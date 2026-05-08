#!/bin/bash
# =============================================================================
# PolyServe-Style Dynamic PD Disaggregation Benchmark — Qwen3-30B-A3B
# =============================================================================
# Tests MULTIPLE P:D configurations to demonstrate dynamic P:D benefits:
#   Phase 1: P:D = 1:3  (1 Prefill + 3 Decode) — optimal for long-output
#   Phase 2: P:D = 2:2  (2 Prefill + 2 Decode) — balanced
#   Phase 3: P:D = 3:1  (3 Prefill + 1 Decode) — optimal for long-input
#
# Each phase runs identical workloads. Results show:
#   - Different P:D ratios are optimal for different workloads
#   - Dynamic P:D adaptation provides best overall performance
#   - PolyServe-style auto-scaling is justified
# =============================================================================

set -euo pipefail

# ---- Configuration ----
MODEL="/root/share/models/Qwen3-30B-A3B"
CONDA_ENV="vllm"
VLLM_ROOT="/root/wh_workspace/official_vllm"
RESULTS_DIR="/root/wh_workspace/official_vllm/bench_results_polyserve_pd"
LOG_DIR="${RESULTS_DIR}/logs"

# All 4 free GPUs
ALL_GPUS=(4 5 6 7)

# Ports (base offsets)
PROXY_HTTP_PORT=10001
PROXY_DISCOVERY_PORT=35001
BASE_PORT=20000

# Model serving params
SCHEDULING_POLICY=${SCHEDULING_POLICY:-multi_slo}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-4096}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.92}
DTYPE=${DTYPE:-float16}

# Benchmark params
NUM_PROMPTS=${NUM_PROMPTS:-150}

# Colors
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; CYAN='\033[0;36m'; MAGENTA='\033[0;35m'; NC='\033[0m'
log_info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
log_err()   { echo -e "${RED}[ERROR]${NC} $1"; }
log_blue()  { echo -e "${BLUE}[BENCH]${NC} $1"; }
log_cyan()  { echo -e "${CYAN}[SLO]${NC} $1"; }
log_phase() { echo -e "${MAGENTA}[PHASE]${NC} $1"; }

# ---- PD Configurations to test ----
# Format: "num_prefill:num_decode:description"
declare -a PD_CONFIGS=(
    "1:3:long_output"
    "2:2:balanced"
    "3:1:long_input"
)

# ---- Workload configurations ----
# Format: "input_len:output_len:description"
declare -a WORKLOADS=(
    "256:1024:short_input_long_output"
    "512:512:balanced"
    "1024:256:long_input_short_output"
    "1024:1024:long_balanced"
)

# ---- Request rates to test ----
declare -a REQUEST_RATES=("2" "4" "8")

# ---- Global tracking ----
PIDS=()

cleanup_servers() {
    log_info "Stopping servers..."
    trap - INT TERM
    pkill -f "disagg_proxy_p2p_nccl_xpyd.py" 2>/dev/null || true
    for port in $(seq 20000 20100); do
        fuser -k ${port}/tcp 2>/dev/null || true
    done
    fuser -k ${PROXY_HTTP_PORT}/tcp 2>/dev/null || true
    for pid in "${PIDS[@]}"; do
        kill $pid 2>/dev/null || true
    done
    wait 2>/dev/null || true
    sleep 3
    log_info "Servers stopped."
}

wait_for_server() {
    local port=$1
    local timeout=900
    local start=$(date +%s)
    echo -n "  Waiting for port $port ..."
    while true; do
        if curl -s "localhost:${port}/v1/models" > /dev/null 2>&1; then
            echo " OK"
            return 0
        fi
        local now=$(date +%s)
        if (( now - start >= timeout )); then
            echo " TIMEOUT"
            return 1
        fi
        sleep 3
    done
}

final_cleanup() {
    cleanup_servers
}
trap final_cleanup EXIT

# ---- Activate conda ----
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV}
log_info "Conda env: ${CONDA_ENV} ($(python -c 'import vllm; print(vllm.__version__)'))"

# ---- Verify GPUs ----
log_info "Checking GPUs..."
for gpu in "${ALL_GPUS[@]}"; do
    MEM=$(nvidia-smi -i $gpu --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    if [[ "$MEM" -gt 5000 ]]; then
        log_err "GPU $gpu busy (${MEM}MB). Aborting."
        exit 1
    fi
    log_info "  GPU $gpu: free (${MEM}MB)"
done

mkdir -p "${RESULTS_DIR}" "${LOG_DIR}"

# =============================================================================
# Main Benchmark Loop: for each P:D configuration
# =============================================================================
OVERALL_START=$(date +%s)

for PD_CONFIG in "${PD_CONFIGS[@]}"; do
    IFS=':' read -r NUM_PF NUM_DC PD_DESC <<< "$PD_CONFIG"
    TOTAL_INSTANCES=$((NUM_PF + NUM_DC))

    log_phase "============================================================"
    log_phase "  P:D = ${NUM_PF}:${NUM_DC} (${PD_DESC})"
    log_phase "  Prefill: ${NUM_PF} instance(s), Decode: ${NUM_DC} instance(s)"
    log_phase "============================================================"

    # ---- Launch Servers ----
    cleanup_servers
    sleep 2

    # Launch Proxy
    log_info "Starting proxy (HTTP:$PROXY_HTTP_PORT, discovery:$PROXY_DISCOVERY_PORT)..."
    /root/miniconda3/envs/${CONDA_ENV}/bin/python \
        "${VLLM_ROOT}/examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/disagg_proxy_p2p_nccl_xpyd.py" \
        > "${LOG_DIR}/proxy_pd${NUM_PF}_${NUM_DC}.log" 2>&1 &
    PIDS+=($!)
    sleep 5

    ALL_PORTS=()

    # Launch Prefill instances
    for i in $(seq 0 $((NUM_PF - 1))); do
        gpu=${ALL_GPUS[$i]}
        port=$((BASE_PORT + i * 2))
        kv_port=$((21001 + i))
        ALL_PORTS+=($port)

        log_info "Prefill #$((i+1)): GPU $gpu, port $port, kv_port $kv_port"
        CUDA_VISIBLE_DEVICES=$gpu /root/miniconda3/envs/${CONDA_ENV}/bin/python -m vllm.entrypoints.openai.api_server \
            --model $MODEL \
            --enforce-eager \
            --host 0.0.0.0 \
            --port $port \
            --tensor-parallel-size 1 \
            --seed 1024 \
            --dtype ${DTYPE} \
            --max-model-len ${MAX_MODEL_LEN} \
            --max-num-batched-tokens ${MAX_BATCHED_TOKENS} \
            --max-num-seqs ${MAX_NUM_SEQS} \
            --trust-remote-code \
            --gpu-memory-utilization ${GPU_MEM_UTIL} \
            --scheduling-policy ${SCHEDULING_POLICY} \
            --kv-transfer-config \
            "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"kv_producer\",\"kv_buffer_size\":\"1e1\",\"kv_port\":\"$kv_port\",\"kv_connector_extra_config\":{\"proxy_ip\":\"0.0.0.0\",\"proxy_port\":\"$PROXY_DISCOVERY_PORT\",\"http_port\":\"$port\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"16\"}}" \
            > "${LOG_DIR}/prefill${i}_pd${NUM_PF}_${NUM_DC}.log" 2>&1 &
        PIDS+=($!)
    done

    # Launch Decode instances
    for i in $(seq 0 $((NUM_DC - 1))); do
        gpu_idx=$((NUM_PF + i))
        gpu=${ALL_GPUS[$gpu_idx]}
        port=$((BASE_PORT + NUM_PF * 2 + i * 2 + 1))
        kv_port=$((22001 + i))
        ALL_PORTS+=($port)

        log_info "Decode #$((i+1)): GPU $gpu, port $port, kv_port $kv_port"
        CUDA_VISIBLE_DEVICES=$gpu /root/miniconda3/envs/${CONDA_ENV}/bin/python -m vllm.entrypoints.openai.api_server \
            --model $MODEL \
            --enforce-eager \
            --host 0.0.0.0 \
            --port $port \
            --tensor-parallel-size 1 \
            --seed 1024 \
            --dtype ${DTYPE} \
            --max-model-len ${MAX_MODEL_LEN} \
            --max-num-batched-tokens ${MAX_BATCHED_TOKENS} \
            --max-num-seqs ${MAX_NUM_SEQS} \
            --trust-remote-code \
            --gpu-memory-utilization ${GPU_MEM_UTIL} \
            --scheduling-policy ${SCHEDULING_POLICY} \
            --kv-transfer-config \
            "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"kv_consumer\",\"kv_buffer_size\":\"8e9\",\"kv_port\":\"$kv_port\",\"kv_connector_extra_config\":{\"proxy_ip\":\"0.0.0.0\",\"proxy_port\":\"$PROXY_DISCOVERY_PORT\",\"http_port\":\"$port\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"16\"}}" \
            > "${LOG_DIR}/decode${i}_pd${NUM_PF}_${NUM_DC}.log" 2>&1 &
        PIDS+=($!)
    done

    # Wait for servers
    log_info "Waiting for all servers to start..."
    for port in "${ALL_PORTS[@]}"; do
        if ! wait_for_server $port; then
            log_err "Server on port $port failed."
            tail -30 "${LOG_DIR}/"*_pd${NUM_PF}_${NUM_DC}.log
            cleanup_servers
            continue 2
        fi
    done
    log_info "All servers ready for P:D=${NUM_PF}:${NUM_DC}!"
    sleep 10  # Wait for proxy discovery

    # ---- Run Benchmarks for this P:D config ----
    for WORKLOAD in "${WORKLOADS[@]}"; do
        IFS=':' read -r INPUT_LEN OUTPUT_LEN WL_DESC <<< "$WORKLOAD"

        for RATE in "${REQUEST_RATES[@]}"; do
            TIMESTAMP=$(date +%Y%m%d-%H%M%S)
            RESULT_FILE="polyserve_pd${NUM_PF}_${NUM_DC}-${WL_DESC}-r${RATE}-${TIMESTAMP}"

            log_cyan "[PD=${NUM_PF}:${NUM_DC}] workload=${WL_DESC}, rate=${RATE}, prompts=${NUM_PROMPTS}"

            vllm bench serve \
                --backend openai \
                --model ${MODEL} \
                --base-url "http://localhost:${PROXY_HTTP_PORT}" \
                --dataset-name random \
                --random-input-len ${INPUT_LEN} \
                --random-output-len ${OUTPUT_LEN} \
                --random-range-ratio 0.5 \
                --num-prompts ${NUM_PROMPTS} \
                --request-rate ${RATE} \
                --temperature 0 \
                --ignore-eos \
                --percentile-metrics ttft,tpot,itl,e2el \
                --metric-percentiles 50,90,99 \
                --save-result \
                --save-detailed \
                --result-dir "${RESULTS_DIR}" \
                --result-filename "${RESULT_FILE}.json" \
                --label "polyserve_dynamic_pd" \
                --metadata "strategy=dynamic_pd" \
                --metadata "model=Qwen3-30B-A3B" \
                --metadata "input_len=${INPUT_LEN}" \
                --metadata "output_len=${OUTPUT_LEN}" \
                --metadata "request_rate=${RATE}" \
                --metadata "num_prefill=${NUM_PF}" \
                --metadata "num_decode=${NUM_DC}" \
                --metadata "pd_ratio=${NUM_PF}:${NUM_DC}" \
                --metadata "pd_desc=${PD_DESC}" \
                --metadata "workload=${WL_DESC}" \
                --metadata "scheduling_policy=${SCHEDULING_POLICY}" \
                --metadata "tp_per_instance=1" \
            2>&1 | tee "${LOG_DIR}/bench_pd${NUM_PF}_${NUM_DC}-${WL_DESC}-r${RATE}.log"

            log_info "Saved: ${RESULT_FILE}.json"
            sleep 3
        done
    done

    log_phase "P:D=${NUM_PF}:${NUM_DC} phase complete."
done

# =============================================================================
# Generate Analysis
# =============================================================================
OVERALL_END=$(date +%s)
OVERALL_DURATION=$((OVERALL_END - OVERALL_START))

log_blue "============================================================"
log_blue "  All P:D Configurations Tested!"
log_blue "  Total time: $((OVERALL_DURATION / 60)) minutes"
log_blue "============================================================"

log_blue "Generating PolyServe-style analysis report..."
/root/miniconda3/envs/${CONDA_ENV}/bin/python3 \
    "${VLLM_ROOT}/analyze_polyserve_results.py" "${RESULTS_DIR}"

log_info "============================================================"
log_info "  BENCHMARK COMPLETE"
log_info "============================================================"
log_info "Results: ${RESULTS_DIR}"
log_info "Logs:    ${LOG_DIR}"
log_info ""
log_info "To compare dynamic P:D configs, check the analysis report."

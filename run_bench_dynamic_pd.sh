#!/bin/bash
# ============================================================
# Official vLLM Dynamic P:D Benchmark with Multi-SLO Scheduling
# Model: Qwen3-30B-A3B
#
# Features:
#   1. Dynamic P:D: varied input/output with random range
#   2. Multi-SLO scheduling (--scheduling-policy multi_slo)
#   3. Per-request SLO classification via slo_per_token_latency_ms
#   4. Comprehensive metrics: TTFT, TPOT, E2EL, raw/eff throughput,
#      total/per-tier SLO achievement rates
#
# Test Matrix:
#   SLO tiers: Tight(20ms), Medium(50ms), Loose(100ms)
#   P:D configs: varied (not fixed ratio)
#   Request rates: inf, 2, 4, 8, 16
# ============================================================

set -e

MODEL_PATH="/root/share/models/Qwen3-30B-A3B"
HOST="0.0.0.0"
PORT=8001
NUM_PROMPTS=300
RANGE_RATIO=0.5
RESULTS_DIR="/root/wh_workspace/official_vllm/bench_results_dynamic_pd"
CONDA_ENV="vllm"
SCHED_POLICY="multi_slo"

# Dynamic P&D configs: "input_len:output_len"
declare -a CONFIGS=(
    "128:128"     # P:D ~ 1:1   balanced short
    "128:512"     # P:D ~ 1:4   short prefill / long decode
    "256:256"     # P:D ~ 1:1   balanced medium-short
    "256:1024"    # P:D ~ 1:4   medium prefill / long decode
    "512:256"     # P:D ~ 2:1   medium prefill / short decode
    "512:512"     # P:D ~ 1:1   balanced medium
    "512:1536"    # P:D ~ 1:3   medium prefill / long decode
    "1024:512"    # P:D ~ 2:1   long prefill / short decode
    "1024:1024"   # P:D ~ 1:1   balanced long
    "1024:3072"   # P:D ~ 1:3   long prefill / very long decode
    "2048:512"    # P:D ~ 4:1   very long prefill / short decode
    "2048:2048"   # P:D ~ 1:1   balanced very long
)

declare -a REQUEST_RATES=("inf" "2" "4" "8" "16")

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
log_info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_blue()  { echo -e "${BLUE}[BENCH]${NC} $1"; }

cleanup() {
    log_info "Cleaning up..."
    [ -n "$SERVER_PID" ] && kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    fuser -k ${PORT}/tcp 2>/dev/null || true
    log_info "Cleanup done."
}
trap cleanup EXIT

# ---- Activate conda ----
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV}
log_info "Activated conda env: ${CONDA_ENV} (vLLM $(python -c 'import vllm; print(vllm.__version__)'))"

# ---- GPU selection ----
log_info "Checking GPU availability..."
CUDA_VISIBLE_DEVICES=""
for i in $(seq 0 7); do
    MEM_USED=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo "99999")
    MEM_USED=$(echo $MEM_USED | tr -d ' ')
    if [ "$MEM_USED" -lt 1000 ]; then
        [ -n "$CUDA_VISIBLE_DEVICES" ] && CUDA_VISIBLE_DEVICES+=","
        CUDA_VISIBLE_DEVICES+="${i}"
    fi
done
log_info "Free GPUs: ${CUDA_VISIBLE_DEVICES}"

[ -z "$CUDA_VISIBLE_DEVICES" ] && { log_error "No free GPUs!"; exit 1; }

NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
TP=2
[ "$NUM_GPUS" -lt 2 ] && TP=1
log_info "Using tensor_parallel=${TP}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
mkdir -p ${RESULTS_DIR}

# ---- Start vLLM Server with Multi-SLO Scheduler ----
log_blue "=========================================="
log_blue " Starting vLLM with Multi-SLO Scheduler"
log_blue " Scheduling Policy: ${SCHED_POLICY}"
log_blue "=========================================="

vllm serve ${MODEL_PATH} \
    --tensor-parallel-size ${TP} \
    --host ${HOST} \
    --port ${PORT} \
    --trust-remote-code \
    --dtype auto \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.90 \
    --scheduling-policy ${SCHED_POLICY} \
    --disable-log-requests \
    > /tmp/vllm_dynamic_pd_slo_server.log 2>&1 &

SERVER_PID=$!

MAX_WAIT=600
ELAPSED=0
log_info "Waiting for server (multi_slo scheduler)..."
while [ $ELAPSED -lt $MAX_WAIT ]; do
    if curl -s http://localhost:${PORT}/v1/models > /dev/null 2>&1; then
        log_info "Server is ready!"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        log_error "Server died! Log:"
        tail -30 /tmp/vllm_dynamic_pd_slo_server.log
        exit 1
    fi
    sleep 5
    ELAPSED=$((ELAPSED + 5))
    echo -n "."
done
echo ""

if [ $ELAPSED -ge $MAX_WAIT ]; then
    log_error "Server startup timeout!"
    tail -30 /tmp/vllm_dynamic_pd_slo_server.log
    exit 1
fi

curl -s http://localhost:${PORT}/v1/models | python -m json.tool 2>/dev/null | head -5

# ---- Run Benchmarks ----
log_blue "=========================================="
log_blue " Starting Dynamic P:D + Multi-SLO Benchmarks"
log_blue " Model: Qwen3-30B-A3B"
log_blue " Prompts: ${NUM_PROMPTS}, Range Ratio: ${RANGE_RATIO}"
log_blue " Scheduler: ${SCHED_POLICY}"
log_blue " Configs: ${#CONFIGS[@]} x Rates: ${#REQUEST_RATES[@]}"
log_blue "=========================================="

TOTAL_RUNS=$((${#CONFIGS[@]} * ${#REQUEST_RATES[@]}))
CURRENT=0

for CONFIG in "${CONFIGS[@]}"; do
    INPUT_LEN=${CONFIG%%:*}
    OUTPUT_LEN=${CONFIG##*:}

    PD_RATIO=$(python3 -c "
from fractions import Fraction
f = Fraction(${INPUT_LEN}, ${OUTPUT_LEN})
print(f'{f.numerator}:{f.denominator}')
")

    log_blue ""
    log_blue "========== Config: in=${INPUT_LEN}, out=${OUTPUT_LEN} (P:D~${PD_RATIO}) =========="

    for RATE in "${REQUEST_RATES[@]}"; do
        CURRENT=$((CURRENT + 1))
        log_blue "[${CURRENT}/${TOTAL_RUNS}] rate=${RATE}"

        TIMESTAMP=$(date +%Y%m%d-%H%M%S)
        LABEL="dynamic_pd_slo"
        RESULT_FILE="${LABEL}-in${INPUT_LEN}-out${OUTPUT_LEN}-r${RATE}-${TIMESTAMP}"

        vllm bench serve \
            --backend openai \
            --model ${MODEL_PATH} \
            --base-url http://localhost:${PORT} \
            --dataset-name random \
            --random-input-len ${INPUT_LEN} \
            --random-output-len ${OUTPUT_LEN} \
            --random-range-ratio ${RANGE_RATIO} \
            --num-prompts ${NUM_PROMPTS} \
            --request-rate ${RATE} \
            --temperature 0 \
            --ignore-eos \
            --percentile-metrics ttft,tpot,itl,e2el \
            --metric-percentiles 50,90,99 \
            --save-result \
            --save-detailed \
            --result-dir ${RESULTS_DIR} \
            --result-filename "${RESULT_FILE}.json" \
            --label "${LABEL}" \
            --metadata "strategy=dynamic_pd_multi_slo" \
            --metadata "model=Qwen3-30B-A3B" \
            --metadata "input_len=${INPUT_LEN}" \
            --metadata "output_len=${OUTPUT_LEN}" \
            --metadata "pd_ratio_approx=${PD_RATIO}" \
            --metadata "request_rate=${RATE}" \
            --metadata "range_ratio=${RANGE_RATIO}" \
            --metadata "scheduling_policy=${SCHED_POLICY}" \
            --metadata "tp=${TP}"

        log_info "Saved: ${RESULT_FILE}.json"
        sleep 5
    done
done

# ---- Generate Analysis ----
log_blue "=========================================="
log_blue " Generating SLO Analysis Report"
log_blue "=========================================="

conda run -n ${CONDA_ENV} python3 /root/wh_workspace/official_vllm/analyze_slo.py ${RESULTS_DIR}

log_info "Done! Results: ${RESULTS_DIR}"
log_info "Server log: /tmp/vllm_dynamic_pd_slo_server.log"

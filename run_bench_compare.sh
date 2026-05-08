#!/bin/bash
# ============================================================
# Official vLLM Benchmark: FCFS vs Multi-SLO Comparison
# with Dynamic P:D and Per-Request SLO Injection
#
# Runs the same workload twice:
#   1. FCFS (default scheduler)
#   2. Multi-SLO scheduler
# Then compares results side-by-side.
# ============================================================

set -e

MODEL_PATH="/root/share/models/Qwen3-30B-A3B"
HOST="0.0.0.0"
PORT=8001
NUM_PROMPTS=200
RANGE_RATIO=0.5
RESULTS_DIR="/root/wh_workspace/official_vllm/bench_results_slo_compare"
CONDA_ENV="vllm"

# Representative configs covering different P:D ratios
declare -a CONFIGS=(
    "128:128"     # P:D ~ 1:1
    "256:1024"    # P:D ~ 1:4
    "512:512"     # P:D ~ 1:1
    "512:1536"    # P:D ~ 1:3
    "1024:512"    # P:D ~ 2:1
    "1024:3072"   # P:D ~ 1:3
)

declare -a REQUEST_RATES=("inf" "4" "8" "16")
declare -a SCHED_POLICIES=("fcfs" "multi_slo")

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; CYAN='\033[0;36m'; NC='\033[0m'
log_info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_blue()  { echo -e "${BLUE}[BENCH]${NC} $1"; }
log_cyan()  { echo -e "${CYAN}[COMPARE]${NC} $1"; }

cleanup() {
    log_info "Cleaning up..."
    [ -n "$SERVER_PID" ] && kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    fuser -k ${PORT}/tcp 2>/dev/null || true
}
trap cleanup EXIT

source /root/miniconda3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV}
log_info "Conda env: ${CONDA_ENV} (vLLM $(python -c 'import vllm; print(vllm.__version__)'))"

# GPU selection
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
TP=2; [ "$NUM_GPUS" -lt 2 ] && TP=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
mkdir -p ${RESULTS_DIR}

# ---- Run each scheduling policy ----
for POLICY in "${SCHED_POLICIES[@]}"; do
    log_cyan ""
    log_cyan "=========================================="
    log_cyan " Starting Benchmark with Policy: ${POLICY}"
    log_cyan "=========================================="

    # Kill any existing server
    fuser -k ${PORT}/tcp 2>/dev/null || true
    sleep 3

    # Start server
    SCHED_FLAG=""
    if [ "$POLICY" = "multi_slo" ]; then
        SCHED_FLAG="--scheduling-policy multi_slo"
    fi

    log_info "Starting vLLM server (policy=${POLICY})..."
    vllm serve ${MODEL_PATH} \
        --tensor-parallel-size ${TP} \
        --host ${HOST} \
        --port ${PORT} \
        --trust-remote-code \
        --dtype auto \
        --max-model-len 4096 \
        --gpu-memory-utilization 0.90 \
        ${SCHED_FLAG} \
        --disable-log-requests \
        > /tmp/vllm_bench_${POLICY}.log 2>&1 &

    SERVER_PID=$!

    MAX_WAIT=600; ELAPSED=0
    while [ $ELAPSED -lt $MAX_WAIT ]; do
        if curl -s http://localhost:${PORT}/v1/models > /dev/null 2>&1; then
            log_info "Server ready (${POLICY})"
            break
        fi
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            log_error "Server died!"; tail -20 /tmp/vllm_bench_${POLICY}.log; exit 1
        fi
        sleep 5; ELAPSED=$((ELAPSED + 5)); echo -n "."
    done
    echo ""
    [ $ELAPSED -ge $MAX_WAIT ] && { log_error "Timeout!"; tail -20 /tmp/vllm_bench_${POLICY}.log; exit 1; }

    # Run benchmarks
    for CONFIG in "${CONFIGS[@]}"; do
        INPUT_LEN=${CONFIG%%:*}
        OUTPUT_LEN=${CONFIG##*:}
        PD_RATIO=$(python3 -c "from fractions import Fraction; f=Fraction(${INPUT_LEN},${OUTPUT_LEN}); print(f'{f.numerator}:{f.denominator}')")

        for RATE in "${REQUEST_RATES[@]}"; do
            TIMESTAMP=$(date +%Y%m%d-%H%M%S)
            LABEL="${POLICY}_dynamic_pd"
            RESULT_FILE="${LABEL}-in${INPUT_LEN}-out${OUTPUT_LEN}-r${RATE}-${TIMESTAMP}"

            log_blue "[${POLICY}] in=${INPUT_LEN}, out=${OUTPUT_LEN}, rate=${RATE}"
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
                --metadata "scheduling_policy=${POLICY}" \
                --metadata "model=Qwen3-30B-A3B" \
                --metadata "input_len=${INPUT_LEN}" \
                --metadata "output_len=${OUTPUT_LEN}" \
                --metadata "pd_ratio_approx=${PD_RATIO}" \
                --metadata "request_rate=${RATE}" \
                --metadata "range_ratio=${RANGE_RATIO}" \
                --metadata "tp=${TP}"

            sleep 3
        done
    done

    # Stop server
    log_info "Stopping server (${POLICY})..."
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    fuser -k ${PORT}/tcp 2>/dev/null || true
    sleep 5
done

# ---- Generate Comparative Analysis ----
log_cyan ""
log_cyan "=========================================="
log_cyan " Generating Comparative SLO Report"
log_cyan "=========================================="

conda run -n ${CONDA_ENV} python3 /root/wh_workspace/official_vllm/analyze_slo.py ${RESULTS_DIR}

log_info "Comparison complete! Results: ${RESULTS_DIR}"

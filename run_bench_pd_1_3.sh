#!/bin/bash
# ============================================================
# Official vLLM P:D=1:3 Benchmark with SLO Analysis
# Model: Qwen3-30B-A3B
# P:D = 1:3 => input_tokens : output_tokens = 1 : 3
# Configurations: 256:768, 512:1536, 1024:3072
# Metrics: TTFT, TPOT, E2EL, Raw/Eff Throughput, SLO rates
# ============================================================

set -e

# ---- Configuration ----
MODEL_PATH="/root/share/models/Qwen3-30B-A3B"
HOST="0.0.0.0"
PORT=8001
NUM_PROMPTS=300
RESULTS_DIR="/root/wh_workspace/official_vllm/bench_results_pd_1_3"

# P:D = 1:3 configurations
declare -a INPUT_LENS=(256 512 1024)
declare -a OUTPUT_LENS=(768 1536 3072)

# Request rates to test (inf = burst all at once)
declare -a REQUEST_RATES=("inf" "2" "4" "8" "16")

# Conda environment
CONDA_ENV="vllm"

# SLO thresholds (ms)
TTFT_SLO=1000
TPOT_SLO=100
E2EL_SLO_BASE=5000

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

log_info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_blue()  { echo -e "${BLUE}[BENCH]${NC} $1"; }

cleanup() {
    log_info "Cleaning up..."
    if [ -n "$SERVER_PID" ]; then
        kill $SERVER_PID 2>/dev/null || true
        wait $SERVER_PID 2>/dev/null || true
    fi
    fuser -k ${PORT}/tcp 2>/dev/null || true
    log_info "Cleanup done."
}
trap cleanup EXIT

# ---- Step 0: Activate conda ----
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ${CONDA_ENV}
log_info "Activated conda env: ${CONDA_ENV} (vLLM $(python -c 'import vllm; print(vllm.__version__)'))"

# ---- Step 1: GPU selection ----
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

if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    log_error "No free GPUs!"
    exit 1
fi

NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
TP=2
[ "$NUM_GPUS" -lt 2 ] && TP=1
log_info "Using tensor_parallel=${TP} with GPUs: ${CUDA_VISIBLE_DEVICES}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
mkdir -p ${RESULTS_DIR}

# ---- Step 2: Start vLLM Server ----
log_info "Starting vLLM server..."
log_info "  Model: ${MODEL_PATH}"
log_info "  TP: ${TP}, Port: ${PORT}"

vllm serve ${MODEL_PATH} \
    --tensor-parallel-size ${TP} \
    --host ${HOST} \
    --port ${PORT} \
    --trust-remote-code \
    --dtype auto \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.90 \
    --disable-log-requests \
    > /tmp/vllm_pd_bench_server.log 2>&1 &

SERVER_PID=$!

MAX_WAIT=600
ELAPSED=0
log_info "Waiting for server to start..."
while [ $ELAPSED -lt $MAX_WAIT ]; do
    if curl -s http://localhost:${PORT}/v1/models > /dev/null 2>&1; then
        log_info "Server is ready!"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        log_error "Server died! Log:"
        tail -30 /tmp/vllm_pd_bench_server.log
        exit 1
    fi
    sleep 5
    ELAPSED=$((ELAPSED + 5))
    echo -n "."
done
echo ""

if [ $ELAPSED -ge $MAX_WAIT ]; then
    log_error "Server startup timeout!"
    tail -30 /tmp/vllm_pd_bench_server.log
    exit 1
fi

# Health check
curl -s http://localhost:${PORT}/v1/models | python -m json.tool 2>/dev/null | head -5

# ---- Step 3: Run Benchmarks ----
log_blue "=========================================="
log_blue " Starting P:D=1:3 Benchmarks"
log_blue " Model: Qwen3-30B-A3B"
log_blue " Prompts: ${NUM_PROMPTS}"
log_blue "=========================================="

for idx in "${!INPUT_LENS[@]}"; do
    INPUT_LEN=${INPUT_LENS[$idx]}
    OUTPUT_LEN=${OUTPUT_LENS[$idx]}

    log_blue ""
    log_blue "=========================================="
    log_blue " Config: input=${INPUT_LEN}, output=${OUTPUT_LEN} (P:D=1:3)"
    log_blue "=========================================="

    for RATE in "${REQUEST_RATES[@]}"; do
        log_blue "--- request_rate=${RATE} ---"

        TIMESTAMP=$(date +%Y%m%d-%H%M%S)
        LABEL="official_vllm_pd_1_3"
        RESULT_FILE="${LABEL}-${RATE}qps-input${INPUT_LEN}-output${OUTPUT_LEN}-${TIMESTAMP}"

        vllm bench serve \
            --backend openai \
            --model ${MODEL_PATH} \
            --base-url http://localhost:${PORT} \
            --dataset-name random \
            --random-input-len ${INPUT_LEN} \
            --random-output-len ${OUTPUT_LEN} \
            --random-range-ratio 0.0 \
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
            --metadata "pd_ratio=1:3" \
            --metadata "model=Qwen3-30B-A3B" \
            --metadata "input_len=${INPUT_LEN}" \
            --metadata "output_len=${OUTPUT_LEN}" \
            --metadata "request_rate=${RATE}" \
            --metadata "tp=${TP}"

        log_info "Saved: ${RESULTS_DIR}/${RESULT_FILE}.json"

        # Cool down between runs
        sleep 10
    done
done

# ---- Step 4: Generate Analysis ----
log_blue ""
log_blue "=========================================="
log_blue " Generating SLO Analysis Report"
log_blue "=========================================="

python3 /root/wh_workspace/official_vllm/analyze_slo.py ${RESULTS_DIR}

log_info "Benchmark complete! Results in: ${RESULTS_DIR}"
log_info "Server log: /tmp/vllm_pd_bench_server.log"

#!/bin/bash
# ============================================================
# Official vLLM Benchmark: P:D=1:3 with Qwen3-30B-A3B
# ============================================================
# P:D = 1:3 means Prefill:Decode = 1:3
# i.e., input_tokens : output_tokens = 1 : 3
# Configurations tested:
#   - input=256,  output=768
#   - input=512,  output=1536
#   - input=1024, output=3072
# ============================================================

set -e

MODEL_PATH="/root/share/models/Qwen3-30B-A3B"
HOST="0.0.0.0"
PORT=8001
NUM_PROMPTS=300
GPUS="0,1,2,3,4,5,6"  # Skip GPU 7 (occupied)

# P:D = 1:3 configurations
declare -a INPUT_LENS=(256 512 1024)
declare -a OUTPUT_LENS=(768 1536 3072)

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

cleanup() {
    log_info "Cleaning up..."
    # Kill vLLM server
    if [ -n "$SERVER_PID" ]; then
        kill $SERVER_PID 2>/dev/null || true
        wait $SERVER_PID 2>/dev/null || true
    fi
    # Also kill any remaining vllm on our port
    fuser -k ${PORT}/tcp 2>/dev/null || true
    log_info "Cleanup done."
}

trap cleanup EXIT

# ---- Step 1: Check GPU availability ----
log_info "Checking GPU availability..."
FREE_GPUS=""
for i in $(seq 0 7); do
    MEM_USED=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo "99999")
    MEM_USED=$(echo $MEM_USED | tr -d ' ')
    if [ "$MEM_USED" -lt 1000 ]; then
        FREE_GPUS="${FREE_GPUS}${i},"
    fi
done
FREE_GPUS="${FREE_GPUS%,}"
log_info "Free GPUs: ${FREE_GPUS}"

if [ -z "$FREE_GPUS" ]; then
    log_error "No free GPUs available!"
    exit 1
fi

NUM_GPUS=$(echo $FREE_GPUS | tr ',' '\n' | wc -l)
log_info "Number of free GPUs: ${NUM_GPUS}"

# For Qwen3-30B-A3B (MoE, ~30B total, 3B active), single GPU is sufficient
# But tensor_parallel can be used for higher throughput
TP=1
if [ "$NUM_GPUS" -ge 2 ]; then
    TP=2
fi
log_info "Using tensor_parallel=${TP}"

# Use only needed GPUs
IFS=',' read -ra GPU_ARRAY <<< "$FREE_GPUS"
CUDA_VISIBLE_DEVICES=""
for ((i=0; i<TP; i++)); do
    if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
        CUDA_VISIBLE_DEVICES+=","
    fi
    CUDA_VISIBLE_DEVICES+="${GPU_ARRAY[$i]}"
done
log_info "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

# ---- Step 2: Start vLLM Server ----
log_info "Starting vLLM server with Qwen3-30B-A3B..."
log_info "Model: ${MODEL_PATH}"
log_info "TP: ${TP}"
log_info "Port: ${PORT}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}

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

# Wait for server to be ready
log_info "Waiting for server to start (this may take a few minutes)..."
MAX_WAIT=600
ELAPSED=0
while [ $ELAPSED -lt $MAX_WAIT ]; do
    if curl -s http://localhost:${PORT}/v1/models > /dev/null 2>&1; then
        log_info "Server is ready!"
        break
    fi
    # Check if process died
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        log_error "Server process died! Check /tmp/vllm_pd_bench_server.log"
        tail -50 /tmp/vllm_pd_bench_server.log
        exit 1
    fi
    sleep 5
    ELAPSED=$((ELAPSED + 5))
    echo -n "."
done

if [ $ELAPSED -ge $MAX_WAIT ]; then
    log_error "Server did not start within ${MAX_WAIT}s!"
    tail -50 /tmp/vllm_pd_bench_server.log
    exit 1
fi

echo ""
# Quick health check
log_info "Server health check:"
curl -s http://localhost:${PORT}/v1/models | python -m json.tool 2>/dev/null | head -10

# ---- Step 3: Run Benchmarks ----
RESULTS_DIR="/root/wh_workspace/official_vllm/bench_results_pd_1_3"
mkdir -p ${RESULTS_DIR}

log_info "=========================================="
log_info " Starting P:D=1:3 Benchmarks"
log_info " Model: Qwen3-30B-A3B"
log_info " Num Prompts: ${NUM_PROMPTS}"
log_info "=========================================="

# Test with different request rates
declare -a REQUEST_RATES=("inf" "4" "8" "16")

for idx in "${!INPUT_LENS[@]}"; do
    INPUT_LEN=${INPUT_LENS[$idx]}
    OUTPUT_LEN=${OUTPUT_LENS[$idx]}
    PD_RATIO="1:3"

    log_info ""
    log_info "=========================================="
    log_info " Config: input=${INPUT_LEN}, output=${OUTPUT_LEN} (P:D=${PD_RATIO})"
    log_info "=========================================="

    for RATE in "${REQUEST_RATES[@]}"; do
        log_info "--- Running with request_rate=${RATE} ---"

        RESULT_FILE="${RESULTS_DIR}/pd_${PD_RATIO//:/_}_input${INPUT_LEN}_output${OUTPUT_LEN}_rate${RATE}.json"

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
            --result-filename "$(basename ${RESULT_FILE})" \
            --label "official_vllm_pd_1_3" \
            --metadata "pd_ratio=1:3" \
            --metadata "model=Qwen3-30B-A3B" \
            --metadata "input_len=${INPUT_LEN}" \
            --metadata "output_len=${OUTPUT_LEN}" \
            --metadata "request_rate=${RATE}" \
            --metadata "tp=${TP}"

        log_info "Results saved to: ${RESULT_FILE}"
    done
done

# ---- Step 4: Summary ----
log_info ""
log_info "=========================================="
log_info " BENCHMARK COMPLETE"
log_info "=========================================="
log_info "Results directory: ${RESULTS_DIR}"
log_info ""
log_info "Summary of results:"
echo ""

for f in ${RESULTS_DIR}/*.json; do
    if [ -f "$f" ]; then
        echo "=== $(basename $f) ==="
        python -c "
import json
with open('$f') as fh:
    d = json.load(fh)
print(f\"  Input/Output tokens: {d.get('total_input_tokens', 'N/A')} / {d.get('total_output_tokens', 'N/A')}\")
print(f\"  Completed/Failed: {d.get('completed', 'N/A')} / {d.get('failed', 'N/A')}\")
print(f\"  Request throughput: {d.get('request_throughput', 'N/A'):.2f} req/s\")
print(f\"  Output throughput: {d.get('output_throughput', 'N/A'):.2f} tok/s\")
print(f\"  Total token throughput: {d.get('total_token_throughput', 'N/A'):.2f} tok/s\")
print(f\"  Mean TTFT: {d.get('mean_ttft_ms', 'N/A'):.2f} ms\")
print(f\"  Median TTFT: {d.get('median_ttft_ms', 'N/A'):.2f} ms\")
print(f\"  P99 TTFT: {d.get('p99_ttft_ms', 'N/A'):.2f} ms\")
print(f\"  Mean TPOT: {d.get('mean_tpot_ms', 'N/A'):.2f} ms\")
print(f\"  Median TPOT: {d.get('median_tpot_ms', 'N/A'):.2f} ms\")
print(f\"  Mean ITL: {d.get('mean_itl_ms', 'N/A'):.2f} ms\")
print(f\"  Mean E2EL: {d.get('mean_e2el_ms', 'N/A'):.2f} ms\")
print(f\"  Median E2EL: {d.get('median_e2el_ms', 'N/A'):.2f} ms\")
print(f\"  P99 E2EL: {d.get('p99_e2el_ms', 'N/A'):.2f} ms\")
" 2>/dev/null || echo "  (Could not parse results)"
        echo ""
    fi
done

log_info "Server log: /tmp/vllm_pd_bench_server.log"
log_info "Done!"

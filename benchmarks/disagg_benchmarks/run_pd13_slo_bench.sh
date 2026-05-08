#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# PolyServe P:D=1:3 SLO-aware Disaggregated Inference Benchmark
# =============================================================================
# Launches 1 prefill + 3 decode instances with SLOScheduler + P2pNcclConnector.
# Then runs the SLO benchmark client.
#
# Usage:
#   bash run_pd13_slo_bench.sh
#   bash run_pd13_slo_bench.sh --skip-launch   # skip launching servers
#   bash run_pd13_slo_bench.sh --cleanup        # kill all servers
# =============================================================================

set -euo pipefail

# --- Configuration ---
MODEL=/root/share/models/Qwen3-30B-A3B
MODEL_NAME=$(basename $MODEL)
PROXY_PORT=30001
PROXY_HTTP_PORT=10001

# GPU assignment (0-3 空闲, 各80GB A800)
PREFILL_GPUS=(0)
DECODE_GPUS=(1 2 3)

# Ports
PREFILL_PORTS=(20003)
DECODE_PORTS=(20005 20007 20009)

# Scheduling
SCHEDULING_POLICY=${SCHEDULING_POLICY:-multi_slo}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
MAX_MODEL_LEN=${MAX_MODEL_LEN:=4096}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:=4096}

# Benchmark
NUM_PROMPTS=${NUM_PROMPTS:-50}
REQUEST_RATE=${REQUEST_RATE:-2}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PIDS=()

# --- Helpers ---

cleanup() {
    echo "Stopping all servers..."
    trap - INT TERM
    # Kill proxy
    pkill -f "disagg_proxy_p2p_nccl_xpyd.py" 2>/dev/null || true
    # Kill vllm servers
    for port in "${PREFILL_PORTS[@]}" "${DECODE_PORTS[@]}"; do
        fuser -k ${port}/tcp 2>/dev/null || true
    done
    for pid in "${PIDS[@]}"; do
        kill $pid 2>/dev/null || true
    done
    wait 2>/dev/null || true
    echo "Cleanup done."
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
        sleep 2
    done
}

# --- Handle flags ---
if [[ "${1:-}" == "--cleanup" ]]; then
    cleanup
    exit 0
fi

SKIP_LAUNCH=false
if [[ "${1:-}" == "--skip-launch" ]]; then
    SKIP_LAUNCH=true
fi

trap cleanup INT TERM

# =============================================================================
# Launch
# =============================================================================

if [[ "$SKIP_LAUNCH" == "false" ]]; then
    echo "================================================================"
    echo "  PolyServe P:D=1:3 SLO Benchmark — Launching Servers"
    echo "================================================================"
    echo "  Model:            $MODEL"
    echo "  Scheduling:       $SCHEDULING_POLICY"
    echo "  Max seqs:         $MAX_NUM_SEQS"
    echo "  Prefill GPUs:     ${PREFILL_GPUS[*]}"
    echo "  Decode GPUs:      ${DECODE_GPUS[*]}"
    echo ""

    # --- Launch Proxy ---
    echo "Starting proxy (port $PROXY_HTTP_PORT / discovery $PROXY_PORT)..."
    /root/miniconda3/envs/vllm/bin/python \
        "$VLLM_ROOT/examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/disagg_proxy_p2p_nccl_xpyd.py" &
    PIDS+=($!)
    sleep 3

    # --- Launch Prefill ---
    for i in "${!PREFILL_GPUS[@]}"; do
        gpu=${PREFILL_GPUS[$i]}
        port=${PREFILL_PORTS[$i]}
        kv_port=$((21001 + i))
        echo "Starting prefill #$((i+1)): GPU $gpu, port $port, kv_port $kv_port"

        CUDA_VISIBLE_DEVICES=$gpu /root/miniconda3/envs/vllm/bin/python -m vllm.entrypoints.openai.api_server \
            --model $MODEL \
            --enforce-eager \
            --host 0.0.0.0 \
            --port $port \
            --tensor-parallel-size 1 \
            --seed 1024 \
            --dtype float16 \
            --max-model-len $MAX_MODEL_LEN \
            --max-num-batched-tokens $MAX_BATCHED_TOKENS \
            --max-num-seqs $MAX_NUM_SEQS \
            --trust-remote-code \
            --gpu-memory-utilization 0.92 \
            --scheduling-policy $SCHEDULING_POLICY \
            --kv-transfer-config \
            "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"kv_producer\",\"kv_buffer_size\":\"1e1\",\"kv_port\":\"$kv_port\",\"kv_connector_extra_config\":{\"proxy_ip\":\"0.0.0.0\",\"proxy_port\":\"$PROXY_PORT\",\"http_port\":\"$port\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"16\"}}" \
            > "$SCRIPT_DIR/logs/prefill$((i+1)).log" 2>&1 &
        PIDS+=($!)
    done

    # --- Launch Decode ---
    for i in "${!DECODE_GPUS[@]}"; do
        gpu=${DECODE_GPUS[$i]}
        port=${DECODE_PORTS[$i]}
        kv_port=$((22001 + i))
        echo "Starting decode #$((i+1)): GPU $gpu, port $port, kv_port $kv_port"

        CUDA_VISIBLE_DEVICES=$gpu /root/miniconda3/envs/vllm/bin/python -m vllm.entrypoints.openai.api_server \
            --model $MODEL \
            --enforce-eager \
            --host 0.0.0.0 \
            --port $port \
            --tensor-parallel-size 1 \
            --seed 1024 \
            --dtype float16 \
            --max-model-len $MAX_MODEL_LEN \
            --max-num-batched-tokens $MAX_BATCHED_TOKENS \
            --max-num-seqs $MAX_NUM_SEQS \
            --trust-remote-code \
            --gpu-memory-utilization 0.92 \
            --scheduling-policy $SCHEDULING_POLICY \
            --kv-transfer-config \
            "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"kv_consumer\",\"kv_buffer_size\":\"8e9\",\"kv_port\":\"$kv_port\",\"kv_connector_extra_config\":{\"proxy_ip\":\"0.0.0.0\",\"proxy_port\":\"$PROXY_PORT\",\"http_port\":\"$port\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"16\"}}" \
            > "$SCRIPT_DIR/logs/decode$((i+1)).log" 2>&1 &
        PIDS+=($!)
    done

    # --- Wait for servers ---
    echo ""
    echo "Waiting for all servers to start..."
    mkdir -p "$SCRIPT_DIR/logs"
    for port in "${PREFILL_PORTS[@]}" "${DECODE_PORTS[@]}"; do
        if ! wait_for_server $port; then
            echo "FAILED to start server on port $port. Check logs in $SCRIPT_DIR/logs/"
            cleanup
            exit 1
        fi
    done
    echo ""
    echo "All servers ready!"
fi

# =============================================================================
# Run Benchmark
# =============================================================================
echo ""
echo "================================================================"
echo "  Running SLO Benchmark ($NUM_PROMPTS prompts, $REQUEST_RATE req/s)"
echo "================================================================"
echo ""

/root/miniconda3/envs/vllm/bin/python \
    "$SCRIPT_DIR/slo_bench_client.py" \
    --base-url "http://localhost:$PROXY_HTTP_PORT/v1" \
    --model "$MODEL" \
    --num-prompts $NUM_PROMPTS \
    --request-rate $REQUEST_RATE

echo ""
echo "Benchmark complete. Logs: $SCRIPT_DIR/logs/"

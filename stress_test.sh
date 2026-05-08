#!/bin/bash
echo "==================================="
echo " vLLM 高并发压测脚本 500 并发"
echo "==================================="

# 并发 500 条（A800 最佳压测量）
for i in {1..500}
do
curl -s -N http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/root/share/models/DeepSeek-V2-Lite",
    "prompt": "Please explain large language model inference optimization, scheduling strategy, KV cache management and high throughput performance.",
    "max_tokens": 256,
    "temperature": 0.2
  }' > /dev/null &
sleep 0.01
done

wait
echo "==================================="
echo "压测完成！查看服务端吞吐量！"
echo "==================================="

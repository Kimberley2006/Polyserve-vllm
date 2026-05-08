#!/bin/bash
echo "开始压测：一次性发送 200 条并发请求"
echo "你会看到：Running > 0，吞吐飙升到 1000+ tokens/s"

# 并发 200 条请求（足够让 Running 保持数字）
for i in {1..200}
do
curl -s -N http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/root/share/models/DeepSeek-V2-Lite",
    "prompt": "Please explain what is large language model inference optimization and why throughput is so important for production environments.",
    "max_tokens": 256,
    "temperature": 0.3
  }' > /dev/null &
done

wait
echo "压测完成！查看服务端日志，Running 一定不再是 0！"

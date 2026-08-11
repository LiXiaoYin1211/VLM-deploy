#!/bin/bash
###############################################################################
# 03_test.sh —— 服务健康检查 + 图文调用冒烟测试（对应任务文档 3.4-C）
###############################################################################
set -euo pipefail
HOST="${HOST:-http://localhost:8000}"

echo "==== 1) 模型列表 ===="
curl -s "${HOST}/v1/models" | python3 -m json.tool || true

echo ""
echo "==== 2) 图文推理测试 ===="
curl -s "${HOST}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen-vl",
    "messages": [{"role":"user","content":[
      {"type":"text","text":"请描述这张图片的内容"},
      {"type":"image_url","image_url":{"url":"https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"}}
    ]}],
    "max_tokens": 256
  }' | python3 -m json.tool || true

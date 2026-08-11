#!/bin/bash
###############################################################################
# 04_benchmark.sh —— QPM 压测（对应任务文档 T4 / 3.5）
# 使用 vllm bench serve 对已启动的服务做吞吐压测。
###############################################################################
set -euo pipefail
MODEL_PATH="${MODEL_PATH:-/apdcephfs/private_hynnzhang/models/Qwen3.5-9B}"
HOST="${HOST:-http://localhost:8000}"
NUM_PROMPTS="${NUM_PROMPTS:-500}"
CONCURRENCY="${CONCURRENCY:-64}"

echo "==== 纯文本吞吐压测 (num=${NUM_PROMPTS}, concurrency=${CONCURRENCY}) ===="
# 新版 vllm: vllm bench serve ; 旧版可用 python -m vllm.entrypoints.benchmarks.benchmark_serving
vllm bench serve \
  --backend openai-chat \
  --base-url "${HOST}" \
  --model "${MODEL_PATH}" \
  --served-model-name qwen-vl \
  --dataset-name random \
  --num-prompts "${NUM_PROMPTS}" \
  --max-concurrency "${CONCURRENCY}" \
  --random-input-len 512 \
  --random-output-len 128 \
  2>/dev/null || {
    echo "[提示] 若上述命令不可用，请改用与所装 vllm 版本匹配的压测入口。"
  }

echo ""
echo "关注指标：Request throughput(req/s)*60=QPM、TTFT、TPOT、P99 延迟。"
echo "调优：GPU 未满->加大 --max-num-seqs / --gpu-memory-utilization；OOM->降 --max-model-len。"

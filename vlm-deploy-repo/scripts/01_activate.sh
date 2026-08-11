#!/bin/bash
###############################################################################
# 01_activate.sh —— 每次开新服务器一键激活服务（对应任务文档 R3 / 3.4-B）
#
# 逻辑：
#   1) 准备本地缓存盘（容器内用 /dockerdata，NVMe 不可用）
#   2) 从 CephFS 解压 conda 环境到本地缓存盘（小文件走本地盘，避免 ceph 慢）
#   3) （可选）将权重同步到本地盘加速加载：设 CACHE_WEIGHT=1
#   4) 启动 vLLM OpenAI 兼容服务
###############################################################################
set -euo pipefail

CEPH_ROOT="/apdcephfs/private_hynnzhang"
# 模型权重目录（2026-07-25 起从 Qwen2.5-VL-7B 切换到 Qwen3.5-9B，可用 MODEL_DIR 覆盖）
MODEL_DIR="${MODEL_DIR:-Qwen3.5-9B}"
MODEL_CEPH="${CEPH_ROOT}/models/${MODEL_DIR}"
ENV_PACK="${CEPH_ROOT}/VLMDeploy/envs/vllm.tar.gz"
# cuda-compat：环境内 torch 为 cu13，宿主机驱动 535/CUDA12.2 过旧，
# 需用户态 cuda-compat 前向兼容库。沉淀到 ceph，随开随用免重下。
COMPAT_CEPH="${CEPH_ROOT}/VLMDeploy/envs/cuda-compat-13"
COMPAT_RPM_URL="${COMPAT_RPM_URL:-https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-compat-13-0-580.95.05-1.el8.x86_64.rpm}"

# 本地缓存盘（容器内 NVMe 不可用，改用 /dockerdata；不可写则退回 /tmp）
LOCAL_CACHE="${LOCAL_CACHE:-/dockerdata}"
if [ ! -d "${LOCAL_CACHE}" ] || [ ! -w "${LOCAL_CACHE}" ]; then
  echo "[提示] ${LOCAL_CACHE} 不可用，退回 /tmp"
  LOCAL_CACHE="/tmp"
fi
ENV_DIR="${LOCAL_CACHE}/vllm_env"
PORT="${PORT:-8000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"   # 压测得单卡 H20 甜点=256（短请求~70req/s，再增只涨延迟不涨吞吐）
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"   # 模型原生支持262144；受KV Cache显存与并发数权衡，默认8192，可覆盖调大
CACHE_WEIGHT="${CACHE_WEIGHT:-0}"   # 1=先把权重 rsync 到本地缓存盘

# ---- 2) 解压环境到本地缓存盘 ----
if [ ! -x "${ENV_DIR}/bin/python" ]; then
  echo "==== 解压环境到 ${ENV_DIR} ===="
  mkdir -p "${ENV_DIR}"
  tar -xzf "${ENV_PACK}" -C "${ENV_DIR}"
fi
# shellcheck disable=SC1091
# conda 的 activate 脚本会引用未定义变量，nounset 下需临时关闭
set +u
source "${ENV_DIR}/bin/activate"
conda-unpack 2>/dev/null || true
set -u

# ---- 2.5) cuda-compat 前向兼容库（关键：驱动 535 带不动 cu13 torch）----
# 优先用 ceph 沉淀副本；缺失则下载 rpm 解压并回写 ceph 持久化（随开随用）。
COMPAT_LOCAL="${LOCAL_CACHE}/cuda-compat-13"
COMPAT_LIBDIR=""
find_compat_dir() {  # 在给定根目录下定位含 libcuda.so 的 compat 目录
  find "$1" -type d -name compat 2>/dev/null | head -n1
}
if [ -d "${COMPAT_CEPH}" ] && [ -n "$(find_compat_dir "${COMPAT_CEPH}")" ]; then
  echo "==== 从 ceph 恢复 cuda-compat 到 ${COMPAT_LOCAL} ===="
  mkdir -p "${COMPAT_LOCAL}"
  rsync -a "${COMPAT_CEPH}/" "${COMPAT_LOCAL}/"
else
  echo "==== ceph 无 cuda-compat，下载 rpm 并解压 ===="
  mkdir -p "${COMPAT_LOCAL}"
  RPM="${LOCAL_CACHE}/cuda-compat.rpm"
  wget -q "${COMPAT_RPM_URL}" -O "${RPM}"
  ( cd "${COMPAT_LOCAL}" && rpm2cpio "${RPM}" | cpio -idmv >/dev/null 2>&1 )
  echo "==== 回写 cuda-compat 到 ceph 持久化：${COMPAT_CEPH} ===="
  mkdir -p "${COMPAT_CEPH}"
  rsync -a "${COMPAT_LOCAL}/" "${COMPAT_CEPH}/"
fi
COMPAT_LIBDIR="$(find_compat_dir "${COMPAT_LOCAL}")"
if [ -n "${COMPAT_LIBDIR}" ]; then
  export LD_LIBRARY_PATH="${COMPAT_LIBDIR}:${LD_LIBRARY_PATH:-}"
  echo "==== cuda-compat 已就绪：${COMPAT_LIBDIR} ===="
else
  echo "[警告] 未找到 cuda-compat libcuda.so，若启动报 driver too old 请检查" >&2
fi

# ---- 2.6) JIT 说明（勿改 CUDA_HOME/CC/CXX）----
# Qwen3.5 的 GDN prefill kernel 需要 -std=c++20，系统 nvcc12.1+gcc8.5 编不过，
# 故启动参数用 --gdn-prefill-backend triton 绕开该 JIT。
# pip 版 nvidia/cu13 为"nvcc13.2+头文件13.0"混搭，设 CUDA_HOME 指向它会触发
# FlashInfer CCCL 版本检查失败，因此保持系统默认工具链（其余 JIT 已验证可过）。

# ---- 3) 权重路径（可选本地缓存）----
MODEL_PATH="${MODEL_CEPH}"
if [ "${CACHE_WEIGHT}" = "1" ]; then
  LOCAL_MODEL="${LOCAL_CACHE}/models/${MODEL_DIR}"
  echo "==== 同步权重到本地 ${LOCAL_MODEL} ===="
  mkdir -p "${LOCAL_MODEL}"
  rsync -a --info=progress2 "${MODEL_CEPH}/" "${LOCAL_MODEL}/"
  MODEL_PATH="${LOCAL_MODEL}"
fi

# ---- 4) 启动 vLLM ----
echo "==== 启动 vLLM 服务 (port ${PORT}) ===="
exec python -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_PATH}" \
  --served-model-name qwen-vl \
  --quantization fp8 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --limit-mm-per-prompt '{"image":4}' \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --gdn-prefill-backend triton \
  --chat-template "${CEPH_ROOT}/VLMDeploy/scripts/chat_template_nothink.jinja" \
  --trust-remote-code \
  --port "${PORT}"

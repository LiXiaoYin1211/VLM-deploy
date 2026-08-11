#!/bin/bash
###############################################################################
# 00_prepare.sh —— 准备阶段（只做一次，将资源沉淀到 CephFS）
# 对应任务文档 T1（环境）/ T3（权重）
#
# 步骤：
#   1) 安装 Miniconda（系统无 conda）
#   2) 创建 python3.10 的 vllm 环境并安装 vllm/modelscope/conda-pack
#   3) 下载 Qwen2.5-VL-7B-Instruct 权重到 CephFS
#   4) 用 conda-pack 打包环境到 CephFS
#
# 说明：本脚本耗时较长（下载依赖 + 16GB 权重）。
#      本地缓存盘使用 /dockerdata（容器内本地高速盘），加速 conda/pip。
###############################################################################
set -euo pipefail

# ---- 路径配置 ----
CEPH_ROOT="/apdcephfs/private_hynnzhang"
MODEL_DIR="${CEPH_ROOT}/models/Qwen2.5-VL-7B-Instruct"
ENV_PACK="${CEPH_ROOT}/VLMDeploy/envs/vllm.tar.gz"
ENV_NAME="vllm"

# 本地缓存盘（容器内 NVMe 不可用，改用 /dockerdata）
LOCAL_CACHE="${LOCAL_CACHE:-/dockerdata}"
if [ -d "${LOCAL_CACHE}" ] && [ -w "${LOCAL_CACHE}" ]; then
  CONDA_HOME="${LOCAL_CACHE}/miniconda3"
  export TMPDIR="${LOCAL_CACHE}/tmp" && mkdir -p "$TMPDIR"
  export PIP_CACHE_DIR="${LOCAL_CACHE}/pipcache" && mkdir -p "$PIP_CACHE_DIR"
else
  CONDA_HOME="/opt/miniconda3"
fi

mkdir -p "$(dirname "${MODEL_DIR}")" "$(dirname "${ENV_PACK}")"

# ---- 1) 安装 Miniconda ----
if [ ! -x "${CONDA_HOME}/bin/conda" ]; then
  echo "==== 安装 Miniconda 到 ${CONDA_HOME} ===="
  TMP_SH="${TMPDIR:-/tmp}/miniconda.sh"
  wget -q "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh" -O "${TMP_SH}" \
    || wget -q "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh" -O "${TMP_SH}"
  bash "${TMP_SH}" -b -p "${CONDA_HOME}"
fi
# shellcheck disable=SC1091
source "${CONDA_HOME}/etc/profile.d/conda.sh"

# ---- 2) 创建环境并安装依赖 ----
if ! conda env list | grep -q "/${ENV_NAME}$"; then
  echo "==== 创建 conda 环境 ${ENV_NAME} (python 3.10) ===="
  # 新版 conda 对 anaconda 官方频道有 ToS 限制，接受兜底并优先用 conda-forge 社区源
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true
  conda create -n "${ENV_NAME}" python=3.10 -y -c conda-forge --override-channels
fi
conda activate "${ENV_NAME}"

# vllm 依赖的 llguidance 等为 Rust 包，部分版本仅有源码包，需 Rust 工具链编译
if ! command -v cargo >/dev/null 2>&1; then
  echo "==== 安装 Rust 工具链 (conda-forge) ===="
  conda install -n "${ENV_NAME}" -c conda-forge rust -y
fi

# 配置 cargo 国内镜像（rsproxy.cn），加速 Rust 依赖(crates)下载，避免 cargo metadata 卡死
mkdir -p "${HOME}/.cargo"
cat > "${HOME}/.cargo/config.toml" <<'EOF'
[source.crates-io]
replace-with = 'rsproxy-sparse'
[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"
[net]
git-fetch-with-cli = true
EOF
export CARGO_NET_GIT_FETCH_WITH_CLI=true

echo "==== 安装 vllm / modelscope / conda-pack ===="
PIP_INDEX="${PIP_INDEX:-https://mirrors.cloud.tencent.com/pypi/simple}"
python -m pip install -U pip -i "${PIP_INDEX}"
python -m pip install -U vllm modelscope conda-pack -i "${PIP_INDEX}" \
  || python -m pip install -U vllm modelscope conda-pack -i https://mirrors.aliyun.com/pypi/simple \
  || python -m pip install -U vllm modelscope conda-pack -i https://pypi.org/simple

# ---- 3) 下载权重到 CephFS ----
if [ ! -f "${MODEL_DIR}/config.json" ]; then
  echo "==== 下载 Qwen2.5-VL-7B-Instruct 到 ${MODEL_DIR} ===="
  modelscope download --model Qwen/Qwen2.5-VL-7B-Instruct --local_dir "${MODEL_DIR}"
else
  echo "==== 权重已存在，跳过下载 ===="
fi

# ---- 4) 打包环境到 CephFS ----
echo "==== 打包环境到 ${ENV_PACK} ===="
rm -f "${ENV_PACK}"
# 使用 vllm 环境内的 conda-pack 可执行文件（base 的 conda 不识别 pack 子命令）
"${CONDA_HOME}/envs/${ENV_NAME}/bin/conda-pack" -p "${CONDA_HOME}/envs/${ENV_NAME}" -o "${ENV_PACK}" --force --ignore-missing-files

echo ""
echo "==== 准备完成 ===="
echo "  权重：${MODEL_DIR}"
echo "  环境包：${ENV_PACK}"
echo "  下次开新机器执行 01_activate.sh 即可拉起服务。"

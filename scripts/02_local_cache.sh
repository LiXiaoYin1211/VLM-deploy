#!/bin/bash
###############################################################################
# 02_local_cache.sh —— 准备本地高速缓存盘
#
# 环境说明（重要）：
#   本机为 Kubernetes Pod 容器环境（cgroup=kubepods，存在 /.dockerenv）。
#   宿主机的 /dev/nvme0n1、/dev/nvme1n1 未映射进容器（/dev 下无设备节点），
#   因此【容器内无法挂载/格式化这两块 NVMe】。
#
#   替代方案：使用容器内已有的本地盘 /dockerdata
#     - 文件系统 xfs，容量 1.2T（几乎全空）
#     - 实测写速度 ~6.1 GB/s，足以承担 conda 环境与权重缓存
#
#   若后续需要真正使用宿主机 NVMe，需在 Pod 创建时通过 hostPath / local PV
#   将设备或已挂载目录映射进容器（属集群侧配置，非容器内可完成）。
###############################################################################
set -euo pipefail

LOCAL_CACHE="${LOCAL_CACHE:-/dockerdata}"

echo "==== 检查本地缓存盘 ${LOCAL_CACHE} ===="
if [ ! -d "${LOCAL_CACHE}" ] || [ ! -w "${LOCAL_CACHE}" ]; then
  echo "  [错误] ${LOCAL_CACHE} 不存在或不可写，请改用其他本地可写目录（如 /tmp）。"
  exit 1
fi

mkdir -p "${LOCAL_CACHE}/vllm_cache"
df -hT "${LOCAL_CACHE}"
echo "  [OK] 本地缓存盘就绪：${LOCAL_CACHE}"

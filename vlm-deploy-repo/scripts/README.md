# VLMDeploy 部署脚本使用说明

对应任务文档：`../多模态模型部署任务文档.md`

## 运行环境（重要）
本机为 **Kubernetes Pod 容器环境**。宿主机的两块 NVMe（`nvme0n1/nvme1n1`）未映射进容器，
**容器内无法挂载/格式化 NVMe**。因此本地高速缓存盘改用容器内的 **`/dockerdata`**
（xfs，1.2T 几乎全空，实测写速 ~6.1 GB/s）。

## 目录结构
```
VLMDeploy/
├── 多模态模型部署任务文档.md      # 方案文档
└── scripts/
    ├── 00_prepare.sh       # 准备阶段：装 conda/vllm + 下权重 + 打包环境（只做一次）
    ├── 01_activate.sh      # 一键激活：开新机器时拉起服务
    ├── 02_local_cache.sh   # 准备本地缓存盘 /dockerdata（含环境说明）
    ├── 03_test.sh          # 健康检查 + 图文冒烟测试
    ├── 04_benchmark.sh     # QPM 压测
    └── README.md
```

## 执行顺序

### 首次部署（一次性）
```bash
cd /apdcephfs/private_hynnzhang/VLMDeploy/scripts
chmod +x *.sh

# 1. 确认本地缓存盘
bash 02_local_cache.sh

# 2. 装环境 + 下权重 + 打包（耗时较长）
bash 00_prepare.sh
```

### 每次开新服务器（随开随用）
```bash
cd /apdcephfs/private_hynnzhang/VLMDeploy/scripts
bash 01_activate.sh                 # 解压环境 + 启动服务
# 如需本地缓存权重加速：CACHE_WEIGHT=1 bash 01_activate.sh
```

### 验证与压测
```bash
bash 03_test.sh        # 冒烟测试
bash 04_benchmark.sh   # QPM 压测
```

## 硬件适配要点
- GPU：单张 H20 96GB → 模型 **Qwen3.5-9B**（原生多模态，2026-07-25 起替换 Qwen2.5-VL-7B）+ FP8。
- 本地缓存：容器内使用 `/dockerdata`（NVMe 在容器内不可用）。
- 存储分层：权重/环境包放 CephFS，运行时环境解压到 `/dockerdata`。
- 无 conda/docker：`00_prepare.sh` 会自动安装 Miniconda。
- 可用环境变量：`LOCAL_CACHE`（本地缓存目录）、`PORT`、`MAX_NUM_SEQS`、`MODEL_DIR`（权重目录名，默认 `Qwen3.5-9B`）、`CACHE_WEIGHT`。
- 服务固定参数：`--quantization fp8`、`--gpu-memory-utilization 0.92`、`--max-model-len 8192`、`--enable-prefix-caching`、`--enable-auto-tool-choice --tool-call-parser hermes`（工具调用）、`--gdn-prefill-backend triton`（绕开 GDN kernel JIT 编译问题，见下）。

## 已知问题与修复（2026-07-25）
- **请求报 500 `EngineCore encountered an issue`**：Qwen3.5 为 GDN 混合架构，其 FlashInfer prefill kernel 需首次推理时 JIT 编译（要求 `-std=c++20`），系统 nvcc 12.1 + gcc 8.5 编不过导致引擎崩溃。修复：启动参数加 `--gdn-prefill-backend triton`（vLLM 官方开关，GDN prefill 走 Triton kernel）。注意 pip 版 `nvidia/cu13` 是"nvcc13.2+头文件13.0"混搭，**不要**将 `CUDA_HOME` 指向它（会触发 FlashInfer CCCL 版本检查失败）。

---

## 压测结果（当前模型：Qwen3.5-9B）

> 测试日期：2026-07-25　工具：`vllm bench serve`（random 数据集）
> 负载：纯文本，输入 512 token / 输出 128 token，`temperature=0`
> 服务端：单卡 H20、FP8、`max-num-seqs 256`、`gpu-memory-utilization 0.92`、GDN triton 后端
> 原始日志：`logs/benchmark_qwen35.log`

| 并发 | 请求吞吐(req/s) | ≈QPM | 输出 token 吞吐(tok/s) | Mean TTFT | P99 TTFT | Mean TPOT |
|---|---|---|---|---|---|---|
| 64 | 18.7 | ~1124 | 2398 | 1222ms | 2168ms | 16.7ms |
| 128 | 19.6 | ~1177 | 2511 | 1628ms | 4282ms | 37.4ms |
| 256 | 19.8 | **~1187** | 2534 | 2664ms | 8521ms | 78.3ms |

### 指标解析

- **吞吐（QPM）**：并发 64 即达约 19 req/s，加并发到 256 仅微增至 19.8 → **峰值吞吐 ≈ 20 req/s（≈1187 QPM）**，并发 64 后基本触顶。
- **瓶颈判定**：KV Cache 容量 168 万 token（8192 长度下理论并发 205x）远未用满；而 TPOT 随并发近似线性上升（16.7→37.4→78.3ms）→ **瓶颈在 GPU decode 计算，不在显存/调度**。继续调大 `max-num-seqs` 无收益，只会增加排队延迟。
- **TTFT（首 token 延迟）**：并发 64 时 1.2s，256 时升至 2.7s（P99 8.5s），prefill 排队明显；生产上建议并发控制在 **≤64**，兼顾 TTFT 与吞吐。
- **使用建议**：
  - 推荐工作点 **并发 32~64**（TTFT 可接受、吞吐已近峰值）；
  - 吞吐偏低的三个原因与对策：① **思考模式**默认开启，Thinking token 占 decode 算力 → 不需要推理的业务传 `chat_template_kwargs={"enable_thinking": false}`；② GDN 走 Triton kernel（权宜之计）→ 修复 FlashInfer JIT 工具链后可切回更快 kernel；③ 未开 **MTP 投机解码** → 开启后 decode 预计提速 1.5~2x；
  - 上表为纯文本结果；真实图文请求含视觉 token（单图约千级 token），QPM 会更低，上线前应按真实图文比例复测。

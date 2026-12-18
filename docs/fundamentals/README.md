# 推理基础

这里先建立从模型语义、推理生命周期、Runtime、内存、分布式、投机解码到 Ascend 910C 执行层的基础直觉，再进入各专题源码分析。

## 入门与总导航

- [第一次用 SGLang 部署 DeepSeek-V4.1-Flash，从下载权重到第一条请求](deepseek-v41-flash-950dt-first-request.md)：在一台 8 卡 Ascend 950DT 上下载 1017 权重、启动容器，用 curl 读出普通和流式回答。
- [AI 推理基础设施名词表：从 Token 到 Ascend Kernel](ai-infra-working-glossary.md)：建立 Token、KV Cache、Scheduler、TP / DP / EP、DeepEP、DSpark、ModelSlim、CANN、Tiling 与 NPU Kernel 的全局坐标。
- [什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](what-is-kv-cache.md)：零基础全景入门，用 6 张图讲清为何只存 K/V 不存 Q、MHA 显存爆炸算账、PagedAttention 分页、RadixCache 前缀复用、GQA / DeepSeek MLA 压缩与线上并发排障。
- [什么是 Continuous Batching 与 Chunked Prefill？大模型推理调度器到底在调度什么](what-is-continuous-batching-and-chunked-prefill.md)：零基础全景入门，用 7 张图讲清静态批处理为何空转、迭代级调度与 Selective Batching、Chunked Prefill 混批原理、调度器四笔账以及与 PD 分离的边界。
- [什么是 CUDA Graph / ACL Graph？为什么 Decode 开图能变快，图档又为什么要手算？](what-is-cuda-graph-and-acl-graph.md)：零基础全景入门，用 7 张图讲清 Decode 发射开销、Capture / Replay 原理、静态显存地址铁律、图档 Padding 手算与昇腾 ACL Graph 差异。
- [什么是零开销调度（Zero-Overhead Scheduling）与异步 Overlap？CPU 调度是怎么拖慢 GPU / NPU 的](zero-overhead-scheduling-and-async-overlap-primer.md)：零基础全景入门，用 7 张图拆清步间 CPU 5 项临界开销、占位符先发车与设备端微核修补、1 步延迟停止，对照 SGLang、vLLM V1 与 DeepInfer ZOS，并梳理 4 条异步工程红线。
- [大模型推理性能指标入门：TTFT、TPOT、ITL、E2E、吞吐与稳态一次讲清](llm-inference-metrics-primer.md)：零基础全景入门，用 7 张图讲清流式请求时间线、TPOT 与 ITL 的差别、吞吐四种口径、Goodput 以及稳态与全段窗口差异。
- [什么是 MoE 模型推理？从稠密 MLP 到路由、All-to-All 通信与 GroupedMatmul](what-is-moe-inference.md)：零基础全景入门，用 7 张图讲清共享与路由专家、MoE 显存与带宽账、EP 两趟 All-to-All 通信、GroupedMatmul 小 \(M_e\) 瓶颈与热点木桶效应。
- [读懂 DeepSeek-V4.1-Flash-1214：比上一版 1017 强在哪、处在什么梯队，以及 V4.1 架构原理解析](deepseek-v41-flash-1214-architecture-deep-dive.md)：逐文件比对 `1214` 与上一版 `1017` 官方仓库的真实异同，配 7 张自绘深浅色 SVG 与 5 张机制图横向对标 `GPT-6.3 Astra`、`Claude Opus 5.5`、`Kimi K3.1 Pro` 与 `MiniMax M4` 的能力与价格站位，手算 510.29 GB 盘面权重、890 字节全局 KV 与 2.58 MiB 本地 SWA，讲清 40 层非对称 CED、CSA2 分层索引、mHC、Engram 与原生 DSpark。
- [多模态大模型（VLM）推理入门：一张图怎么变成 Token、ViT 为什么拖慢首字，以及 E/P/D 分离架构](vlm-multimodal-inference-primer.md)：以一张 1920×1080 桌面截图串联全文，配 6 张自绘深浅色 SVG 与 1 张时序图讲清 Patchify、AnyRes 与原生动态分辨率（Qwen-VL / DeepSeek-V4.1）Token 手算、混部卡四类瓶颈、BLAKE3 指纹前缀缓存与全局 Embedding 缓存，以及 SGLang E/P/D 三层解耦与部署建议。
- [什么是 mHC（多流超连接）与 Engram（条件查表记忆）？新一代模型架构为什么不只是加宽 MoE](mhc-and-engram-architecture-primer.md)：从加宽 MoE 撞上的单路残差与静态词典两堵墙切入，用 7 张图讲清 mHC 四路残差与 Sinkhorn 双随机矩阵约束、Engram 词表压缩与多头素数哈希、Lazy Post 五合一融合以及 Host RDMA 异步预取。
- [什么是 FlashAttention 与长上下文瓶颈？从 O(N²) 显存墙、分块计算到 Context Parallelism](what-is-flashattention-and-long-context.md)：零基础全景入门，用 7 张图讲清 128K 显存墙、片上分块 Tiling、Online Softmax、FlashDecoding 与 Ring / Ulysses 上下文并行。
- [线性注意力与混合架构推理入门：SWA、Mamba、Gated DeltaNet 的 O(1) 显存与引擎难题](linear-attention-and-hybrid-architecture-primer.md)：零基础全景入门，用 7 张图讲清 SWA、Mamba 与 Gated DeltaNet 如何把状态压成 O(1)、3:1 混合架构为何兼顾省显存与精确回忆，以及 Prefix Cache 快照、投机解码回滚与异构双内存池三大引擎难题。
- [稀疏注意力与长上下文新范式入门：NSA、DSA、Lightning Indexer 与 YOCO 怎么打破 128K 带宽墙](sparse-attention-nsa-dsa-yoco-primer.md)：从 128K MLA 的 280 GB 单步带宽账切入，用 7 张图讲清 NSA 三路硬件对齐稀疏、DSA FP8 Lightning Indexer 与 IndexCache 跨层复用、YOCO 共享全局 KV 与 140-token 有界重放，以及分布式前缀缓存 SWA 恢复机制。
- [大模型推理显存手算指南：权重、KV Cache、激活值、Graph 池与 OOM 排查](llm-inference-memory-budget-guide.md)：零基础全景入门，用 7 张图和 64 GB 单卡手算账，讲清静动态显存切分、`allocated` 与 `reserved` 碎片、四大隐形显存刺客以及不同阶段 OOM 的排障路径。
- [大模型是怎么加载起来的？从 config.json、Safetensors 到多卡权重分片](how-llm-weights-load-primer.md)：从 671B 权重目录切入，用 7 张图讲清 Safetensors 三段式二进制头、多卡空壳初始化与 `weight_loader` 边切边拼 QKV、后处理重排峰值、`mmap` 读放大解法以及预分片与跨机热克隆。
- [NVIDIA GPU 架构完全入门：SM、Warp、Tensor Core、HBM/SRAM 与 NVLink 到底怎么协同工作？](nvidia-gpu-architecture-primer.md)：零基础硬件底座入门，以 H100 / Blackwell 为例用 7 张图讲清 SM 内部解剖、Warp 零开销切换藏延迟、合并访存与 Bank Conflict、TMA / NVLink，并与昇腾 Ascend NPU 横向对照。
- [AI 推理的宿主机瓶颈入门：CPU 绑核、NUMA、PCIe 拓扑、Pinned Memory 与大页内存为什么能卡死千亿模型](host-cpu-numa-pcie-bottleneck-primer.md)：沿宿主机到加速卡的物理链路，用 7 张图与 10 分钟上架体检表讲清 NUMA 跨节点绕路、CPU 绑核与 cgroup/IRQ 干扰、PCIe `PIX` vs `SYS` 与 ACS 陷阱、Pinned Memory 一跳直通及 2 MB / 1 GB 大页与 THP `defrag` 尖刺。
- [矩阵乘法 GEMM 完全入门：为什么整个 AI 推理都绕不开 M、N、K？](gemm-mnk-ai-inference-primer.md)：从 Profiling Trace 里占比 80%–90% 的矩阵乘法出发，用 7 张图讲清 `M/N/K` 在大模型各层的对应关系、三级分块 64 倍复用原理、Prefill / Decode / MoE 三种几何形态，以及 Tile/Wave 量化、Split-K/Stream-K 与对齐排障。
- [Roofline 模型与算术强度入门：一张图算清你的算子是卡算力还是卡显存带宽](roofline-and-arithmetic-intensity-primer.md)：零基础全景入门，用 6 张图和矩阵乘法手算账，讲清算术强度、H100 BF16 / FP8 屋脊点、五大推理优化在 Roofline 上的落点以及四道现实天花板。
- [PyTorch Tensor 内存布局入门：Shape、Stride、View、Reshape 与 Contiguous](pytorch-tensor-memory-layout-primer.md)：从 HBM 一维扁平字节数组和 `Storage` / `Stride` 寻址公式讲起，用 7 张图拆清零拷贝转置与 `expand`、`contiguous` 判据、`view` 与 `reshape` 的真实子空间边界，以及 Attention、KV 切片防泄漏与 mHC 免拷贝视图实战。
- [算子融合与手写 Kernel 入门：从 PyTorch Eager 到 torch.compile、Triton 与 Ascend C](operator-fusion-and-custom-kernel-primer.md)：零基础全景入门，用 7 张图与 `Add + RMSNorm` 访存手算账讲清算子融合省下的三笔账、四道硬件红线，以及从 Eager、`torch.compile`、Triton 到 CUDA C++ / Ascend C 的工程选型路径。
- [TileLang 入门：为什么新一代算子 DSL 能在 NVIDIA GPU 和昇腾 NPU 上一套写法通吃？](tilelang-gpu-npu-dsl-primer.md)：从 25 行 TileLang 矩阵乘法和 TVM TIR 编译管线讲起，用 7 张图拆清显式三级片上内存、自动布局推演、NVIDIA SM 与昇腾 Cube/Vector 映射差异，以及 DeepInfer 950DT 上 33 个生产核的真实共享与分离边界。
- [大模型采样与解码入门：从 Logits、Temperature、Top-K/P 到 Greedy 漂移与结构化输出](llm-sampling-and-structured-output-primer.md)：零基础全景入门，用 6 张图和 5 词手算例子，讲清采样流水线、Temperature/Top-K/Top-P、Greedy 跨 Batch 浮点漂移以及 XGrammar / Jump-Forward 结构化输出。
- [大模型推理里的“确定性”与 Batch-Invariant Kernel 入门：温度设 0 为什么输出还会变](deterministic-inference-and-batch-invariant-kernels.md)：对照 `sgl-project/sglang@0386fe33` 与 6 张自绘深浅色 SVG，拆清 GPU 同输入确定性 vs 跨 Batch 漂移、BF16 浮点非结合律、RMSNorm / GEMM / Attention（固定块长 vs 固定段数）的批次不变改造、GPU/昇腾实现、MoE / AllReduce / 无状态采样与 On-Policy RL 收益。
- [大模型精度评测与“变傻”排障入门：PPL、GSM8K 怎么看，推理引擎改完代码模型胡言乱语怎么二分定位？](llm-accuracy-eval-and-debugging-primer.md)：零基础精度校验与排障指南，用 7 张图讲清 Logits 对齐、PPL 与 GSM8K 小样本标准误，区分正常浮点抖动与真 Bug，并给出外围开关隔离、64 层二分定位与 6 类底层误差指纹速查表。
- [GPU / NPU Profiling Trace 怎么看：从时间线定位 5 类常见性能瓶颈](how-to-read-gpu-npu-profiling-trace.md)：零基础看图指南，用 7 张图讲清四条核心轨道、发射空泡 / 同步断崖 / 串行楼梯 / AI CPU 回退与慢卡 / Wait-Anchor 假热点五类经典波形，以及多流并集口径。
- [Tokenization、Chat Template 与词表入门：文本如何变 Tensor，为何错一换行就废掉前缀缓存](tokenization-chat-template-and-vocab-primer.md)：零基础全景入门，用 6 张图讲清 Byte-level BPE、Chat Template 与 Special Tokens、换行符/时间戳破坏前缀缓存的机制、32K→152K 词表双向账及增量 Detokenizer 防乱码。
- [RoPE 旋转位置编码与长上下文外推入门：大模型怎么感知词序，为什么 DeepSeek MLA 要把 RoPE 单独拆出来？](rope-and-mla-decoupled-rope-primer.md)：零基础全景入门，用 6 张图与“多速时钟”直觉讲清 RoPE 2D 旋转、PI / NTK / YaRN 长上下文外推，以及 DeepSeek MLA 用 Decoupled RoPE 化解矩阵吸收冲突的原理。
- [FP16、BF16、FP8、MXFP4 与 UE8M0 缩放因子入门：浮点数里的每 1 个 bit 怎么决定精度与速度](floating-point-formats-and-ue8m0-primer.md)：配 6 张自绘深浅色 SVG，以 `6.5` 贯穿手算拆解符号/指数/尾数、FP16 vs BF16（65,504 上溢与过 256 跳奇数）、FP8 E4M3 砍 `Inf` 保 `±448`、FP4 E2M1 与 `UE8M0` 左移 23 位还原（含 `e=0/255` 边界）、MXFP4 vs NVFP4、乘法器 `(M+1)²` 面积律与 FP32 累加防大数吃小数。
- [推理量化入门：BF16、W8A8、FP8、MXFP8、FP4 到底省了什么，为什么有时量化后反而变慢？](what-is-llm-quantization.md)：零基础全景入门，用 6 张图讲清异常值与量化粒度、BF16/W8A8/FP8/MXFP8/FP4 差异、W4A16 与原生低比特执行路径，以及量化后反而变慢的五个真实原因。
- [Prefill 与 Decode 为什么性能不同：从计算形状到执行开销](prefill-vs-decode-performance.md)：从真实 Dense / MoE shape、Weight reuse、DSV4 SWA/C4/C128 历史读取与 Ascend 910C Profiling 指标建立第一套性能直觉。
- [从一次 Decode 读懂 SGLang：Tensor、缓存与下一枚 Token](sglang-decode-source-reading-primer.md)：用一个普通 Decode Step 串起 ScheduleBatch、ForwardBatch、mHC、KV ownership、MoE、Vocab Parallel Logits 与 Sampling，建立源码阅读坐标。

## 建议阅读顺序

1. 先读工作名词表，建立“Model → Runtime → Memory → Distributed → Communication → Operator → Kernel → Hardware”的整体地图。
2. 再读 Prefill / Decode 性能文章，理解同一模型为什么形成两种不同 Workload Geometry，以及 KV Cache、Continuous Batching、Chunked Prefill、投机解码和 PD 分离为什么会出现。
3. 接着读 SGLang Decode 源码入门篇，用一枚 Token 走完“调度状态 → Forward Tensor → KV Cache → Attention → MoE → Logits → Sampling”的闭环。
4. 然后进入 [SGLang 源码](../sglang/README.md)，沿 Request Lifecycle、Scheduler、ModelRunner、Attention 与 MoE 分专题下钻。
5. 遇到量化、并行、投机解码或性能诊断问题，再进入对应专题。

[返回仓库首页](../../README.md)

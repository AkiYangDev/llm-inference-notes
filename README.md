# LLM Inference Notes

大模型推理工程文档：原理、源码、部署与性能分析。

Engineering notes on LLM inference, with an emphasis on SGLang and Ascend NPU.

[在线阅读](https://akiyangdev.github.io/llm-inference-notes/)

## 内容导航

| 主题 | 内容范围 |
| --- | --- |
| [推理基础](docs/fundamentals/README.md) | 工作知识地图、Tensor、Attention、Prefill / Decode、KV Cache |
| [SGLang 源码](docs/sglang/README.md) | 请求链路、Scheduler、批次组织与模型执行 |
| [SGLang PR 精读](docs/pr-reviews/README.md) | 从真实 merged PR 学设计、Bug、性能优化与工程取舍 |
| [Ascend 部署](docs/ascend/README.md) | 环境配置、模型部署、算子后端与排障 |
| [分布式推理](docs/distributed/README.md) | TP / DP / EP / PP、通信与数据归属 |
| [投机解码](docs/speculative-decoding/README.md) | Draft / Verify、接受逻辑与缓存状态 |
| [性能分析](docs/performance/README.md) | TTFT、TPOT、吞吐、显存与 Profiling |

## EPLB 专题

[从专家热度、权重迁移到服务收益](docs/distributed/eplb-study-guide.md)：按入门、统计与决策、存储与正确性、性能验证串起文章，也可沿 PR #49701 的实际提交查看优化与取舍。

专题包含 GPU / NPU 实现对照、路由与副本入门、原始计数读取、存储边界、通信、显存和服务验证；配有源码图、原始材料与可运行算例。

新补充：[GPU / NPU 共用与差异](docs/distributed/sglang-eplb-gpu-npu-implementation.md) · [打包 ND 字节边界](docs/performance/eplb-packed-nd-byte-boundaries.md) · [FP4 格式修复](docs/performance/eplb-fp4-nz-format-validation.md) · [归约前求和的设计](docs/performance/eplb-count-reduction-before-communication.md) · [动态 EPLB 间隔自适应设计（PR #53290）](docs/performance/ascend-dynamic-eplb-interval-tuning-design.md) · [PD 分离选择性迁移与生产验收设计](docs/performance/ascend-pd-dynamic-eplb-selective-migration-design.md)。

## 专题文章

- [昇腾 910B / 910C（910_93）到 Ascend 950（950PR / 950DT）型号与超节点完全导览](docs/ascend/ascend-910b-910c-950-models-and-superpod-guide.md)：对照《昇腾 950 NPU 架构白皮书》与 `sgl-project/sglang@0386fe33`，配 6 张清爽自绘深浅色 SVG 理清 Atlas A2/A3/A5 五套命名、910C（`910_93`）双 Die 暴露 2 逻辑卡拓扑、`DAV_3510` 五大升级、950PR（`HiBL 1.0 · 1.6 TB/s`）与 950DT（`HiZQ 2.0 · 4.0 TB/s`）硅片级 PD 分工、CloudMatrix 384 与 Atlas 950 SuperPoD 超节点及上机认卡选型口诀。

- [昇腾内存格式与张量存储入门：ND、FRACTAL_NZ、5HD 与 32 字节对齐为什么总让你踩坑](docs/ascend/ascend-memory-formats-nd-fractal-nz-5hd-alignment-primer.md)：对照 `sgl-project/sglang@0386fe33` 与 6 张清爽自绘深浅色 SVG，拆清 `NPUStorageDesc` 逻辑与物理脱钩、MTE/UB/Cube 32 字节对齐源头、`FRACTAL_NZ` 大 N 小 Z 映射与 `[6, 17, 64]` Padding 算账、`ND / 5HD（NC1HWC0）/ NZ` 分工、EPLB 与 MegaMoE 物理字节切片以及五步排障速查。

- [昇腾大模型量化工具链入门：ModelSlim、W8A8 / W8A8_DYNAMIC / MXFP4 与 FRACTAL_NZ 权重打包](docs/ascend/ascend-quantization-modelslim-fractal-nz-primer.md)：对照 `sgl-project/sglang@0386fe33` 与 6 张清爽自绘深浅色 SVG，拆清 ModelSlim 导出到 AI Core 四阶段、`quant_model_description.json` 逐层混精度保护、静态 `W8A8` 与动态 `W8A8_DYNAMIC` 差异、MXFP4 打包进 `FRACTAL_NZ_C0_16` 与 `UE8M0` 3D 重排、Ascend 910C 到 950 量化路线换挡及五个部署高频坑。

- [昇腾 HCCL 集合通信与 MC2 通算融合入门：HCCS、RoCE、通信域拆分与 AllGather / ReduceScatter 融合原理](docs/ascend/ascend-hccl-and-mc2-fusion-primer.md)：对照 `sgl-project/sglang@0386fe33` 与 6 张清爽自绘深浅色 SVG，拆透 HCCS/RoCE 分层拓扑、HCCL 多通信域与 `HCCL_BUFFSIZE` 显存账、`AllGatherMatmul` / `MatmulReduceScatter` 四拍通算重叠、从 910B/910C 到 Ascend 950 三代 MC2 底层路线（HCCL / MTE 对称窗口 / AIV+UDMA）以及四步排障清单。

- [昇腾 ACL Graph（NPUGraph）入门：录制、重放、Workspace 静态化与 Update 机制怎么避免碎图](docs/ascend/ascend-acl-graph-npugraph-primer.md)：对照 `sgl-project/sglang@0386fe33` 与 6 张清爽自绘深浅色 SVG，拆透昇腾全图与碎图时间线差异、2 轮预热与 `auto_dispatch_capture`、FIA `get_max_workspace` 与 `.out` 静态化、`graph.update` 传 Python `list` 与 `_rebind_fence` 防踩踏、多档共享显存池、EPLB 原位写回以及五类碎图避坑与 CUDA Graph 对照。

- [CANN、torch_npu、op-plugin 与 ACLNN 入门：一行 PyTorch 代码是怎么一路落到昇腾 AI Core 上的](docs/ascend/cann-torch-npu-op-plugin-aclnn-primer.md)：配 6 张清爽自绘深浅色 SVG，沿着一行矩阵乘法拆清 PyTorch `PrivateUse1` 与 `torch_npu` 异步 `TaskQueue`、`op-plugin` 三路分流与隐式 `npu_format_cast`、ACLNN 两段式 `GetWorkspaceSize + Execute` 与 Executor Cache、`sgl-kernel-npu` / TileLang 三路算子接入及四类高频报错排障图。

- [大模型推理里的“确定性”与 Batch-Invariant Kernel 入门：温度设 0 为什么输出还会变](docs/fundamentals/deterministic-inference-and-batch-invariant-kernels.md)：对照 `sgl-project/sglang@0386fe33` 与 6 张清爽自绘深浅色 SVG，破除“GPU 随机竞态”误会，用 BF16 手算讲清浮点非结合律与自回归分叉，拆解 RMSNorm / GEMM / Attention（固定块长 vs 固定段数）的批次不变改造、SGLang GPU 与昇腾 NPU 源码拦截路径、MoE / AllReduce / 无状态采样三处隐形漂移，以及 On-Policy RL 与 CI KL 归零的吞吐权衡。

- [FP16、BF16、FP8、MXFP4 与 UE8M0 缩放因子入门：浮点数里的每 1 个 bit 怎么决定精度与速度](docs/fundamentals/floating-point-formats-and-ue8m0-primer.md)：配 6 张清爽自绘深浅色 SVG，用 `6.5` 贯穿手算拆解 IEEE 754 符号/指数/尾数、FP16 vs BF16 动态范围与过 256 跳奇数、FP8 E4M3 砍 `Inf` 保 `±448` vs E5M2、15 值 FP4 E2M1 与 `UE8M0` 左移 23 位还原（含 `e=0/255` 边界）、MXFP4 vs NVFP4、乘法器 `(M+1)²` 面积律与 FP32 累加防大数吃小数。

- [昇腾 NPU 架构完全入门：Cube / Vector / Scalar、UB / L1 片上内存、MTE 搬运与 HCCS 怎么协同工作](docs/ascend/ascend-npu-architecture-primer.md)：配 6 张清爽自绘深浅色 SVG 与 1 张软件栈图，系统拆解 1:2 分离式 AI Core（AIC/AIV）、L1/L0 与单 AIV 独立 UB 容量、40 KB Tiling 双缓冲手算、`FRACTAL_NZ` 512 字节分形布局、910B/910_93 到 Ascend 950 五大微架构演进、AI CPU 回退、MC2 通算融合与 HCCS/RoCE 互联。

- [多模态大模型（VLM）推理入门：一张图怎么变成 Token、ViT 为什么拖慢首字，以及 E/P/D 分离架构](docs/fundamentals/vlm-multimodal-inference-primer.md)：对照 `sgl-project/sglang@0386fe33`，以一张 1920×1080 截图贯穿手算，配 6 张自绘深浅色 SVG 与 1 张时序图拆解图像转 Token 五步管线、AnyRes 与原生动态分辨率（Qwen-VL / DeepSeek-V4.1）、混部卡 CPU 预处理与 ViT 四类瓶颈、BLAKE3 指纹前缀缓存与全局 Embedding 缓存，以及 SGLang E/P/D 三层解耦与 10 MiB RDMA 传输账。

- [读懂 DeepSeek-V4.1-Flash-1214：比上一版 1017 强在哪、处在什么梯队，以及 V4.1 架构原理解析](docs/fundamentals/deepseek-v41-flash-1214-architecture-deep-dive.md)：逐文件比对 `1214` 与上一版 `1017` 两个官方仓库的真实异同（含 `chat_template.jinja` 与 `encoding.py` 协议升级），配 7 张自绘深浅色 SVG 与 5 张机制图横向对标 `GPT-6.3 Astra`、`Claude Opus 5.5`、`Kimi K3.1 Pro`、`MiniMax M4` 的能力与价格站位，手算 510.29 GB 盘面权重、890 B/tok 全局 KV 与 2.58 MiB 本地 SWA 显存账，解析 CED、SWA 有界重放、CSA2、mHC、Engram 与原生 DSpark。

- [DFlash 块级并行草稿与变长 MTP：DeepInfer 如何把投机解码塞进 ZOS 与静态图](docs/performance/deepinfer-dflash-and-varlen-mtp-source-analysis.md)：对照 `DeepInfer@70081482` 与 `sglang@c92a64a1`，面向基础薄弱与引擎开发读者，用 8 张图和小数字示例讲清 DFlash 块级并行草稿、SWA 环形覆写不变量、低秩 Markov 与 `ConfidenceHead`、变长 MTP 名额拍卖、ZOS 下“CPU 看 N-2 定大桶 + 设备看 N-1 分小格”以及三图共享显存池的完整执行节拍。

- [mHC（流形约束超连接）与 Engram 在推理侧怎么落地：惰性合并、mega_mhc 融合与 Host 卸载](docs/performance/deepinfer-mhc-and-engram-inference-source-analysis.md)：对照 `DeepInfer@70081482` 与 `sglang@c92a64a1`，系统拆解 4 路 mHC 的 `HCLazyPostData` 惰性合并与 `mega_mhc` 五合一融合、Engram 词表压缩/素数哈希/第 0 层前异步预取、`hc_post_intervention` 交汇打断机制，以及 GPU 单边 RDMA 对比 SGLang 950DT 两条 Host 卸载路线，附 8 张机制图。

- [DeepInfer 在 Ascend 950DT 上的 33 个 TileLang 算子模块：从免除法 LUT 量化到无状态批不变采样](docs/performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis.md)：盘点 `DeepInfer@70081482` 的 `tilelang_ops/asc/` 33 个生产算子模块与 `SimdVF / SimtVF` 通用骨架，拆解免除法 8 项寄存器 LUT、粘滞位 FP4 防二次舍入打包、16 轮四分搜索与两级 `2^31` 无状态批不变采样，并梳理 `sgl-kernel-npu #1134` 的工程踩坑与优先复用清单，附 8 张机制图。

- [Prefill 计算量减半的底层实现：DeepInfer YOCO SWA 有界重放（140-token Compact）与 StateBlock 落盘布局](docs/performance/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis.md)：拆解 `DeepInfer@70081482` 如何把 20 层解码器 SWA 从 2,560 token 压到 140-token 有界重放、用 `StateBlock` 低高地址分区把落盘砍半至 1.35 MB/请求、用 Ascend TileLang 核做宽环重排与 `mask/compact` 两级验收，并标出 `sglang@c92a64a1` 挡住 950DT 的三道平台门禁，附 6 张机制图。

- [三图共享内存池与 ZOS 异步调度：DeepInfer 如何在 Ascend 950DT 压掉 23 ms Decode 里的主机气泡](docs/performance/deepinfer-ascend-950dt-three-graph-zos-source-analysis.md)：源码级拆解 `DeepInfer@70081482` 如何用 Main / TargetSampling / DFlash 三图共享内存池、ZOS 四阶段循环与 `remap` 设备端修补、以及 `pinned_mem_register:True` 下的 `MappedHostMemoryTensor` 双向零拷贝 I/O 消除 aarch64 主机发射与同步空泡，并对照 `sglang@c92a64a1` 梳理迁移缺口，附 6 张机制图。

- [从 HCCL P2P 到 UDMA 单边搬运：DeepInfer 的 Ascend 950DT 动态 EPLB 全链路源码剖析](docs/performance/deepinfer-ascend-950dt-udma-eplb-source-analysis.md)：沿着 `DeepInfer@70081482` 的图内计数核、TileLang 分层规划、单层 2 MiB SHMEM Mirror 双流重叠与 64 行 Ascend C UDMA GET 核，对照 `sglang@c92a64a1` HCCL P2P 路径讲清原理与迁移前提，附 6 张机制图。

- [DeepSeek-V4.1-Flash 线上部署 Q&A 拆解：E/P/D 架构、3FS 缓存与集群调度](docs/performance/deepseek-production-inference-deployment-qa-explained.md)：基于 `DeepInfer@70081482` 官方部署 Q&A、Wide-EP Pareto 曲线与拓扑源码，用 7 张机制图拆解 E/P/D 分离、EP64 vs EP8、四套负载均衡、100 PiB 3FS 10+2 纠删码缓存、SWA 128-token 有界重放、ZOS、DSpark 变长验证与大 EP 容灾。

- [DeepInfer 的 Ascend 950DT 源码拆解：对照 SGLang 最新主线与在途 PR，哪些优化还值得迁？](docs/performance/deepinfer-ascend-950dt-to-sglang-porting-analysis.md)：结合 DeepSeek-V4.1-Flash 线上数据与官方 128K Pareto 曲线，逐项核对 `sglang@c92a64a1` 与 `sgl-kernel-npu` 代码及在途 PR，梳理 10 项 950DT 移植优先级与社区踩坑，附 12 张机制图。

- [同样的输入，换个 batch，为什么答案会变？](docs/performance/same-prompt-different-batch-numerics.md)：用可运行舍入算例解释 seed、确定性与 batch 不变性，再沿第一处分叉定位精度问题。

- [平均 TPOT 变差了，吞吐却提高了：这两个指标为什么不矛盾？](docs/performance/tpot-worse-throughput-better.md)：结合一组真实 OFF/ON 数据，拆开首 token 等待、生成节奏与流水线产出。

- [EPLB 权重搬完没报错，怎样验证模型还在算对？](docs/performance/eplb-weight-migration-correctness.md)：从字节与量化参数，到映射、图读取和固定状态前向，讲清迁移正确性如何逐项验证。

- [专家收到的 token 一样多，为什么有的卡还是更慢？](docs/performance/moe-equal-token-counts-unequal-latency.md)：从每专家矩阵分组、尾块到通信到达时间，解释计数均衡与执行耗时之间的差别。

- [多放一份专家，还是多留一点 KV Cache？显存应该花在哪里](docs/performance/eplb-expert-kv-memory-budget.md)：按每层、每 EP 组与每 rank 算清副本成本，再看 KV 容量、实际 batch 和服务吞吐怎样取舍。

- [让 EPLB 在后台搬权重，前台推理就不用等了吗？](docs/performance/async-eplb-foreground-wait.md)：沿后台接收、跨 rank 就绪和前台提交，解释异步迁移怎样隐藏时间、又留下哪些开销。

- [动态 EPLB 会不会追着旧热点跑？拆清检查间隔 I 与统计窗口 W 的滞后](docs/performance/dynamic-eplb-stale-hotspots.md)：用热点切换算例解释 I、W、布局生效延迟，以及如何验证更新能跟上真实业务。

- [一轮 EPLB 更新的时间，究竟花在哪里？](docs/performance/eplb-update-time-breakdown.md)：沿统计、布局与权重迁移，解释 CPU 标注的包含关系、P2P 提交和更新成本的摊销。

- [图捕获以后，为什么还能改权重，却不能随便换张量？](docs/performance/graph-capture-tensor-storage.md)：用原地复制、变量赋值和存储替换，解释静态输入输出、NPU 参数更新与 EPLB 权重迁移。

- [搬专家权重，还需要 NZ→ND 吗？一次 Ascend EPLB 存储路径重构](docs/performance/ascend-eplb-physical-storage-migration.md)：对照 NZ↔ND 中转与物理字节视图，讲清 padding、scratch、地址与生命周期，以及显存和 update 耗时的变化。

文章按主要阅读角色组织；专题、标签与系列阅读仍在网站中并行保留。

- [纯 P、纯 D、端到端压测，一条请求到底在测什么？](docs/performance/sglang-pure-p-pure-d-e2e-benchmark.md)。用同一个 DeepSeek 长文档请求看懂三种压测，附实测、原始终端截图和 SGLang 发压命令。

- [AISBench 的 whole、native、TPOT 和 ITL，到底在量什么？](docs/performance/aisbench-whole-native-tpot-itl.md)：从单请求时间线、事件间隔到原生稳定段选择，讲清延迟、并发和吞吐的样本与分母。

- [到了更新间隔，为什么不一定要搬专家？](docs/distributed/eplb-skip-unnecessary-migration.md)：区分周期判断、布局变化和真实搬运，核对默认配置与跳过成本。
- [16 个冗余专家怎么分：从专家热度到副本，再到物理布局](docs/distributed/eplb-redundant-expert-allocation.md)：沿真实分配算法，把逻辑负载、副本数和物理槽位连起来。
- [动态 EPLB 的 decode 收益怎么测：从一次 forward 到稳态吞吐](docs/performance/dynamic-eplb-decode-benefit-measurement.md)：把布局收益、迁移成本和整服务吞吐串成可核对的实验链路。
- [EPLB 滚动窗口排查：Draft 写入零记录为何会改变专家负载均衡？](docs/performance/eplb-zero-record-rolling-window.md)：从真实 200 条记录追到七轮副本分配，解释 draft 空记录与 target 窗口的关系。
- [DeepEP 收到了多少路由，不等于模型真正执行了多少有效路由](docs/performance/deepep-received-vs-valid-routes.md)：结合两卡实测，解释 graph padding 如何混入接收计数，以及有效 TopK 统计怎样还原专家需求。
- [复用 TP 通信组到底省在哪里？一次 WORLD 与 HCCL 显存分配追踪](docs/performance/ascend-eplb-tp-world-memory.md)：从 OFF 后续预热和首次 WORLD 通信，追踪复用 TP 避免的额外显存分配。
- [一次 Ascend EPLB 显存优化：为什么逐层处理，仍然堆出了多层临时张量？](docs/performance/ascend-eplb-memory-bounded-staging.md)：解释逐层迁移中的跨 stream 临时张量积压，以及完成事件如何降低缓存水位。
- [静态 EPLB 之后：动态专家负载均衡怎样安全地迁移权重？](docs/distributed/ascend-dynamic-eplb-weight-migration.md)：从专家槽位、W8A8/NZ暂存和通信等待，讲到逐层路由提交、验证范围与迁移成本。

- [SGLang 流式压测：怎样保留接受率和缓存计数，又不改坏计时](docs/performance/sglang-stream-acceptance-cache-timing.md)：沿真实缺字段诊断、原SSE计时与observer写盘链，说明计数来源、事件扰动和统计窗口怎样对应。
- [SGLang `stream_interval` 实测：每攒 8 个 token 再发 SSE，吞吐会更高吗？](docs/performance/sglang-stream-interval-throughput.md)。用七张图讲清生成、发包和刷新，附请求级 stream_interval 配法、SSE 探针和八卡 1 对 8 实测。

- [128K 已经命中 90% 前缀缓存，为什么推理仍然不轻松？](docs/performance/128k-prefix-cache-remaining-costs.md)：解释前缀命中之后的新输入计算、压缩历史访问、PD状态交接和持续生成成本。

- [用 AISBench 压测 SGLang：从第一条请求到一份可信报告](docs/performance/aisbench-sglang-first-request-to-report.md)：从现有服务和一条请求开始，沿独立配置、小测、正式负载与原生稳态后处理读懂报告。

- [EPLB 专家计数导出排查：为什么走 HCCL 会失败，改走 CPU / Gloo 才稳？](docs/performance/expert-count-export-hccl-gloo.md)：沿一次HCCL导出故障，解释异步错误、CPU/Gloo整数归约、真实多worker验证和循环计数的使用边界。

- [DeepSeek-V4.1-Flash 热前缀压测，Ascend 910C 怎么配启动参数？](docs/performance/deepseek-v41-flash-ascend-910c-hot-prefix-tuning.md)。六档实测启动参数和 PR，附补批间隔、图档与 KV 容量的同负载对照。
- [DeepSeek-V4.1-Flash 128K 热前缀压测，从并发 48 起步怎么改启动配置？](docs/performance/deepseek-v41-flash-128k-launch-config.md)。先用 C48 跑出基线，再按实测改并发、补批、DSpark、MoE 后端和图档。附起步和最终两份启动脚本。
- [SGLang 解码图档怎么配？从算最大档到补 92 档](docs/performance/deepseek-v41-flash-decode-graph-buckets.md)。从 3 条请求为何用 4 档讲起，手算八卡最大图档和填充行，再按实际批量分布选新增档位。
- [DeepSeek-V4.1-Flash 128K 解码调优实录（八卡全程突破 30,000 tok/s）](docs/performance/deepseek-v41-flash-128k-hot-decode-tuning.md)。从 C48 起步，沿补批、专家布局、尾页折叠、Engram 和 92 图档走到八卡单轮全程 30,345.12 tok/s。
- [Decode 一次只生成一个 token，MegaMoE 为什么还能加速？](docs/performance/deepseek-v41-flash-megamoe-decode.md)。跟着一个 token 走过六个专家，再用八卡时间线看清 190 行时省在哪、每卡一条请求时又为什么可能更慢。
- [推理吞吐提升卡住时，下一组实验怎么选？](docs/performance/inference-tuning-next-experiment.md)：从 DeepSeek-V4.1-Flash 的 C48 基线讲到 30,000 tok/s 单轮过线，复盘如何用补批日志、全程和稳态、设备 trace 选下一组对照。
- [压测开了 1,024 并发，为什么每卡只有 90 多条请求在解码？](docs/performance/sglang-concurrency-vs-decode-batch.md)。从 C48 的小例子讲清客户端在途、服务运行上限和实际 Decode 批量，附 C1024 两轮日志和排队诊断。
- [投机解码配档指南：以 DSpark 为例，算清验证宽度与 Graph 档位](docs/performance/dspark-speculative-decoding-tuning.md)。从四个草稿、五行验证讲起，手算 92 请求档和 γ3、γ4、γ5 的吞吐持平线，再看八卡 128K 实测。
- [SGLang 补批调度：解码批次空出一个位置，为什么不立刻补 Prefill？](docs/performance/decode-batch-prefill-refill.md)。用两条调度时间线和 C112 实测，看懂补批间隔、低批量提前放行，以及怎么查 TTFT 和 TPOT。
- [SGLang 补批怎么调？算清 Prefill 能等几轮，再定什么时候提前接请求](docs/performance/sglang-prefill-decode-interval-tuning.md)。从一次补批画到两个启动参数，用轮耗时估间隔、用本地请求数选阈值，再看 C112 和 C144 怎么测。
- [128K 输入、1K 输出，SGLang 的上下文上限和 SWA 尾部预算怎么配？](docs/performance/sglang-swa-prefix-tails-and-context-length.md)。用 128K 实测算上下文长度和 SWA 尾部预算，再用冷 Prefill 对照看分块和首 token 时间。
- [服务能启动，128K 预热为什么会 OOM？SGLang 的三个容量参数怎么配](docs/performance/sglang-serving-capacity-128k-warmup-oom.md)。用 128K 预热的实测，从静态显存、KV 池容量算到每卡运行批量，再按第一条异常决定改哪个参数。
- [每卡 96 条请求，DeepEP 派发容量为什么要配到 480？](docs/performance/sglang-deepep-dispatch-capacity-96-to-480.md)。从 DSpark 的 5 个验证位置手算派发容量，区分图档、DeepEP 缓冲和 MC2 补齐，附 C896 排查与 C256 对照。
- [SGLang Ascend MoE 后端配置：Prefill（alltoallv）、Decode（MegaMoE）与草稿（low_latency）](docs/performance/sglang-ascend-moe-prefill-target-draft-backends.md)。从三项启动参数看懂主模型和草稿的 MoE 路径，附两份 AscendOps 配置、草稿捕图排查和 C304/C8 对照。
- [为什么 Engram 在 Ascend 950 上用乘法替代左移？](docs/performance/engram-e8m0-int64-leftshift-ascend-950.md)：沿 Engram PyTorch gather 路径与 PR #53702，讲清 `exps << 23` 在 Ascend 950DT 上落到 `int64` `LeftShift` 的现象、`exponent * (1 << 23)` 的防溢出与位级等价性，以及微基准、trace 和热前缀服务三层证据边界。

- [128K 输入、90% 前缀缓存：怎样把压测场景真正跑准](docs/performance/128k-prefix-cache-benchmark-calibration.md)：从首轮实际命中不足九成，到多 DP 预热、逐条验收和成本记录，展开 128K/1K 缓存场景的校准过程。

### 流量入口

面向第一次进入 AI Infra / SGLang 的读者，从更广泛的问题切入。

- [Prefill 与 Decode 为什么性能不同：从计算形状到执行开销](docs/fundamentals/prefill-vs-decode-performance.md)：从 DeepSeek-V4 的真实 Dense / MoE shape、SWA/C4/C128 长上下文读流量和 Ascend 910C Profiling 指标解释两阶段为何落在不同 Workload Shape 空间。
- [从一次 Decode 读懂 SGLang：Tensor、缓存与下一枚 Token](docs/fundamentals/sglang-decode-source-reading-primer.md)：沿普通 Decode 的 L→L+1 时间线串起 ForwardBatch、mHC、DSV4 KV ownership、MoE、Vocab Parallel Logits 与 Sampling，作为进入 SGLang 深层源码的桥梁。
- [模型怎样跨多卡运行：从显存容量到 TP、DP Attention 与 EP](docs/distributed/why-large-models-need-multi-card-tp-dp-ep.md)：从 304B / 13B 的 MoE 参数账和 910C HBM 约束出发，区分 TP 的 Tensor 分片、普通 DP 与 DPA 的请求 / KV 布局、EP 的 Expert ownership，并用 TP16 / DP8 / EP16 串起 Attention 与 MoE 的两套并行视角。
- [SGLang 请求生命周期：从 Chat Completion 到 Ascend NPU](docs/sglang/sglang-ascend-request-lifecycle.md)：以 DeepSeek-V4 为例，连接请求调度、共享与压缩缓存、Ascend 算子及流式输出，并说明 DSPARK 的验证边界。

### 进阶

- [CP2 替代 CP4：通信组变小了，为什么整体吞吐没有提高？](docs/performance/ascend-910c-cp2-vs-cp4-prefill-throughput.md)：沿CP/DP重组、每rank行数与normal分轮，解释TPOT下降但同负载native/whole吞吐未提高，以及阶段计时的归因边界。

- [NPU 时间线里有 19% 空隙，为什么不能直接得到 19% 加速？](docs/performance/npu-timeline-gaps-and-recoverable-speedup.md)：用真实rank0/1区间统计与小拷贝定位，区分记录空隙、跨rank等待、采集扰动与可回收关键路径时间。

- [Prefill chunk 应该怎么选：从 DP 折算、页对齐到通信轮次与尾块合批](docs/performance/deepseek-v4-prefill-chunk-size-selection.md)：用8192→8320与CP2负例，解释有效chunk、页预算、通信分轮和跨请求合批怎样共同决定吞吐。

- [DeepSeek-V4 IndexCache freq2：跨层 TopK 复用省了什么，又改变了什么](docs/performance/deepseek-v4-indexcache-freq2-cross-layer-topk-reuse.md)：解释freq2按c4层复用历史位置选择，结合源码与同负载对照说明少算了什么、为何仍需质量验收。

- [Ascend 910C 上的 P 端场景静态 EPLB：从路由计数、专家布局到实测收益](docs/performance/ascend-910c-prefill-scenario-static-eplb.md)：从P端路由计数生成固定专家布局，区分放置、副本分发与在线重排，并用16K/128K对照解释收益。
- [Ascend 910C 推理调优负例分析：为什么合理的优化没有带来吞吐收益](docs/performance/ascend-910c-inference-tuning-negative-results-and-stop-rules.md)：从TPOT降低却吞吐不增、whole升高但native不变等对照，分析负例能支持什么结论、何时应停止试验。
- [一次 Ascend 910C 推理调优复盘：真正有效的优化、失败假设与实验成本](docs/performance/ascend-910c-inference-tuning-effective-optimizations-and-costs.md)：复盘P合批带来的32.27%稳态吞吐提升，以及Compact、静态布局与实验成本的取舍。
从概念进入实现，连接 Scheduler、ModelRunner、Attention、MoE、分布式与量化执行。

- [Decode 很快却吃不满吞吐：从 Chunked Prefill 4-token 短尾块说起](docs/performance/decode-fast-throughput-limited-by-prefill.md)：从 8.7ms TPOT 和 4-token 尾块追到 P 端合批，展开同负载 native 吞吐提高 32.27% 的实测过程。
- [让 AI 连续调优几天后，我发现实验流程也有瓶颈](docs/performance/inference-tuning-workflow-postmortem.md)：回看复制脚本、反复检查、采集失败和多代理等待，追问为什么忙了很久，正式实验还没发出。
- [把性能目标交给 AI 之后：大模型推理自动调优的决策与实验选择](docs/performance/ai-driven-inference-autotuning-decision-loop.md)：沿 P 端尾块合批与并发取舍，讲清下一轮实验怎么选、什么结果值得保留。
- [一轮实验什么时候算完成：全自动调优的状态、证据与恢复](docs/performance/ai-driven-inference-autotuning-execution-and-evidence.md)：跟着配置、进程、缓存和原始统计走完整条执行链，讨论出错后从哪里接。
- [从缓存校准到并发取舍：DeepSeek-V4-Pro 在 Ascend 910C 上的一次 32k/1k 调优记录](docs/performance/deepseek-v4-pro-32k-prefix-cache-concurrency-tuning.md)：从 85.8%→91.8% 的缓存校准，到 C24/C36/C72 的吞吐与等待时间对照，解释 TPOT 的非单调变化和压测日志的统计口径。
- [GSM8K 精度排查：从 200 题失败到全量与逐题对照](docs/sglang/gsm8k-accuracy-debugging-from-200-to-full-evaluation.md)：记录 DeepSeek-V2-Lite-W8A8 的配置对照、原始评测器核对与两轮全量结果，解释为什么准确率过线和逐题输出稳定需要分别判断。
- [DeepSeek-V4 W8A8 执行链：从量化权重到 Ascend INT8 算子](docs/ascend/deepseek-v4-w8a8-ascend-910c.md)：严格区分官方 `W8A8_DYNAMIC` 主路径与静态 W8A8 对照路径，追踪 Dense QuantMatmul、MoE GroupedMatmul、DeepEP INT8 wire，以及 FRACTAL_NZ → `aclnnQuantMatmulWeightNz` → CANN QuantBatchMatmulV3。
- [SGLang Scheduler：请求怎样组批、执行和持续生成](docs/sglang/sglang-scheduler-source-analysis.md)：从 `Req`、`ScheduleBatch`、`ForwardBatch` 三个生命周期切入，追踪 admission、Prefix Cache、Prefill / Decode 与 ModelRunner 边界。
- [SGLang ModelRunner：九个输入 Token 怎样产生两行 Logits](docs/sglang/sglang-modelrunner-source-analysis.md)：沿 `ForwardBatch → ModelRunner → DeepSeek-V4 → LogitsProcessor → Sampling` 追踪一次 Prefill / Decode 的真实执行边界。
- [DeepSeek-V4 Attention：Query、缓存写入与历史寻址](docs/sglang/deepseek-v4-attention-source-analysis.md)：追踪 Query 构造、NPU cache write、request-to-page 映射，以及按层选择的 SWA / C4 / C128 历史读取路径。
- [DeepSeek-V4 MoE：Token 从路由到专家计算，再回到原位置](docs/sglang/deepseek-v4-moe-source-analysis.md)：从 Router / HashTopK 追到 Expert ownership、EP dispatch、Expert compute、combine，并解释 Ascend FuseEP 的融合边界。
- [DeepSeek-V4 分布式 Forward：Attention 与 MoE 怎样交换布局](docs/sglang/deepseek-v4-distributed-parallel-source-analysis.md)：解释 `dp_size → attn_dp/attn_tp`、Attention→MoE 布局桥、A2A 下 EP=TP，以及 TP32/DP16 在 DSpark 路径中的显式限制。
- [DeepSeek-V4 DSpark：一轮 Draft、Verify、Accept 与 Commit](docs/speculative-decoding/deepseek-v4-speculative-decoding-source-analysis.md)：沿 DSparkWorkerV2 追踪 Draft Block、Verify Planner、Target Verify、greedy/sampling accept、commit_lens 与 Target hidden → Draft state 提交。
- [DeepSeek-V4 MTP：NextN 怎样逐步生成候选](docs/speculative-decoding/deepseek-v4-mtp-speculative-decoding-source-analysis.md)：区分 MTP / NextN / EAGLE 三层语义，追踪 Target mHC hidden → Draft Extend → multi-step NextN candidate chain，并解释 Ascend NPU 的 dsv4 multi-step Draft 路径。
- [投机解码的性能收支：接受长度、Verify 成本与并发](docs/performance/deepseek-v4-speculative-performance-analysis.md)：从 Accept Length/Step Time、strict Accept Rate、DSpark SPS cost model 到 Ragged Verify，解释 speculative latency/throughput 的 break-even 与动态 Verify Budget。
- [DeepSeek-V4 PD 分离：首 Token、KV 状态与 Decode 接管](docs/sglang/deepseek-v4-pd-disaggregation-source-analysis.md)：沿 Prefill bootstrap、Decode prealloc、KV/state transfer、PREBUILT handoff 与首轮 Decode 追踪一次 P→D ownership 迁移，并拆清 Ascend DSV4 的 C4/SWA/C128 wire layout。

### 深水

源码、性能、投机解码、Ascend Profiling 与 PR 级工程细节。

- [日志里的 TP16 为什么应是 TP8：SGLang PR #39871](docs/pr-reviews/sglang-pr-39871-attention-parallel-widths.md)：从一个真实日志 Bug 切入，解释 `tp_size` 与 `attn_tp_size` 为什么不同，并把 Config Value、Runtime Derived Value、Rank / Group 与 Single Source of Truth 串成一条完整工程链路。
- [小 Tensor 为什么保活大内存：SGLang PR #39120 的 View 缓存修复——从 SGLang PR #39120 理解 View、Storage 与 Cache Memory Accounting](docs/pr-reviews/sglang-pr-39120-tensor-view-storage-cache.md)：从多模态 embedding cache 的 retained Storage 问题切入，解释为什么逻辑 Tensor payload 不等于实际保活内存，以及 ownership / lifetime 为什么必须进入 Cache 账本。
- [DeepSeek-V4 W8A8 性能分析：小 M、NZ 布局与测量方法](docs/performance/deepseek-v4-w8a8-ascend-910c-performance.md)：从 DynamicQuant 的 `coreNum=min(vectorCoreNum,M)`、QuantBatchMatmulV3 SmallMN/StreamK、真实 W8A8 Dense shape 与 GroupedMatmul `M_e` 调优边界解释 INT8 理论优势为何不一定等于端到端加速。
- [DeepSeek-V4 DSpark 的并行限制与 Draft 布局](docs/distributed/deepseek-v4-dspark-parallel-layout-analysis.md)：区分 Dense/MoE draft 的并行上下文，解释 DP/MoE token-count metadata、SpecTpSync、Verify layout，并把 TP32/DP16 的已知事实与待验证根因分开。
- [EAGLE 候选树：从候选池到 Verify 与接受路径](docs/speculative-decoding/deepseek-v4-eagle-draft-tree-source-analysis.md)：从累计路径 score、candidate-pool 索引与 parent metadata 出发，解释多分支候选如何被裁剪并恢复成 Verify Tree。
- [EAGLE Tree Attention：候选布局、位置与可见性](docs/speculative-decoding/deepseek-v4-tree-attention-source-analysis.md)：从 Candidate Layout、Tree Position、FULL_MASK / QLEN_ONLY 到 backend 消费方式，解释 multi-branch Verify 的 ancestor-only visibility。
- [SGLang 投机解码调度：请求进度、设备状态与跨轮交接](docs/speculative-decoding/sglang-speculative-decoding-scheduler-source-analysis.md)：从 Req/ReqKvInfo、ScheduleBatch、ForwardBatch、GenerationBatchResult 到 FutureMap，追一轮 Draft→Verify→Accept，重点解释 overlap 多时钟、publish fence、forward isolation 与 mixed-tail late binding。
- [DSpark 自适应 Verify：怎样分配候选预算](docs/speculative-decoding/deepseek-v4-dspark-adaptive-verify-scheduler.md)：严格区分 DeepSpec 的 soft accept-rate 训练 target 与 SGLang STS 的 greedy prefix label，解释 `tau=B+sum(survival)` 的 committed-progress 边界、1D/Additive SPS 的 Graph tier cliff 风险，以及 Ascend 910C 当前 static→compact 的真实 backend 缺口。
- [Ascend 910C 投机解码：Graph、多流与通信的执行依赖](docs/performance/deepseek-v4-speculative-ascend-performance-critical-path-analysis.md)：从 EAGLE Draft Graph、Target Verify request bucket、Plan Stream、Target Attention Multi-Stream 到 DeepEP async event，拆解 Ascend 910C 上一轮 speculative iteration 的真实 critical path，并核清 Draft-Extend Graph 的配置边界。
- [在 Ascend 910C 上分析 DSpark：从阶段计时到 NPU 时间线](docs/performance/deepseek-v4-speculative-decoding-ascend-profiling.md)：严格核清 DSpark NPU Event 计时、Ascend 上 eager Accept/Commit、DSV4 Graph replay 边界，以及 DeepEP/ZBAL async/recv-hook 的真实 overlap 能力，把源码阶段映射到 910C Profiling 时间线。
- [投机解码 Accept：从 Verify 行到最终输出路径](docs/speculative-decoding/deepseek-v4-accept-decision-source-analysis.md)：区分 Draft path score、Greedy Tree Match、Target-only Tree Sampling 与 classic p/q rejection，并解释 accept_index、bonus 与 DSpark correct_len 的真实语义。
- [投机解码 KV 管理：接受路径怎样提交、整理与回收](docs/speculative-decoding/deepseek-v4-speculative-kv-commit-compact-rollback-source-analysis.md)：追踪 accept_index 到 candidate KV、move_kv_cache(tgt, src)、accepted-path compaction、Spec V2 overshoot 回收，并拆分 Ascend DSV4 的 C4/C128 KV 与 compressor-state 生命周期。
- [多卡投机解码：Draft、Verify 与 Accept 怎样保持一致](docs/distributed/deepseek-v4-speculative-distributed-consistency-source-analysis.md)：拆分 speculative control、logical layout 与 model-data collective 三层一致性，对比 DSpark SpecTpSync 与 EAGLE Accept broadcast，并厘清 Ascend HCCL、ZBAL、DeepEP 的职责边界。

### Reference

适合反复查阅的名词表、并行拓扑、通信语义与知识地图。

- [AI 推理基础设施名词表：从 Token 到 Ascend Kernel](docs/fundamentals/ai-infra-working-glossary.md)：作为全仓库总入口，串起模型、Runtime、内存、分布式、投机解码与 Ascend 执行层，并提供当前 SGLang 源码入口索引和后续专题阅读路线。
- [SGLang Rank 与 Group：读懂 TP、DP Attention 和 EP 坐标](docs/distributed/sglang-rank-group-deepseek-v4.md)：作为分布式源码前置，区分 Native DP 与 DPA 下的 `dp_rank`，解释 Attention 的 `DP × CP × TP`、MoE 的 `DP × EP × TP` 坐标，以及 Ascend 910C 上独立 `_MOE_EP` Group。
- [SGLang Collective：从张量分片到 Attention 与 MoE 通信](docs/distributed/sglang-collectives-deepseek-v4.md)：沿 Tensor ownership 解释 TP AllReduce/AllGather、DPA 的三类 gather、MoE ReduceScatter，以及 Ascend DeepEP / FuseEP 的 A2A 数据面边界。

## 配套内容

- [代码示例](examples/README.md)：文章配套的可运行示例。
- [图表资源](assets/README.md)：架构图、调用链图和实验图表。
- [写作模板](templates/README.md)：源码解析与部署实践模板。
- [AI Infra Skills](skills/README.md)：源码取证、SGLang PR 精读、连续工程叙事、图解与文章评审规则。
- [贡献与维护](CONTRIBUTING.md)：命名、证据要求与检查方式。

文章按具体版本解释实现；原理示例、源码确认与实测结果分别标注。

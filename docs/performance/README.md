# 性能分析

[EPLB 专题：从专家热度、权重迁移到服务收益](../distributed/eplb-study-guide.md)，按问题查阅，也可顺着系列阅读。

时延、吞吐、显存、算子、通信与 Profiling。这里重点回答的不只是“哪个 Kernel 最慢”，而是如何从源码建立性能假设，再用 Ascend 的真实运行数据与 Timeline 验证。

## 压测入门

- [大模型推理压测与容量规划入门：怎么测才不测假，给定 QPS 和 SLA 怎么手算需要几张卡？](llm-benchmark-and-capacity-planning-primer.md)：零基础压测与算卡指南，用 7 张图讲清闭环 vs 开环发压、5 个最容易测假的大坑、曲棍球杆曲线与 Goodput，并用 5 步完整手算从峰值 QPS 与 SLA 推导出精准卡数和 PD 配比。
- [纯 P、纯 D、端到端压测，一条请求到底在测什么？](sglang-pure-p-pure-d-e2e-benchmark.md)。通过 DeepSeek 长文档问答理解首 token 前后的压测口径，附三组实测与发压命令。

## 调优实践

- [DFlash 块级并行草稿与变长 MTP：DeepInfer 如何把投机解码塞进 ZOS 与静态图](deepinfer-dflash-and-varlen-mtp-source-analysis.md)：对照 `DeepInfer@70081482` 与 `sglang@c92a64a1`，用 8 张图和小数字示例讲透 DFlash 块级并行输入与双向注意力、SWA 环形槽位“盲写+覆写”不变量、`ConfidenceHead` 与 `MTPInfoPool` 稳定槽位、累积置信度“名额拍卖”、ZOS 下“CPU 看第 N-2 轮定大桶 + 设备看第 N-1 轮分小格”以及 `TargetSampling` 与三图共享显存池的完整节拍。
- [mHC（流形约束超连接）与 Engram 在推理侧怎么落地：惰性合并、mega_mhc 融合与 Host 卸载](deepinfer-mhc-and-engram-inference-source-analysis.md)：对照 `DeepInfer@70081482` 与 `sglang@c92a64a1`，拆解 4 路 mHC 的 `HCLazyPostData` 惰性合并与五合一 `mega_mhc` 融合、Engram 压缩词表与第 0 层前异步预取、`hc_post_intervention` 交汇约束，以及 GPU 单边 RDMA 与 SGLang Ascend 950 两条 Host 卸载路线，附 8 张机制图。
- [DeepInfer 在 Ascend 950DT 上的 33 个 TileLang 算子模块：从免除法 LUT 量化到无状态批不变采样](deepinfer-ascend-950dt-tilelang-ops-source-analysis.md)：盘点 `DeepInfer@70081482` 的 `tilelang_ops/asc/` 全部 33 个生产算子模块，深挖 `SimdVF / SimtVF` 与多级 UB 流水骨架、FP8 E4M3 免除法 8 项寄存器 LUT、粘滞位 FP4 防二次舍入打包、16 轮四分搜索与 `2^31` 两级定点无状态采样，并梳理 `sgl-kernel-npu #1134` 优先复用清单，附 8 张机制图。
- [Prefill 计算量减半的底层实现：DeepInfer YOCO SWA 有界重放（140-token Compact）与 StateBlock 落盘布局](deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis.md)：沿着 `DeepInfer@70081482` 的 `yoco.py`、`prepare_tensor_input_v4.cpp`、`StateBlock` 与 Ascend TileLang 重排核，讲透 2,560→140 截断数学、chunk 单行占位、低高地址落盘分区（1,415,040 B）与 `yoco_equiv.py` 两级验收，并定位 `sglang@c92a64a1` 挡住 950DT 的三道平台门禁，附 6 张机制图。
- [三图共享内存池与 ZOS 异步调度：DeepInfer 如何在 Ascend 950DT 压掉 23 ms Decode 里的主机气泡](deepinfer-ascend-950dt-three-graph-zos-source-analysis.md)：逐层拆解 `DeepInfer@70081482` 的 Main / TargetSampling / DFlash 三图共享 `graph_memory_pool`、ZOS 四阶段异步循环与设备端 `remap` 拼接、`MappedHostMemoryTensor` 双向零拷贝 I/O 及图外 `replay_done` 与 `forbid_cuda_sync()` 防线，并对照 `sglang@c92a64a1` 标明采样与结构化输出入图缺口，附 6 张机制图。
- [从 HCCL P2P 到 UDMA 单边搬运：DeepInfer 的 Ascend 950DT 动态 EPLB 全链路源码剖析](deepinfer-ascend-950dt-udma-eplb-source-analysis.md)：逐行拆解 `DeepInfer@70081482` 的图内计数核、TileLang 按层分片规划、单层 SHMEM Mirror 双流重叠、SoA 描述符与 64 行 Ascend C UDMA GET 核，并对照 `sglang@c92a64a1` HCCL P2P 梳理迁移前提，附 6 张机制图。
- [DeepSeek-V4.1-Flash 线上部署 Q&A 拆解：E/P/D 架构、3FS 缓存与集群调度](deepseek-production-inference-deployment-qa-explained.md)：拆解 `DeepInfer@70081482` 官方线上 Q&A，用 7 张图讲清 E/P/D 与 Wide-EP、Prefill 拉取 vs Decode 全局派发、100 PiB 3FS 10+2 纠删码与 SWA 128-token 有界重放、ZOS/DSpark 变长验证、大 EP 缩容容灾与 DeepSeek Recipe。
- [DeepInfer 的 Ascend 950DT 源码拆解：对照 SGLang 最新主线与在途 PR，哪些优化还值得迁？](deepinfer-ascend-950dt-to-sglang-porting-analysis.md)：结合 DeepSeek-V4.1-Flash 线上数据与官方 128K Pareto 曲线，逐项核对 `sglang@c92a64a1` 与 `sgl-kernel-npu` 主线及在途 PR，梳理 10 项 950DT 移植优先级与社区坑点。
- [合法的 int32 权重，为什么被 EPLB 拒绝了？从元素个数到专家字节边界](eplb-packed-nd-byte-boundaries.md)：从 int8→int32 view 和二维 GPTQ reshape 的真实修复，算清专家字节跨度、容量、前缀与仍需拒绝的切片。
- [FP4 第一次搬专家就报错：该补格式，还是放宽 stride 检查？](eplb-fp4-nz-format-validation.md)：沿 Ascend 950PR 三组真实探针和 124 次迁移记录，解释为什么补格式允许项就够了，原 NZ stride 条件应保留。
- [1000 条热度记录都要跨卡传吗？先看 EPLB 算法最后用了什么](eplb-count-reduction-before-communication.md)：沿统计 dump 与算法消费者判断何时可压缩记录轴，用 144 组 CPU 对照说明等价条件、信息损失与通信容量。

- [P 端和 D 端，为什么不能照抄同一套 EPLB 参数？](eplb-prefill-decode-parameter-design.md)：把 I、W 换成各端真实执行节奏，解释 chunk、DSpark、窗口新鲜度与周期更新的收益成本。
- [Ascend 动态 EPLB 间隔怎么自动调？PR #53290 设计与实现拆解](ascend-dynamic-eplb-interval-tuning-design.md)。先讲清固定检查间隔为什么难调、PR #53290 的四块收益与 `fixed / recommend / auto` 三档配置怎么选，再结合八张配图拆解单步执行流、三臂影子回放、`auto` 试跑五道护栏、`IntervalWindow` 分块缓存求和、多卡控制面与八卡 PD 分离自动保留 `D128`（+29.4% 吞吐）实测复盘。
- [Ascend PD 分离动态 EPLB 下一阶段设计：选择性迁移、租约控制与生产验收](ascend-pd-dynamic-eplb-selective-migration-design.md)。基于 PR #53290 `663050a65` 拆解下一阶段演进，涵盖 `t - H` 冻结留出评分、单层热点独立否决、`ceil(T/E)` 理论改善上界、`C16` 稀疏覆盖实证、设备否决与双套 Canary 交界、rank 0 单调时钟租约协议、PD C8 三层账本以及 M0 到 M3 证伪路线。
- [EPLB 的收益上限在哪？先看 MoE 占了多少时间](eplb-speedup-upper-bound.md)：从关键路径占比、负载均衡到更新摊销和 PD 瓶颈，用可运行算例判断下一轮优化是否值得测。
- [EPLB 一次更新到底搬了多少数据？从专家字节账到 P2P 时间下限](eplb-migration-byte-budget.md)：从主权重、scale、NZ padding 与目标 rank 去重，算到最忙发送端和共享链路的传输时间下限。
- [一个 EPLB PR 怎样收敛：沿提交看存储、兼容性与优化取舍](eplb-pr49701-commit-evolution.md)：逐项核对 PR #49701 的实际提交，说明存储重构、ND 兼容、TP 复用、FP4 格式，以及后来撤回的扩展与小优化。

- [同样的输入，换个 batch，为什么答案会变？](same-prompt-different-batch-numerics.md)：从浮点加法走到 logits、MoE 路由与固定前缀对照，区分舍入和真实数据缺陷。

- [平均 TPOT 变差了，吞吐却提高了：这两个指标为什么不矛盾？](tpot-worse-throughput-better.md)：吞吐提高 36.93%、TPOT 增加 18.82% 时，怎样判断收益、代价与下一轮对照。

- [EPLB 权重搬完没报错，怎样验证模型还在算对？](eplb-weight-migration-correctness.md)：用六种可运行迁移版本，说明 canary、字节校验、图回放和任务评测各自覆盖什么。

- [专家收到的 token 一样多，为什么有的卡还是更慢？](moe-equal-token-counts-unequal-latency.md)：用相同路由总数的三个分布和两 rank 时间线，讲清分组、padding、通信与慢端。

- [多放一份专家，还是多留一点 KV Cache？显存应该花在哪里](eplb-expert-kv-memory-budget.md)：用 DeepSeek 维度复算专家和 KV 的交换，区分固定容量对照与固定显存预算的上线选择。

- [让 EPLB 在后台搬权重，前台推理就不用等了吗？](async-eplb-foreground-wait.md)：从两卡交换专家到事件交接与理想时间线，讲清传输重叠、布局提交和资源争用。

- [动态 EPLB 会不会追着旧热点跑？拆清检查间隔 I 与统计窗口 W 的滞后](dynamic-eplb-stale-hotspots.md)：沿统计窗口、检查间隔和迁移时间，解释历史热度何时过期、参数怎样配合。

- [一轮 EPLB 更新的时间，究竟花在哪里？](eplb-update-time-breakdown.md)：结合真实 trace 和逐轮日志，区分整轮重平衡、CPU 调用与设备执行，说明更新开销怎样摊到 forward。

- [图捕获以后，为什么还能改权重，却不能随便换张量？](graph-capture-tensor-storage.md)：从三种改权重的操作，解释图读取的地址、输入输出缓冲和显式更新接口。

- [搬专家权重，还需要 NZ→ND 吗？一次 Ascend EPLB 存储路径重构](ascend-eplb-physical-storage-migration.md)：从完整专家字节块、padding 与共享存储视图，解释省去整层格式转换与写回的实现和实测结果。

- [动态 EPLB 的 decode 收益怎么测：从一次 forward 到稳态吞吐](dynamic-eplb-decode-benefit-measurement.md)：用固定计算、周期策略和原生稳态三层对照，解释 batch、I/W、DSpark 与净收益的测量方法。

- [EPLB 滚动窗口排查：Draft 写入零记录为何会改变专家负载均衡？](eplb-zero-record-rolling-window.md)：沿 recorder 生命周期和环形覆盖规则，解释 draft 零记录如何占用 target 历史，附真实入窗与副本分配数据。

- [DeepEP 收到了多少路由，不等于模型真正执行了多少有效路由](deepep-received-vs-valid-routes.md)：从 graph padding、零路由权重和双视图计数，解释接收负载为何会掩盖真实专家需求。

- [复用 TP 通信组到底省在哪里？一次 WORLD 与 HCCL 显存分配追踪](ascend-eplb-tp-world-memory.md)：核对 OFF 后续预热与首次 WORLD 分配，附逐 rank 显存数据和迁移、图回放验证。

- [一次 Ascend EPLB 显存优化：为什么逐层处理，仍然堆出了多层临时张量？](ascend-eplb-memory-bounded-staging.md)：从逐地址分配记录追到异步排队，用完成事件限制跨层临时张量积压，附完整服务对照与逐 rank 数据。

- [AISBench 的 whole、native、TPOT 和 ITL，到底在量什么？](aisbench-whole-native-tpot-itl.md)：结合真实whole/native统计与离线算例，解释TPOT、ITL、并发封顶和系统吞吐。

- [SGLang 流式压测：怎样保留接受率和缓存计数，又不改坏计时](sglang-stream-acceptance-cache-timing.md)：附原解析方法的离线回放，解释metadata-only事件、父类后保留字段、缺失计数与AL/接受率分母。
- [SGLang `stream_interval` 实测：每攒 8 个 token 再发 SSE，吞吐会更高吗？](sglang-stream-interval-throughput.md)。用七张图讲清生成、发包和刷新，附请求级 stream_interval 配法、SSE 探针和八卡 1 对 8 实测。

- [128K 已经命中 90% 前缀缓存，为什么推理仍然不轻松？](128k-prefix-cache-remaining-costs.md)：区分token命中、计算量、状态驻留和传输，结合真实128K实验解释剩余开销。

- [用 AISBench 压测 SGLang：从第一条请求到一份可信报告](aisbench-sglang-first-request-to-report.md)：附可运行配置、JSONL与脚本，解释模型名、tokenizer、N/C/r、retry及whole/native结果保存。

- [CP2 替代 CP4：通信组变小了，为什么整体吞吐没有提高？](ascend-910c-cp2-vs-cp4-prefill-throughput.md)：沿CP/DP重组、每rank行数与normal分轮，解释TPOT下降但同负载native/whole吞吐未提高，以及阶段计时的归因边界。

- [EPLB 专家计数导出排查：为什么走 HCCL 会失败，改走 CPU / Gloo 才稳？](expert-count-export-hccl-gloo.md)：从storage.cpu暴露的HcclAllreduce内存申请失败，走到同成员CPU/Gloo导出和有效统计文件验收。

- [NPU 时间线里有 19% 空隙，为什么不能直接得到 19% 加速？](npu-timeline-gaps-and-recoverable-speedup.md)：用真实rank0/1区间统计与小拷贝定位，区分记录空隙、跨rank等待、采集扰动与可回收关键路径时间。

- [DeepSeek-V4.1-Flash 128K 热前缀压测，从并发 48 起步怎么改启动配置？](deepseek-v41-flash-128k-launch-config.md)。先用 C48 跑出基线，再按实测改并发、补批、DSpark、MoE 后端和图档。附起步和最终两份启动脚本。
- [SGLang 解码图档怎么配？从算最大档到补 92 档](deepseek-v41-flash-decode-graph-buckets.md)。从 3 条请求为何用 4 档讲起，手算八卡最大图档和填充行，再按实际批量分布选新增档位。
- [DeepSeek-V4.1-Flash 128K 解码调优实录（八卡全程突破 30,000 tok/s）](deepseek-v41-flash-128k-hot-decode-tuning.md)。从 C48 起步，沿补批、专家布局、尾页折叠、Engram 和 92 图档走到八卡单轮全程 30,345.12 tok/s。
- [Decode 一次只生成一个 token，MegaMoE 为什么还能加速？](deepseek-v41-flash-megamoe-decode.md)。跟着一个 token 走过六个专家，再用八卡时间线看清 190 行时省在哪、每卡一条请求时又为什么可能更慢。
- [推理吞吐提升卡住时，下一组实验怎么选？](inference-tuning-next-experiment.md)：从 DeepSeek-V4.1-Flash 的 C48 基线讲到 30,000 tok/s 单轮过线，复盘如何用补批日志、全程和稳态、设备 trace 选下一组对照。
- [压测开了 1,024 并发，为什么每卡只有 90 多条请求在解码？](sglang-concurrency-vs-decode-batch.md)。从 C48 的小例子讲清客户端在途、服务运行上限和实际 Decode 批量，附 C1024 两轮日志和排队诊断。
- [投机解码配档指南：以 DSpark 为例，算清验证宽度与 Graph 档位](dspark-speculative-decoding-tuning.md)。从四个草稿、五行验证讲起，手算 92 请求档和 γ3、γ4、γ5 的吞吐持平线，再看八卡 128K 实测。
- [SGLang 补批调度：解码批次空出一个位置，为什么不立刻补 Prefill？](decode-batch-prefill-refill.md)。用两条调度时间线和 C112 实测，看懂补批间隔、低批量提前放行，以及怎么查 TTFT 和 TPOT。
- [SGLang 补批怎么调？算清 Prefill 能等几轮，再定什么时候提前接请求](sglang-prefill-decode-interval-tuning.md)。从一次补批画到两个启动参数，用轮耗时估间隔、用本地请求数选阈值，再看 C112 和 C144 怎么测。
- [128K 输入、1K 输出，SGLang 的上下文上限和 SWA 尾部预算怎么配？](sglang-swa-prefix-tails-and-context-length.md)。用 128K 实测算上下文长度和 SWA 尾部预算，再用冷 Prefill 对照看分块和首 token 时间。
- [服务能启动，128K 预热为什么会 OOM？SGLang 的三个容量参数怎么配](sglang-serving-capacity-128k-warmup-oom.md)。用 128K 预热的实测，从静态显存、KV 池容量算到每卡运行批量，再按第一条异常决定改哪个参数。
- [每卡 96 条请求，DeepEP 派发容量为什么要配到 480？](sglang-deepep-dispatch-capacity-96-to-480.md)。从 DSpark 的 5 个验证位置手算派发容量，区分图档、DeepEP 缓冲和 MC2 补齐，附 C896 排查与 C256 对照。
- [SGLang Ascend MoE 后端配置：Prefill（alltoallv）、Decode（MegaMoE）与草稿（low_latency）](sglang-ascend-moe-prefill-target-draft-backends.md)。从三项启动参数看懂主模型和草稿的 MoE 路径，附两份 AscendOps 配置、草稿捕图排查和 C304/C8 对照。
- [为什么 Engram 在 Ascend 950 上用乘法替代左移？](engram-e8m0-int64-leftshift-ascend-950.md)：沿 Engram PyTorch gather 路径与 PR #53702，讲清 `exps << 23` 在 Ascend 950DT 上落到 `int64` `LeftShift` 的现象、`exponent * (1 << 23)` 的防溢出与位级等价性，以及微基准、trace 和热前缀服务三层证据边界。

- [128K 输入、90% 前缀缓存：怎样把压测场景真正跑准](128k-prefix-cache-benchmark-calibration.md)：沿真实 tokenizer 核长、共享区与独立后缀、seed/check 和正式 usage，解释预测前缀与实际命中的差别。

- [Prefill chunk 应该怎么选：从 DP 折算、页对齐到通信轮次与尾块合批](deepseek-v4-prefill-chunk-size-selection.md)：用8192→8320与CP2负例，解释有效chunk、页预算、通信分轮和跨请求合批怎样共同决定吞吐。

- [DeepSeek-V4 IndexCache freq2：跨层 TopK 复用省了什么，又改变了什么](deepseek-v4-indexcache-freq2-cross-layer-topk-reuse.md)：沿c4层调度、compressor更新和Graph共享存储，解释同负载native吞吐提升5.41%的来源与精度边界。

- [Ascend 910C 上的 P 端场景静态 EPLB：从路由计数、专家布局到实测收益](ascend-910c-prefill-scenario-static-eplb.md)：沿逻辑专家、副本分发、循环计数与离线拟合，解释16K方案whole提升14.18%的归因边界和128K小收益。
- [Decode 很快却吃不满吞吐：从 Chunked Prefill 4-token 短尾块说起](decode-fast-throughput-limited-by-prefill.md)：沿请求供给、分块接纳和页对齐，解释 Pcap1→2 为何提高吞吐而 TPOT 略高。
- [Ascend 910C 推理调优负例分析：为什么合理的优化没有带来吞吐收益](ascend-910c-inference-tuning-negative-results-and-stop-rules.md)：逐项分析CP/chunk、到达速率、Compact与SPS预算、静态EPLB的小收益和负例，区分瓶颈假设、窗口差异与停止条件。
- [一次 Ascend 910C 推理调优复盘：真正有效的优化、失败假设与实验成本](ascend-910c-inference-tuning-effective-optimizations-and-costs.md)：从P端尾块合批、IndexCache与静态布局的实测收益，讲到Compact负例、缓存口径和实验成本。
- [让 AI 连续调优几天后，我发现实验流程也有瓶颈](inference-tuning-workflow-postmortem.md)：沿真实时间账与几次返工，讨论脚本复制、检查错位、多代理协作和跨会话接续。
- [把性能目标交给 AI 之后：大模型推理自动调优的决策与实验选择](ai-driven-inference-autotuning-decision-loop.md)：从固定场景、瓶颈证据到短筛确认，讨论下一轮实验怎么选。
- [一轮实验什么时候算完成：全自动调优的状态、证据与恢复](ai-driven-inference-autotuning-execution-and-evidence.md)：沿一次实验的执行和采集过程，说明热状态接续、计数范围与跨会话交接。
- [Ascend 950DT 单机 PD 调优：128K/1K、90% Cache 场景下的配置与实测](ascend-950dt-single-node-pd-optimization.md)：从整体结果展开 P 端缓存调整、D 端 DSPARK、dispatch 容量与图档位，结合四张图和 N192/C48 完整实测解释优化效果。
- [从缓存校准到并发取舍：DeepSeek-V4-Pro 在 Ascend 910C 上的一次 32k/1k 调优记录](deepseek-v4-pro-32k-prefix-cache-concurrency-tuning.md)：记录共享前缀命中率校准、C24/C36/C72 的同 N 对照，结合 TTFT、TPOT、输出吞吐与客户端统计口径分析取舍；附实验 CSV 和测试脚本。

## 性能直觉入口

- [Prefill 与 Decode 为什么性能不同：从计算形状到执行开销](../fundamentals/prefill-vs-decode-performance.md)：先用 DeepSeek-V4 的 Dense M、Expert M_e、SWA/C4/C128 与 Ascend 910C PMU 指标建立性能分析坐标，再进入具体算子和 Profiling。

## W8A8 与算子性能

- [DeepSeek-V4 W8A8 性能分析：小 M、NZ 布局与测量方法](deepseek-v4-w8a8-ascend-910c-performance.md)：分析 DynamicQuant 的小 M 并行度、QuantBatchMatmulV3 的 SmallMN / StreamK tiling、DeepSeek-V4 实际 FRACTAL_NZ shape，以及 GroupedMatmul 的 expert-token 调优边界。

## 投机解码性能

- [投机解码的性能收支：接受长度、Verify 成本与并发](deepseek-v4-speculative-performance-analysis.md)：从 Accept Length / Step Time、DSpark SPS cost model 到 Ragged Verify，建立 speculative decoding 的 break-even 模型。
- [Ascend 910C 投机解码：Graph、多流与通信的执行依赖](deepseek-v4-speculative-ascend-performance-critical-path-analysis.md)：拆解 Draft Graph、Target Verify、Plan Stream、Target Attention Multi-Stream 与 DeepEP async event 的 critical path。
- [在 Ascend 910C 上分析 DSpark：从阶段计时到 NPU 时间线](deepseek-v4-speculative-decoding-ascend-profiling.md)：把 DSpark Draft / Verify、NPU Graph、Accept / Commit 与 DeepEP/ZBAL 映射到真实 910C Timeline。

## 建议阅读顺序

1. W8A8 方向先读 [执行链](../ascend/deepseek-v4-w8a8-ascend-910c.md)，再读 [W8A8 性能分析](deepseek-v4-w8a8-ascend-910c-performance.md)。
2. 投机解码方向先读 [执行链与状态机](../speculative-decoding/README.md)，再读 [性能模型](deepseek-v4-speculative-performance-analysis.md)。
3. 最后进入 [Ascend 910C Critical Path](deepseek-v4-speculative-ascend-performance-critical-path-analysis.md) 与 [Profiling 指南](deepseek-v4-speculative-decoding-ascend-profiling.md)。

[返回仓库首页](../../README.md)

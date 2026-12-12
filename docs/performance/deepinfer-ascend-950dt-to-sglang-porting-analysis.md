# DeepInfer 的 Ascend 950DT 源码拆解：对照 SGLang 主线与在途 PR，哪些优化还值得迁？

DeepInfer 在 11 月底合入了一套面向 Ascend 950DT 的完整推理实现，涵盖 UDMA 专家权重重排、融合注意力、Mega-MHC、FP4 主 KV 量化和采样入图；随后官方又放出了 DeepSeek-V4.1-Flash 在 `950DT-PC16 UBL128` 与 NVIDIA SM100 上的线上对照数据（[推理部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L17) 中“某竞品”对应 SM100，单集群日吞吐 155 万亿 token）。

与此同时，SGLang 主线和 `sgl-kernel-npu` 也在密集补齐 Ascend 950（A5）后端。如果今天要把 DeepInfer 验证过的 950DT 优化迁回 SGLang，真正需要先回答的不是“整体替换还是不替换”，而是逐项分清三件事：哪些属于 SGLang 尚无方案的真缺口，哪些在主线里其实已有骨架、只是被平台门禁或小段胶水代码挡住，哪些已经有社区在途 PR 在推进、适合直接协作而不是重复实现。

逐模块核对源码后的结论可以压缩成四条：动态 EPLB 走 ACLSHMEM + UDMA 单边异步搬运在 SGLang 目前没有在途方案，可直接落地；YOCO SWA 有界重放和二次代价动态 Chunk 在主线已有完整骨架，950DT 优先解开 `deepseek_v4_hook.py` 门禁并补齐 DP 组对齐；MegaMoE 零拷贝契约、采样与结构化输出全入图、窗口/主 KV 切 FP4 以及 TileLang-Ascend 均有上游 PR 或算子底座在推进，顺着社区主线合入后再补余项更省力；进程级绑核、`aclrtHostRegister(MAPPED)` 和批不变算子库主线已基本齐平，只需局部收尾。

下文引用的源码与 PR 状态固定在 2026-12-02 的三个提交：`deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`、`sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047` 和 `sgl-project/sgl-kernel-npu@2308203e716b151cdee449ddca4aef9f56851fd5`。

## 一、线上数据与 128K 性能基线

### 1.1 Ascend 950DT 与 SM100 线上实测对比

大模型线上部署通常把 **Prefill**（处理完整提示词并产出首字，决定首字延迟 TTFT）和 **Decode**（逐字生成输出，决定单用户输出速度）拆到不同机器池运行（PD 分离）。DeepSeek-V4.1-Flash 每层包含 384 个路由专家，线上将专家切分到 64 或 128 张卡上，每卡仅保存其中一部分权重，即 **Wide-EP64/128**。

对照的两套硬件形态需要先把口径对准。`950DT-PC16 UBL128` 是单机 16 卡 Ascend 950DT，多机通过 Unified Bus（灵衢总线）组成 128 卡高速互联域；`SM100` 指 NVIDIA Blackwell 数据中心架构（B200 芯片，HGX B200 与 GB200 NVL72 均属 SM100）。按 [README.md L94](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L94) 和 [Q&A L11](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L11) 的说明，Decode 端 64 卡位于同一 NVLink 域内，对应 **GB200 NVL72 超节点**；Prefill 端采用常规 8 卡机（按 4 卡拆为 EP4），对应 **HGX B200**（或 GB200 节点）。

[![DeepSeek-V4.1-Flash 2026-12-01 实际线上运行数据原图](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/v41-flash-online-metrics-20261201.jpg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/v41-flash-online-metrics-20261201.jpg)

*图 1　DeepSeek-V4.1-Flash 线上数据原表（2026-12-01 16:00–18:00），对照平台为 950DT-PC16 UBL128 与 SM100（B200 / GB200 NVL72）。*

按原表数据换算两平台比值、单 token 间隔和稳态单卡并发（单卡总吞吐 ÷ 单用户速度）：

| 指标 | 950DT-PC16 UBL128 | SM100（B200 / GB200） | 950DT / SM100 | 说明 |
| --- | ---: | ---: | ---: | --- |
| Prefill 非命中满载吞吐 | 26.03K tps/卡 | 77.74K tps/卡 | 33.48% | 纯算力差距最大，约为 SM100 的 1/3 |
| Prefill 含命中满载吞吐 | 929.6K tps/卡 | 2.776M tps/卡 | 33.49% | 97.20% 命中率把有效吞吐放大了 35.7 倍 |
| TTFT P50 / P90 | 277 ms / 459 ms | 205 ms / 380 ms | 慢 72 / 79 ms | 平均输入 98.44K，实际非命中约 2.76K tokens |
| Decode 单卡吞吐 | 7.409K tps/卡 | 17.84K tps/卡 | 41.53% | 相对效率高于 Prefill 约 8 个百分点 |
| Decode 单用户输出速度 | 137.9 tps | 238.9 tps | 57.72% | 单 token 平均间隔 7.25 ms（SM100 为 4.19 ms） |
| 反推稳态单卡并发请求数 | 约 53.7 req/卡 | 约 74.7 req/卡 | 71.9% | 单卡吞吐除以单用户速度，950DT 少 28% |
| P:D 卡数配比 | 1.24 : 1 | 1 : 1 | — | 41.53% ÷ 33.48% = 1.2404 |

[![950DT 与 SM100 线上指标相对比值及 1.24:1 配比来源](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/01-online-metrics-breakdown.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/01-online-metrics-breakdown.svg)

*图 2　以 SM100 为 100% 基准的 950DT 相对比例、三条核心派生结论，以及闲时单卡创收交叉验算。*

950DT 的 Prefill 相对效率（33.48%）低于 Decode（41.53%），两数相除正是表中的 **1.24:1** 卡数配比：

\[
\frac{41.53\%}{33.48\%} \approx 1.2404
\]

为了让 Prefill 供给匹配 Decode 消耗，950DT 集群需要多配 24% 的 Prefill 卡。按原图底部的闲时定价（命中 0.02 元/M、未命中 1 元/M、输出 4 元/M，Prefill 按 80% 负载折算）验算，950DT 单张 Prefill 卡每小时处理非命中 token 约 74.97M（74.97 元）与命中 token 约 2,602.3M（52.05 元），合计 **127.0 元/卡·时**；单张 Decode 卡每小时产出 26.67M token，合 **106.7 元/卡·时**；按 1.24:1 加权平均为 **117.9 元/卡·时**，按 6.7 汇率折算即表中的 **\$17.6**（SM100 同口径算出 P 卡 379.3 元/时、D 卡 256.9 元/时，1:1 均值 318.1 元/时即 **\$47.5**）。因此，压低 Prefill 计算量（例如解锁 YOCO SWA 有界重放）既能降 TTFT，也能把 P:D 配比往 1:1 拉回。

### 1.2 前缀缓存命中率对首字延迟的影响

线上请求平均输入长达 98.44K tokens，依靠 3FS 分布式存储上约 100 PiB 的 SSD 前缀缓存（[Q&A L187-L211](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L187-L211) 披露 Agent 流量保留 72 小时跨周末、Chatbot 保留 7 天，若将 Chatbot 压到 3 天会损失 0.5%–1% 命中率），平均缓存命中率达到 **97.20%**。

实际需要现场计算的未命中后缀平均只有约 2.76K tokens：

\[
98{,}440 \times (1 - 0.9720) \approx 2{,}756\text{ tokens}
\]

叠加 YOCO 解码器有界重放只算末尾 140 个 token，纯计算耗时被压进百毫秒级。尽管 950DT 与 SM100 的 Prefill 算力相差约 3 倍，线上 P50 首字延迟差距只有 72 ms（277 ms vs 205 ms）。纯计算缩短之后，TTFT 里非计算部分的占比随之上升，主要落在历史 KV 加载与计算的流水重叠，以及 DP 组内长短前缀混跑产生的同步等待。

### 1.3 128K Pareto 曲线与稳态并发上限

Decode 性能通常用 **Pareto 曲线**衡量：横轴为单用户输出速度（越右越快），纵轴为单卡总吞吐（越上越省卡）。提高并发能推高单卡总吞吐，同时摊薄单用户速度，曲线明显折弯的位置往往就是线上工作点。

将 DeepInfer 仓库 `doc/images/` 公开的四张 128K 离线基准图（[prefill_pareto_ascend.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/prefill_pareto_ascend.png)、[decode_pareto_ascend.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/decode_pareto_ascend.png) 及对应的 SM100 曲线）合到同一坐标系下：

[![Ascend 950 与 SM100（GB200 NVL72）128K Decode Pareto 曲线对比](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/08-pareto-knee-950dt-vs-sm100.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/08-pareto-knee-950dt-vs-sm100.svg)

*图 3　Ascend 950 与 SM100（GB200 NVL72）在 128K 上下文、EP64DP64 下的 Decode Pareto 曲线对比，橙点为 950DT 线上实测工作点。*

以下为从四张官方 1350×930 Pareto 图按像素坐标反推的读数（误差在量程 ±1% 内；Prefill 为 131,072 上下文、384+32 专家、Decoder Bounded Replay 140 tokens；Decode 为 EP64DP64、384+64 专家、`nextn=3` 固定 75% 接受率即 `τ=3.25`）：

| 阶段与档位 | Ascend 950（官方离线曲线读数） | SM100（官方离线曲线读数） | 对照结果 |
| :--- | :--- | :--- | :--- |
| Prefill `chunk=8,192`（Ascend EP8 / SM100 EP4） | ~275 ms/步，~29.8K tps/卡 | ~104 ms/步，~79.2K tps/卡 | 950 用 EP8 跑 Prefill（SM100 用 EP4），32K chunk 峰值约 31.7K |
| Prefill `chunk=32,768` 峰值对比线上 | 离线峰值 ~31.7K vs 线上 26.03K（**82%**） | 离线峰值 ~87.9K vs 线上 77.74K（**88%**） | 符合 [Q&A L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L155) 线上效率约离线基准 80% 的说法 |
| Decode `bsz=8` req/卡 | ~332 tps/人，~2.65K tps/卡 | ~352 tps/人，~2.80K tps/卡 | 低并发时 950DT 单用户速度达到 SM100 的 94%，步长都在 9–10 ms |
| Decode `bsz=32` req/卡 | ~213 tps/人，~6.79K tps/卡 | ~327 tps/人，~10.42K tps/卡 | 950DT 开始明显掉速，SM100 仍接近平顶 |
| Decode `bsz=64` req/卡 | **~131 tps/人，~8.38K tps/卡** | ~282 tps/人，~18.00K tps/卡 | 950DT 线上点（53.7 并发、137.9 tps、7.41K）正好位于该区间 |
| Decode `bsz=128` req/卡 | ~71.5 tps/人，~9.13K tps/卡 | ~186.7 tps/人，~23.84K tps/卡 | 950DT 并发翻倍仅换来 +8.9% 吞吐，单用户速度跌去近半 |

SM100 从 8 并发拉到 64 并发，单用户速度只掉 20%（352 → 282 tps），吞吐线性增长 6.4 倍；950DT 从 8 并发拉到 64 并发，单用户速度已掉 61%（332 → 131 tps），继续推到 128 并发吞吐只涨 8.9%，单用户速度跌破 75 tps。再加上 DeepInfer 在 Ascend NPU 上尚未支持 Engram 词表的 CPU Offload，所有 Engram 参数只能常驻 HBM（[Q&A L81-L88](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L81-L88)、[environ.py L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155)）。线上稳态并发停在 54 左右，同时受曲线提前进入平台期和 HBM 占用两方面约束。

按单用户 137.9 tps 折算，平均每吐出 1 个 token 用时 7.25 ms。开启投机解码（DSpark）后每步平均产出约 3.2 个 token，留给一整步（主模型验证 + 采样与拒绝判定 + 草稿模型生成）的总预算只有约 **23 ms**。Ascend 950DT 搭配的 aarch64 主机单核发射能力弱于高端 x86，如果采样、结构化输出掩码或草稿留在逐算子下发的 Eager 模式，几十个小算子的主机调度开销就会吃掉几毫秒。

## 二、DeepInfer 开源范围与 SGLang 现状对照

### 2.1 DeepInfer 开源内容与社区实测

[![DeepInfer Ascend 950DT 四层架构全景与开源边界](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)

*图 4　DeepInfer 950DT 四层结构与开源边界。虚线框为 DeepSeek 内部未开源的线上集群层，实线框为仓库内已开源的单实例与超节点引擎。*

DeepInfer 开源了离线 / 单实例推理引擎本体（Apache-2.0，要求 Python 3.12 + torch-npu 2.13 + CANN 9.3）。底层算子与通信库由 [build_vendor.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_vendor.sh#L13-L17) 和 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L18-L25) 构建，Ascend 侧接入 `DeepSelect`、`FlashMLA`、`DeepEP-Ascend`、`DeepGEMM-Ascend`，以及开启 `ACLSHMEM_UDMA_SUPPORT=ON` 和多链路支持的 `cann_shmem`。框架层在 `tilelang_ops/asc/` 下维护了 33 个 950DT TileLang 生产算子模块，配套 UDMA 专家重排、`pinned_mem_register:True` 映射和三图共享池捕获。

开源版与内部版的差异在 [Q&A L287-L292](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L287-L292) 有明确说明：开源 `FlashMLA` 少了一处手调 SASS 优化，Decode 核慢 5%–10%，端到端差距不超过 5%；草稿模型内部版略新，性能接近。未开源的是 3FS 分布式缓存、E/P/D 线上编排和集群级 DP 负载均衡器。

仓库的社区 PR 主要集中在在线服务外壳和老一代硬件适配，例如 OpenAI 兼容服务（[`#147`](https://github.com/deepseek-ai/DeepInfer/pull/147)）、Mooncake PD 传输（[`#214`](https://github.com/deepseek-ai/DeepInfer/pull/214)）、HBM 前缀缓存（[`#155`](https://github.com/deepseek-ai/DeepInfer/pull/155)）、重排保留本地常驻专家的 [`#355`](https://github.com/deepseek-ai/DeepInfer/pull/355)（`DEEPINFER_EPLB_MINIMIZE_SHUFFLE=1`），以及 Ascend 910C（[`#46`](https://github.com/deepseek-ai/DeepInfer/pull/46)、[`#267`](https://github.com/deepseek-ai/DeepInfer/pull/267)）与 910B（[`#152`](https://github.com/deepseek-ai/DeepInfer/pull/152)、[`#288`](https://github.com/deepseek-ai/DeepInfer/pull/288)）的实验性支持。这些在线服务能力 SGLang 原本就具备，且 SGLang 在 910B、910C 与 950 上共用一套后端框架。

[`DeepInfer Discussion #224`](https://github.com/deepseek-ai/DeepInfer/discussions/224) 给出一组 8×B200 对照数据（AgentX trace、MTP=5、平均接受长 3.51）：高并发（`c=128 / 256`）下 DeepInfer 吞吐为 vLLM / SGLang 的 1.02×、交互速度为 1.15×–1.45×；并发降到 `c ≤ 16` 时，DeepInfer 因缺少 TP（张量并行）路径，受限于 MoE 约 **7 ms/步** 的下限，单用户速度（391 → 327 tps）只有 SGLang / vLLM TP4（665 → 505 tps）的 **0.6 倍**。比起用 DeepInfer 替换 SGLang，把 DeepInfer 验证过的 950DT 底层原语按模块抽进 SGLang 更稳妥。

### 2.2 SGLang 主线与在途 PR 进展总览

对照 `sgl-project/sglang@c92a64a1` 和 `sgl-project/sgl-kernel-npu@2308203e` 的主线代码与在途 PR，各项优化的落位分成四档：

| SGLang 现状 | 对应项目与关键提交 / PR | 后续做法 |
| :--- | :--- | :--- |
| 尚无在途方案 | EPLB 传输层 ACLSHMEM + UDMA 单边异步 GET | 无上游冲突，可直接开发 |
| 主线已有 GPU / 通用骨架，950DT 未打通或被门禁拦截 | MegaMoE 零拷贝 `mHC / Gate → sym_buffer` 契约、YOCO Decoder 与 Encoder SWA 有界重放、DSpark 变长验证解禁 PD 分离、`DynamicChunkSizer` 从 PP 扩到 DP 组 | 复用主线骨架，补 NPU 适配并解开平台门禁 |
| 已有在途 PR 推进或待算子对接 | 窗口/主 KV 切 FP4（288 B/tok）与 `FlashMLA` 对接、DSpark accept 与采样入图（`#53224`、`#53002`、`#53709`、`#53778`、`#53401`）、TileLang-Ascend `arch35` 后端（`sgl-kernel-npu #1134`）、Ascend Engram Host Offload（`sgl-kernel-npu #1138`、`sglang #52582`、`#52723`） | 配合上游合入，再补齐剩余细节 |
| 主线已基本齐平，仅剩局部收尾 | NPU 进程级绑核（`#53731` 已合入）、Host 侧 `aclrtHostRegister(MAPPED)`（`npu_host_memory.py` 已在主线）、NPU 批不变算子库（`npu_batch_invariant_ops.py` 已在主线，`#50295` / `#54335` 补测试与边界） | 局部加固 2–3 天即可，不重复实现 |

## 三、Decode 阶段可移植优化

按线上 54 并发、DSpark `nextn=5`（每条请求送主模型验证最多 6 个位置）估算，主模型每步处理约 200–324 行，总时间预算约 23 ms。这一步依次经过专家层、采样校验层和下轮验证规划，SGLang 与 DeepInfer 的差距集中在以下三处。

### 3.1 MegaMoE 零拷贝输入与融合算子

MoE 层每步需要把 token 发给专家所在的卡（Dispatch）、计算专家矩阵乘（GMM）、再把结果传回原卡（Combine）。传统拆核实现会把中间张量反复写回 HBM，**MegaMoE** 将通信与计算融成一个大核，减少中间读写。

但在本站此前的 [八卡 Ascend 950DT MegaMoE 实测](deepseek-v41-flash-megamoe-decode.md) 中，把主模型 Decode 专家后端切到 CANN `arch35` 的 MegaMoE（PR #50691）后，C304 满载（单卡 38 请求 / 190 行）下吞吐提升 **6.02%**，但拆开时间线能看到一笔额外成本：40 层专家本体省了 **2.65 ms**，进入 MegaMoE 前的输入整理却多花了 **0.89 ms**；单卡 1 请求低并发时，这笔固定整理开销会把 MegaMoE 拖得慢于分段 MC2。

原因落在 [`hardware_backend/npu/moe/mega_moe.py` L292-L313](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L292-L313)：调用 `mega_moe(...)` 前，SGLang 仍要经过 `_prepare_inputs()`，把上游激活 `x`、路由索引 `topk_ids` 和权重 `topk_weights` 过滤补齐并拷贝进 MegaMoE 专用的对称缓冲区 `sym_buffer`。

[![SGLang 现行 MegaMoE 输入整理路径与 DeepInfer 零拷贝契约对比](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)

*图 5　SGLang 950DT 现行 MegaMoE 仍需经过 `_prepare_inputs()` 整理；DeepInfer 把 `sym_buffer` 指针直接传入上游 `mega_mhc` 和 `bf16_mega_gate`，原地写完直接执行。*

DeepInfer 把 `sym_buffer` 的设备地址直接下传给上游算子，省掉了整段中间搬运（[Q&A L283-L285](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L283-L285) 因此指出超节点域内无论 EP 规模还是 batch 大小，MegaMoE 均快于非融合路径）：

1. 在 [hc.py 的 `_mega_mhc()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L220-L291) 中，`deep_gemm.mega_mhc` 融合了前层残差、本层混合、RMSNorm 和 MXFP8 量化，并输出两路结果：BF16 输出 `y_bf16` 留给路由器门控，FP8 激活和 scale `(y_fp8, y_routed_sf)` 直接指向 [mlp.py 的 `fused_norm_cast_kwargs()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L280-L307) 提供的 `sym_buffer.x[:num_tokens]` 和 `sym_buffer.x_sf[:num_tokens]`。
2. 随后的 [mlp.py `mega_moe_forward()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L528-L561) 调用 `deep_gemm.bf16_mega_gate`，把 `out=(sym_buffer.topk_idx[:num_tokens], sym_buffer.topk_weights[:num_tokens])` 原地写进同一块对称缓冲，并在同一核内用 `mask=input_metadata.valid_token_mask` 屏蔽图填充行、完成逻辑到物理专家映射和 EPLB 逻辑计数。
3. 发起 `fp8_fp4_mega_moe`（950DT Decode 自动带 `low_latency=True`）前只做两行指针断言，不再经过 `_prepare_inputs()`：

```python
# deepinfer/model_executor/models/v4_modules/mlp.py L537-L560 (节选)
self.gate_forward(
    hidden_states_bf16,
    input_metadata,
    out=(sym_buffer.topk_idx[:num_tokens], sym_buffer.topk_weights[:num_tokens]),
)
if self.use_fp8_act:
    assert hidden_states[0].data_ptr() == sym_buffer.x.data_ptr()
    assert hidden_states[1].data_ptr() == sym_buffer.x_sf.data_ptr()
self.mega_moe_func(
    out, self._weight_and_sf(self.gate_up_proj_weight),
    self._weight_and_sf(self.down_proj_weight), sym_buffer,
    **self.shared_weights_kwargs,
    **({"low_latency": True} if PLATFORM.is_npu and not input_metadata.is_prompt else {}),
    cumulative_local_expert_recv_stats=self._eplb_layer().expert_count,
)
```

注意力侧采用了同样的融合思路：[attention_backend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py#L49-L117) 接入 `FlashMLA` 的 `fused_norm_rope_attn_rope_cast` 直接产出 per-32 量化的 `(fp8, sf)`；[attn.py `_wv_and_o_proj()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L219-L240) 用 `deep_gemm.fp8_einsum` 直出 FP8 喂给 `out_proj`，省掉一次 BF16 写回与重量化；面向 V4.1-Flash 维度，[v41f_projections.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L29-L154) 融合了 `v41f_qkv_lora` 与 `v41f_wv_o_proj`，Top-K 选块走原生 `deep_select.interface.topk`。

目前 SGLang 各硬件后端在这条链路上的进度并不一致：

| 平台 | SGLang 主线与在途 PR 状态 | 剩余缺口 |
| :--- | :--- | :--- |
| AMD HIP | [`deepseek_v4_mhc.py` L787-L873](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_mhc.py#L787-L873) 已接入 `flydsl_mega_mhc` | 仅覆盖 HIP |
| NVIDIA GPU | 已合入 `#46163`（Decode/Verify MegaGate 直写）；[`#46056`](https://github.com/sgl-project/sglang/pull/46056) 在途（大 batch Prefill mHC 直写 `sym_buffer`） | 契约已成型，可作 Ascend 接口参考 |
| Ascend 950 | 已合入 [`#53057`](https://github.com/sgl-project/sglang/pull/53057)（CANN V2 `MhcPreSinkhorn`）和 [`#49341`](https://github.com/sgl-project/sglang/pull/49341)（A2A 共享专家融合）；[`#48923`](https://github.com/sgl-project/sglang/pull/48923)（draft，A5 MXFP 专家接 MegaMoE）与 [`#53385`](https://github.com/sgl-project/sglang/pull/53385)（MXFP8 SwiGLU / RMSNorm）在途 | mHC 与 Gate 尚未直写 `sym_buffer`，仍经过 `_prepare_inputs()` |

落地顺序上，先沿 GPU 侧 `#46163 / #46056` 的接口契约将 `sym_buffer` 零拷贝平移到 Ascend 950，可直接回收实测的 **0.89 ms/步** 并消除低并发倒挂，随后再接 `fused_norm_rope_attn_rope_cast` 和 `fp8_einsum` 直出 FP8。对接算子时要注意 950DT 的 scale 打包格式：**Ascend 上 UE8M0 scale 按 `torch.int16` 打包每 2 个 scale，CUDA 按 `torch.int32` 打包每 4 个 scale**（[platform.py L158](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L158)、[hc.py L259-L260](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L259-L260)）。

### 3.2 采样、结构化输出与草稿全入 ACLGraph

普通 Eager 模式下，CPU 需要逐个算子向 NPU 下发命令，在 aarch64 主机上小算子密集时很容易拉出主机发射空泡。**ACLGraph** 把一整串算子录成静态图，推理时单次下发整图回放；只要后半段遇到未入图的操作（例如带 `top_p` / `top_k` 的采样或 JSON 结构化输出），整段就会退回 Eager。

SGLang 的 [`speculative/dspark_components/dspark_worker_v2.py` L498-L563](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L498-L563) 在 NPU 后半段入图上有两道硬限制：

- 主线虽然允许 NPU 开启 `DsparkVerifyEpilogue`（把 greedy 贪心接收折进主模型图），但 L550-L555 创建非贪心采样图对象 `DsparkSamplingAcceptGraph` 时写死了 `and is_cuda()`，NPU 根本进不去。
- 即便在 CUDA 上，[`dspark_sampling_accept_graph.py` L24-L25](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_sampling_accept_graph.py#L24-L25) 也只接不含 `top_k`、`top_p`、logit 修正和 grammar 结构化输出的批次，线上请求只要带上这些参数就会退回 Eager。

[![Decode 三图共享内存池捕获与 ZOS 异步重叠时间线](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)

*图 6　DeepInfer 让主模型、TargetSampling 与 DFlash 三套设备图共用一个 `graph_memory_pool` 顺序回放，并在图内直接读取 pinned CPU 上的结构化输出掩码。*

DeepInfer 把整条 Decode 后半段完整收进设备图，核心由三步配合完成（完整源码与 ZOS 异步流水线逐行拆解见同目录 [三图共享内存池与 ZOS 异步调度全链路剖析](deepinfer-ascend-950dt-three-graph-zos-source-analysis.md)）：

1. [cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L140-L142)、[target_sampling_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L36-L106) 和 [dflash_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/dflash_cuda_graph_runner.py#L44-L75) 同流顺序回放并共用同一个 `graph_memory_pool`，避免大词表 `logits` 在图间重复占 HBM。
2. 回放前由单个 TileLang 核 [asc/prepare_verification_input.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_verification_input.py#L17-L111) 一次写入行级采样参数和 padding；图内的 [asc/structure_output.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L17-L78) 通过 [MappedHostMemoryTensor](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py#L12-L50) 跨总线直接读取 pinned CPU 上的 xgrammar bitmask，省去每步 H2D 拷贝和同步。
3. [target_sampling_cuda_graph_runner.py L102-L105](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L102-L105) 把 `self.replay_done.record()` 放在**图外**触发，避免等待图内事件导致 CPU 过早覆写下一轮 bitmask 缓冲。

SGLang 社区目前已经有一批相关 PR 在逐段补齐采样、草稿和图回放，合入后剩余的缺口就是把带 `top_p` / `top_k`、结构化输出 bitmask 和拒绝采样的完整 `TargetSampling` 与主模型、DFlash 收进同一个共享内存池：

| 仓库与 PR | 覆盖范围 |
| :--- | :--- |
| [`sglang #53224`](https://github.com/sgl-project/sglang/pull/53224) / [`#53002`](https://github.com/sgl-project/sglang/pull/53002) | DSpark accept 折入 NPU graph；`top_p` 与 `top_k` renorm 融为单核（原双排序在 910B `[216, 248320]` 上耗时 25.8 ms） |
| [`sgl-kernel-npu #1122`](https://github.com/sgl-kernel-npu/pull/1122) | 消除按 batch 尺寸重复编译采样核的开销 |
| [`sglang #53778`](https://github.com/sgl-project/sglang/pull/53778) / [`#53709`](https://github.com/sgl-project/sglang/pull/53709) | 950 在线 MXFP8 草稿主干、LM-head 共享与 DFlash 融合；去掉 950 静态 verify replay 多余的 CPU 长度拷贝 |
| [`sglang #53401`](https://github.com/sgl-project/sglang/pull/53401) | 给 `NPUCudaGraphBackend` 增加 2-slot 乒乓异步输入更新 |

移植到 950DT 时还需避开两处 ACLGraph 限制：ACLGraph 当前不支持 `keep_graph=True`（[cuda_graph_runner.py L125-L126](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L125-L126)），图内计时器 [graph_timer_asc.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/graph_timer/graph_timer_asc.cpp#L7-L19) 在 NPU 上也是空实现。

### 3.3 DSpark 变长投机验证与 PD 门禁

投机解码（DSpark）由草稿模型每步先猜 5 个 token，再交主模型并行验证。定长验证每条请求都验满 5 个位置，低置信度草稿会占掉本可用于有效 token 的验证算力；变长验证让草稿模型额外输出置信度分数，按期望接受率裁掉低把握草稿，把验证预算留给更容易命中的位置。

DeepInfer 在 [Q&A L309-L316](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L309-L316) 给出了 Open-PerfectBlend（EP64/DP64）的实测对照，单步平均验证草稿数压掉约 30%，平均接受长度基本持平：

| 单卡并发（seqs/rank） | 定长-5 平均验证长 | 变长平均验证长 | 定长-5 接受长 | 变长接受长 | 变长相对定长-5 吞吐收益 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 5.00 | 4.44 | 3.32 | 3.24 | -1.5% |
| 32 | 5.00 | 3.65 | 3.25 | 3.17 | +1.6% |
| 48 | 5.00 | 3.94 | 3.30 | 3.26 | +3.6% |
| 60 | 5.00 | 3.58 | 3.30 | 3.21 | **+5.4%** |
| 72 | 5.00 | 3.24 | 3.29 | 3.12 | **+6.7%** |
| 96 | 5.00 | 3.24 | 3.30 | 3.15 | **+11.0%** |

在 950DT 线上约 54 并发附近，净收益落在 +4%–5%；并发推到 96 时达到 +11.0%。

SGLang 的 [`speculative/dspark_components/dspark_planner.py` L226-L520](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_planner.py#L226-L520) 其实已经实现了 `compact` 变长规划器、Overlap 预计算预算以及设备端 `RaggedVerifyLayout.from_verify_lens_device`（算法拆解见本站 [DSpark 自适应 Verify 拆解](../speculative-decoding/deepseek-v4-dspark-adaptive-verify-scheduler.md)，DeepInfer 侧 DFlash 块级草稿、SWA 覆写与变长 MTP 全链路见同目录 [DFlash 块级并行草稿与变长 MTP 源码剖析](deepinfer-dflash-and-varlen-mtp-source-analysis.md)），但 [`arg_groups/deepseek_v4_hook.py` L411-L425](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L411-L425) 在 PD 分离模式下强行锁定了 `RaggedVerifyMode.STATIC`（定长验证）。

[![异步调度（ZOS）下的变长投机验证时序解耦](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/12-zos-varlen-mtp-decoupling.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/12-zos-varlen-mtp-decoupling.svg)

*图 7　异步调度（ZOS）下的变长验证时序解耦：CPU 用第 `N-2` 步置信度定全组图档，NPU 单核现场读取第 `N-1` 步最新置信度切分各请求验证长度。*

解开 PD 门禁后，DeepInfer 的 [mtp_varlen.hpp L172-L334](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L172-L334) 和 [asc/schedule_mtp_varlen.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py#L17-L160) 里有三项工程细节值得补进 `dspark_planner.py`：

1. 异步调度（ZOS）下，CPU 准备第 `N` 步时第 `N-1` 步的草稿置信度还没传回主机。DeepInfer 用 `schedule_cnt / process_cnt` 错开两拍，CPU 先用第 `N-2` 步置信度定出全组统一总图档 `total_q`；每条请求的实际验证长度改由 NPU 单核 `schedule_mtp_varlen` 直读显存里最新的第 `N-1` 步置信度（累积乘积、全局排序取 Top-K、remap scatter），再经 mapped pinned buffer 回写 `seqlens_q_cpu` 供采样核读取。
2. 针对离线标定 SPS 表随上下文长度漂移的问题，`ForwardRuntimeEstimator` 在线维护 `(forward_ms - baseline_ms) / graph_size` 的双堆动态中位数，实时修正不同图档的边际耗时斜率。
3. DP 组选图提供 `simple`（各卡取上中位数并钳位到最大请求数）和 `complex`（在 `[min_q, max_q]` 上对预期产出做 `AllReduce SUM`、耗时做 `AllReduce MAX`，挑出全局吞吐最高档）两种策略。

## 四、Prefill 与 KV Cache 优化

### 4.1 KV 量化格式对照：区分窗口主池与压缩池

在 100K 长上下文下，每个历史 token 的 512 维 KV 向量都要写入显存并在后续步骤反复读取。FP8 每维占 1 字节，FP4 每维占半字节（两数拼 1 字节），再按每 16 或 32 维附带一个缩放系数（scale）还原数值范围。单 token 的真实存储宽度等于数据字节数加上 scale 字节数。

[![单 Token KV Cache 字节布局对比：FP8（544 B）vs mxfp4_bf16（320 B）vs FlashMLA FP4（288 B）](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/09-kv-fp4-vs-fp8-byte-layout.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/09-kv-fp4-vs-fp8-byte-layout.svg)

*图 8　单个 512 维 token 在三种量化格式下的字节占用对比，区分窗口 / 非压缩池与 V4.1 压缩池两种口径。*

对照 DeepInfer 的 [Q&A L269-L275](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L269-L275)、[cache_engine.py L150-L157](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L150-L157) 以及 SGLang `c92a64a1` 的 [`dsv4_kv_layout.py` L25-L125](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L25-L125) 与 [`dsv4_memory_pool.py` L132-L138, L467-L490](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L132-L138)，A5（950）上两边不同 KV 池的差异需要拆开看：

| KV 池类型 | DeepInfer 950DT（`FlashMLA`） | SGLang `c92a64a1` A5（`kv_compress_epilog_v2`） | 字节差与根因 |
| :--- | :--- | :--- | :--- |
| 窗口 / 非压缩主 KV | `ca_cache` 稀疏主 KV 默认 per-16 `e4m3` **FP4（288 B/tok）**（可选 MXFP8 528 B） | 非压缩窗口 / 主池默认 `V41_SWA_FP8`（`mxfp8_bf16`，**544 B/tok**） | 差 **47%**；切到 FP4 依赖底层 Attention 算子支持（`FlashMLA` 同时支持 FP8/FP4，配套 [asc/kv_quant.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py#L69-L168)） |
| V4.1 压缩池 KV（C1 / C2 / ratio-1） | 同上 `ca_cache`（per-16 `e4m3` **FP4，288 B/tok**） | 已使用 `V41_CMP_FP4`（`mxfp4_bf16` group 16，**320 B/tok**） | 差 **10%（32 B/tok）**；SGLang 压缩池已用打包 FP4，但 scale 存 BF16（2 B）而非 E4M3（1 B） |
| 局部滑动窗口 SWA 状态 | `swa_cache` 用 MXFP8（per-32 `ue8m0`，**528 B/tok**） | `V41_SWA_FP8`（`mxfp8_bf16`，**544 B/tok**） | 差 16 B/tok，同样差在 scale 格式（`ue8m0` vs `bf16`） |
| Indexer K | MXFP4（per-32 `ue8m0`） | A5 已对齐为打包 FP4 + `uint8` `e8m0` | A5 上格式基本一致 |

拆开两类池子后，收益边界就清楚了：如果长上下文请求落在仍走 `V41_SWA_FP8`（544 B/tok）的非压缩主池上，切换 FP4（288 B/tok）能把显存占用与 Attention 读带宽砍掉 **47%**；而对于 SGLang A5 已经走 `V41_CMP_FP4`（320 B/tok）的 V4.1 压缩池（包括 `dsv4_kv_layout.py` L35-L37 标注为压缩池读取的 `ratio-1` 聚合层），进一步对齐到 288 B/tok 的收益是 **10%** 的 scale 缩减。两条路都绕不开底层 Attention 核与量化核的联合对齐，属于中高难度投入。

### 4.2 YOCO SWA 有界重放与 NPU 门禁

DeepSeek-V4.1-Flash 采用 **YOCO（You Only Cache Once）** 结构：前半段编码器算出完整的全局 KV，后半段 20 层解码器直接复用前半段最后一层产出的全局 KV，每层自己只维护一个 128-token 的局部滑动窗口（SWA）。

Prefill 阶段如果要严格精确还原后半段 20 层解码器的滑动窗口，逐层往前覆盖 128 个 token，20 层叠加需重算末尾 `20 × 128 = 2,560` 个 token。**有界重放（`compact` 模式）**只截出末尾 **140 个 token** 送入解码器层，并把注意力窗口截断在这段内部（`max(s, i - 127) .. i`），重算成本变为常数，[Q&A L235-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L235-L246) 给出的结果是总 Prefill 计算量减少近一半（实现见 [yoco.py L112-L144](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144)）。

[![YOCO Decoder SWA 有界重放（compact 模式）示意](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-bounded-replay.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-bounded-replay.svg)

*图 9　YOCO 边界 `compact` 截断只保留末尾 140 个 token 进入后半段解码器层，把 20 层 SWA 重算压成常数开销。*

SGLang `c92a64a1` 主线已经具备核心骨架：[`models/deepseek_v4_replay_tail.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_replay_tail.py#L1-L10) 实现了 Decoder SWA 有界重放，Encoder SWA 有界重放也已合入主线；周边配套有 [`#54431`](https://github.com/sgl-project/sglang/pull/54431)（开启后 HiCache 只备份前 20 层编码器 SWA，省一半 Host SWA 缓存）以及 [`#43009`](https://github.com/sgl-project/sglang/pull/43009)、[`#51749`](https://github.com/sgl-project/sglang/pull/51749)、[`#46920`](https://github.com/sgl-project/sglang/pull/46920) 在补逐出重算和 PD-prefill CP 联用。

Ascend 950 当前没用上这套路径，直接卡在两道平台门禁：

- [`arg_groups/deepseek_v4_hook.py` L469-L482](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L469-L482) 中，`enable_decoder_swa_bounded_replay` 的自动开启条件写的是 `get_platform().is_cuda or get_platform().is_hip`，NPU 默认关闭。
- 同文件 [L335-L343](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L335-L343) 对 `enable_encoder_swa_bounded_replay` 直接在 CUDA 和 gfx950 以外的硬件上抛 `ValueError`。

950DT 不需要重写 YOCO 截断逻辑，重点是适配 NPU 注意力与图捕获路径并解开两处门禁（完整边界截断源码、`StateBlock` 布局与 SGLang 三道门禁拆解见同目录 [YOCO SWA 有界重放与 StateBlock 落盘布局剖析](deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis.md)）。同时可对照 DeepInfer 补齐三项工程细节：其一是 [cache_engine.py L160-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L160-L246) 的 `StateBlock` 低高地址分区布局（P→D 搬整块、落盘按长度截断头部）；其二是 [`examples/yoco/yoco_equiv.py`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/yoco/README.md) 的两级验收（L1 秒级校验 SWA pivot 与可见区间，L2 八卡 teacher-forcing 逐元素比对 logprob 和 DFlash 置信度）；其三是避开 [`DeepInfer PR #337`](https://github.com/deepseek-ai/DeepInfer/pull/337) 暴露的 compact 路径重复分配 pinned 区间缓冲问题。

```text
低地址 ───────────────────────────────────────────────── 高地址
[ stored region: 前 20 层编码器 SWA ] [ dropped region: 解码器 SWA | 压缩边界累加器 ]
|<─────── state_size_to_disk ──────>|
```

DeepInfer 每条请求的落盘区大小 `state_size_to_disk = 20 × 134 × 528 B = 1,415,040 B`（约 1.35 MB），每层多留的 6 个环形缓冲槽（`134 = 128 + 6`）用来吸收投机解码跨 128 边界时最多 5 个 token 的越界。主线骨架已经齐备，950DT 解锁这项功能的投入产出比很高，可排到 **P0**。

### 4.3 基于二次耗时模型的 DP 动态 Chunk

Chunked Prefill 把长输入切块分步执行，避免单条长请求堵住整张卡。固定每步新算 token 上限（如 4K 或 16K）在多卡数据并行（DP）下有一个明显短板：同样算 4K 个新 token，带着 100K 历史前缀的卡注意力访存远重于只带 4K 前缀的卡，短前缀卡会在 DP 同步点空等（参见本站 [Prefill chunk 选型分析](deepseek-v4-prefill-chunk-size-selection.md)）。

[![固定 Token 上限 Chunk 与二次代价动态 Chunk 在 DP 组内的同步等待对比](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/10-dynamic-chunk-dp-balance.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/10-dynamic-chunk-dp-balance.svg)

*图 10　固定切块长度会让短前缀 DP 卡在同步点空等长前缀卡；按二次耗时模型加 `AllReduce MIN` 动态反解每卡的 chunk 长度后，各卡完成时间更齐。*

[Q&A L65-L69](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L65-L69) 解释了线上暂不用 Context Parallel（CP，把单条长序列切给多卡合算）的原因：CP 虽然能压低单条长请求的尾 TTFT，但端到端实测最多比 DP 慢 **5%**，增加核函数、通信和 CPU 开销，且往往拉差 MoE 专家并行均衡。V4.1 线上改用四档长度分桶（`<16K / 16–64K / 64–256K / ≥256K`）配二次代价模型 `cost(q, c)`（按新 token 数 `q` 和已缓存前缀长度 `c` 预测耗时）在 DP 组内做 `AllReduce MIN` 对齐预算。

SGLang 的 [`managers/scheduler_components/dynamic_chunk_sizer.py` L38-L90](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/managers/scheduler_components/dynamic_chunk_sizer.py#L38-L90) 与 [`managers/scheduler.py` L4805-L4810](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/managers/scheduler.py#L4805-L4810) 已内置二次延迟拟合器 `DynamicChunkSizer`，只是当前仅用于 **PP（Pipeline Parallel）** 流水线均衡。将该拟合器的时间预算反解扩展到 **DP 组内做 `AllReduce MIN` 对齐**，再参照 [worker.py L89-L197](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L89-L197) 补齐 Prefill 末块到 Decode 首步的设备端直连，预计 3–5 天可落地。

## 五、EPLB 传输层、主机配置与算子底座

### 5.1 动态 EPLB：ACLSHMEM + UDMA 单边拉取

MoE 专家热度不均会让持有热点专家的卡拖慢全组，**动态 EPLB** 通过给热点专家分配冗余副本、每隔数千步重排物理槽位来拉平各卡耗时。[Q&A L123-L132](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L123-L132) 公布的线上稳态均衡度 `moe_lb`（最慢卡 / 均值）为：Prefill（4 冗余/卡、100 步窗、每 1,000 步重排）**1.045–1.074**；Decode EP64（1 冗余/卡凑整到 7 专家/卡、1,000 步窗、每 10,000 步重排）**1.090**。

SGLang 主线 [`hardware_backend/npu/eplb.py` L425-L429](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/eplb.py#L425-L429) 的 NPU 动态 EPLB 搬运权重仍走 HCCL 双边批量 P2P（`torch.distributed.batch_isend_irecv`），收发两端必须对称配对并经临时缓冲二次写回。本站此前在 [Ascend PD 分离动态 EPLB 选择性迁移设计](ascend-pd-dynamic-eplb-selective-migration-design.md) 记录的早期 950DT trace 中，一次重排把 `VERIFY → DRAFT` 宿主间隔拉到 **1,687.56 ms**（正常中位数 20.74 ms），其中 **480 次 HCCL 批量收发并集占了 1,557.84 ms**。

社区在 EPLB 控制面已有较多推进：[`#53290`](https://github.com/sgl-project/sglang/pull/53290) 做了 NPU 动态间隔自适应调优（8 卡实测自动切 `D128` 提升 +29.4%）；[`#50975`](https://github.com/sgl-project/sglang/pull/50975) 已合入 NPU LPLB；[`#45282`](https://github.com/sgl-project/sglang/pull/45282) 搭建了非阻塞后台 migrator 框架；`sgl-kernel-npu` [`#1009`](https://github.com/sgl-kernel-npu/pull/1009) 在 DCP 场景引入了 SHMEM 核。但在 EPLB 权重传输层，SGLang 与 `sgl-kernel-npu` 尚无 UDMA 单边异步 GET 的 PR。

[![动态 EPLB 权重搬运对比：HCCL 批量 P2P 与 950DT UDMA 单边 GET](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)

*图 11　常规 HCCL 批量 P2P 依赖双边配对；DeepInfer 用紧凑描述符表驱动单个 AscendC 核发起多 QP 单边 UDMA GET，并在独立 `_remote_stream` 上与本地拷贝重叠。*

DeepInfer 在 [udma_copy.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L52-L224)、[udma_copy.asc](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc#L18-L56) 和 [shuffle_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L94-L220) 写了一套约 500 行的独立传输实现（完整源码逐行拆解见同目录 [Ascend 950DT UDMA 动态 EPLB 全链路源码剖析](deepinfer-ascend-950dt-udma-eplb-source-analysis.md)）。按 EP 通信组规模自适应切分 QP：EP ≤8 卡（如 Prefill EP8）开 **4 个 direct MESH QP** 分落 `NET_LAYER_0/1`，EP >8 卡（如 EP16 / EP64）切 **1 个 CLOS QP** 按对端并行。Host 侧按 `src_rank` 分组并按字节降序打成连续 SoA 描述符表，设备侧起单个 AscendC 核，每个 block 独占一条 `(peer, qp)`，扣掉本机 `local_heap` 基址再加上对端注册基址 `remote_heap` 后发起单边 `aclshmemi_udma_read`：

```cpp
// deepinfer/csrc/eplb/asc/udma_copy.asc L42-L55 (节选)
auto udma_info = aclshmemi_udma_qp_info_fetch();
auto remote_mem = aclshmemi_udma_get_mem_info(udma_info, peer, qp_idx);
const uint64_t local_heap = reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base);
const uint64_t remote_heap = remote_mem->addr;

for (uint32_t copy_index = start + qp_idx; copy_index < end; copy_index += slice_count) {
    const uint64_t row_bytes = size_table[copy_index];
    const uint64_t offset = static_cast<uint64_t>(src_table[copy_index]) - local_heap;
    __gm__ uint8_t *dst = reinterpret_cast<__gm__ uint8_t *>(dst_table[copy_index]);
    __gm__ uint8_t *src = reinterpret_cast<__gm__ uint8_t *>(remote_heap + offset);
    aclshmemi_udma_read<uint8_t, ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>(dst, src, peer, qp_idx, row_bytes);
}
aclshmemx_udma_qp_quiet(peer, qp_idx);
```

Python 侧 [NpuUdmaShuffleOps.remote_read()](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L191-L220) 将远端 GET 放到独立的 `_remote_stream`，与本卡本地拷贝并行重叠。这套传输后端嵌进 SGLang `hardware_backend/npu/eplb.py` 后，可与 `#53290`、`#45282` 以及 [物理存储直接搬运重构](ascend-eplb-physical-storage-migration.md) 直接叠加。前置条件是按 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L23-L25) 编译开启 `ACLSHMEM_UDMA_SUPPORT=ON` 和多链路支持的 `cann_shmem`，并保证专家权重连续存储且预留 2MB 对齐的单层镜像空间。

### 5.2 aarch64 主机配置：Pinned 映射、NUMA 与 ACL IPC

950DT 在主机侧依赖三项基础机制：Pinned 锁页内存映射（允许 NPU 核跨总线直读主机内存）、NUMA 绑核（把 worker 进程和内存锁在对应 NPU 的本地 CPU 节点上）以及多进程显存共享的 ACL IPC。

SGLang 主线已有其中两块：2026-11-28 合入的 [`#53731`](https://github.com/sgl-project/sglang/pull/53731) 实现了基于 `npu-smi info -t topo` 的进程级 P-core 绑核（`SGLANG_NPU_AFFINITY_PCORES_PER_PROC`）；[`mem_cache/pool_host/npu_host_memory.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/mem_cache/pool_host/npu_host_memory.py#L14-L62) 和 [`ple.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/ple.py#L82) 也接入了 `aclrtHostRegister(ACL_HOST_REGISTER_MAPPED)`。

从 DeepInfer 只需补齐三处 950DT 专属细节，总工作量约 2–3 天：

1. 在导入 `torch_npu` 前往 `PYTORCH_NPU_ALLOC_CONF` 注入 `pinned_mem_register:True`，并断言拦截冲突项 `pin_memory_expandable_segments:True`（[platform.py L107-L116](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L107-L116)），同时把现有的 `aclrtHostRegisterV2` 扩展到采样和 SO bitmask 缓冲。
2. 950DT 拓扑解析参照 [deep_cluster/hardware/ascend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/hardware/ascend.py#L65-L176) 补上 `/sys/class/ubcore/udma*` 直读和 `MPOL_BIND` 内存绑定；同时参考 [`DeepInfer PR #129`](https://github.com/deepseek-ai/DeepInfer/pull/129) 的容器回退方案，当 `npu-smi info -t topo` 和 `ubcore` 同时不可用时，改由 `npu-smi info -m` 加 `info -t board` 读取 PCI sysfs `numa_node`，避免容器内直接报错。
3. 多进程共享显存时补齐 [asc_utils.cpp L32-L72](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L32-L72) 的 2MB 地址与长度对齐校验，以及 `DISABLE_PID_VALIDATION` / `ENABLE_PEER_ACCESS` 标志，避开 `507899` 报错。

### 5.3 TileLang-Ascend 与批不变推理收尾

在非 GEMM 算子开发上，`sgl-kernel-npu` 已经开始引入 Python 算子 DSL **TileLang-Ascend**：[`sgl-kernel-npu #1134`](https://github.com/sgl-project/sgl-kernel-npu/pull/1134) 为 `arch35` 引入了 Hyper-Connection、QSA 和 RMSNorm 后端，[`#1032`](https://github.com/sgl-project/sgl-kernel-npu/pull/1032) 在建 A5 TileLang CI runner，[`#1094–#1107`](https://github.com/sgl-project/sgl-kernel-npu/pull/1107) 在补 950 C8 CopySFA、Quant Lightning Indexer 和稀疏 KV offload 核。后续顺着 `#1134` 把 DeepInfer [asc/kv_quant.py L34-L105](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py#L34-L105) 里的免除法 8 项寄存器查表（LUT）量化迁入即可（33 个 Ascend TileLang 生产算子的全景拆解见同目录 [DeepInfer Ascend 950DT TileLang 算子剖析](deepinfer-ascend-950dt-tilelang-ops-source-analysis.md)）。

**批不变推理（Batch-Invariant Inference）**要求同一条请求无论拼在什么 batch 里算，浮点输出完全一致（数学根因见本站 [换个 batch 为什么答案会变](same-prompt-different-batch-numerics.md)）。SGLang 主线 [`hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L1-L114) 已接入 `sgl_kernel_npu.operators.batch_invariant` 的核心矩阵、归约和注意力算子，在途 PR [`#50295`](https://github.com/sgl-project/sglang/pull/50295) 与 [`#54335`](https://github.com/sgl-project/sglang/pull/54335) 正在补 RL 确定性测试和 V4 decoder tail 路径。剩下的工作量仅 2–3 天：参照 DeepInfer [asc/fused_sample.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L22-L178) 补齐固定词表分块归约与无状态确定性采样，并在开启确定性模式时按需关闭会改变累加序的融合核（DeepInfer 开启后会关闭 `v41f_*` 融合）。

## 六、移植优先级、Engram 卸载与落地避坑

### 6.1 10 项移植点优先级汇总

扣除 `sglang@c92a64a1` 已合入代码与在途 PR 后，10 项移植点的剩余工作量和优先级如下：

[![扣除 SGLang 主线与在途 PR 后的 950DT 移植优先级矩阵](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)

*图 12　扣除 SGLang 主线已合入与在途进展后，10 项移植点及社区在途 Engram Host Offload 方案的四象限分布。*

| 排名 | 梯队 | 移植点 | SGLang `c92a64a1` 与在途状态 | 950DT 剩余工作量与收益依据 |
| :---: | :---: | :--- | :--- | :--- |
| 1 | P0 | MegaMoE 零拷贝契约 + 950 融合大核 | 主线已合 `#53057 / #49341`；GPU 有 `#46163 / #46056 [open]`；950 侧有 `#48923 / #53385 [open]`，但 `mega_moe.py` 仍走 `_prepare_inputs()` | 中高（分步落地）；回收实测 **0.89 ms/步** 整理开销，并对接 `FlashMLA` 注意力融合 |
| 2 | P0 | 950DT 解锁 YOCO Decoder & Encoder SWA 有界重放 | 主线**已有** `deepseek_v4_replay_tail.py`，但 `deepseek_v4_hook.py` 拦截了 NPU；`#54431 / #43009 / #51749 / #46920 [open]` 在途 | 中（复用骨架）；DeepSeek 实测总 Prefill 算力省近半，直接缓解 1.24:1 失衡 |
| 3 | P0/P1 | EPLB 搬运换底：ACLSHMEM + UDMA 单边异步 GET | `npu/eplb.py` 仍走 `batch_isend_irecv`，**尚无 UDMA PR**；控制面有 `#53290 / #45282 [open]`，LPLB 已合 `#50975` | 中；替换实测耗时 **1,557.84 ms** 的 480 次 HCCL P2P，稳住 `moe_lb` 1.05–1.09 |
| 4 | P0 | 窗口 / 主 KV 切 FP4（288 B/tok）与 `FlashMLA` 对接 | SGLang A5 窗口/非压缩主池走 `V41_SWA_FP8`（544 B/tok），压缩池已走 `V41_CMP_FP4`（320 B/tok） | 中高（依赖 `FlashMLA` FP4 或等价 CANN 核）；非压缩主池可减 **47%** 带宽与显存，压缩池可再省 **10%** scale 开销 |
| 5 | P1 | TargetSampling + SO Bitmask + DFlash 全入共享池 ACLGraph | `DsparkSamplingAcceptGraph` 硬编码 `is_cuda()` 且不接 top-k/top-p/SO；已有 `#53224 / #53002 / #53709 / #53778 / #53401 [open]` | 中（推合在途 PR + 补全采样入图）；压缩 23 ms 步长内 aarch64 后半段发射与掩码拷贝开销 |
| 6 | P1 | aarch64 主机配置补齐（`pinned_mem_register`、`ubcore`、`ACL IPC`） | 已合 `#53731`（`npu-smi` 绑核），HiCache 已有 `aclrtHostRegister(MAPPED)` | 极低（2–3 天）；补 `pinned_mem_register:True` 校验、`MPOL_BIND` / PCI 兜底与 IPC 2MB 对齐 |
| 7 | P1 | `DynamicChunkSizer` 从 PP 扩到 DP 组 + Prefill 末块直连 | 主线已有面向 PP 的二次模型 `DynamicChunkSizer`，缺 DP 组 `AllReduce MIN` | 低（3–5 天）；缓解混合前缀长度下 DP 组快卡等慢卡的同步尾延迟 |
| 8 | P2 | 解禁 PD 变长投机校验 + 在线斜率与 ZOS 设备重算 | 主线已有 `dspark_planner.py` `compact` 骨架，但 `deepseek_v4_hook.py` L412 锁死 PD 为 `STATIC` | 中；DeepSeek Open-PerfectBlend 实测并发 60 **+5.4%**、96 **+11.0%** |
| 9 | P2 | TileLang-Ascend 950 算子链 + 寄存器 LUT 量化 | **`sgl-kernel-npu #1134 [open]`** 与 `#1032` 已引入 TileLang-Ascend `arch35` | 中（含 AOT/JIT 缓存）；降低非 GEMM 维护成本，需提前规避 20+ 分钟冷编译 |
| 10 | P2 | 950DT 批不变与确定性采样收尾 | 主线**已有** `npu_batch_invariant_ops.py`，`#50295 / #54335 [open]` 补测试与边界 | 极低（2–3 天）；仅补采样侧固定分块归约与无状态确定性 PRNG 对齐 |

### 6.2 SGLang 在途的 Engram 主机内存卸载

**Engram** 是 DeepSeek-V4.1 的大容量静态查表嵌入表，每步仅按当前 token ID 查表取极少几行。整表常驻 HBM 会直接挤压 KV Cache 空间，搬到主机 DRAM 按需查表即可腾出 HBM 承接更高并发。

[![Ascend 950DT Engram 常驻 HBM 对比卸载到主机内存（Host Offload）](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/11-engram-hbm-vs-host-offload.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/11-engram-hbm-vs-host-offload.svg)

*图 13　DeepInfer 目前在 NPU 上把 Engram 常驻 HBM；SGLang 正在通过 Mapped Host UVA 和 MemFabric 两条路线将其卸载到主机内存。*

DeepInfer 在 Ascend 950DT 上目前把 Engram 写死为全驻 HBM（[environ.py L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155)），没有 NPU 侧 CPU Offload。SGLang 的 [`layers/engram.py` L738-L782](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/layers/engram.py#L738-L782) 中 `_HostTable` 也还停在 CUDA 专用的 `cudaHostRegister`，不过社区对 Ascend 950 已在并行推进两条卸载路线：

- 走 Mapped Host UVA 的 [`sgl-kernel-npu #1138`](https://github.com/sgl-kernel-npu/pull/1138) 新增 `mapped_engram_gather`，支持按 `int64` mapped-host 基址查表并覆盖 `E4M3FN` / `INT8` 载荷加 packed E8M0 scale；配套 [`sglang #52582`](https://github.com/sgl-project/sglang/pull/52582)（draft）加入 `hardware_backend/npu/dsv4/engram_host_uva.py`。
- 走 MemFabric Offload 的 [`sglang #52723`](https://github.com/sgl-project/sglang/pull/52723) 通过 `acc_offload` 池卸载 A3 / A5 上的 DSV4.1 Engram 词表。

周边算子同时还有 [`#53837`](https://github.com/sgl-project/sglang/pull/53837)（950 融合 Engram gate）和 [`#53702`](https://github.com/sgl-project/sglang/pull/53702)（消除 E8M0 `int64` LeftShift，原理见本站 [Engram 乘法替代左移拆解](engram-e8m0-int64-leftshift-ascend-950.md)）。这批 PR 合入后，SGLang 可以比 DeepInfer 更早在 950DT 上释放这部分常驻 HBM（mHC 与 Engram 两条主线的完整推理落地拆解见同目录 [mHC 与 Engram 推理侧落地源码剖析](deepinfer-mhc-and-engram-inference-source-analysis.md)）。

### 6.3 950DT 真机复现与移植的四个坑点

如果要在 950DT 真机上拉起 DeepInfer 核对基线或迁入算子，以下四类已记录的工程问题需要提前规避：

1. `bisheng` 与 GCC 12 `stl_pair.h` 编译冲突：[`DeepInfer Discussion #308`](https://github.com/deepseek-ai/DeepInfer/discussions/308) 记录了 8×Ascend 950DT（`dav-3510`、openEuler aarch64、CANN 9.2.1、`bisheng` clang 15.0.5）下即使把 GCC 13.4 放在 `PATH` 最前，编译 `DeepSelect/kernel.asc`（`-std=c++20 --npu-arch=dav-3510`）仍会报错。因为 `bisheng` 基于 Clang，找 `libstdc++` 头文件时不看 `PATH` 而是扫描 `/usr/include/c++/12`，需要显式传 `--gcc-toolchain` 或替换系统 libstdc++。另外 [`DeepInfer PR #372`](https://github.com/deepseek-ai/DeepInfer/pull/372) 指出 `.asc` 增量编译缓存会漏扫 Make 转义头文件，改头文件后若行为异常应手动清缓存。
2. TileLang 首次冷编译超过 20 分钟：[examples/README.md L28](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L28) 注明 Ascend 首次运行编译模型和图像算子可能超 20 分钟（回归测试超时设到 60 分钟，NVIDIA 为 10 分钟）。SGLang 引入 TileLang-Ascend 后，线上镜像需提前打入 AOT 产物或持久化 JIT 缓存。
3. Profiler 残留降速与 LB 刷盘抖动：[examples/README.md L79-L86](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L79-L86) 记录 `PROFILE=1` 退出后设备仍残留 **7%–11% 降速**（`bsz=1` 实测），trace 内部单步耗时虚高近 **50%**，测纯吞吐须在挂 Profiler 之前完成；MoE LB 统计刷盘（`EP all_gather`）会带来十几毫秒抖动，测稳态 SPS 时需剔除撞上 flush 的采样窗。
4. 不要把 Ascend 950 的 BF16 Cube 峰值写死为 432 TFLOP/s：[`DeepInfer PR #170`](https://github.com/deepseek-ai/DeepInfer/pull/170) 核对 CANN `data/platform_config` 发现子型号差异明显：`Ascend950PR_9589 / 958b` 与 `Ascend950DT_9581..9588` 为 32 核 @ 1650 MHz（432 TFLOP/s），`Ascend950DT_9571` 为 28 核 @ 1650 MHz（**378 TFLOP/s**，硬编码高估 14%），`Ascend950PR_9599` 为 36 核 @ 1800 MHz（**530 TFLOP/s**，硬编码低估 18%），Roofline 和代价模型应从 CANN 动态读取。

### 6.4 不建议移植的两部分代码

**离线 `LLMEngine` 与 C++ `Scheduler` 外壳不要搬。** DeepInfer 开源版不含在线 API、前缀树缓存和完整 PD 编排，而且 [`DeepInfer Discussion #224`](https://github.com/deepseek-ai/DeepInfer/discussions/224) 实测显示纯 EP 在低并发下受制于 7 ms/步的下限。SGLang 的 RadixAttention、Overlap Scheduler、PD 分离、TP/EP 组合、HiCache / Mooncake 以及 `#53290` / `#45282` 的动态 EPLB 控制面更完整，只抽取 950DT 底层原语嵌进 SGLang 即可。

**[patch_imports.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/npu_ops/patch_imports.py#L96-L142) 的 `builtins.__import__` 全局劫持与 `transfer_to_npu` 重定向不要搬。** 单模型引擎用 import hook 把 `torch.cuda` 映射成 `torch.npu` 能省初期迁移代码，但在支持数十种模型和多后端的 SGLang 里会大幅抬高排障成本。所有 950DT 逻辑应继续放在 SGLang 显式的 `hardware_backend/npu`、`AttentionBackend`、`FusedMoE` 和 `EPLB` 分发入口下。

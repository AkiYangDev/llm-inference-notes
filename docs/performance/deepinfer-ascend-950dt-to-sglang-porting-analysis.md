# DeepInfer 的 Ascend 950DT 源码拆解：对照 SGLang 最新主线与在途 PR，哪些优化还值得迁？

11 月 28 日，DeepSeek 在 DeepInfer 仓库里合入了一轮面向 Ascend 950DT 的优化，涵盖 UDMA 专家权重重排、融合注意力、Mega-MHC、FP4 主 KV 量化和采样校验入图。三天后（12 月 1 日），官方公开了 DeepSeek-V4.1-Flash 在 `950DT-PC16 UBL128` 与 NVIDIA SM100 上的线上运行数据（[推理部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L17) 中“某竞品”即 SM100，单集群日吞吐 155 万亿 token）。

对比 DeepInfer 这批 950DT 实现与 SGLang 主线、在途 PR 的现状：目前 SGLang 尚无在途方案的主要是 EPLB 走 ACLSHMEM + UDMA 的单边异步搬运；YOCO SWA 有界重放和二次代价动态 Chunk 主线已有骨架，950DT 主要是被 `deepseek_v4_hook.py` 的平台门禁挡住了；MegaMoE 零拷贝、DSpark 采样入图、FlashMLA FP4/FP8 主 KV 对齐和 TileLang-Ascend 也各有上游工作在推进，更适合协作合入后补齐剩余部分。

下文源码与 PR 状态固定在 2026-12-02 的三个提交：`deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`、`sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047` 和 `sgl-project/sgl-kernel-npu@2308203e716b151cdee449ddca4aef9f56851fd5`。

## 一、先读懂线上数据：为什么 950DT 是 1.24:1 配比和 53.7 并发

### 1.1 硬件规格、1.24:1 配比与闲时收入核算

大模型推理通常拆成两个阶段单独配卡（PD 分离）：**Prefill（首字阶段）** 一口气读完用户输入的整段提示词，算出第一个输出字，决定首字等待时间（TTFT）；**Decode（生成阶段）** 每次生成一个新字，决定用户看到文字往外冒的速度（单用户速度）。因为 DeepSeek-V4.1-Flash 是混合专家模型（MoE，总计 384 个路由专家），线上会把这些专家拆散到 64 或 128 张卡上，每张卡只存一小部分权重，这叫 **大专家并行（Wide-EP64/128）**。

两套对照硬件的形态如下：`950DT-PC16 UBL128` 指单机插 16 张 Ascend 950DT，多台机器通过 Unified Bus（灵衢高速总线）连成 128 卡高速互联域；`SM100` 是 NVIDIA Blackwell 数据中心架构（B200 芯片，HGX B200 与 GB200 NVL72 都属于 SM100）。结合 [README.md L94](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L94) 和 [Q&A L11](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L11) 的拓扑描述，Decode 端要求 64 卡在同一个 NVLink 互联域内，对应的是 **GB200 NVL72 超节点**；Prefill 端用常规 8 卡机器（按 4 卡拆两组 EP4），对应 **HGX B200**（或 GB200 节点）。

下面是 2026-12-01 16:00–18:00 观测窗口的公开数据原图。

[![DeepSeek-V4.1-Flash 2026-12-01 实际线上运行数据原图](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/v41-flash-online-metrics-20261201.jpg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/v41-flash-online-metrics-20261201.jpg)

*图 1　DeepSeek-V4.1-Flash 线上数据原表（2026-12-01 16:00–18:00），对照平台为 950DT-PC16 UBL128 与 SM100（B200 / GB200 NVL72）。*

按原表数据折算比值，再补出单 token 间隔和稳态单卡并发数（单卡总吞吐 ÷ 单用户速度）：

| 指标 | 950DT-PC16 UBL128 | SM100（B200 / GB200） | 950DT / SM100 | 推导出的运行特征 |
| --- | ---: | ---: | ---: | --- |
| Prefill 非命中满载吞吐 | 26.03K tps/卡 | 77.74K tps/卡 | 33.48% | 纯算力差距最大，约为 SM100 的 1/3 |
| Prefill 含命中满载吞吐 | 929.6K tps/卡 | 2.776M tps/卡 | 33.49% | 97.20% 命中率把有效吞吐放大了 35.7 倍 |
| TTFT P50 / P90 | 277 ms / 459 ms | 205 ms / 380 ms | 慢 72 / 79 ms | 平均输入 98.44K，实际非命中约 2.76K tokens |
| Decode 单卡吞吐 | 7.409K tps/卡 | 17.84K tps/卡 | 41.53% | 相对效率比 Prefill 高出约 8 个百分点 |
| Decode 单用户输出速度 | 137.9 tps | 238.9 tps | 57.72% | 单 token 平均间隔 7.25 ms（SM100 为 4.19 ms） |
| 反推稳态单卡并发请求数 | 约 53.7 req/卡 | 约 74.7 req/卡 | 71.9% | 单卡吞吐除以单用户速度，950DT 少 28% |
| P:D 卡数配比 | 1.24 : 1 | 1 : 1 | — | 41.53% ÷ 33.48% = 1.2404 |

[![从线上数据倒推 950DT 的四条瓶颈与 1.24:1 配比来源](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/01-online-metrics-breakdown.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/01-online-metrics-breakdown.svg)

*图 2　以 SM100 为 100% 基准的 950DT 相对比例，以及闲时单卡创收的交叉验算。*

950DT 的 Prefill 吞吐是 SM100 的 33.48%，Decode 吞吐是 41.53%，两数相除正好得到 **1.24:1**：

\[
\frac{41.53\%}{33.48\%} \approx 1.2404
\]

为了不让 Prefill 卡拖慢 Decode 卡的供给，950DT 集群必须多配 24% 的 Prefill 卡。把原图底部的闲时定价（命中 0.02 元/M、未命中 1 元/M、输出 4 元/M，Prefill 按 80% 负载计）代进去验算，账面完全对得上：

- 950DT 单张 Prefill 卡每小时处理非命中 token 约 74.97M（收 74.97 元），加上命中 token 约 2,602.3M（收 52.05 元），合计 **127.0 元/卡·时**。
- 单张 Decode 卡每小时产出 26.67M token，收 **106.7 元/卡·时**。
- 按 1.24:1 加权平均正好是 **117.9 元/卡·时**，按 6.7 汇率折算就是表里的 **17.6 美元**（SM100 同口径算出 P 卡 379.3 元/时、D 卡 256.9 元/时，1:1 平均正好 318.1 元/时，即 47.5 美元）。

在这套定价下，950DT 单张 Prefill 卡的创收高于 Decode 卡。能省掉 Prefill 计算量的优化（如 YOCO SWA 有界重放），既压低首字时延，又能把 P:D 配比往 1:1 拉回。

### 1.2 为什么 Prefill 吞吐差 3 倍，首字时延只慢 72 ms

线上请求的平均输入长达 98.44K tokens（差不多是一本短篇小说的字数），但如果每次都从头重算会慢得无法接受。DeepSeek 在 3FS 分布式存储上堆了约 100 PiB 的 SSD 做持久化前缀缓存（[Q&A L187-L211](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L187-L211) 披露：Agent 流量保留 72 小时刚好跨过周末，Chatbot 流量保留 7 天；如果把 Chatbot 压到 3 天会损失 0.5%–1% 命中率），让平均输入缓存命中率达到 **97.20%**。

算下来，单条请求真正要现场计算的未命中后缀平均只有约 2.76K tokens：

\[
98{,}440 \times (1 - 0.9720) \approx 2{,}756\text{ tokens}
\]

再叠加 DeepSeek-V4.1-Flash 的 YOCO 解码器有界重放只算末尾 140 个 token，纯计算时间被压到百毫秒级。计算时间变短之后，TTFT 里剩下的非计算开销就更显眼，主要是历史 KV 访存与加载重叠，以及 DP 组内长短前缀混跑引起的同步等待。

### 1.3 看懂 128K Pareto 曲线：为什么并发停在 54 左右

评估 Decode 性能最直观的工具是 **Pareto 曲线**：横轴是单用户输出速度（越往右越快，体验越流畅），纵轴是单卡总吞吐（越往上越省卡）。并发请求越多，单卡总吞吐通常越高，但每条请求分到的算力和带宽变少，单用户速度会往下掉。曲线明显折弯、再加并发吞吐也涨不动的位置，就是合理的线上工作点。

把 DeepInfer 仓库 `doc/images/` 里公开的四张 128K 上下文离线 Pareto 基准图（[prefill_pareto_ascend.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/prefill_pareto_ascend.png)、[decode_pareto_ascend.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/decode_pareto_ascend.png) 及对应的 SM100 曲线）画在同一坐标系里，就能直接看清 53.7 并发为什么停在这个位置。

[![Ascend 950 与 SM100（GB200 NVL72）128K Decode Pareto 曲线对比](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/08-pareto-knee-950dt-vs-sm100.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/08-pareto-knee-950dt-vs-sm100.svg)

*图 3　Ascend 950 与 SM100（GB200 NVL72）在 128K 上下文、EP64DP64 下的 Decode Pareto 曲线对比，橙点为 950DT 线上实测工作点。*

下表为从四张官方 1350×930 Pareto 图按像素坐标读出的对照数据（误差在坐标轴量程 ±1% 内；Prefill 为 131,072 上下文、384+32 专家、Decoder Bounded Replay 140 tokens；Decode 为 EP64DP64、384+64 专家、`nextn=3` 固定 75% 接受率即 `τ=3.25`）：

| 阶段与档位 | Ascend 950（官方离线曲线读数） | SM100（官方离线曲线读数） | 交叉对照结论 |
| :--- | :--- | :--- | :--- |
| Prefill `chunk=8,192`（Ascend EP8 / SM100 EP4） | ~275 ms/步，~29.8K tps/卡 | ~104 ms/步，~79.2K tps/卡 | 950 用 EP8 跑 Prefill（SM100 用 EP4），32K chunk 峰值约 31.7K |
| Prefill `chunk=32,768` 峰值对比线上 | 离线峰值 ~31.7K vs 线上 26.03K（**82%**） | 离线峰值 ~87.9K vs 线上 77.74K（**88%**） | 印证 [Q&A L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L155) “线上均衡做到离线基准约 80%”的说法 |
| Decode `bsz=8` req/卡 | ~332 tps/人，~2.65K tps/卡 | ~352 tps/人，~2.80K tps/卡 | **低并发时 950DT 单用户速度达到 SM100 的 94%**，步长都在 9–10 ms |
| Decode `bsz=32` req/卡 | ~213 tps/人，~6.79K tps/卡 | ~327 tps/人，~10.42K tps/卡 | 950DT 开始明显掉速，SM100 几乎还在平顶区 |
| Decode `bsz=64` req/卡 | **~131 tps/人，~8.38K tps/卡** | ~282 tps/人，~18.00K tps/卡 | 950DT 线上工作点（53.7 并发、137.9 tps、7.41K）正好卡在这里 |
| Decode `bsz=128` req/卡 | ~71.5 tps/人，~9.13K tps/卡 | ~186.7 tps/人，~23.84K tps/卡 | 950DT 并发翻倍只换来 +8.9% 吞吐，单用户速度却掉去近一半 |

从图 3 可以看出两个关键点。第一，SM100 从 8 并发拉到 64 并发，单用户速度只掉了 20%（352 → 282 tps），吞吐线性涨了 6.4 倍；950DT 从 8 并发拉到 64 并发，单用户速度就掉了 61%（332 → 131 tps），再推到 128 并发，吞吐只多 8.9%，单用户速度却跌破 75 tps。加上 DeepInfer 在 Ascend NPU 上还没做 Engram 词表的 CPU Offload，所有 Engram 参数只能常驻 HBM（见 [Q&A L81-L88](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L81-L88) 和 [environ.py L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155)），线上稳态并发卡在 54 左右，既是 950DT 自身曲线过早进入平台期，也有显存占用的限制。

第二，单用户 137.9 tps 折合每输出 1 个 token 只花 7.25 ms。开启投机解码（DSpark）后，平均每跑一步大约能一次产出 3.2 个 token，换算下来一整步（主模型前向验证 + 采样与拒绝判定 + 草稿模型生成）留给系统的时间只有约 **23 ms**。Ascend 950DT 搭配的是 aarch64 主机，单核主频与发射能力弱于高端 x86。如果输出层的采样、结构化输出掩码或草稿模型留在逐算子下发的 Eager 模式，几十个小算子的主机调度和同步很容易吃掉几毫秒，直接拖慢出字速度。

## 二、划清范围：DeepInfer 开源了什么，SGLang 已经做到哪一步

### 2.1 DeepInfer 的开源边界与社区动态

[![DeepInfer Ascend 950DT 四层架构全景与开源边界](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)

*图 4　DeepInfer 950DT 四层结构与开源边界。虚线框为 DeepSeek 内部未开源的线上集群层，实线框为仓库内已开源的单实例与超节点引擎。*

DeepInfer 开源的是离线 / 单实例推理引擎本体（Apache-2.0，环境要求 Python 3.12 + torch-npu 2.13 + CANN 9.3）。底层算子与通信库由 [build_vendor.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_vendor.sh#L13-L17) 和 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L18-L25) 编译拉起，Ascend 侧接入 `DeepSelect`、`FlashMLA`、`DeepEP-Ascend`、`DeepGEMM-Ascend`，以及开启 `ACLSHMEM_UDMA_SUPPORT=ON` 和多链路支持的 `cann_shmem`。框架层在 `tilelang_ops/asc/` 下维护了 34 个 950DT TileLang 算子，配套 UDMA 专家重排、`pinned_mem_register:True` 映射和三图共享池捕获。

开源版与 DeepSeek 内部版的差异在 [Q&A L287-L292](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L287-L292) 有说明：开源 `FlashMLA` 少了一处手写 SASS 优化，Decode 内核慢 5%–10%，端到端差距在 5% 以内；草稿模型内部版略新，性能差别不大。未开源的是 3FS 分布式缓存、E/P/D 线上编排以及集群级 DP 均衡器。

DeepInfer 仓库目前有 2.7 万多 Star、300 多个 PR（关闭了 Issues，技术讨论都在 Discussions）。社区活跃 PR 集中在给它补在线服务、PD 传输和老卡兼容：例如 OpenAI 兼容服务 [`DeepInfer #147`](https://github.com/deepseek-ai/DeepInfer/pull/147)、基于 Mooncake Transfer Engine 的 PD 分离传输 [`DeepInfer #214`](https://github.com/deepseek-ai/DeepInfer/pull/214)、HBM 前缀缓存 [`DeepInfer #155`](https://github.com/deepseek-ai/DeepInfer/pull/155)、重排时保留本地常驻专家以减少搬运的 [`DeepInfer #355`](https://github.com/deepseek-ai/DeepInfer/pull/355)（`DEEPINFER_EPLB_MINIMIZE_SHUFFLE=1`），以及社区自行维护的 Ascend 910C（[`#46`](https://github.com/deepseek-ai/DeepInfer/pull/46)、[`#267`](https://github.com/deepseek-ai/DeepInfer/pull/267)）和 910B（[`#152`](https://github.com/deepseek-ai/DeepInfer/pull/152)、[`#288`](https://github.com/deepseek-ai/DeepInfer/pull/288)）实验性适配。这些能力 SGLang 原本就有，而且 SGLang 从 910B、910C 到 950 共用同一套后端架构。

另一个有参考价值的数据来自 [`DeepInfer Discussion #224`](https://github.com/deepseek-ai/DeepInfer/discussions/224) 的 8×B200 实测（AgentX trace、MTP=5、接受长 3.51）。高并发（`c=128 / 256`）下，DeepInfer 吞吐做到 vLLM / SGLang 的 1.02×，交互速度做到 1.15×–1.45×；并发降到 `c ≤ 16` 后，DeepInfer 因为只有 EP 没有 TP（张量并行）路径，被 MoE 约 **7 ms/步** 的下限卡住，单用户速度（391 → 327 tps）只有 SGLang / vLLM TP4（665 → 505 tps）的 **0.6 倍**。因此没必要拿 DeepInfer 的离线引擎替换 SGLang，更合理的做法是把 DeepInfer 在 950DT 上验证过的底层实现按模块抽进 SGLang。

### 2.2 对照 SGLang 主线与在途 PR 的现状总览

对照 `sgl-project/sglang@c92a64a1`、`sgl-project/sgl-kernel-npu@2308203e` 的主线代码与在途 PR，各项优化的现状分为四类：

| SGLang 现状 | 对应项目与关键提交 / PR | 后续处理方式 |
| :--- | :--- | :--- |
| 尚无在途方案 | EPLB 传输层 ACLSHMEM + UDMA 单边异步 GET | 无上游冲突，可直接开发 |
| 主线已有 GPU / 通用骨架，950DT 未打通或被门禁挡住 | MegaMoE 零拷贝 `mHC / Gate → sym_buffer` 契约、YOCO Decoder 与 Encoder SWA 有界重放、DSpark 变长验证解禁 PD 分离、`DynamicChunkSizer` 从 PP 扩到 DP 组 | 复用主线骨架，补 NPU 适配并解开平台门禁 |
| 已有在途 PR 推进或待算子对接 | 主 KV 切 FP4（288 B/tok）与 `FlashMLA` 对接、DSpark accept 与采样入图（`#53224`、`#53002`、`#53709`、`#53778`、`#53401`）、TileLang-Ascend `arch35` 后端（`sgl-kernel-npu #1134`）、Ascend Engram Host Offload（`sgl-kernel-npu #1138`、`sglang #52582`、`#52723`） | 协同推进合入，再补齐剩余细节 |
| 主线已基本齐平，仅剩局部收尾 | NPU 进程级绑核（`#53731` 已合入）、Host 侧 `aclrtHostRegister(MAPPED)`（`npu_host_memory.py` 已在主线）、NPU 批不变算子库（`npu_batch_invariant_ops.py` 已在主线，`#50295` / `#54335` 补测试与边界） | 做 2–3 天局部加固即可，不重复实现 |

## 三、Decode 阶段优化：怎么把每步压进 23 ms

按线上 54 并发、DSpark `nextn=5`（每条请求送进主模型验证最多 6 个位置）算，主模型一轮大约消化 200–324 行输入，单步预算约 23 ms。这一步依次穿过专家层、采样校验层和下轮验证规划，SGLang 与 DeepInfer 的差距主要在下面三处。

### 3.1 MegaMoE 零拷贝：省掉进专家层前 0.89 ms 的整理开销

先用大白话理解 MegaMoE 在省什么。MoE 层每步要做三件事：把 token 发给对应专家所在的卡（Dispatch）、各卡算专家矩阵乘（GMM）、再把结果发回原卡（Combine）。传统做法拆成几个独立算子，中间结果反复写回 HBM；**MegaMoE** 把通信和计算融成一个大算子，直接省掉中间读写。

但在本站此前的 [八卡 Ascend 950DT MegaMoE 实测](deepseek-v41-flash-megamoe-decode.md) 中，把主模型 Decode 专家后端换成 CANN `arch35` 的 MegaMoE（PR #50691）后，满载（C304，单卡 38 请求 / 190 行）下整批输出吞吐涨了 **6.02%**，把时间线拉细后却露出一笔额外开销：40 层专家本体省了 **2.65 ms**，进入 MegaMoE 前的输入整理却多花了 **0.89 ms**；并发降到每卡 1 条请求时，这笔固定整理费甚至让 MegaMoE 反比分段 MC2 更慢。

在当前的 [`hardware_backend/npu/moe/mega_moe.py` L292-L313](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L292-L313) 中，这笔开销仍在：每次调 `mega_moe(...)` 之前，仍要走一遍 `_prepare_inputs()`，把上游算好的激活 `x`、路由索引 `topk_ids` 和权重 `topk_weights` 重新补齐、拷进 MegaMoE 专用的对称缓冲区 `sym_buffer`。

相邻算子的进展各平台还不齐整：[`models/deepseek_v4_mhc.py` L787-L873](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_mhc.py#L787-L873) 中的 `mega_mhc` 目前只覆盖 AMD HIP（`flydsl_mega_mhc`）。NVIDIA GPU 侧已合入 `#46163`（Decode / Verify 阶段 MegaGate 直写），并有待合入 PR [`#46056`](https://github.com/sgl-project/sglang/pull/46056) 把大 batch eager prefill 的 mHC 输出直接写进 `sym_buffer`。Ascend 950 侧刚合入了 [`#53057`](https://github.com/sgl-project/sglang/pull/53057)（CANN V2 `MhcPreSinkhorn` pre-mix 融合）和 [`#49341`](https://github.com/sgl-project/sglang/pull/49341)（A2A 共享专家融合），另有 [`#48923`](https://github.com/sgl-project/sglang/pull/48923)（draft，A5 MXFP 专家接 MegaMoE）和 [`#53385`](https://github.com/sgl-project/sglang/pull/53385)（950 原生 MXFP8 SwiGLU / RMSNorm 融合）在途，**但还没把 mHC 和 Gate 的输出直接落进 `sym_buffer`**。

[![SGLang 现行 MegaMoE 输入整理路径与 DeepInfer 零拷贝契约对比](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)

*图 5　SGLang 950DT 现行 MegaMoE 仍需经过 `_prepare_inputs()` 整理；DeepInfer 把 `sym_buffer` 指针直接下沉到上游 `mega_mhc` 和 `bf16_mega_gate`，原地写完直接算。*

DeepInfer 的思路非常直接：既然 MegaMoE 一定要从 `sym_buffer` 读数据，干脆让上游算子**直接把结果写进 `sym_buffer` 的物理地址**，省掉中间搬运（[Q&A L283-L285](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L283-L285) 因此称超节点域内无论 EP 规模或 batch 大小 MegaMoE 都快于非融合路径）：

1. 在 [hc.py 的 `_mega_mhc()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L220-L291) 中，单个 `deep_gemm.mega_mhc` 算子融合了前层残差、本层混合、RMSNorm 和 MXFP8 量化，并且一核双出：BF16 输出 `y_bf16` 留给路由器门控，FP8 激活和 scale `(y_fp8, y_routed_sf)` 直接指向 [mlp.py 的 `fused_norm_cast_kwargs()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L280-L307) 提供的 `sym_buffer.x[:num_tokens]` 和 `sym_buffer.x_sf[:num_tokens]`。
2. 随后 [mlp.py 的 `mega_moe_forward()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L528-L561) 调用 `deep_gemm.bf16_mega_gate`，把 `out=(sym_buffer.topk_idx[:num_tokens], sym_buffer.topk_weights[:num_tokens])` 原地写进同一块对称缓冲。核内同时接收 `mask=input_metadata.valid_token_mask` 屏蔽图填充行，在同一核内完成逻辑到物理专家映射与 EPLB 逻辑计数。
3. 发起 `fp8_fp4_mega_moe`（950DT Decode 自动传 `low_latency=True`）前，只做两行指针断言，彻底省掉 `_prepare_inputs()`：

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

注意力侧的融合思路完全一致。[attention_backend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py#L49-L117) 接入 `FlashMLA` 的 `fused_norm_rope_attn_rope_cast`，直接吐出 per-32 量化的 `(fp8, sf)`；[attn.py 的 `_wv_and_o_proj()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L219-L240) 用 `deep_gemm.fp8_einsum` 直出 FP8 喂给 `out_proj`，省掉一次 BF16 写回和重量化；面向 950DT 的 V4.1-Flash 维度，[v41f_projections.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L29-L154) 还融合了 `v41f_qkv_lora` 和 `v41f_wv_o_proj`，Top-K 选块走原生 `deep_select.interface.topk`。

对 SGLang 950DT 来说，可以先将 GPU 侧 `#46163 / #46056` 的 `sym_buffer` 零拷贝契约平移到 Ascend 950（配合 `#48923` 与 `#53385`），直接拿回实测那 **0.89 ms/步** 并消除低并发倒挂，第二步再接 `fused_norm_rope_attn_rope_cast` 和 `fp8_einsum` 直出 FP8。写算子接口时有一个 950DT 专属排布别搞错：**Ascend 上 UE8M0 scale 按 `torch.int16` 打包每 2 个 scale，而 CUDA 按 `torch.int32` 打包每 4 个 scale**（见 [platform.py L158](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L158) 与 [hc.py L259-L260](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L259-L260)）。

### 3.2 采样、结构化输出与草稿全入图：减少 aarch64 主机下发气泡

普通 **Eager 模式**下，CPU 每执行一行算子代码就给 NPU 发一条启动命令，算子小且多时，aarch64 主机发不过来，NPU 算完一个就要干等下一个。**ACLGraph（设备图捕获）** 相当于提前把一整串算子录成一张静态执行图，推理时 CPU 只发一条“回放整张图”的命令，就能大幅消掉主机发射气泡。但只要后半段碰到没录进图里的动态操作（比如带 `top_p` / `top_k` 的采样或 JSON 格式约束），那一段就会退回 Eager 逐个下发。

SGLang 当前的 [`speculative/dspark_components/dspark_worker_v2.py` L498-L563](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L498-L563) 在 NPU 的 Decode 后半段入图上卡在两处限制：

- 平台判断限制：主线已经允许 NPU 开启 `DsparkVerifyEpilogue`（把 greedy 贪心采样接收折叠进主模型图），但 L550-L555 创建非贪心采样入图对象 `DsparkSamplingAcceptGraph` 时写死了 `and is_cuda()`，Ascend NPU 没有入口。
- 功能范围限制：哪怕在 CUDA 上，[`dspark_sampling_accept_graph.py` L24-L25](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_sampling_accept_graph.py#L24-L25) 也只接“全采样且**不含 top-k / top-p、logit 修正或 grammar 结构化输出**”的批次。请求只要带了 `top_p`、`top_k` 或 JSON schema 约束，采样和拒绝验证就会整段退回 Eager 模式。

社区围绕 NPU 后半段已有几个在途 PR：

- 校验与采样算子：[`#53224`](https://github.com/sgl-project/sglang/pull/53224) 在把 DSpark accept 折叠进 NPU graph；[`#53002`](https://github.com/sgl-project/sglang/pull/53002) 把 verify 阶段的 `top_p_renorm_prob` 与 `top_k_renorm_prob` 融成单核（原双排序在 910B `[216, 248320]` 上耗时 25.8 ms）；`sgl-kernel-npu` [`#1122`](https://github.com/sgl-project/sgl-kernel-npu/pull/1122) 消除了按 batch 重复编译采样核的开销。
- 草稿主干与同步清理：[`#53778`](https://github.com/sgl-project/sglang/pull/53778) 为 950 补齐在线 MXFP8 草稿主干、LM-head 共享以及 DFlash norm / SwiGLU 融合；[`#53709`](https://github.com/sgl-project/sglang/pull/53709) 在 950 静态 verify replay 中去掉了多余的 CPU 长度拷贝。
- 图输入异步刷新：[`#53401`](https://github.com/sgl-project/sglang/pull/53401) 给 `NPUCudaGraphBackend` 加了 2-slot 乒乓异步更新，减轻刷新输入对主机线程的阻塞。

这些 PR 合入后，对照图 6 的 DeepInfer 实现，SGLang 还缺一块能力：**把带 top-p / top-k 过滤、结构化输出（SO）bitmask 和拒绝采样的完整 `TargetSampling` 流程，和主模型、DFlash 草稿收进同一个 `graph_memory_pool`**。

[![Decode 全链路三图共享内存池捕获与 ZOS 异步重叠时间线](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)

*图 6　DeepInfer 让主模型、TargetSampling 与 DFlash 三套设备图共用一个 `graph_memory_pool` 顺序回放，并在图内直接读取 pinned CPU 上的结构化输出掩码。*

DeepInfer 把全采样和 SO 约束装进 ACLGraph 的实现要点有三处。[cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L140-L142)、[target_sampling_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L36-L106) 和 [dflash_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/dflash_cuda_graph_runner.py#L44-L75) 同流顺序回放并共用一个 `graph_memory_pool`，大块词表 `logits` 不在图间重复占 HBM；回放前用单个 TileLang 核 [asc/prepare_verification_input.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_verification_input.py#L17-L111) 一次写入行级采样参数和 padding，图内的 [asc/structure_output.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L17-L78) 通过 [MappedHostMemoryTensor](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py#L12-L50) 直接跨总线读取 pinned CPU 上的 xgrammar bitmask，省掉每步 H2D 拷贝和同步；[target_sampling_cuda_graph_runner.py L102-L105](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L102-L105) 刻意把 `self.replay_done.record()` 放在**图外**触发，避免等待静态图内事件导致 CPU 过早复写下一轮 bitmask 缓冲。

移植到 950DT 时还有两处平台差异需要提前绕开：ACLGraph 当前不支持 `keep_graph=True`（见 [cuda_graph_runner.py L125-L126](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L125-L126)），而且图内插桩计时器 [graph_timer_asc.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/graph_timer/graph_timer_asc.cpp#L7-L19) 在 NPU 上还是空桩。

### 3.3 变长投机验证：把算力留给高置信度草稿

投机解码（DSpark）是用一个小巧的草稿模型一口气往后猜 5 个词，再让大模型一次并行验收。**定长验证**是不管草稿靠谱不靠谱都验满 5 个，低置信度的草稿大概率会被打回，把大模型的验证算力耗在了无效位置上。**变长验证**则是让草稿模型顺便给每个草稿打一个置信度分，把握小的直接砍掉，把验证预算留给更有把握的请求。

DeepInfer 在 [Q&A L309-L316](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L309-L316) 公开了 Open-PerfectBlend（EP64/DP64）的实测对照，变长把每步平均验证草稿数压低约 30%，平均接受长度几乎不变，并发上去后净收益很明显：

| 单卡并发（seqs/rank） | 定长-5 平均验证长 | 变长平均验证长 | 定长-5 接受长 | 变长接受长 | 变长相对定长-5 吞吐收益 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 5.00 | 4.44 | 3.32 | 3.24 | -1.5% |
| 32 | 5.00 | 3.65 | 3.25 | 3.17 | +1.6% |
| 48 | 5.00 | 3.94 | 3.30 | 3.26 | +3.6% |
| 60 | 5.00 | 3.58 | 3.30 | 3.21 | **+5.4%** |
| 72 | 5.00 | 3.24 | 3.29 | 3.12 | **+6.7%** |
| 96 | 5.00 | 3.24 | 3.30 | 3.15 | **+11.0%** |

在 950DT 线上约 54 并发附近，这已经落在 +4%–5% 正收益区；并发推到 96 时能到 +11.0%。

SGLang 的 [`speculative/dspark_components/dspark_planner.py` L226-L520](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_planner.py#L226-L520) 已经实现了 `compact` 变长规划器、Overlap 预计算预算以及设备端 `RaggedVerifyLayout.from_verify_lens_device`（算法拆解见本站 [DSpark 自适应 Verify 拆解](../speculative-decoding/deepseek-v4-dspark-adaptive-verify-scheduler.md)）。真正卡住线上的是 [`arg_groups/deepseek_v4_hook.py` L411-L425](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L411-L425) 里的一条硬门禁：**PD 分离模式下的 DeepSeek-V4.1 DSpark 目前强制要求 `RaggedVerifyMode.STATIC`（定长验证）**。

解开 PD 门禁的同时，DeepInfer 在 [mtp_varlen.hpp L172-L334](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L172-L334) 和 [asc/schedule_mtp_varlen.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py#L17-L160) 里有三处实现值得吸纳进 `dspark_planner.py`：

- 开启异步调度（ZOS，让 CPU 提前安排下一步以隐藏调度耗时）后，CPU 规划第 `N` 步时，第 `N-1` 步的置信度还没传回主机。DeepInfer 用 `schedule_cnt / process_cnt` 错开两拍，CPU 只拿已回传的 **第 `N-2` 步置信度**定出全组统一总图档 `total_q`；每条请求具体验几行，推迟到 NPU 单核现场读显存里最新的 **第 `N-1` 步置信度**（做累积乘积、全局排序取 top-k 与 remap scatter），再经 mapped pinned buffer 回写 `seqlens_q_cpu`。
- 离线标定的 SPS 表在上下文长度变化后会失准，DeepInfer 用 `ForwardRuntimeEstimator` 在线维护 `(forward_ms - baseline_ms) / graph_size` 的双堆动态中位数，实时校准每档图耗时的斜率漂移。
- DP 组内选图提供 `simple`（取上中位数并钳位到最大请求数）和 `complex`（在候选区间 `[min_q, max_q]` 上对预期产出做 `AllReduce SUM`、对耗时做 `AllReduce MAX`，挑全局吞吐最大档）两种模式。

## 四、Prefill 阶段优化：压缩 KV、削减重算与对齐 DP 耗时

线上 Prefill 平均输入 98.44K、非命中后缀约 2.76K。这一阶段的核心优化围绕三件事：把主 KV 存得更小、把后半段解码器重算砍掉一半、以及让同一 DP 组里长短前缀的卡尽量同时算完。

### 4.1 主 KV 量化格式：DeepInfer 默认 FP4（288 B/tok）vs SGLang 默认 FP8（544 B/tok）

在 100K 长上下文下，每个历史 token 的 KV 向量（512 维）都要存进显存并在后续步骤里反复读取。**FP8** 用 1 字节存 1 个数，**FP4** 用半字节存 1 个数（2 个数拼进 1 字节），此外每 16 或 32 个数还要配一个缩放系数（scale）来还原数值范围。显存占用和读带宽取决于这两个数字：数据本身几字节，加上缩放系数几字节。

[![单 Token KV Cache 字节布局对比：FP8（544 B）vs mxfp4_bf16（320 B）vs FlashMLA FP4（288 B）](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/09-kv-fp4-vs-fp8-byte-layout.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/09-kv-fp4-vs-fp8-byte-layout.svg)

*图 7　单个 512 维 token 在三种量化格式下的实际字节占用对比。*

DeepInfer 在 [Q&A L269-L275](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L269-L275) 与 [cache_engine.py L152, L275](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L152) 里，**主稀疏块 KV 默认存 FP4**（每 16 个数配 1 个 1 字节 `e4m3` scale，类似不带全局 scale 的 NVFP4），单 token 只占 **288 字节**（256 B 数据 + 32 B scale）。它能默认开 FP4，前提是底层 `FlashMLA` 原生同时支持 FP8 和 FP4 KV，并配套了 TileLang 量化核 [asc/kv_quant.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py#L69-L168)。

对照 SGLang `c92a64a1` 的 [`dsv4_kv_layout.py` L25-L125](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py#L25-L125) 和 [`dsv4_memory_pool.py` L132-L138, L467-L490](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L132-L138)，A5（950）上两边 KV 字节布局的差异如下：

| KV 池类型 | DeepInfer 950DT（`FlashMLA`） | SGLang `c92a64a1` A5（`kv_compress_epilog_v2`） | 差异原因 |
| :--- | :--- | :--- | :--- |
| 窗口 / 非压缩主 KV | 稀疏主 KV 默认 per-16 `e4m3` **FP4（288 B/tok）** | 窗口 / 主池默认 `V41_SWA_FP8`（`mxfp8_bf16`，**544 B/tok**） | 主 KV 切到 FP4 需要对应注意力算子支持（`FlashMLA` 同时支持 FP8/FP4） |
| V4.1 C1 / C2 压缩 KV | 同上（per-16 `e4m3` FP4，**288 B/tok**） | `V41_CMP_FP4`（`mxfp4_bf16` group 16，**320 B/tok**） | SGLang 已用打包 FP4，但 scale 存 BF16（2 B）而非 E4M3（1 B） |
| SWA 状态 KV | MXFP8（per-32 `ue8m0`，**528 B/tok**） | `V41_SWA_FP8`（`mxfp8_bf16`，**544 B/tok**） | 同样差在 scale 存储格式（`ue8m0` vs `bf16`） |
| Indexer K | MXFP4（per-32 `ue8m0`） | A5 已对齐为打包 FP4 + `uint8` `e8m0` | 两边在 A5 上格式基本一致 |

在 100K 级长上下文下，主 KV 从 FP8（544 B/tok）压到 FP4（288 B/tok）能直接省掉近一半的 HBM 占用与 Attention 读带宽，前提是底层注意力算子链先打通 `FlashMLA` FP4 路径或等价的 CANN 核。

### 4.2 YOCO SWA 有界重放：只算末尾 140 个 token，把 Prefill 算力砍近一半

DeepSeek-V4.1-Flash 采用 **YOCO（You Only Cache Once）** 编码器-解码器结构，可以把它想象成前后两半：前半段编码器负责算完整的全局 KV，后半段 20 层解码器直接复用前半段最后一层产出的全局 KV，自己每层只维护一个很小的 128-token 局部滑动窗口（SWA，只看最近 128 个词）。

问题出在 Prefill 阶段。如果严格精确还原后半段 20 层解码器的滑动窗口，第 20 层往前看 128 个词、第 19 层再往前看 128 个词，20 层叠加下来要倒推重算 `20 × 128 = 2,560` 个 token。**有界重放（`compact` 模式）** 的做法是只截出末尾 **140 个 token** 送进后半段 20 层解码器，并把注意力窗口截断在这 140 个 token 内部（`max(s, i - 127) .. i`）。这样重算成本变成很小的常数，[Q&A L235-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L235-L246) 给出的结果是**总 Prefill 计算量省掉将近一半**（实现见 [yoco.py L112-L144](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144)）。

[![YOCO SWA 有界重放与 ZOS 变长投机验证双机制示意](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-and-varlen-mtp.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-and-varlen-mtp.svg)

*图 8　上：YOCO 边界 `compact` 截断只保留末尾 140 token 进入解码器层；下：ZOS 下变长投机验证的 CPU / NPU 时序解耦。*

在 `sglang@c92a64a1` 里，YOCO 有界重放的核心代码其实已经在主线中。[`models/deepseek_v4_replay_tail.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_replay_tail.py#L1-L10) 已经实现了 Decoder SWA 有界重放，Encoder SWA 有界重放也已就位。在途 PR 里，[`#54431`](https://github.com/sgl-project/sglang/pull/54431) 在开启 Decoder bounded replay 后让 HiCache 只备份前 20 层编码器 SWA，省掉一半 Host SWA 缓存；[`#43009`](https://github.com/sgl-project/sglang/pull/43009) 和 [`#51749`](https://github.com/sgl-project/sglang/pull/51749) 分别补 SWA 逐出重算和 PD-prefill CP 联用；[`#46920`](https://github.com/sgl-project/sglang/pull/46920) 也在推进相关路径。

Ascend 950 当前用不上这套代码，主要卡在两处平台门禁。在 [`arg_groups/deepseek_v4_hook.py` L469-L482](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L469-L482)，`enable_decoder_swa_bounded_replay` 自动开启条件写成 `get_platform().is_cuda or get_platform().is_hip`，Ascend NPU 默认关闭；同文件 [L335-L343](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L335-L343) 对 `enable_encoder_swa_bounded_replay` 更直接，CUDA 和 gfx950 以外的硬件直接抛 `ValueError` 拒绝启动。

因此 950DT 在 SGLang 上不需要重写 YOCO 截断，剩余工作集中在三件事：适配 NPU 注意力与图捕获路径并解开上述两道门禁；借鉴 DeepInfer [cache_engine.py L160-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L160-L246) 的 `StateBlock` 低高地址分区布局，让 P→D 搬整块、落盘按长度截断头部；参考 DeepInfer [`examples/yoco/yoco_equiv.py`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/yoco/README.md) 建一套两级验收（L1 秒级校验 SWA pivot 与可见区间，L2 八卡 teacher-forcing 逐元素比对 logprob 和 DFlash 置信度），同时避开 [`DeepInfer PR #337`](https://github.com/deepseek-ai/DeepInfer/pull/337) 发现的 compact 路径重复分配 pinned 区间缓冲的额外主机开销。

```text
低地址 ───────────────────────────────────────────────── 高地址
[ stored region: 前 20 层编码器 SWA ] [ dropped region: 解码器 SWA | 压缩边界累加器 ]
|<─────── state_size_to_disk ──────>|
```

DeepInfer 里每条请求的落盘区大小 `state_size_to_disk = 20 × 134 × 528 B = 1,415,040 B`（约 1.35 MB），每层多留的 6 个环形缓冲槽（`134 = 128 + 6`）刚好吸收投机解码跨越 128 边界时最多 5 个 token 的越界。因为 SGLang 主线骨架已经齐备，950DT 解锁 YOCO SWA 重放的剩余工作量远小于从零实现，优先级应直接提上 **P0**。

### 4.3 二次代价动态 Chunk：避免长短前缀混跑时快卡等慢卡

**Chunked Prefill** 是把很长的输入拆成小块（Chunk）分步算，避免单条长请求长时间堵住整张卡。常规做法是固定每步最多算多少新 token（比如 4K 或 16K），但在多卡数据并行（DP）里会遇到一个很直观的问题：同样算 4K 个新 token，带着 100K 历史前缀的请求做注意力时要读 100K 历史 KV，带着 4K 前缀的请求只需要读 4K 历史 KV，两张卡耗时差几倍，算得快的卡只能停在 DP 同步点干等慢卡（参见本站 [Prefill chunk 选型分析](deepseek-v4-prefill-chunk-size-selection.md)）。

[![固定 Token 上限 Chunk 与二次代价动态 Chunk 在 DP 组内的同步等待对比](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/10-dynamic-chunk-dp-balance.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/10-dynamic-chunk-dp-balance.svg)

*图 9　固定切块长度会让短前缀 DP 卡在同步点干等长前缀卡；按二次耗时模型加 `AllReduce MIN` 动态反解每卡的 chunk 长度后，各卡几乎同时算完。*

至于为什么不用 Context Parallel（CP，把同一条长序列切开分给多张卡并行算）来拆匀，DeepSeek 在 [Q&A L65-L69](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L65-L69) 给出了线上取舍：CP 能压低单条长请求的尾 TTFT，但端到端实测最多比 DP 慢 **5%**，同时会增加内核、通信和 CPU 开销，反而容易把 MoE 的专家并行均衡搞差。因为 V4.1 本身速度足够快，他们线上暂不开 CP，而是靠四档长度分桶（`<16K / 16–64K / 64–256K / ≥256K`）加二次代价模型 `cost(q, c)`（根据新 token 数 `q` 和已缓存前缀长度 `c` 预测耗时）在 DP 组内做 `AllReduce MIN` 来压平耗时。

SGLang 在 [`managers/scheduler_components/dynamic_chunk_sizer.py` L38-L90](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/managers/scheduler_components/dynamic_chunk_sizer.py#L38-L90) 与 [`managers/scheduler.py` L4805-L4810](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/managers/scheduler.py#L4805-L4810) 已经内置了基于二次延迟拟合的 `DynamicChunkSizer`，只是目前仅用于 **PP（Pipeline Parallel）** 流水线均衡。复用这套现成拟合器，把时间预算反解最大 `q` 扩展到 **DP 组内做一次 `AllReduce MIN` 对齐**，再参考 [worker.py L89-L197](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L89-L197) 补齐 Prefill 末块到 Decode 首步的设备端直连，3–5 天就能落地。

## 五、专家搬运、主机配置与 950DT 常见坑点

### 5.1 动态 EPLB 传输层：从 HCCL 双边 P2P 换成 UDMA 单边拉取

在 MoE 模型里，不同专家被选中的频率冷热不均，热门专家所在的卡就会变成整组最慢的卡。**动态 EPLB（专家并行负载均衡）** 做的事很简单：给热门专家多复制几份副本，并每隔几千步把专家权重在卡间重新挪位置。

DeepSeek 在 [Q&A L123-L132](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L123-L132) 披露了线上宽专家并行的稳态均衡度 `moe_lb`（最慢卡 / 平均耗时，越接近 1 越均衡）：Prefill（每卡 4 个冗余专家、100 步统计窗、每 1,000 步重排）跑出 **1.045–1.074**；Decode EP64（每卡 1 个冗余专家取整到 7 专家/卡、1,000 步统计窗、每 10,000 步重排）跑出 **1.090**。

问题在于“挪权重”这件事本身有多慢。**HCCL 双边 P2P（`batch_isend_irecv`）** 像两个人当面寄快递，发件方和收件方必须同步握手、按队列排队；而 **UDMA 单边异步 GET** 相当于接收方提前拿到了对端的显存地址，需要哪个专家权重就自己顺着高速总线直接拉过来，不打断对端算力。

SGLang 最新主线 [`hardware_backend/npu/eplb.py` L425-L429](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/eplb.py#L425-L429) 的 NPU 动态 EPLB 搬运专家权重至今仍然走 `torch.distributed.batch_isend_irecv`。本站此前在 [Ascend PD 分离动态 EPLB 选择性迁移设计](ascend-pd-dynamic-eplb-selective-migration-design.md) 里记录过真实 trace：早期 950DT 上一次重排把 `VERIFY → DRAFT` 宿主间隔拉到了 **1,687.56 ms**（正常中位数仅 20.74 ms），其中 **480 次 HCCL 批量收发并集占了 1,557.84 ms**。

SGLang 社区在 EPLB 控制面和调度框架上已有不少进展：[`#53290`](https://github.com/sgl-project/sglang/pull/53290) 做了 NPU 动态间隔自适应调优（8 卡实测自动切 `D128` 提升 +29.4%）；[`#50975`](https://github.com/sgl-project/sglang/pull/50975) 已合入 NPU LPLB；[`#45282`](https://github.com/sgl-project/sglang/pull/45282) 搭了非阻塞后台 migrator 框架；`sgl-kernel-npu` [`#1009`](https://github.com/sgl-project/sgl-kernel-npu/pull/1009) 也开始在 DCP 场景引入 SHMEM 核。**但在 EPLB 权重搬运传输层，SGLang 和 `sgl-kernel-npu` 目前都没有 UDMA 单边异步 GET 的 PR**。

[![EPLB 专家权重搬运：常规 HCCL 批量 P2P 对比 950DT ACLSHMEM UDMA 单边异步 GET](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)

*图 10　常规 HCCL 批量 P2P 依赖双边握手排队；DeepInfer 用紧凑描述符表驱动单个 AscendC 核发起多 QP 单边 UDMA GET，并在独立 `_remote_stream` 上重叠。*

DeepInfer 在 [udma_copy.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L52-L224)、[udma_copy.asc](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc#L18-L56) 和 [shuffle_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L94-L220) 里给出了一套约 500 行、高度自包含的 950DT 传输实现。单机 ≤8 卡开 **4 个 direct MESH QP（通信队列对）** 分摊到 `NET_LAYER_0/1`，跨机超节点 >8 卡切 **1 个 CLOS QP** 按 peer 并行。Host 侧把待搬专家槽位按 `src_rank` 分组并按字节数降序打包进连续的 SoA（结构体数组）描述符表；设备侧只起一个 AscendC 核，按 `block = peer_index * qp_count + qp_idx` 独占一条 QP，扣除本机 `local_heap` 基址加上对端 `remote_heap` 后，直接发起单边 `aclshmemi_udma_read`：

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

Python 侧 [NpuUdmaShuffleOps.remote_read()](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L191-L220) 把远端 GET 丢进独立的 `_remote_stream`，与本卡本地拷贝和下层规划并行重叠。把这套传输后端嵌进 SGLang `hardware_backend/npu/eplb.py`，和 `#53290`（控制迁移频率）、`#45282`（非阻塞框架）以及我们之前做的 [物理存储直接搬运重构](ascend-eplb-physical-storage-migration.md) 叠加，就能同时解决搬运频率和底层传输带宽。前置依赖是按 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L23-L25) 编译带 `ACLSHMEM_UDMA_SUPPORT=ON` 和多链路支持的 `cann_shmem`，并保证待重排专家权重连续存储且 2MB 镜像对齐。

### 5.2 aarch64 主机配置：Pinned 内存、UB NUMA 与多进程显存共享

把 950DT 跑稳离不开三件主机侧基础配置：**Pinned 锁页内存映射**让 NPU 核能直接跨总线读主机内存，不必先拷进 HBM；**NUMA 绑核**保证调度进程和它控制的 NPU 插在同一个 CPU 物理插座上，不跨片绕远路；**ACL IPC** 负责多进程间共享显存句柄。

主机侧的基础能力 SGLang 已有两块：2026-11-28 合入的 [`#53731`](https://github.com/sgl-project/sglang/pull/53731) 实现了基于 `npu-smi info -t topo` 的进程级 P-core 绑核（`SGLANG_NPU_AFFINITY_PCORES_PER_PROC`）；[`mem_cache/pool_host/npu_host_memory.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/mem_cache/pool_host/npu_host_memory.py#L14-L62) 和 [`ple.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/ple.py#L82) 也已经用上了 `aclrtHostRegister(ACL_HOST_REGISTER_MAPPED)`。

从 DeepInfer 里只需要补齐三处 950DT 专属细节，总工作量大约 2–3 天：

1. 在导入 `torch_npu` 前强制往 `PYTORCH_NPU_ALLOC_CONF` 注入 `pinned_mem_register:True`，同时明确断言拦截冲突项 `pin_memory_expandable_segments:True`（见 [platform.py L107-L116](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L107-L116)），并把现有的 `aclrtHostRegisterV2` 从 HiCache 复用推广到采样和 SO bitmask 缓冲。
2. 在 950DT 拓扑解析上参考 [deep_cluster/hardware/ascend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/hardware/ascend.py#L65-L176) 补齐 `/sys/class/ubcore/udma*` 直读和 `MPOL_BIND` 内存绑定策略；同时吸取 [`DeepInfer PR #129`](https://github.com/deepseek-ai/DeepInfer/pull/129) 的容器踩坑经验，当 `npu-smi info -t topo` 和 `ubcore` 同时缺失时，退回经 `npu-smi info -m` 加 `info -t board` 读取 PCI sysfs `numa_node`，避免容器内直接抛 `RuntimeError`。
3. 多进程共享显存时补全 [asc_utils.cpp L32-L72](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L32-L72) 的 2MB 地址与长度对齐校验，以及 `DISABLE_PID_VALIDATION` / `ENABLE_PEER_ACCESS` 标志，避开经典的 `507899` 报错。

### 5.3 TileLang-Ascend、批不变推理与四个真机坑点

**TileLang** 是一套写算子的 Python DSL，可以少写大量手写 C++/AscendC 模板代码。`sgl-kernel-npu` 也开始引入 TileLang-Ascend：2026-11-30 开启的 [`sgl-kernel-npu #1134`](https://github.com/sgl-project/sgl-kernel-npu/pull/1134) 引入了 **TileLang-Ascend `arch35` 后端**用于 Hyper-Connection、QSA 和 RMSNorm，[`#1032`](https://github.com/sgl-project/sgl-kernel-npu/pull/1032) 在搭 A5 TileLang CI runner，[`#1094–#1107`](https://github.com/sgl-project/sgl-kernel-npu/pull/1107) 在补齐 Ascend 950 C8 CopySFA、Quant Lightning Indexer 和稀疏 KV offload 核。后续可以沿 `#1134` 把 DeepInfer [asc/kv_quant.py L34-L105](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py#L34-L105) 里的免除法 8 项寄存器查表（LUT）量化技巧迁过来。

**批不变推理（Batch-Invariant Inference）** 指同一条请求不管跟哪些别的请求拼在一个 batch 里算，浮点结果都完全一致，对 RL 训练采样一致性排查非常重要（数学根因见本站 [换个 batch 为什么答案会变](same-prompt-different-batch-numerics.md)）。SGLang 主线已有完整基建：[`hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L1-L114) 已经接入 `sgl_kernel_npu.operators.batch_invariant` 的 `mm`、`matmul`、`reduce_mean`、`log_softmax`、`rms_norm` 与带图更新 handler 的 `fused_infer_attention_score_batch_invariant`，在途 PR [`#50295`](https://github.com/sgl-project/sglang/pull/50295) 和 [`#54335`](https://github.com/sgl-project/sglang/pull/54335) 正在补 RL 确定性测试和 V4 decoder tail 路径。我们只需参照 DeepInfer [asc/fused_sample.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L22-L178) 补齐固定词表分块归约与无状态确定性采样即可，同时注意开启确定性模式通常会关掉一部分激进融合核（DeepInfer 开启后就会关闭 `v41f_*` 融合）。

如果在 950DT 真机上复现 DeepInfer 或移植上述模块，有四个社区和文档里已经记录的坑需要提前避开：

1. **`bisheng` 与 GCC 12 `stl_pair.h` 编译冲突。** 在 [`DeepInfer Discussion #308`](https://github.com/deepseek-ai/DeepInfer/discussions/308) 里，社区开发者在 8×Ascend 950DT（`dav-3510`、openEuler aarch64、CANN 9.2.1、`bisheng` clang 15.0.5）上按 README 编译了 GCC 13.4 并放在 `PATH` 最前面，编译 `DeepSelect/kernel.asc`（`-std=c++20 --npu-arch=dav-3510`）依然报错。原因是 `bisheng` 基于 Clang，查找 `libstdc++` 头文件时不看 `PATH` 而会去扫系统默认路径 `/usr/include/c++/12`，必须显式指定 `--gcc-toolchain` 或替换系统 libstdc++；另附 [`DeepInfer PR #372`](https://github.com/deepseek-ai/DeepInfer/pull/372) 发现的 `.asc` 增量编译缓存漏扫 Make 转义头文件问题，改完头文件后若结果异常要手动清缓存。
2. **TileLang 首次冷编译超过 20 分钟。** DeepInfer [examples/README.md L28](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L28) 明确注明，Ascend 首次运行编译模型和图像算子可能耗时超过 20 分钟（回归测试超时因此设到了 60 分钟，而 NVIDIA 只要 10 分钟）。SGLang 沿 `sgl-kernel-npu #1134` 引入 TileLang-Ascend 后，线上镜像必须把 AOT 产物或持久化 JIT 缓存提前打进去。
3. **Profiler 残留降速与 LB 刷盘抖动。** [examples/README.md L79-L86](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L79-L86) 记录了两个极易污染压测口径的现象。一是 `PROFILE=1` 退出后，设备仍残留 **7%–11% 的性能下降**（`bsz=1` 实测），而 trace 内部的单步耗时更会虚高近 **50%**，所以必须先跑完纯吞吐窗口再在进程末尾挂 Profiler；二是 MoE LB 统计刷盘（`EP all_gather`）会带来十几毫秒抖动，测稳态 SPS 时要把撞上 flush 的采样间隔踢出窗口。
4. **不要把 Ascend 950 的 BF16 Cube 峰值写死成 432 TFLOP/s。** [`DeepInfer PR #170`](https://github.com/deepseek-ai/DeepInfer/pull/170) 查了 CANN 的 `data/platform_config` 指出，同属 950 系列的不同子型号 Cube 核数和频率差异很大：`Ascend950PR_9589 / 958b` 与 `Ascend950DT_9581..9588` 是 32 核 @ 1650 MHz（432 TFLOP/s），`Ascend950DT_9571` 只有 28 核 @ 1650 MHz（**378 TFLOP/s**，硬编码高估 14%），`Ascend950PR_9599` 有 36 核 @ 1800 MHz（**530 TFLOP/s**，硬编码低估 18%）。在 SGLang 里写 Roofline 或代价模型时务必从 CANN 动态读取。

## 六、移植优先级总表、Engram 显存卸载与不建议照搬的代码

### 6.1 10 项移植点优先级总表与四象限图

扣除 `sglang@c92a64a1` 已合入代码与在途推进项后，10 项移植点的剩余工作量和优先级汇总如下。

[![结合 SGLang 最新代码与待合入 PR 的 DeepInfer 950DT 移植矩阵](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)

*图 11　扣除 SGLang 主线已合入与在途进展后，10 项移植点及在途 Engram Host Offload 方案的四象限分布。*

| 排名 | 梯队 | 移植点 | SGLang `c92a64a1` 与在途状态 | 950DT 剩余工作量与收益依据 |
| :---: | :---: | :--- | :--- | :--- |
| 1 | P0 | MegaMoE 零拷贝契约 + 950 融合大核 | 主线已合 `#53057 / #49341`；GPU 有 `#46163 / #46056 [open]`；950 侧有 `#48923 / #53385 [open]`，但 `mega_moe.py` 仍走 `_prepare_inputs()` | 中（1–3 周，分步做）；直接回收实测 **0.89 ms/步** 整理费，并对接 `FlashMLA` FP4/FP8 注意力融合 |
| 2 | P0 | 950DT 解锁 YOCO Decoder & Encoder SWA 有界重放 | 主线**已有** `deepseek_v4_replay_tail.py`，但 `deepseek_v4_hook.py` 拦截了 NPU；`#54431 / #43009 / #51749 / #46920 [open]` 在途 | 中（1–2 周，复用骨架）；DeepSeek 实测总 Prefill 算力省近半，直接缓解 1.24:1 失衡 |
| 3 | P0/P1 | EPLB 搬运换底：ACLSHMEM + UDMA 单边异步 GET | `npu/eplb.py` 仍走 `batch_isend_irecv`，**尚无 UDMA PR**；控制面有 `#53290 / #45282 [open]`，LPLB 已合 `#50975` | 中（1–2 周）；直接替换实测耗时 **1,557.84 ms** 的 480 次 HCCL P2P，稳住 `moe_lb` 1.05–1.09 |
| 4 | P0 | 主 KV 切 FP4（288 B/tok）与 `FlashMLA` 对接 | SGLang A5 窗口/主池默认 FP8（544 B/tok），C1/C2 压缩池走 `mxfp4_bf16`（320 B/tok） | 依赖 `FlashMLA` FP4 算子或等价 CANN 核支持；长上下文下主 KV 显存占用与读带宽可压近半 |
| 5 | P1 | TargetSampling + SO Bitmask + DFlash 全入共享池 ACLGraph | `DsparkSamplingAcceptGraph` 硬编码 `is_cuda()` 且不接 top-k/top-p/SO；已有 `#53224 / #53002 / #53709 / #53778 / #53401 [open]` | 中（推合 PR + 1–2 周补齐采样入图）；压掉 23 ms 步长里 aarch64 的后半段发射与掩码拷贝气泡 |
| 6 | P1 | aarch64 主机配置补齐（`pinned_mem_register`、`ubcore`、`ACL IPC`） | 已合 `#53731`（`npu-smi` 绑核），HiCache 已有 `aclrtHostRegister(MAPPED)` | 极低（2–3 天）；补 `pinned_mem_register:True` 校验、`MPOL_BIND` / PCI 兜底与 IPC 2MB 对齐 |
| 7 | P1 | `DynamicChunkSizer` 从 PP 扩到 DP 组 + Prefill 末块直连 | 主线已有面向 PP 的二次模型 `DynamicChunkSizer`，缺 DP 组 `AllReduce MIN` | 低（3–5 天）；缓解混合前缀长度下 DP 组快卡等慢卡的同步尾延迟 |
| 8 | P2 | 解禁 PD 变长投机校验 + 在线斜率与 ZOS 设备重算 | 主线已有 `dspark_planner.py` `compact` 骨架，但 `deepseek_v4_hook.py` L412 锁死 PD 为 `STATIC` | 中（1–2 周）；DeepSeek Open-PerfectBlend 实测并发 60 **+5.4%**、96 **+11.0%** |
| 9 | P2 | TileLang-Ascend 950 算子链 + 寄存器 LUT 量化 | **`sgl-kernel-npu #1134 [open]`** 与 `#1032` 已开局引入 TileLang-Ascend `arch35` | 中（含 AOT/JIT 缓存）；降低非 GEMM 维护成本，必须提前防 20+ 分钟首次冷编译 |
| 10 | P2 | 950DT 批不变与确定性采样收尾 | 主线**已有** `npu_batch_invariant_ops.py`，`#50295 / #54335 [open]` 补测试与边界 | 极低（2–3 天）；仅补采样侧固定分块归约与无状态确定性 PRNG 对齐 |

### 6.2 SGLang 已有在途方案：把 Engram 搬去主机内存腾显存

**Engram** 可以理解成给 DeepSeek-V4.1 外挂的一本大容量静态查表字典：每一步只按当前 token ID 查其中极少几行，并不像普通矩阵权重那样全表参与乘法。如果整本字典常驻在容量紧张的 NPU HBM 里，就会挤掉原本可以放 KV Cache 的显存；搬到大容量主机 DRAM 里按需查表拉取，就能腾出显存承接更多并发请求。

[![Ascend 950DT Engram 常驻 HBM 对比卸载到主机内存（Host Offload）](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/11-engram-hbm-vs-host-offload.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/11-engram-hbm-vs-host-offload.svg)

*图 12　DeepInfer 目前在 NPU 上把 Engram 常驻 HBM；SGLang 正在通过 Mapped Host UVA 和 MemFabric 两条路线将其卸载到主机内存。*

DeepInfer 在 Ascend 950DT 上至今把 Engram 写死为全驻 HBM（[environ.py L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155)），还没做 NPU 侧的 CPU Offload。SGLang 当前的 [`layers/engram.py` L738-L782](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/layers/engram.py#L738-L782) 里，`_HostTable` 也还停在 `cudaHostRegister`（CUDA 专用），但 SGLang 社区已经针对 Ascend 950 开了两条并行在途方案：

- Mapped Host UVA 路线：2026-12-01 开启的 [`sgl-kernel-npu #1138`](https://github.com/sgl-project/sgl-kernel-npu/pull/1138) 新增了 `mapped_engram_gather`，支持直接通过 `int64` mapped-host 基址查表，同时覆盖 `E4M3FN` 和 `INT8` 载荷加 packed E8M0 scale；配套的 [`sglang #52582`](https://github.com/sgl-project/sglang/pull/52582)（draft）新增 `hardware_backend/npu/dsv4/engram_host_uva.py`。
- MemFabric Offload 路线：[`sglang #52723`](https://github.com/sgl-project/sglang/pull/52723) 用 MemFabric `acc_offload` 池卸载 DSV4.1 Engram 词表（覆盖 A3 / A5）。
- 算子配套：[`#53837`](https://github.com/sgl-project/sglang/pull/53837)（950 融合 Engram gate）和 [`#53702`](https://github.com/sgl-project/sglang/pull/53702)（消除 E8M0 `int64` LeftShift，原理见本站 [Engram 乘法替代左移拆解](engram-e8m0-int64-leftshift-ascend-950.md)）。

这类方案落地后，SGLang 可以比 DeepInfer 更早在 950DT 上释放这批常驻 HBM，拓宽单卡 KV 与并发余量。

### 6.3 不建议从 DeepInfer 照搬的两部分代码

**离线 `LLMEngine` 与 C++ `Scheduler` 外壳不要搬。** DeepInfer 开源版剥离了在线 API、前缀树缓存和完整 PD 编排，而且如 [`DeepInfer Discussion #224`](https://github.com/deepseek-ai/DeepInfer/discussions/224) 实测所示，纯 EP 架构在低并发下存在 7 ms/步地板。SGLang 的 RadixAttention、Overlap Scheduler、PD 分离、TP/EP 灵活组合、HiCache / Mooncake 以及 `#53290` / `#45282` 的动态 EPLB 控制面已经远比它完整，只抽取 950DT 底层原语嵌进 SGLang 即可。

**[patch_imports.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/npu_ops/patch_imports.py#L96-L142) 的 `builtins.__import__` 全局劫持与 `transfer_to_npu` 重定向也不要搬。** 单模型家族引擎用 import hook 把 `torch.cuda` 伪装成 `torch.npu` 能省早期迁移代码，但放进承接数十种模型与多后端的 SGLang 会制造极高的排障成本。所有 950DT 逻辑都应继续走 SGLang 显式的 `hardware_backend/npu`、`AttentionBackend`、`FusedMoE` 和 `EPLB` 分发入口。

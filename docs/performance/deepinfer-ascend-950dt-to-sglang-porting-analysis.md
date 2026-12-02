# DeepInfer 的 Ascend 950DT 源码拆解：对照 SGLang 最新主线与在途 PR，哪些优化还值得迁？

2026 年 12 月 1 日，DeepSeek 公开了一组 DeepSeek-V4.1-Flash 的线上运行数据，把华为昇腾 **950DT-PC16 UBL128** 和一列标为“某竞品”的加速卡摆在一起对比。翻开 DeepInfer 仓库里的 [推理部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L17) 可以直接对上口径：单集群日吞吐 155 万亿 token，对照卡就是 **NVIDIA SM100**，两边的闲时单卡小时收入（17.6 美元对 47.5 美元）完全一致。

把表里的数字折成比值，马上能看出三处反差。第一，950DT 的单卡 Prefill 非命中满载吞吐只有 SM100 的 **33.5%**（26.03K 对 77.74K tok/s），首字时延（TTFT）中位数却只慢了 **72 ms**（277 ms 对 205 ms）。第二，SM100 集群按 **1:1** 配 Prefill 和 Decode 卡，950DT 集群配成了 **1.24:1**。第三，用单卡 Decode 吞吐除以单用户输出速度，950DT 稳态每卡大约挂着 **53.7 条**并发请求，比 SM100 的 **74.7 条**少了近三成。就在公开线上数据的前三天（2026-11-28），DeepInfer 合并了一轮专门针对 Ascend 950DT 的系统更新，一口气补进了 1GB 大页 KV Cache、UDMA 专家权重重排、融合注意力、Mega-MHC 和采样校验全入图。

很多团队看到这轮更新后的第一反应，是照着 DeepInfer 的 Release Note 列一张移植清单往 SGLang 里搬。但如果先拉下 SGLang 上游最新代码和待合入 PR 逐项核对，就会发现清单上将近一半项目要么已经被主线合入，要么正有密集 PR 在路上，反而是少数看起来不起眼的基础能力全仓空白，或者被一两行平台门禁挡在外面。

这篇文章面向内部推理引擎与昇腾调优同学，所有源码与 PR 核对固定在三个精确提交（核对日期 2026-12-02）：`deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`、`sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047` 与 `sgl-project/sgl-kernel-npu@2308203e716b151cdee449ddca4aef9f56851fd5`。文中严格区分四类证据来源：DeepSeek 公开的线上数据、Q&A 实测表与离线 Pareto 曲线；上述三仓库源码及社区 PR / Discussion 记录；本站此前在 SGLang Ascend 950DT 上采集的实测 trace；以及尚未跨框架跑完对照的机制级判断。

## 一、把线上数据放回官方 Pareto 曲线：950DT 的四个真实约束

先交代一下硬件命名。`950DT-PC16 UBL128` 指单机插 16 张 Ascend 950DT，多台机器经由 Unified Bus（灵衢高速总线）组成 128 卡高速互联域，用来在超节点内部跑大专家并行（Wide-EP64/128）。下面是 2026-12-01 16:00–18:00 观测窗口的线上数据原图。

[![DeepSeek-V4.1-Flash 2026-12-01 实际线上运行数据原图](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/v41-flash-online-metrics-20261201.jpg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/v41-flash-online-metrics-20261201.jpg)

*图 1　DeepSeek-V4.1-Flash 线上数据原表（2026-12-01 16:00–18:00），对照平台为 950DT-PC16 UBL128 与 SM100。*

把两列原始指标折算成相对比例，再补算出原表没有直接给出的单 token 间隔和稳态并发，就能把 950DT 的瓶颈位置标出来。

| 指标 | 950DT-PC16 UBL128 | SM100（某竞品） | 950DT / SM100 | 推导出的运行特征 |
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

### 1.24:1 配比和闲时收入账

先看 **1.24:1** 这个配比是怎么出来的。950DT 在 Prefill 阶段只能跑到 SM100 的 33.48%，而在 Decode 阶段能跑到 41.53%。两数相除：

\[
\frac{41.53\%}{33.48\%} \approx 1.2404
\]

为了让 P 端供得上 D 端的消耗速率，950DT 集群必须多配 24% 的 Prefill 卡。把原图底部的闲时定价（命中 0.02 元/M、未命中 1 元/M、输出 4 元/M，Prefill 按 80% 负载计）代进去验算，账面完全对得上：

- 950DT 单张 Prefill 卡每小时处理非命中 token 约 74.97M（收 74.97 元），加上命中 token 约 2,602.3M（收 52.05 元），合计 **127.0 元/卡·时**。
- 单张 Decode 卡每小时产出 26.67M token，收 **106.7 元/卡·时**。
- 按 1.24:1 加权平均正好是 **117.9 元/卡·时**，按 6.7 汇率折算就是表里的 **17.6 美元**（SM100 同口径算出 P 卡 379.3 元/时、D 卡 256.9 元/时，1:1 平均正好 318.1 元/时，即 47.5 美元）。

在这套定价下，950DT 单张 Prefill 卡的创收高于 Decode 卡。凡是能省掉一部分 Prefill 算力的优化（比如 YOCO SWA 有界重放），既压 TTFT，又能直接把 P:D 配比往 1:1 拉回。

### 为什么 Prefill 吞吐差 3 倍，TTFT 中位数只差 72 ms

线上平均输入长达 98.44K tokens，靠着 3FS 上约 100 PiB SSD 撑起的持久化缓存（[Q&A L187-L211](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L187-L211) 披露：Agent 流量 TTL 72 小时刚好跨过周末，Chatbot 流量 7 天；若把 Chatbot 压到 3 天会损失 0.5%–1% 命中率），平均输入缓存命中率高达 **97.20%**。单条请求真正要现场算的后缀长度平均只有大约 2.76K tokens：

\[
98{,}440 \times (1 - 0.9720) \approx 2{,}756\text{ tokens}
\]

再叠加 DeepSeek-V4.1-Flash 的 YOCO 解码器有界重放只算末尾 140 个 token，纯计算时间被压进了百毫秒级。纯计算变短后，TTFT 里的非计算项就会浮出水面，最典型的是近 100K 历史 KV 随机跳读引发的 HBM 页表 TLB miss，以及 DP 组里长短前缀混跑导致的同步尾延迟。

### 放回 DeepInfer 官方离线 Pareto 曲线，看懂 53.7 并发的真正上限

单看线上表，很容易把 950DT 的 53.7 并发单纯归因于 HBM 容量不够。但如果把 DeepInfer 仓库 `doc/images/` 里公开的四张 128K 上下文离线 Pareto 基准图（[prefill_pareto_ascend.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/prefill_pareto_ascend.png)、[decode_pareto_ascend.png](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/decode_pareto_ascend.png) 及对应的 SM100 曲线）读出来对照，物理画面会清晰得多。

下表数据按像素坐标从四张官方 1350×930 Pareto 图估算（误差在坐标轴量程 ±1% 内；Prefill 为 131,072 上下文、384+32 专家、Decoder Bounded Replay 140 tokens；Decode 为 EP64DP64、384+64 专家、`nextn=3` 固定 75% 接受率即 `τ=3.25`）：

| 阶段与档位 | Ascend 950（官方离线曲线读数） | SM100（官方离线曲线读数） | 交叉对照结论 |
| :--- | :--- | :--- | :--- |
| Prefill `chunk=8,192`（Ascend EP8 / SM100 EP4） | ~275 ms/步，~29.8K tps/卡 | ~104 ms/步，~79.2K tps/卡 | 950 用 EP8 跑 Prefill（SM100 用 EP4），32K chunk 峰值约 31.7K |
| Prefill `chunk=32,768` 峰值对比线上 | 离线峰值 ~31.7K vs 线上 26.03K（**82%**） | 离线峰值 ~87.9K vs 线上 77.74K（**88%**） | 印证 [Q&A L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L155) “线上均衡做到离线基准约 80%”的说法 |
| Decode `bsz=8` req/卡 | ~332 tps/人，~2.65K tps/卡 | ~352 tps/人，~2.80K tps/卡 | **低并发时 950DT 单用户速度达到 SM100 的 94%**，步长都在 9–10 ms |
| Decode `bsz=32` req/卡 | ~213 tps/人，~6.79K tps/卡 | ~327 tps/人，~10.42K tps/卡 | 950DT 开始明显掉速，SM100 几乎还在平顶区 |
| Decode `bsz=64` req/卡 | **~131 tps/人，~8.38K tps/卡** | ~282 tps/人，~18.00K tps/卡 | 950DT 线上工作点（53.7 并发、137.9 tps、7.41K）正好卡在这里 |
| Decode `bsz=128` req/卡 | ~71.5 tps/人，~9.13K tps/卡 | ~186.7 tps/人，~23.84K tps/卡 | 950DT 并发翻倍只换来 +8.9% 吞吐，单用户速度却掉去近一半 |

这组对比揭示了两个特别关键的工程事实。

第一，**950DT 的稳态并发停在 54 左右，不只是显存约束，更受制于 Pareto 曲线过早进入平台区**。SM100 从 8 并发拉到 64 并发，单用户速度只掉了 20%（352 → 282 tps），吞吐线性拉起 6.4 倍；950DT 从 8 并发拉到 64 并发，单用户速度就掉了 61%（332 → 131 tps），再往 128 并发硬推，吞吐边际收益已经不足 9%，单用户速度却跌破 75 tps。与此同时，[Q&A L81-L88](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L81-L88) 和 [environ.py L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155) 明确写着，DeepInfer 在 Ascend NPU 上还没有实现 Engram 词表的 CPU Offload，所有 Engram 参数只能常驻 HBM。一边是曲线折弯偏早，一边是 Engram 常驻吃显存，共同锁死了 950DT 的并发天花板。

第二，**单用户 137.9 tps 意味着每步 Decode 只有约 23 ms 预算**。137.9 tps 折合每 token 7.25 ms；在 DSpark 平均每步接受约 3.2 个 token 的工作点下，一整步（主模型验证前向 + 采样与拒绝判定 + DFlash 草稿生成）必须压在 23 ms 以内。Ascend 950DT 搭配的是 aarch64 主机，单核主频和发射能力弱于高端 x86。只要输出层的采样、结构化输出掩码或草稿模型留在 Eager 模式，几十个小算子的主机下发和同步就能轻易吃掉几毫秒，直接把单用户速度往下拽。

## 二、开源边界、社区动向与 SGLang 上游全景

动手谈移植之前，得先弄清楚两件事：DeepInfer 仓库里到底放了什么、没放什么，以及 SGLang 和 `sgl-kernel-npu` 最新主线已经走到哪一步。

[![DeepInfer Ascend 950DT 四层架构全景与开源边界](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/02-deepinfer-950dt-stack.svg)

*图 3　DeepInfer 950DT 四层结构与开源边界。虚线框为 DeepSeek 内部未开源的线上集群层，实线框为仓库内可直接核对源码的单实例与超节点引擎。*

DeepInfer 开源的是离线 / 单实例推理引擎本体（Apache-2.0，当前定位在 Python 3.12 + torch-npu 2.13 + CANN 9.3）。底层算子与通信库由 [build_vendor.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_vendor.sh#L13-L17) 和 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L18-L25) 编译拉起，Ascend 侧接入 `DeepSelect`、`FlashMLA`、`DeepEP-Ascend`、`DeepGEMM-Ascend`，以及开启 `ACLSHMEM_UDMA_SUPPORT=ON` 和多链路支持的 `cann_shmem`。框架层在 `tilelang_ops/asc/` 下维护了 34 个 950DT TileLang 算子，配套 1GB 大页 KV、UDMA 专家重排、`pinned_mem_register:True` 映射和三图共享池捕获。

至于开源版与 DeepSeek 内部版的差距，[Q&A L287-L292](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L287-L292) 交代得很坦诚：开源 `FlashMLA` 少了一处手写 SASS 优化，Decode 内核慢 5%–10%，端到端差距最多 5%；草稿模型内部版略新，但性能差别不大。未开源的部分主要是 3FS 分布式缓存、E/P/D 线上编排以及集群级 DP 均衡器。

### 两个社区正在发生的“双向趋同”

翻看 `deepseek-ai/DeepInfer` 社区（已有 2.7 万+ Star、300+ PR，Issues 关闭但开放了 Discussions），能看到一个挺有意思的对照：**DeepInfer 社区正在往里面补 SGLang 早已成熟的在线 Serving 能力，而 SGLang 社区正在补 DeepInfer 在 950DT 上跑通的底层执行原语**。

从 DeepInfer 社区的活跃 PR 就能看出端倪。一边是外部开发者不断给它补在线服务与 PD 能力，比如 OpenAI 兼容服务 [`DeepInfer #147`](https://github.com/deepseek-ai/DeepInfer/pull/147)、基于 Mooncake Transfer Engine 的 PD 分离传输 [`DeepInfer #214`](https://github.com/deepseek-ai/DeepInfer/pull/214)、HBM 前缀缓存 [`DeepInfer #155`](https://github.com/deepseek-ai/DeepInfer/pull/155)，以及重排时保留本地常驻专家以减少搬运的 [`DeepInfer #355`](https://github.com/deepseek-ai/DeepInfer/pull/355)（`DEEPINFER_EPLB_MINIMIZE_SHUFFLE=1`）——这些在 SGLang 里原本就是现成基建。另一边，DeepInfer 官方只维护 Ascend 950（`dav-3510`）和 CANN 9.3，Ascend 910C 适配（[`DeepInfer #46`](https://github.com/deepseek-ai/DeepInfer/pull/46)、[`#267`](https://github.com/deepseek-ai/DeepInfer/pull/267)）和 910B 适配（[`DeepInfer #152`](https://github.com/deepseek-ai/DeepInfer/pull/152)、[`#288`](https://github.com/deepseek-ai/DeepInfer/pull/288)）目前全是社区实验性 PR，而 SGLang 从 910B、910C 到 950 一套代码全覆盖。

更值得参考的是 [`DeepInfer Discussion #224`](https://github.com/deepseek-ai/DeepInfer/discussions/224) 里的一组同口径实测。社区开发者在 8×B200（AgentX trace、MTP=5、接受长 3.51）上把 DeepInfer 和 vLLM / SGLang 拉到一起跑：高并发（`c=128 / 256`）下，DeepInfer 吞吐做到 1.02×、交互速度做到 1.15×–1.45×；但一旦并发降到 `c ≤ 16`，DeepInfer 因为只有 EP 没有 TP 路径，被 MoE 约 **7 ms/步** 的地板卡住，单用户速度（391 → 327 tps）只有 SGLang / vLLM TP4（665 → 505 tps）的 **0.6 倍**。

把这层背景看透，路线选择就很明确了：绝不要拿 DeepInfer 的离线壳子替代 SGLang，而是把 DeepInfer 在 950DT 上已经验证有效的底层能力，按需拆进 SGLang 的模块化后端里。

### 对照 `sglang@c92a64a1` 与待合入 PR 后的四类现状

拉下 `sgl-project/sglang@c92a64a1` 和 `sgl-project/sgl-kernel-npu@2308203e`，把主线代码和所有活跃 PR 逐项对一遍后，11 个候选点会立刻分化成四类：

| SGLang 上游现状 | 对应项目与关键提交 / PR | 团队落地策略 |
| :--- | :--- | :--- |
| 全仓纯空白，尚无在途 PR | NPU HBM 1GB 独占大页 KV Cache（`ACL_MEM_MALLOC_HUGE1G_ONLY`）、EPLB 传输层 ACLSHMEM + UDMA 单边异步 GET | 零冲突直接开干，优先补齐 |
| 主线已有 GPU / 通用骨架，950DT 未打通或被门禁挡住 | MegaMoE 零拷贝 `mHC / Gate → sym_buffer` 契约、YOCO Decoder 与 Encoder SWA 有界重放、DSpark 变长验证解禁 PD 分离、`DynamicChunkSizer` 从 PP 扩到 DP 组 | 复用主线骨架，补 NPU 适配并解开平台门禁 |
| 已有密集在途 PR 推进，但留有缺口 | DSpark accept 与采样入图（`#53224`、`#53002`、`#53709`、`#53778`、`#53401`）、TileLang-Ascend `arch35` 后端（`sgl-kernel-npu #1134`）、Ascend Engram Host UVA 卸载（`sgl-kernel-npu #1138`、`sglang #52582`） | 先协同推合在途 PR，再补最后一段缺口 |
| 主线已基本齐平，仅剩局部收尾 | NPU 进程级绑核（`#53731` 已合入）、HiCache Host 侧 `aclrtHostRegister(MAPPED)` 与 hugetlb（`#50676` 已合入）、NPU 批不变算子库（`npu_batch_invariant_ops.py` 已在主线，`#50295` / `#54335` 补测试与边界） | 只做 2–3 天轻量加固，不重造轮子 |

下面沿着 **Decode 关键路径 → Prefill 关键路径 → 通信、主机与社区暗坑** 三条线，把每个点的源码细节和剩余缺口拆开讲透。

## 三、Decode 23 ms 步长里的三笔账

按线上 54 并发、DSpark `nextn=5`（每条请求送进主模型验证最多 6 个位置）来算，主模型一轮大约消化 200–324 行输入，整步耗时紧卡在 23 ms 左右。沿着这一步穿过 MoE 专家层、采样校验层和下轮验证规划，SGLang 最新主线与 DeepInfer 的真实差距落在三个具体位置。

### 3.1 MegaMoE 零拷贝契约：GPU 侧在推 `#46163 / #46056`，950DT 还在付 0.89 ms 整理费

在本站此前的 [八卡 Ascend 950DT MegaMoE 实测](deepseek-v41-flash-megamoe-decode.md) 中，只把主模型 Decode 的专家后端从分段 MC2 换成 CANN `arch35` 的 MegaMoE（PR #50691），满载（C304，单卡 38 请求 / 190 行）下整批输出吞吐涨了 **6.02%**。但把时间线拉到上游算子结束位置后能看到一笔刺眼的开销：40 层专家本体省了 **2.65 ms**，进入 MegaMoE 前的输入整理却多花了 **0.89 ms**；并发降到每卡 1 条请求时，这笔固定整理费甚至让 MegaMoE 比分段 MC2 还慢。

翻开最新主线 [`hardware_backend/npu/moe/mega_moe.py` L292-L313](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L292-L313)，这笔整理费原封不动还在那里。每次调 `mega_moe(...)` 之前，都必须经过 `_prepare_inputs()` 对 `x`、`topk_ids` 和 `topk_weights` 做补齐、连续化与掩码整理。

再看上游相邻算子的进展，各平台的进度并不齐整。[`models/deepseek_v4_mhc.py` L787-L873](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_mhc.py#L787-L873) 中的 `mega_mhc` 目前只覆盖 AMD HIP（`flydsl_mega_mhc`）。NVIDIA GPU 侧已经合入了 `#46163`（Decode / Verify 阶段 MegaGate 直写），还有待合入 PR [`#46056`](https://github.com/sgl-project/sglang/pull/46056) 把大 batch eager prefill 的 mHC 输出直接写进 MegaMoE `sym_buffer`。Ascend 950 侧虽然刚合入了 [`#53057`](https://github.com/sgl-project/sglang/pull/53057)（CANN V2 `MhcPreSinkhorn` pre-mix 融合）和 [`#49341`](https://github.com/sgl-project/sglang/pull/49341)（A2A 共享专家融合），另有 [`#48923`](https://github.com/sgl-project/sglang/pull/48923)（draft，A5 MXFP 专家接 MegaMoE）和 [`#53385`](https://github.com/sgl-project/sglang/pull/53385)（950 原生 MXFP8 SwiGLU / RMSNorm 融合）在途，**但还没把 mHC 和 Gate 的输出直接落进 `sym_buffer`**。

[![SGLang 现行 MegaMoE 输入整理路径与 DeepInfer 零拷贝契约对比](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/03-megamoe-zero-copy-contract.svg)

*图 4　SGLang 950DT 现行 MegaMoE 仍需经过 `_prepare_inputs()` 整理；DeepInfer 把 `sym_buffer` 指针直接下沉到上游 `mega_mhc` 和 `bf16_mega_gate`，原地写完直接算。*

DeepInfer 之所以敢在 [Q&A L283-L285](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L283-L285) 断言超节点域内无论 EP 规模或 batch 大小 MegaMoE 都快于非融合路径，靠的就是这套锁死物理地址的指针契约：

1. 在 [hc.py 的 `_mega_mhc()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L220-L291) 中，单个 `deep_gemm.mega_mhc` 算子融合了前层 residual post、本层 pre mix、RMSNorm 和 MXFP8 量化，并且一核双出。BF16 输出 `y_bf16` 留给路由器门控，FP8 激活和 scale `(y_fp8, y_routed_sf)` 直接指向 [mlp.py 的 `fused_norm_cast_kwargs()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L280-L307) 提供的 `sym_buffer.x[:num_tokens]` 和 `sym_buffer.x_sf[:num_tokens]`。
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

注意力侧的融合思路完全一致。[attention_backend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py#L49-L117) 接入 `FlashMLA` 的 `fused_norm_rope_attn_rope_cast`，直接吐出 per-32 量化的 `(fp8, sf)`；[attn.py 的 `_wv_and_o_proj()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L219-L240) 用 `deep_gemm.fp8_einsum` 直出 FP8 喂给 `out_proj`，砍掉一次 BF16 写回和重量化；面向 950DT 的 V4.1-Flash 维度，[v41f_projections.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/v41f_projections.py#L29-L154) 还融合了 `v41f_qkv_lora` 和 `v41f_wv_o_proj`，Top-K 选块走原生 `deep_select.interface.topk`。

对 SGLang 950DT 来说，最稳妥的分步做法是先把 GPU 侧 `#46163 / #46056` 的 `sym_buffer` 零拷贝契约平移到 Ascend 950（配合 `#48923` 与 `#53385`），直接拿回实测那 **0.89 ms/步** 并消除低并发倒挂；第二步再接 `fused_norm_rope_attn_rope_cast` 和 `fp8_einsum` 直出 FP8。写算子接口时有一个 950DT 专属排布别搞错：**Ascend 上 UE8M0 scale 按 `torch.int16` 打包每 2 个 scale，而 CUDA 按 `torch.int32` 打包每 4 个 scale**（见 [platform.py L158](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L158) 与 [hc.py L259-L260](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/hc.py#L259-L260)）。

### 3.2 采样、校验与草稿全入图：SGLang 在途 PR 已铺开，缺口收窄到 top-k/top-p 与 SO 掩码

翻看 SGLang 最新主线 [`speculative/dspark_components/dspark_worker_v2.py` L498-L563](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L498-L563)，Decode 后半段入图并不是零基础，而是卡在两处明确限制上。

第一道限制在平台判断上。主线已经允许 NPU 开启 `DsparkVerifyEpilogue`（把 greedy accept 折叠进主模型图），但 L550-L555 创建非贪心采样入图对象 `DsparkSamplingAcceptGraph` 时，直接写死了 `and is_cuda()`，Ascend NPU 连入口都没放开。第二道限制在功能范围上。哪怕在 CUDA 上，[`dspark_sampling_accept_graph.py` L24-L25](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_sampling_accept_graph.py#L24-L25) 也只接“全采样且**不含 top-k / top-p、logit 修正或 grammar 结构化输出**”的批次。线上请求只要带了 `top_p`、`top_k` 或者 JSON schema 约束，采样和拒绝验证就会整段退回 Eager 模式。

社区围绕 NPU 后半段已经在推进三条并行线，规划前先对齐避免撞车：

- 在校验与采样算子上，[`#53224`](https://github.com/sgl-project/sglang/pull/53224) 正在把 DSpark accept 折叠进 NPU graph，[`#53002`](https://github.com/sgl-project/sglang/pull/53002) 把 verify 阶段的 `top_p_renorm_prob` 与 `top_k_renorm_prob` 融成单核（原双排序在 910B `[216, 248320]` 上耗时 25.8 ms），`sgl-kernel-npu` [`#1122`](https://github.com/sgl-project/sgl-kernel-npu/pull/1122) 消除了按 batch 重复编译采样核的开销。
- 在草稿主干与冗余同步上，[`#53778`](https://github.com/sgl-project/sglang/pull/53778) 为 950 补齐在线 MXFP8 草稿主干、LM-head 共享以及 DFlash norm / SwiGLU 融合，[`#53709`](https://github.com/sgl-project/sglang/pull/53709) 在 950 静态 verify replay 中砍掉了多余的 CPU 长度拷贝。
- 在图重放更新上，[`#53401`](https://github.com/sgl-project/sglang/pull/53401) 给 `NPUCudaGraphBackend` 加了 2-slot 乒乓异步更新，减轻图输入刷新对主机线程的阻塞。

把上面这些 PR 推合之后，对照 DeepInfer 的图 5 架构，SGLang 还差最后一块拼图：**把带 top-p / top-k 过滤、结构化输出（SO）bitmask 和拒绝采样的完整 `TargetSampling` 流程，与主模型、DFlash 草稿收进同一个 `graph_memory_pool`**。

[![Decode 全链路三图共享内存池捕获与 ZOS 异步重叠时间线](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/05-full-aclgraph-pinned-io.svg)

*图 5　DeepInfer 让主模型、TargetSampling 与 DFlash 三套设备图共用一个 `graph_memory_pool` 顺序回放，并在图内直接读取 pinned CPU 上的结构化输出掩码。*

DeepInfer 能把全采样和 SO 约束一起装进 ACLGraph，靠的是三个很具体的做法。

首先是三图共池省显存。[cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L140-L142)、[target_sampling_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L36-L106) 和 [dflash_cuda_graph_runner.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/dflash_cuda_graph_runner.py#L44-L75) 同流顺序回放并共用一个 `graph_memory_pool`，主模型吐出的大块词表 `logits` 不在图间重复占 HBM。其次是一核喂参数加图内直读 bitmask：回放前用单个 TileLang 核 [asc/prepare_verification_input.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_verification_input.py#L17-L111) 一次写入所有行级采样参数与 padding；图内的 [asc/structure_output.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L17-L78) 则借 [MappedHostMemoryTensor](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py#L12-L50) 跨总线直接读取 pinned CPU 上的 xgrammar bitmask，省掉每步 H2D 拷贝和主机同步。最后是图外记录完成事件防竞态：[target_sampling_cuda_graph_runner.py L102-L105](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L102-L105) 刻意把 `self.replay_done.record()` 放在**图外**触发，防止等待静态图内事件导致 CPU 过早复写下一轮 bitmask 缓冲。

移植到 950DT 时还有两处平台差异需要提前绕开：ACLGraph 当前不支持 `keep_graph=True`（见 [cuda_graph_runner.py L125-L126](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L125-L126)），而且图内插桩计时器 [graph_timer_asc.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/graph_timer/graph_timer_asc.cpp#L7-L19) 在 NPU 上还是空桩。

### 3.3 变长置信度投机验证：SGLang 已有 `compact` 规划器，卡在 PD `STATIC` 门禁

DSpark 草稿模型会给每个草稿 token 打一个置信度分。定长验证（每次固定验 5 个草稿）的问题在于，低置信度草稿大概率会被拒绝，把主模型的验证算力耗在了无效位置上。DeepInfer 在 [Q&A L309-L316](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L309-L316) 公开了 Open-PerfectBlend（EP64/DP64）的实测对照，变长把每步平均验证草稿数压低约 30%，平均接受长度几乎不变，并发上去后净收益很明显：

| 单卡并发（seqs/rank） | 定长-5 平均验证长 | 变长平均验证长 | 定长-5 接受长 | 变长接受长 | 变长相对定长-5 吞吐收益 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 5.00 | 4.44 | 3.32 | 3.24 | -1.5% |
| 32 | 5.00 | 3.65 | 3.25 | 3.17 | +1.6% |
| 48 | 5.00 | 3.94 | 3.30 | 3.26 | +3.6% |
| 60 | 5.00 | 3.58 | 3.30 | 3.21 | **+5.4%** |
| 72 | 5.00 | 3.24 | 3.29 | 3.12 | **+6.7%** |
| 96 | 5.00 | 3.24 | 3.30 | 3.15 | **+11.0%** |

在 950DT 线上约 54 并发附近，这已经落在 +4%–5% 正收益区；并发推到 96 时能到 +11.0%。

查 SGLang 最新主线 [`speculative/dspark_components/dspark_planner.py` L226-L520](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_planner.py#L226-L520) 可以确认，SGLang 其实已经写好了 `compact` 变长规划器、Overlap 预计算预算以及设备端 `RaggedVerifyLayout.from_verify_lens_device`（算法拆解见本站 [DSpark 自适应 Verify 拆解](../speculative-decoding/deepseek-v4-dspark-adaptive-verify-scheduler.md)）。真正卡住线上的是 [`arg_groups/deepseek_v4_hook.py` L411-L425](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L411-L425) 里的一条硬门禁：**PD 分离模式下的 DeepSeek-V4.1 DSpark 目前强制要求 `RaggedVerifyMode.STATIC`（定长验证）**。

解开 PD 门禁的同时，DeepInfer 在 [mtp_varlen.hpp L172-L334](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/mtp_varlen.hpp#L172-L334) 和 [asc/schedule_mtp_varlen.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py#L17-L160) 里有三处实现很值得吸纳进 `dspark_planner.py`：

- 开启异步调度（ZOS）后，CPU 规划第 `N` 步时，第 `N-1` 步的置信度还没传回主机。DeepInfer 用 `schedule_cnt / process_cnt` 错开两拍，CPU 只拿已回传的 **第 `N-2` 步置信度**定出全组统一总图档 `total_q`；每条请求具体验几行，推迟到 NPU 单核现场读显存里最新的 **第 `N-1` 步置信度**（做累积乘积、全局排序取 top-k 与 remap scatter），再经 mapped pinned buffer 回写 `seqlens_q_cpu`。
- 离线标定的 SPS 表在上下文长度变化后会失准，DeepInfer 用 `ForwardRuntimeEstimator` 在线维护 `(forward_ms - baseline_ms) / graph_size` 的双堆动态中位数，实时校准每档图耗时的斜率漂移。
- DP 组内选图提供 `simple`（取上中位数并钳位到最大请求数）和 `complex`（在候选区间 `[min_q, max_q]` 上对预期产出做 `AllReduce SUM`、对耗时做 `AllReduce MAX`，挑全局吞吐最大档）两种模式。

## 四、给 1.24:1 的 Prefill 减负：1GB HBM 大页、解锁 YOCO 骨架与 DP 动态 Chunk

把视线切到 Prefill 端（平均 98.44K 上下文、2.76K 非命中后缀），对照 `sglang@c92a64a1` 后发现的预期差最大：**很多人以为是纯空白的 YOCO 截断和二次动态 Chunk，SGLang 主线里都已经有了骨架；真正全仓空白的反而是最容易落地的 1GB HBM 大页 KV**。

### 4.1 NPU HBM 1GB 独占大页 KV Cache：全仓纯空白的 P0 快赢项

先划清一个很容易看混的边界。全仓检索 `sglang@c92a64a1` 和全部在途 PR 可以确认：SGLang 通过 `#50676` 和 [`mem_cache/pool_host/npu_host_memory.py` L14-L73](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/mem_cache/pool_host/npu_host_memory.py#L14-L73) 已经支持把 `2MB / 1GB hugetlb` 用于 **Host 侧 HiCache 内存池**；但 **NPU 设备侧 HBM 的 KV Cache 池仍然默认走 `torch.empty`（`NPUCachingAllocator`），全仓没有任何 `ACL_MEM_MALLOC_HUGE1G_ONLY` 或 `aclrtGetMemInfo(ACL_HBM_MEM_HUGE1G)` 调用，也没有任何在途 PR**。

物理收益的账很好算。在接近 100K 的长上下文稀疏 MLA 访问下，一块 64 GB 的 HBM KV 池按 2MB 页切分会产生 **32,768 条**页表项，稀疏注意力随机跳读历史块时极易反复触发 TLB miss；换成 **1GB 独占大页**后，整个 64 GB 池只需要 **64 条**页表项，单条 TLB 覆盖面放大 512 倍。

DeepInfer 的整套实现不到百行，分成三步：

1. [asc_utils.cpp 的 `alloc_tensor()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L83-L103) 在 `is_kvcache=true` 时按 1 GiB 向上对齐，显式传入 `ACL_MEM_MALLOC_HUGE1G_ONLY`：

```cpp
// deepinfer/csrc/asc_utils.cpp L88-L93
const aclrtMemMallocPolicy policy =
    is_kvcache ? ACL_MEM_MALLOC_HUGE1G_ONLY : ACL_MEM_MALLOC_HUGE_FIRST;
const size_t request =
    round_up_page_size(size, is_kvcache ? kHuge1GPageSize : kRequestAlignUnit);
const aclError ret = aclrtMalloc(&ptr, request, policy);
```

2. [platform.py 的 `get_free_1g_bytes()`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L176-L238) 用 `ctypes` 直接调 `libascendcl.so` 的 `aclrtGetMemInfo(ACL_HBM_MEM_HUGE1G=10)`，探测每张卡真实的 1G 剩余大页池。
3. [base.py L261-L289](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/base.py#L261-L289) 对各 rank 的 1G 可用块数做 `all_reduce(MIN)`，防止单卡碎片引发 OOM。

这里直接引用 DeepInfer 社区的一个真实排雷案例。[`DeepInfer PR #331`](https://github.com/deepseek-ai/DeepInfer/pull/331) 指出，`base.py` 计算普通 KV 块数时虽然 docstring 写着取所有 worker 的最小值，代码实际却写了 `all_reduce(SUM)` 取均值，一旦某张卡碎片偏多或激活峰值偏高就会直接 OOM，只有 1G 大页分支才是对的 `MIN`。我们往 SGLang 移植时，千万别把前半段均值逻辑照抄过来：在 `sgl-kernel-npu` 暴露一个 `alloc_huge1g_tensor`，在 SGLang NPU `TokenToKVPool` 初始化时全链路严格按 `all_reduce(MIN)` 对齐 1 GiB 池，1–2 天就能在 64K–128K 长上下文上跑出干净对照，且与任何在途 PR 零冲突。

### 4.2 YOCO SWA 有界重放：SGLang 主线已有骨架，但两道门禁挡住了 Ascend 950

DeepSeek-V4.1-Flash 采用 YOCO（You Only Cache Once）因果编码器-解码器架构。前半部分编码器产出全局块 KV，后半部分 20 层解码器的全局块 KV 直接由编码器末层隐藏态投影得到，每层只需维护 128-token 的 SWA 局部滑动窗口。

如果按常规方式精确还原 20 层解码器的 SWA，每层往前看 128 个 token，20 层叠加的感受野要倒推重算 **2,560 个 token**。而开启有界重放（`compact` 模式，只保留末尾 140 个 token 进入后半部分解码器，并把注意力窗口截断在重放段内：`max(s, i - 127) .. i`），重算代价就变成与上下文长度和层数无关的常数，[Q&A L235-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L235-L246) 给出的结论是**总 Prefill 计算量砍掉将近一半**（实现见 [yoco.py L112-L144](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/yoco.py#L112-L144)）。

[![YOCO SWA 有界重放与 ZOS 变长投机验证双机制示意](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-and-varlen-mtp.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/07-yoco-swa-and-varlen-mtp.svg)

*图 6　上：YOCO 边界 `compact` 截断只保留末尾 140 token 进入解码器层；下：ZOS 下变长投机验证的 CPU / NPU 时序解耦。*

很多人以为 SGLang 还没有 YOCO 有界重放，查 `sglang@c92a64a1` 会看到完全不同的情况。

主线核心模块其实已经在里面了。[`models/deepseek_v4_replay_tail.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/models/deepseek_v4_replay_tail.py#L1-L10) 已经实现了 Decoder SWA 有界重放，Encoder SWA 有界重放也已就位。在途 PR 里，[`#54431`](https://github.com/sgl-project/sglang/pull/54431) 正在对齐 DeepInfer 的做法，开启 Decoder bounded replay 后让 HiCache 只备份前 20 层编码器 SWA，直接省掉一半 Host SWA 缓存；[`#43009`](https://github.com/sgl-project/sglang/pull/43009) 和 [`#51749`](https://github.com/sgl-project/sglang/pull/51749) 分别补 SWA 逐出重算和 PD-prefill CP 联用；[`#46920`](https://github.com/sgl-project/sglang/pull/46920) 也在推进相关路径。

Ascend 950 真正吃亏的地方，是被两处平台门禁硬拦在了外面。在 [`arg_groups/deepseek_v4_hook.py` L469-L482](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L469-L482)，`enable_decoder_swa_bounded_replay` 自动开启条件写成 `get_platform().is_cuda or get_platform().is_hip`，Ascend NPU 默认关闭；同文件 [L335-L343](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L335-L343) 对 `enable_encoder_swa_bounded_replay` 更直接，CUDA 和 gfx950 以外的硬件直接抛 `ValueError` 拒绝启动。

因此 950DT 在 SGLang 上完全不需要重写 YOCO 截断，真正要干的是三件具体的活：适配 NPU 注意力与图捕获路径并解开上述两道门禁；借鉴 DeepInfer [cache_engine.py L160-L246](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L160-L246) 的 `StateBlock` 低高地址分区布局，让 P→D 搬整块、落盘按长度截断头部；参考 DeepInfer [`examples/yoco/yoco_equiv.py`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/yoco/README.md) 建一套两级验收（L1 秒级校验 SWA pivot 与可见区间，L2 八卡 teacher-forcing 逐元素比对 logprob 和 DFlash 置信度），同时避开 [`DeepInfer PR #337`](https://github.com/deepseek-ai/DeepInfer/pull/337) 发现的 compact 路径重复分配 pinned 区间缓冲的额外主机开销。

```text
低地址 ───────────────────────────────────────────────── 高地址
[ stored region: 前 20 层编码器 SWA ] [ dropped region: 解码器 SWA | 压缩边界累加器 ]
|<─────── state_size_to_disk ──────>|
```

DeepInfer 里每条请求的落盘区大小 `state_size_to_disk = 20 × 134 × 528 B = 1,415,040 B`（约 1.35 MB），每层多留的 6 个环形缓冲槽（`134 = 128 + 6`）刚好吸收投机解码跨越 128 边界时最多 5 个 token 的越界。因为 SGLang 主线骨架已经齐备，950DT 解锁 YOCO SWA 重放的剩余工作量远小于从零实现，优先级应直接提上 **P0**。

### 4.3 二次代价动态 Chunk 与为什么 DeepSeek 线上暂不开 CP

常规 Chunked Prefill 固定一个 token 上限（如 16K 或 32K），但在长短前缀混跑的 DP 组里，同样算 4K 新 token，带着 100K 历史前缀的卡和带着 4K 前缀的卡耗时差得很远（参见本站 [Prefill chunk 选型分析](deepseek-v4-prefill-chunk-size-selection.md)）。

这里很容易冒出一个疑问：为什么不直接开 Context Parallel（CP）把长序列拆匀？DeepSeek 在 [Q&A L65-L69](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L65-L69) 给了很务实的线上经验。CP 虽然能压低单条长请求的尾 TTFT，但端到端实测最多比 DP 慢 **5%**，而且会增加内核、通信和 CPU 开销，反而容易把 MoE 的专家并行均衡搞差。因为 V4.1 本身速度足够快，他们线上暂不开 CP，而是靠四档长度分桶（`<16K / 16–64K / 64–256K / ≥256K`）加上二次代价模型 `cost(q, c)` 在 DP 组内做 `AllReduce MIN` 来压平耗时。

核对 SGLang 主线 [`managers/scheduler_components/dynamic_chunk_sizer.py` L38-L90](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/managers/scheduler_components/dynamic_chunk_sizer.py#L38-L90) 与 [`managers/scheduler.py` L4805-L4810](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/managers/scheduler.py#L4805-L4810)，SGLang **已经内置了基于二次延迟拟合的 `DynamicChunkSizer`**，只是目前仅用于 **PP（Pipeline Parallel）** 流水线均衡。复用这套现成拟合器，把时间预算反解最大 `q` 扩展到 **DP 组内做一次 `AllReduce MIN` 对齐**，再参考 [worker.py L89-L197](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L89-L197) 补齐 Prefill 末块到 Decode 首步的设备端直连，3–5 天就能落地。

## 五、超节点通信、aarch64 主机加固与 950DT 一手暗坑

### 5.1 动态 EPLB 搬运换底：SGLang 仍在走 `batch_isend_irecv`，UDMA GET 是另一处纯空白

先看两边实测数字的对比。DeepSeek 在 [Q&A L123-L132](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L123-L132) 披露了线上宽专家并行的稳态均衡度 `moe_lb`（最慢卡 / 平均耗时）：Prefill（每卡 4 个冗余专家、100 步统计窗、每 1,000 步重排）跑出 **1.045–1.074**；Decode EP64（每卡 1 个冗余专家取整到 7 专家/卡、1,000 步统计窗、每 10,000 步重排）跑出 **1.090**。

而翻开 SGLang 最新主线 [`hardware_backend/npu/eplb.py` L425-L429](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/eplb.py#L425-L429)，NPU 动态 EPLB 搬运专家权重至今仍然走 `torch.distributed.batch_isend_irecv`（HCCL 双边 P2P）。本站此前在 [Ascend PD 分离动态 EPLB 选择性迁移设计](ascend-pd-dynamic-eplb-selective-migration-design.md) 里记录过真实 trace：早期 950DT 上一次重排把 `VERIFY → DRAFT` 宿主间隔拉到了 **1,687.56 ms**（正常中位数仅 20.74 ms），其中 **480 次 HCCL 批量收发并集就占了 1,557.84 ms**。

看 SGLang 社区的在途工作，控制面和调度壳子其实走得很快：[`#53290`](https://github.com/sgl-project/sglang/pull/53290) 做了 NPU 动态间隔自适应调优（8 卡实测自动切 `D128` 提升 +29.4%）；[`#50975`](https://github.com/sgl-project/sglang/pull/50975) 已合入 NPU LPLB；[`#45282`](https://github.com/sgl-project/sglang/pull/45282) 搭了非阻塞后台 migrator 框架；`sgl-kernel-npu` [`#1009`](https://github.com/sgl-project/sgl-kernel-npu/pull/1009) 也开始在 DCP 场景引入 SHMEM 核。**但在 EPLB 权重搬运传输层，SGLang 和 `sgl-kernel-npu` 目前都没有 UDMA 单边异步 GET 的 PR**。

[![EPLB 专家权重搬运：常规 HCCL 批量 P2P 对比 950DT ACLSHMEM UDMA 单边异步 GET](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/04-eplb-udma-vs-hccl-p2p.svg)

*图 7　常规 HCCL 批量 P2P 依赖双边握手排队；DeepInfer 用紧凑 SoA 描述符表驱动单个 AscendC 核发起多 QP 单边 UDMA GET，并在独立 `_remote_stream` 上重叠。*

DeepInfer 在 [udma_copy.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L52-L224)、[udma_copy.asc](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc#L18-L56) 和 [shuffle_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L94-L220) 里给出了一套约 500 行、高度自包含的 950DT 传输实现。单机 ≤8 卡开 **4 个 direct MESH QP** 分摊到 `NET_LAYER_0/1`，跨机超节点 >8 卡切 **1 个 CLOS QP** 按 peer 并行。Host 侧把待搬专家槽位按 `src_rank` 分组并按字节数降序打包进连续的 SoA 描述符表；设备侧只起一个 AscendC 核，按 `block = peer_index * qp_count + qp_idx` 独占一条 QP，扣除本机 `local_heap` 基址加上对端 `remote_heap` 后，直接发起单边 `aclshmemi_udma_read`：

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

Python 侧 [NpuUdmaShuffleOps.remote_read()](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L191-L220) 把远端 GET 丢进独立的 `_remote_stream`，与本卡本地拷贝和下层规划并行重叠。把这套传输后端嵌进 SGLang `hardware_backend/npu/eplb.py`，和 `#53290`（决定何时少搬）、`#45282`（非阻塞框架）以及我们之前做的 [物理存储直接搬运重构](ascend-eplb-physical-storage-migration.md) 正交叠加，就能把“少搬”和“快搬”真正凑齐。前置依赖是按 [build_shmem.sh](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/scripts/build_shmem.sh#L23-L25) 编译带 `ACLSHMEM_UDMA_SUPPORT=ON` 和多链路支持的 `cann_shmem`，并保证待重排专家权重连续存储且 2MB 镜像对齐。

### 5.2 aarch64 主机加固：承接已合入的 `#53731` 与 `npu_host_memory.py` 补齐三处细节

主机侧不用从头来。SGLang 在 2026-11-28 刚合入 [`#53731`](https://github.com/sgl-project/sglang/pull/53731)，已经实现基于 `npu-smi info -t topo` 的进程级 P-core 绑核（`SGLANG_NPU_AFFINITY_PCORES_PER_PROC`）；[`mem_cache/pool_host/npu_host_memory.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/mem_cache/pool_host/npu_host_memory.py#L14-L62) 和 [`ple.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/ple.py#L82) 也已经用上了 `aclrtHostRegister(ACL_HOST_REGISTER_MAPPED)`。

从 DeepInfer 里只需要补齐三处 950DT 专属细节，总工作量大约 2–3 天：

1. 在导入 `torch_npu` 前强制往 `PYTORCH_NPU_ALLOC_CONF` 注入 `pinned_mem_register:True`，同时明确断言拦截冲突项 `pin_memory_expandable_segments:True`（见 [platform.py L107-L116](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L107-L116)），并把现有的 `aclrtHostRegisterV2` 从 HiCache 复用推广到采样和 SO bitmask 缓冲。
2. 在 950DT 拓扑解析上参考 [deep_cluster/hardware/ascend.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deep_cluster/hardware/ascend.py#L65-L176) 补齐 `/sys/class/ubcore/udma*` 直读和 `MPOL_BIND` 内存绑定策略；同时吸取 [`DeepInfer PR #129`](https://github.com/deepseek-ai/DeepInfer/pull/129) 的容器踩坑经验，当 `npu-smi info -t topo` 和 `ubcore` 同时缺失时，退回经 `npu-smi info -m` 加 `info -t board` 读取 PCI sysfs `numa_node`，避免容器内直接抛 `RuntimeError`。
3. 多进程共享显存时补全 [asc_utils.cpp L32-L72](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L32-L72) 的 2MB 地址与长度对齐校验，以及 `DISABLE_PID_VALIDATION` / `ENABLE_PEER_ACCESS` 标志，避开经典的 `507899` 报错。

### 5.3 TileLang-Ascend、批不变性与 950DT 实战避坑清单

算子工具链上，`sgl-kernel-npu` 已经与 DeepInfer 汇合。2026-11-30 开启的 [`sgl-kernel-npu #1134`](https://github.com/sgl-project/sgl-kernel-npu/pull/1134) 正式引入 **TileLang-Ascend `arch35` 后端**来写 Hyper-Connection、QSA 和 RMSNorm，[`#1032`](https://github.com/sgl-project/sgl-kernel-npu/pull/1032) 在搭 A5 TileLang CI runner，[`#1094–#1107`](https://github.com/sgl-project/sgl-kernel-npu/pull/1107) 则在集中补齐 Ascend 950 C8 CopySFA、Quant Lightning Indexer 和稀疏 KV offload 核。沿着 `#1134` 把 DeepInfer [asc/kv_quant.py L34-L105](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py#L34-L105) 里的免除法 8 项寄存器 LUT 量化技巧搬进来很自然。

批不变推理方面，SGLang 主线走得比很多同学预想的更靠前：[`hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L1-L114) 已经接入 `sgl_kernel_npu.operators.batch_invariant` 的 `mm`、`matmul`、`reduce_mean`、`log_softmax`、`rms_norm` 与带图更新 handler 的 `fused_infer_attention_score_batch_invariant`，在途 PR [`#50295`](https://github.com/sgl-project/sglang/pull/50295) 和 [`#54335`](https://github.com/sgl-project/sglang/pull/54335) 正在补 RL 确定性测试和 V4 decoder tail 路径（数学根因见本站 [换个 batch 为什么答案会变](same-prompt-different-batch-numerics.md)）。我们只需参照 DeepInfer [asc/fused_sample.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L22-L178) 补齐固定词表分块归约与无状态确定性采样收尾即可，同时记住开启确定性模式通常要让位一部分激进融合核（DeepInfer 开启后就会关闭 `v41f_*` 融合）。

如果团队接下来要在真机上复现 DeepInfer 950DT 或移植上述代码，下面四个来自 DeepInfer 官方文档和社区的实测暗坑值得提前避开：

1. **`bisheng` 与 GCC 12 `stl_pair.h` 编译冲突。** 在 [`DeepInfer Discussion #308`](https://github.com/deepseek-ai/DeepInfer/discussions/308) 里，社区开发者在 8×Ascend 950DT（`dav-3510`、openEuler aarch64、CANN 9.2.1、`bisheng` clang 15.0.5）上按 README 编译了 GCC 13.4 并放在 `PATH` 最前面，编译 `DeepSelect/kernel.asc`（`-std=c++20 --npu-arch=dav-3510`）依然报错。原因是 `bisheng` 基于 Clang，查找 `libstdc++` 头文件时不看 `PATH` 而会去扫系统默认路径 `/usr/include/c++/12`，必须显式指定 `--gcc-toolchain` 或替换系统 libstdc++；另附 [`DeepInfer PR #372`](https://github.com/deepseek-ai/DeepInfer/pull/372) 发现的 `.asc` 增量编译缓存漏扫 Make 转义头文件问题，改完头文件后若结果异常要手动清缓存。
2. **TileLang 首次冷编译超过 20 分钟。** DeepInfer [examples/README.md L28](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L28) 明确注明，Ascend 首次运行编译模型和图像算子可能耗时超过 20 分钟（回归测试超时因此设到了 60 分钟，而 NVIDIA 只要 10 分钟）。SGLang 沿 `sgl-kernel-npu #1134` 引入 TileLang-Ascend 后，线上镜像必须把 AOT 产物或持久化 JIT 缓存提前打进去。
3. **Profiler 残留降速与 LB 刷盘抖动。** [examples/README.md L79-L86](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#L79-L86) 记录了两个极易污染压测口径的现象。一是 `PROFILE=1` 退出后，设备仍残留 **7%–11% 的性能下降**（`bsz=1` 实测），而 trace 内部的单步耗时更会虚高近 **50%**，所以必须先跑完纯吞吐窗口再在进程末尾挂 Profiler；二是 MoE LB 统计刷盘（`EP all_gather`）会带来十几毫秒抖动，测稳态 SPS 时要把撞上 flush 的采样间隔踢出窗口。
4. **不要把 Ascend 950 的 BF16 Cube 峰值写死成 432 TFLOP/s。** [`DeepInfer PR #170`](https://github.com/deepseek-ai/DeepInfer/pull/170) 查了 CANN 的 `data/platform_config` 指出，同属 950 系列的不同子型号 Cube 核数和频率差异很大：`Ascend950PR_9589 / 958b` 与 `Ascend950DT_9581..9588` 是 32 核 @ 1650 MHz（432 TFLOP/s），`Ascend950DT_9571` 只有 28 核 @ 1650 MHz（**378 TFLOP/s**，硬编码高估 14%），`Ascend950PR_9599` 有 36 核 @ 1800 MHz（**530 TFLOP/s**，硬编码低估 18%）。在 SGLang 里写 Roofline 或代价模型时务必从 CANN 动态读取。

## 六、校准后的移植优先级总表、SGLang 反超线与落地排期

扣除 `sglang@c92a64a1` 已合入代码与在途 PR 覆盖的部分后，10 项移植点的真实剩余工作量和排期发生了明显变化：YOCO SWA 有界重放因为可以复用主线骨架直接升入 P0，主机绑核与批不变性降为 2–3 天的轻量收尾。

[![结合 SGLang 最新代码与待合入 PR 的 DeepInfer 950DT 移植矩阵](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)](../../assets/deepinfer-ascend-950dt-to-sglang-porting-analysis/06-porting-roi-matrix.svg)

*图 8　扣除 SGLang 主线已合入与在途 PR 覆盖部分后，10 项移植点与 Engram Host Offload 抢跑线的四象限分布。*

| 排名 | 梯队 | 移植点 | SGLang `c92a64a1` 与待合入 PR 现状 | 950DT 真实剩余工作量与净收益依据 |
| :---: | :---: | :--- | :--- | :--- |
| 1 | P0 | NPU HBM 1GB 独占大页 KV + 全 rank `MIN` 对齐 | **全仓空白、无在途 PR**（`#50676` 仅覆盖 Host HiCache 池） | 极低（1–2 天）；64 GB 池页表项 32,768 → 64，直击 100K 长上下文 TLB miss（注意避开 DeepInfer `#331` 的均值坑） |
| 2 | P0 | MegaMoE 零拷贝契约 + 950 融合大核 | 主线已合 `#53057 / #49341`；GPU 有 `#46163 / #46056 [open]`；950 侧有 `#48923 / #53385 [open]`，但 `mega_moe.py` 仍走 `_prepare_inputs()` | 中（1–3 周，分步做）；直接回收实测 **0.89 ms/步** 整理费并消除注意力 BF16 往返 |
| 3 | P0 | 950DT 解锁 YOCO Decoder & Encoder SWA 有界重放 | 主线**已有** `deepseek_v4_replay_tail.py`，但 `deepseek_v4_hook.py` 拦截了 NPU；`#54431 / #43009 / #51749 / #46920 [open]` 在途 | 中（1–2 周，复用骨架）；DeepSeek 实测总 Prefill 算力省近半，直接缓解 1.24:1 失衡 |
| 4 | P0/P1 | EPLB 搬运换底：ACLSHMEM + UDMA 单边异步 GET | `npu/eplb.py` 仍走 `batch_isend_irecv`，**无 UDMA PR**；控制面有 `#53290 / #45282 [open]`，LPLB 已合 `#50975` | 中（1–2 周）；直击实测耗时 **1,557.84 ms** 的 480 次 HCCL P2P，稳住 `moe_lb` 1.05–1.09 |
| 5 | P1 | TargetSampling + SO Bitmask + DFlash 全入共享池 ACLGraph | `DsparkSamplingAcceptGraph` 硬编码 `is_cuda()` 且不接 top-k/top-p/SO；已有 `#53224 / #53002 / #53709 / #53778 / #53401 [open]` | 中（推合 PR + 1–2 周补齐采样入图）；压掉 23 ms 步长里 aarch64 的后半段发射与掩码拷贝气泡 |
| 6 | P1 | aarch64 主机加固（`pinned_mem_register`、`ubcore`、`ACL IPC`） | 已合 `#53731`（`npu-smi` 绑核），HiCache 已有 `aclrtHostRegister(MAPPED)` | 极低（2–3 天）；补 `pinned_mem_register:True` 校验、`MPOL_BIND` / PCI 兜底与 IPC 2MB 对齐 |
| 7 | P1 | `DynamicChunkSizer` 从 PP 扩到 DP 组 + Prefill 末块直连 | 主线已有面向 PP 的二次模型 `DynamicChunkSizer`，缺 DP 组 `AllReduce MIN` | 低（3–5 天）；缓解混合前缀长度下 DP 组快卡等慢卡的同步尾延迟 |
| 8 | P2 | 解禁 PD 变长投机校验 + 在线斜率与 ZOS 设备重算 | 主线已有 `dspark_planner.py` `compact` 骨架，但 `deepseek_v4_hook.py` L412 锁死 PD 为 `STATIC` | 中（1–2 周）；DeepSeek Open-PerfectBlend 实测并发 60 **+5.4%**、96 **+11.0%** |
| 9 | P2 | TileLang-Ascend 950 算子链 + 寄存器 LUT 量化 | **`sgl-kernel-npu #1134 [open]`** 与 `#1032` 已开局引入 TileLang-Ascend `arch35` | 中（含 AOT/JIT 缓存）；降低非 GEMM 维护成本，必须提前防 20+ 分钟首次冷编译 |
| 10 | P2 | 950DT 批不变与确定性采样收尾 | 主线**已有** `npu_batch_invariant_ops.py`，`#50295 / #54335 [open]` 补测试与边界 | 极低（2–3 天）；仅补采样侧固定分块归约与无状态确定性 PRNG 对齐 |

### SGLang 已经起跑的反超线：950DT Engram Host UVA Offload

回到开头 53.7 对 74.7 的并发差距。DeepInfer 在 Ascend 950DT 上至今把 Engram 写死为全驻 HBM（[environ.py L155](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/environ.py#L155)），还没做 NPU 侧的 CPU Offload。

检查 SGLang 主线 [`layers/engram.py` L738-L782](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/layers/engram.py#L738-L782)，当前 `_HostTable` 确实也还停在 `cudaHostRegister`（CUDA 专用）。但 SGLang 社区已经在 Ascend 950 上抢先动起来了：

- 2026-12-01 开启的 [`sgl-kernel-npu #1138`](https://github.com/sgl-project/sgl-kernel-npu/pull/1138) 新增了 `mapped_engram_gather`，支持直接通过 `int64` mapped-host 基址查表，同时覆盖 `E4M3FN` 和 `INT8` 载荷加 packed E8M0 scale。
- 配套的 [`sglang #52582`](https://github.com/sgl-project/sglang/pull/52582)（draft）正在新增 `hardware_backend/npu/dsv4/engram_host_uva.py`。
- 外加 [`#53837`](https://github.com/sgl-project/sglang/pull/53837)（950 融合 Engram gate）和 [`#53702`](https://github.com/sgl-project/sglang/pull/53702)（消除 E8M0 `int64` LeftShift，原理见本站 [Engram 乘法替代左移拆解](engram-e8m0-int64-leftshift-ascend-950.md)）。

只要把 `#1138 + #52582` 推合，并把 `_HostTable` 的 FP8 / MXFP4 路径切到 `aclrtHostRegister(ACL_HOST_REGISTER_MAPPED)`，SGLang 就能比 DeepInfer 更早在 950DT 上腾出这批常驻 HBM，直接拓宽单卡 KV 与并发余量。

### 两块明确不要从 DeepInfer 照搬的代码

**离线 `LLMEngine` 与 C++ `Scheduler` 外壳不要搬。** DeepInfer 开源版剥离了在线 API、前缀树缓存和完整 PD 编排，而且如 [`DeepInfer Discussion #224`](https://github.com/deepseek-ai/DeepInfer/discussions/224) 实测所示，纯 EP 架构在低并发下存在 7 ms/步地板。SGLang 的 RadixAttention、Overlap Scheduler、PD 分离、TP/EP 灵活组合、HiCache / Mooncake 以及 `#53290` / `#45282` 的动态 EPLB 控制面已经远比它完整，我们只抽取 950DT 底层原语嵌进 SGLang。

**[patch_imports.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/npu_ops/patch_imports.py#L96-L142) 的 `builtins.__import__` 全局劫持与 `transfer_to_npu` 重定向也不要搬。** 单模型家族引擎用 import hook 把 `torch.cuda` 伪装成 `torch.npu` 能省早期迁移代码，但放进承接数十种模型与多后端的 SGLang 会制造极高的排障成本。所有 950DT 逻辑都应继续走 SGLang 显式的 `hardware_backend/npu`、`AttentionBackend`、`FusedMoE` 和 `EPLB` 分发入口。

### 给内部团队的按周落地排期

按当下 `sglang@c92a64a1` 与在途 PR 的进度，分成三个阶段推进最省摩擦。

第 1 周先抓纯空白快赢项并协同推合在途 PR。独立开发并验证 `#1 HBM 1GB 大页 KV`（严格按 `MIN` 对齐，在 128K 场景测 TLB 与 TTFT 变化）和 `#6 aarch64 主机三项加固`，同时跟进社区推合 `#53224 / #53002 / #53709 / #53778` 以及 Engram 反超线 `sgl-kernel-npu #1138 + sglang #52582`。

第 2 至 3 周并行啃下三块真正拉开代差的硬骨头：解锁 `#3 950DT YOCO SWA 有界重放`（复用 `deepseek_v4_replay_tail.py` 并跑通 L1/L2 logprob 对齐验收），落地 `#2 MegaMoE 零拷贝契约`（把 `#46056` 的 `sym_buffer` 直写平移到 950，直接验 0.89 ms/步整理费归零），以及开发 `#4 ACLSHMEM UDMA EPLB 传输后端`（验证 480 次搬运从秒级压到毫秒级，并与 `#53290` 联调）。

第 4 周起收口长尾收益和工具链：把带 top-p / top-k 与 SO bitmask 的完整 `TargetSampling` 装进共享池 ACLGraph（`#5`），把 `DynamicChunkSizer` 扩到 DP 组（`#7`），解禁 PD 分离下的 DSpark 变长验证并接入在线斜率校准（`#8`），最后在 `sgl-kernel-npu #1134` 的 TileLang-Ascend 流水线里补齐镜像级 AOT / JIT 缓存（`#9`）。

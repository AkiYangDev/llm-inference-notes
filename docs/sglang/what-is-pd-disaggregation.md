# 什么是 PD 分离？为什么大模型推理要把 Prefill 和 Decode 拆到不同机器

做过在线大模型服务的人，几乎都遇到过一种让人头疼的抖动：平时几十个用户正在流畅地看流式吐字，每隔 15 毫秒蹦出一个词；突然有人丢进来一份 64K 字的长文档，瞬间全集群所有正在生成的对话一起卡住一两秒，等那份长文档算完才恢复流畅。

问题出在传统的 **PD 混部（Colocated Serving）** 上。我们在[Prefill 与 Decode 为什么性能不同](../fundamentals/prefill-vs-decode-performance.md)里拆解过：Prefill（吃进 Prompt）是一场重算力的百米冲刺，Decode（逐字生成）是一场重带宽、重节奏的马拉松。把这两个性格完全相反的阶段硬塞在同一批卡上跑，它们必然互相抢算力、抢显存、抢调度预算。

**PD 分离（Prefill-Decode Disaggregation）** 的解法非常直截了当：把集群拆成两个专业资源池。**Prefill（P）池**专门负责一口气啃完长 Prompt、算出初始 KV Cache 和第一个输出词；算完后立刻通过高速网络把 KV 状态交给 **Decode（D）池**，由 D 池接管后续平稳的流式吐字。

```mermaid
flowchart TD
    subgraph COLO["传统 PD 混部（同一批卡同时跑 P 和 D）"]
        C1["Decode 稳步吐字 -> 突然插进 64K Prefill -> 全员卡顿 -> 恢复 Decode"]
    end

    subgraph DISAGG["PD 分离（独立资源池 + 高速 KV 交接）"]
        R["前端 Router"] --> P["Prefill 实例池（专攻高算力与 TTFT）"]
        P -->|"高速网络搬运 KV Cache + 首 Token"| D["Decode 实例池（专攻低延迟与稳定 TPOT）"]
        D --> U["平稳流式输出给用户"]
    end
```

下面从零开始，用图示和具体数字讲清：混部到底难受在哪、为什么有了 Chunked Prefill 还要拆、一条请求跨机交接究竟发生什么、以及 PD 分离必须算清的三笔新成本。

<details markdown="1">
<summary>源码基线与讨论范围说明</summary>

文中涉及的 SGLang PD 分离语义参考 `sgl-project/sglang @ 5c69e32abe013fa1b913022682a3104c79105f37` 及同版本的 [PD Disaggregation 文档](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/docs/docs/advanced_features/pd_disaggregation.mdx)。文中的网络传输耗时估算用于建立数量级直觉，不代表特定集群的实测成绩。

</details>

## 一、混在一起跑到底有什么问题？

在 SGLang 的官方 PD 分离文档里，合设调度最痛的矛盾被归结为两类干扰，再加上底层硬件配置目标的天然冲突，一共是三道坎。

### 1. Prefill 打断干扰（Prefill Interruption）

正在流式输出的请求，每一轮 Decode 只需要十几毫秒。一旦同一台机器上插进来一条 32K 或 64K 的长 Prompt，整张卡的算力和调度周期立刻被长 Prefill 独占，其他正在吐字的请求被迫原地停摆，用户肉眼看到的就是“字突然卡住不出了”，监控上表现为 TPOT 尾延迟剧烈抖动。

### 2. DP Attention + MoE 下的跨卡偏斜（DP Attention Imbalance）

在多卡分布式推理里（尤其是开了 DP Attention 和 MoE 的模型），混部还会放大多卡木桶效应：假设 4 个 DP 组里有 1 个组恰好接了一条 64K 长 Prefill，其余 3 个组都在跑极轻量的 Decode。走到 MoE 层需要跨卡同步时，跑完 Decode 的 3 个组只能干等那 1 个慢组把长 Prefill 算完。

```mermaid
flowchart LR
    subgraph INT["痛点 1：单机时间线打断"]
        T1["Decode"] --> T2["Decode"] --> T3["64K 长 Prefill（抢占数百毫秒）"] --> T4["Decode（TPOT 出现大尖刺）"]
    end

    subgraph IMB["痛点 2：DPA + MoE 跨卡干等"]
        DP0["DP 0：正在算 64K 长 Prefill"] --> SYNC["MoE 同步点（全员被 DP 0 拖慢）"]
        DP1["DP 1..3：轻量 Decode 早早算完，原地空转"] --> SYNC
    end
```

### 3. 两端想要的最佳配置互相打架

Prefill 追求高算力利用率、低 TTFT，不太需要留很大的 KV 显存池（因为算完很快就能释放），也不需要捕图和投机解码；Decode 追求极低且平稳的 TPOT，希望留出尽量大的 KV 显存池来扛高并发长序列，还强依赖 CUDA / NPU Graph 图桶和投机解码。混在一台机器上时，所有参数都只能折中，哪一边都跑不到极限。

### 既然有 Chunked Prefill，为什么还要 PD 分离？

这是新手最常问的一个好问题。**Chunked Prefill** 把一条 64K 的长 Prompt 切成很多 2K 或 4K 的小块，穿插在 Decode 之间慢慢算，确实能大幅缓解单机上的 TPOT 尖刺。

但 Chunked Prefill 并没有改变“两端共用同一套机器、同一套并行度和同一块显存池”的事实：把长 Prefill 切得太碎，每一块都要重复读取前面已经算好的历史 KV，会拉长首字延迟（TTFT）；而且在 DPA + MoE 场景下，不同 DP 组之间的负载形态依然容易错位。单机或小规模部署用 Chunked Prefill 非常划算；一旦集群大到本来就要部署多台机器，直接拆成 P 池和 D 池，两端才能彻底放开手脚各自优化。

## 二、PD 分离是怎么工作的？一条请求的完整跨机交接

把 Prefill 和 Decode 拆到两台机器后，最关键的问题就变成了：**P 端算好的状态，怎样不丢、不错位地交给 D 端？**

顺着一条完整请求走完六步，整条跨机链路非常清晰：

```mermaid
flowchart TD
    S1["1. Router 选定配对的 P 实例与 D 实例，下发会话元数据"] --> S2["2. P 端算完 Prompt 全部 KV Cache，并采样出首 Token h"]
    S1 --> S3["3. D 端在本地显存池提前预分配目标 KV 槽位"]
    S2 --> S4["4. P 端把首 Token h 返回客户端（TTFT 结束），同时经 Transfer Engine 写 KV 到 D 端"]
    S3 --> S4
    S4 --> S5["5. 传输落定，Ownership 正式移交 D 端，P 端释放该请求显存"]
    S5 --> S6["6. D 端把 h 作为第 1 轮输入，平稳流式生成后续全部 Token"]
```

工程实现里，第 2 步到第 6 步之间藏着一个新手最容易数错一位的细节：**首 Token `h` 到底有没有 KV？**

当 P 端算完长度为 `L` 的 Prompt（位置 `0..L-1`）后，末尾的 LM Head 与 Sampler 已经挑出了第 1 个输出词 `h`，但 `h` 本身还没有作为输入穿过模型网络，所以 P 端传给 D 端的只有 Prompt `0..L-1` 的 KV 缓存，外加 `h` 的整数 ID。D 端接管后的第一轮 Decode，正是把 `h` 送进网络，顺手算出 `h` 的 KV、落盘到位置 `L`，并吐出第 2 个输出词。

```mermaid
flowchart LR
    P["P 端产出：Prompt KV [0..L-1] + 首词 ID h（h 尚无 KV）"] -->|"RDMA / NVLink / Ascend MemFabric"| D["D 端接管：载入 KV [0..L-1]，以 h 为输入跑第 1 轮 Decode"]
    D --> N["算出 h 的 KV（写到 pos L），采样出第 2 个词继续流式生成"]
```

此外，为了不让传输本身拖慢首字延迟，成熟的传输引擎（如 RDMA、NVLink、Ascend MemFabric）通常采用**逐层流水传输（Layer-wise Transfer）**：P 端刚算完第 0 层的 KV，就在后台网卡直接往 D 端发，同时算第 1 层，把网络传输时间和 Prefill 计算时间重叠起来。

## 三、拆开之后，P 端和 D 端各自怎么“量身定制”

PD 分离真正的威力，不只是“互不打扰”，而是让你可以把所有推理优化手段按两端性格**分别配到极致**：

| 调优维度 | Prefill 实例（P 池） | Decode 实例（D 池） |
| --- | --- | --- |
| 核心优化目标 | 压低 TTFT、拉高输入吞吐 | 压低并稳住 TPOT、拉高并发输出吞吐 |
| 硬件瓶颈形态 | 算力受限（单轮矩阵行数大） | 显存带宽与启动延迟受限（单轮行数小） |
| 显存与 KV 策略 | KV 算完传走就释放，停留时间短 | 需要尽量大的 KV Pool 扛住长序列高并发 |
| Graph 与投机解码 | 输入长度变化大，一般跑 Eager 且不开投机 | 强依赖 CUDA / NPU Graph 图桶 + 投机解码（EAGLE / DSpark） |
| 动态 EPLB 节奏 | 单步耗时较长，更新间隔 `I` 可设小（如 50 步） | 单步耗时短，更新间隔 `I` 需拉大（如 4000 步）以防迁移回不了本 |
| 硬件选型潜力 | 优先配算力极强的计算型芯片 | 可配显存容量大、HBM 带宽高的芯片 |

## 四、PD 分离不是免费的：三笔必须算清的新账

看到上面那么多好处，千万别以为“只要拆开就一定更快”。PD 分离引入了三笔实打实的新账，算不明白反而会越拆越慢。

### 1. KV 跨机传输带宽与延迟账

跨机搬运 KV Cache 吃的是实打实的网络带宽。拿一条 32K 上下文的请求，按单向 `25 GB/s`（约 200 Gbps 高速互联）的理想带宽粗算一遍，就能立刻明白为什么早年 MHA 模型很难做 PD 分离，而 GQA 和 DeepSeek MLA 让它彻底落地：

| KV 架构（32K 上下文，BF16） | 单条请求需搬运的 KV 体积 | 25 GB/s 理想传输耗时 | 工程可行性 |
| --- | ---: | ---: | --- |
| 70B 级标准 MHA（2.5 MiB/token） | 约 80 GiB | 约 3.4 秒 | 几乎不可行，光传 KV 就把 TTFT 拖爆 |
| GQA 1/8 压缩（320 KiB/token） | 约 10 GiB | 约 430 毫秒 | 需强高速互联 + 逐层传输隐藏 |
| DeepSeek-V3 MLA（68.625 KiB/token） | 约 2.14 GiB | 约 92 毫秒 | 完全可行，叠加逐层重叠后几乎无感 |

### 2. P / D 配比失衡带来的流水线木桶效应

拆成两个池子后，P 池和 D 池构成了一条串联流水线。我们在[EPLB 的收益上限在哪？](../performance/eplb-speedup-upper-bound.md)里算过：如果 P 池最多每秒送出 3 条请求、D 池最多每秒消化 5 条，整条系统的产出就被死死卡在每秒 3 条。

```mermaid
flowchart LR
    subgraph C1["长输入 + 短输出（如长文摘要）"]
        P1["P 池满载排队（瓶颈）"] --> D1["D 池供水不足，大片空转"]
    end

    subgraph C2["短输入 + 长输出（如代码/推理生成）"]
        P2["P 池早早闲置"] --> D2["D 池 KV 与带宽打满（瓶颈）"]
    end
```

因为 P 池和 D 池的卡不能临时互相借用，一旦线上业务的“输入长度 / 输出长度”比例发生剧烈变化，固定的 `xPyD` 配比就会出现一端爆满、另一端闲置的浪费，必须结合业务画像合理定配比，或引入弹性扩缩容。

### 3. 额外的工程复杂度与控制面开销

交接一条请求，D 端必须先完成显存预分配和内存注册，防止传输到一半 OOM；两端要对齐通信组、状态版本号与超时回收逻辑，一旦某一方网络抖动或进程异常，另一端必须干净释放资源，避免显存泄漏。

## 五、什么时候该用 PD 分离，什么时候老实混部？

落到实际部署，顺着下面这张决策图走一遍，基本不会选错方向：

```mermaid
flowchart TD
    Q1{"1. 集群规模够拆出独立 P / D 实例，且机器间具备高速 RDMA / 互联？"}
    Q1 -->|"否（单机或弱网络）"| A1["老实 PD 混部 + 开启 Chunked Prefill"]
    Q1 -->|"是"| Q2{"2. 模型采用 GQA / MLA 等紧凑 KV，跨机传输耗时远小于 TTFT 预算？"}
    Q2 -->|"否（原始 MHA 体积过大）"| A2["优先做架构/KV 量化瘦身或升级网络，强拆会拖爆 TTFT"]
    Q2 -->|"是"| Q3{"3. 线上长短 Prompt 混排严重，且同时对 TTFT 与稳定 TPOT 有硬 SLO？"}
    Q3 -->|"否（离线批量任务，只看总吞吐）"| A3["混部通常运维更省心、卡利用率更易拉满"]
    Q3 -->|"是"| A4["启用 PD 分离，按业务输入/输出比定 P:D 配比并独立调优两端"]
```

### 延伸阅读

把 PD 分离的动机、交接步骤和成本账摸清之后，可以顺着下面几篇继续进入 SGLang 源码与实机压测：

1. [DeepSeek-V4 PD 分离：首 Token、KV 状态与 Decode 接管](deepseek-v4-pd-disaggregation-source-analysis.md)（直入 SGLang 源码，细拆 `ownership`、P→D 握手与 Ascend MemFabric 传输）
2. [什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](../fundamentals/what-is-kv-cache.md)（回头核对为什么 MLA 能把跨机搬运体积压低 37 倍）
3. [Prefill 与 Decode 为什么性能不同：从计算形状到执行开销](../fundamentals/prefill-vs-decode-performance.md)（理解两端为何在算力与带宽上彻底分道扬镳）
4. [纯 P、热前缀纯 D 与端到端压测怎么读](../performance/sglang-pure-p-pure-d-e2e-benchmark.md)（学会分别压测 P 端、D 端与整条 PD 流水线）
5. [EPLB 的收益上限在哪？先看 MoE 占了多少时间](../performance/eplb-speedup-upper-bound.md)（看流水线瓶颈如何决定单端优化能不能传导到整服务吞吐）

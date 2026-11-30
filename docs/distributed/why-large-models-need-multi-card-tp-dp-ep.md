# 模型怎样跨多卡运行：从显存容量到 TP、DP Attention 与 EP

DeepSeek-V4-Flash 每处理一个 Token 只激活大约 13B 参数，但线上部署时，常驻显存里的权重必须按约 304B 的总参数来安排。因为这一轮没有被路由选中的专家，下一条请求随时可能用到。只有先把“这么多权重和状态往哪放”算明白，才谈得上多张卡怎样分工去算。

落到具体并行策略上，TP 负责拆分矩阵，普通 DP 负责复制请求处理能力，EP 负责把众多专家分散到不同设备上。更关键的是，同一批物理 Rank 在模型不同层里还可以切换视角，Attention 阶段按一种方式编组，走进 MoE 阶段又换成另一种布局。下面先从 HBM 容量账算起，再一步步把这些分工接成完整的一层 Forward。

<details markdown="1">
<summary>源码基线与讨论范围说明</summary>

本文涉及的并行语义固定参考 `sgl-project/sglang @ 176dbcb85d3b7737564e4911947035cc0af65f0a`，核对日期为 2026-09-21，模型规模与 Ascend 硬件支持信息参考 SGLang 官方文档，全篇仅讨论推理部署场景。

</details>

## 一、显存需要容纳哪些内容

### 304B 总参数 vs. 13B 激活参数：先算静态权重下界

SGLang cookbook 给出的 `DeepSeek-V4-Flash-0731` 规格大约是 304B Total Parameters 和 13B Active Parameters。这两个数字很容易混在一起，其实口径完全不同。304B 统计的是整套模型的所有参数，13B 则是单个 Token 做一次前向计算真正激活的部分。只要采用常规常驻部署，哪怕某批专家在这一步完全轮空，权重依然要留在服务能随时访问的设备 HBM 里。本文后续估算均以权重常驻 HBM 为前提；如果引入权重卸载和按需装载，读取调度与执行流水需要单独设计。

先按总参数量和理想位宽算一个最保守的静态下界。这里不再重复累加已经包含在 304B 里的 Embedding，也暂不计入量化 Scale、内存对齐和 Runtime 缓冲：

| 权重精度 | 理想化每参数字节数 | 304B 参数的权重下界 |
| --- | ---: | ---: |
| BF16 | 2 Byte | 约 608 GB |
| W8 / INT8 | 1 Byte | 约 304 GB |
| 4 bit | 0.5 Byte | 约 152 GB |

表里用的是十进制 GB（`1 GB = 10^9 Byte`），和命令行工具常见的 GiB 对照前要先做单位换算。即便如此，这组数字也只是理论底线，真实部署里还会叠加量化 Scale、保留未量化的层、特定排布格式和字节对齐。像 ModelSlim 的 W8/W4 量化能压低对应权重的占用，但 KV Cache、workspace 和框架 Runtime 依然要另算。

拿硬件容量对照一下，多卡的必要性立刻就出来了。SGLang 的 Ascend 文档把 `A3 Series` 描述为每张物理卡含 2 个 die、每个 die 带 64 GB device memory（本文统一称为 Ascend 910C，同时保留文档名称便于对照）。需要注意，`tp_size` 统计的是参与计算的逻辑 device / die 数，换算成物理卡数还要按双 die 折算。一张双 die 卡合起来有 128 GB 显存，而且分属两个独立 die 的本地 HBM；哪怕直接按总量算，也远装不下约 304 GB 的 304B W8 理论权重。

### 单卡装不下的不只是权重

何况显存里装的远不只是权重。推理跑起来之后，KV Cache、activations / hidden states、Attention 与 MoE 的临时 workspace、通信 buffer、Graph 静态缓冲全都要占位置，另外还要给显存分配器的空闲保留块和碎片留足余量。

```mermaid
flowchart LR
    subgraph NEED["304B 模型常驻部署的真实显存需求"]
        W["常驻模型权重（W8 理论下界约 304 GB）"]
        KV["KV Cache（DeepSeek-V4 含 SWA 与压缩历史）"]
        ACT["Activations 与 Attention/MoE Workspace"]
        BUF["通信 Buffer、Graph 静态缓冲与分配器空闲保留"]
    end

    subgraph CARD["单张 Ascend 910C（A3 Series 双 die）"]
        D0["Die 0 本地 HBM：64 GB"]
        D1["Die 1 本地 HBM：64 GB"]
    end

    NEED -.->|"远超单卡 128 GB 上限，必须跨多卡拆分"| CARD
```

核算显存时有个容易算重的细节：allocator 报告的 `reserved` 已经包含当前活跃分配，估算额外开销时只应计入“未使用的保留部分”和碎片，避免把权重和 KV 重复算两遍。针对 DeepSeek-V4，KV 状态还拆成 SWA 和压缩历史，容量随并发和上下文长度变化，不能拿标准 MHA 的估算公式直接套用。

因此在权重常驻 HBM 的前提下，多卡最先解决的是容量问题。一旦把模型拆到多张卡上，每个 Rank 只守着自己的本地权重、Tensor 和缓存，只要下一步计算需要用到其他设备上的数据，就必须通过 collective 或点对点通信来交换。

```mermaid
flowchart LR
    R0["Rank 0 本地 HBM（分片权重 + 本地 KV）"]
    R1["Rank 1 本地 HBM（分片权重 + 本地 KV）"]
    R2["Rank 2 本地 HBM（分片权重 + 本地 KV）"]
    R3["Rank 3 本地 HBM（分片权重 + 本地 KV）"]

    R0 <-->|"collective / P2P"| R1
    R1 <-->|"collective / P2P"| R2
    R2 <-->|"collective / P2P"| R3
```

多卡并行的设计，说到底都在同时回答三个问题：数据放在哪张卡上、计算由谁执行、跨卡数据在什么时候交换。

## 二、TP、DP 与 EP 分别切什么

把常见的三种并行策略摆到一张表里，分工非常清楚。TP 沿特征维度切开矩阵权重和计算，普通 DP 把不同请求交给独立的模型副本，EP 则按专家把 MoE 的庞大权重拆散到各张卡上。

| 并行方式 | 主要切分对象 | 最先解决的问题 | 一个 Token 的直觉 |
| --- | --- | --- | --- |
| **TP** | Tensor / Linear 权重维度 | Dense / 共享权重太大，单设备放不下或算不动 | 同一个 Token 由多个 Rank 协作计算 |
| **DP** | Request / Batch | 请求多，需要更高吞吐 | 不同 Replica 处理不同请求 |
| **EP** | MoE Expert ownership | Expert 权重太多，不能全部复制 | Token 被 Router 发给持有目标 Expert 的 Rank |

在 MoE 模型里，Dense 层和共享权重可以用 TP 分片，数量庞大的路由专家可以交给 EP 分散，两者沿互不冲突的维度帮单张卡减负。组合起来之后，同一个 Decoder Layer 在 Attention 阶段按请求与特征切分，到了 MoE 阶段又按专家归属重新解释同一批 Rank。

在固定版本的 [`runtime_context.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/runtime_context.py#L249-L377) 中，开启 DPA 后，Attention 视角满足 `tp_size = attn_dp_size × attn_cp_size × attn_tp_size`，MoE 视角则满足 `tp_size = moe_dp_size × moe_ep_size × moe_tp_size`。

```mermaid
flowchart TD
    W["同一批 model-parallel Ranks（总数 = tp_size）"]

    subgraph ATTN["Attention 阶段视角"]
        A["tp_size = attn_dp × attn_cp × attn_tp"]
        ADP["attn_dp（按请求组切分）"]
        ACP["attn_cp（按上下文切分）"]
        ATP["attn_tp（组内切分权重）"]
        A --> ADP
        A --> ACP
        A --> ATP
    end

    subgraph MOE["MoE 阶段视角"]
        M["tp_size = moe_dp × moe_ep × moe_tp"]
        MDP["moe_dp（数据并行组）"]
        EP["moe_ep（按专家归属切分）"]
        MTP["moe_tp（单专家内再切分）"]
        M --> MDP
        M --> EP
        M --> MTP
    end

    W --> A
    W --> M
    ATTN <-->|"阶段切换时的跨卡布局桥接"| MOE
```

这两个乘积描述的是同一批 model-parallel Rank。正因为同一组卡在两个阶段扮演了不同角色，每当数据从 Attention 跨入 MoE、或从 MoE 回到下一层 Attention 时，都需要经过相应的通信把张量换成下一模块能消费的布局。

## 三、TP：拆分矩阵计算，再合并结果

### Column Parallel 与 Row Parallel 怎样配合

看 TP 最直观的方式是拿一个 Linear / GEMM 矩阵乘 `Y = XW` 来拆解。如果沿权重 `W` 的输出维度做 Column Parallel，把 `W` 竖着切成 `W = [W0 | W1]`，那么 Rank 0 和 Rank 1 各自只存一半权重，拿同样的输入分别算出 `Y0 = XW0` 和 `Y1 = XW1`。

紧跟在后面的层往往顺手做成 Row Parallel：把下一层权重 `V` 横着切成上下两块 `V0` 和 `V1`，各卡拿自己手里的分片输出 `Y0`、`Y1` 直接相乘，算出局部和（partial output）`Z0`、`Z1`，最后再做一次跨卡归约得到完整输出。

```mermaid
flowchart LR
    X["输入 X（各卡相同）"] --> R0C["Rank 0：Column W0"]
    X --> R1C["Rank 1：Column W1"]
    R0C -->|"局部输出 Y0"| R0R["Rank 0：Row V0"]
    R1C -->|"局部输出 Y1"| R1R["Rank 1：Row V1"]
    R0R -->|"局部和 Z0"| AR["AllReduce / ReduceScatter"]
    R1R -->|"局部和 Z1"| AR
    AR --> Z["输出 Z（按需合并或继续分片）"]
```

按同样的道理，如果这块权重能均匀做 8-way TP，每张卡就只需要存约 `1/8` 的权重，同时只承担对应的那一份计算。不过这个 `1/8` 只针对这块可均匀分片的矩阵，整套模型里往往还混着复制存放的权重以及按 EP 切分的专家，单 Rank 最终占用多少 HBM，仍要结合具体结构、TP / EP 组合、量化方案和运行时实现一起核算。

拆开算完之后，结果怎么汇总完全取决于下游消费方式。如果下游需要完整的 replicated Tensor，就把结果合并回来；如果下游能直接消费分片状态，就可以把通信省掉或推迟。平时日志里频繁出现的 AllReduce、AllGather 和 ReduceScatter，本质上都是在响应这些不同的布局交接需求。

### TP 宽度不是越大越好

TP 的权衡点非常明确。并行宽度太小，显存装不下或者单步算得太慢；宽度拉得太大，单卡上的 GEMM 又会被切得过碎，跨卡通信与同步的占比会迅速抬头。合适的 TP 宽度，就是在容量、单卡计算效率和通信开销之间找平衡。

## 四、普通 DP 与 DP Attention 怎样分配请求

当一份模型已经能靠 TP 顺畅跑起来，想继续拉高并发吞吐时，最直接的办法就是普通 DP：多起几份独立副本，每个 Replica 各自接不同的 Request / Batch。比如一份模型需要 `TP=8` 共 8 个 device worker，配置普通 `DP=2` 就是拉起两组互不相干的 TP8 副本，每组各持有一套完整的 TP shards。第二组增加的是并发处理能力，并不会给第一组多腾出一点模型存储空间。

### 同样的 `TP16 + DP8`，开不开 DPA 差出 8 倍卡数

但在 SGLang 里读到 `--dp-size` 时必须多留个心眼，它既可能指普通 Native DP，也可能配合 `--enable-dp-attention` 用于 DP Attention（DPA）。官方的 DPA 只在 Attention 阶段做数据并行，每个 shard 各自管好自己那批请求和 KV Cache，走出 Attention 之后再把数据桥接到 FFN / MoE 的布局。

同样在配置里写着 `TP16` 和 `DP8`，开不开 DPA，实际动用的设备数和组织方式完全不同：

| 配置 | 含义（忽略 PP 等其他维度） | device worker 直觉 |
| --- | --- | ---: |
| `TP16 + DP8`，普通 Native DP | 8 套完整的 16-way TP Replica | 约 128 |
| `TP16 + DP8 + DPA` | 1 个 16-way model-parallel world，Attention 内重解释为 DP8 × TP2 | 16 |

把这两种组织方式画在一起，差别一眼就能看穿：

```mermaid
flowchart TB
    subgraph NATIVE["普通 Native DP：TP16 + DP8（约 128 个 worker）"]
        NR0["Replica 0：完整 TP16（16 卡）"]
        NR1["Replica 1：完整 TP16（16 卡）"]
        NRD["... 独立复制到 Replica 7（共 8 套）"]
    end

    subgraph DPA["DP Attention：TP16 + DP8 + DPA（仅 16 个 worker）"]
        DG0["attn_dp 0：Rank 0, Rank 1（组内 TP2）"]
        DG1["attn_dp 1：Rank 2, Rank 3（组内 TP2）"]
        DGD["... 共 8 组，瓜分同一套 16 卡"]
        DG7["attn_dp 7：Rank 14, Rank 15（组内 TP2）"]
    end
```

对照固定版本的派生公式，这套切分规则一目了然：

```python
attn_dp_size = dp_size if enable_dp_attention else 1
attn_tp_size = tp_size // attn_dp_size // attn_cp_size
```

代入 `tp_size=16`、`dp_size=8`、`enable_dp_attention=True`、`attn_cp_size=1`，算出来的结果是 `attn_dp_size = 8`、`attn_tp_size = 16 / 8 / 1 = 2`。整组服务总共还是只有 16 个 model-parallel Rank，只不过在 Attention 阶段被划成了 8 个请求组，每组由 2 个 Attention-TP Rank 搭档计算：

| attn_dp_rank | attn_tp_rank=0 | attn_tp_rank=1 |
| ---: | --- | --- |
| 0 | Rank0 | Rank1 |
| 1 | Rank2 | Rank3 |
| 2 | Rank4 | Rank5 |
| 3 | Rank6 | Rank7 |
| 4 | Rank8 | Rank9 |
| 5 | Rank10 | Rank11 |
| 6 | Rank12 | Rank13 |
| 7 | Rank14 | Rank15 |

这 8 个组全部落在原来的 16 个 Rank 内部。在固定版本的官方 [`dp_dpa_smg_guide.mdx`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/docs/docs/advanced_features/dp_dpa_smg_guide.mdx) 里，也特意把普通 DP 的完整副本与 DPA 拆开说明，后者独立处理各自的 Attention batch 和 KV Cache，到了 MoE 层又经常与 EP 配合使用。以后拿到一份并行配置，先确认 DP 到底是完整副本还是 DPA，再去数 Replica 和组内 TP，卡数才不会算错。

## 五、EP：让 Token 找到对应专家

走到 MoE 层，切分的对象从请求和矩阵换成了专家。

普通 Dense FFN 里，所有 Token 都要穿过同一套 MLP；而在 MoE 里，Router 只会为每个 Token 挑出少量几个专家，这也是为什么模型总参数能做到 304B，每步实际激活却只有约 13B。EP 做的事情就是把这批专家权重分散存到各张卡上，比如 Rank 0 负责一部分，Rank 1 负责另一部分。真实系统里还会叠加 shared experts、热门专家副本以及 EPLB 动态重排，所以某一个专家眼下究竟在哪张卡上，必须以当前路由映射为准，未必按编号连续、均匀地排布。

只要 Token 和它被选中的专家不在同一张卡上，跨卡搬运就不可避免。假设 Token A 眼下在 Rank 0，Router 把它派给了驻留在 Rank 2 的 Expert 37，系统就得把它的 Hidden State 发到 Rank 2 做完专家前馈，再把算出来的贡献传回后续需要它的位置：

```mermaid
flowchart LR
    subgraph R0["Rank 0（Token 所在卡）"]
        TA["Token A Hidden State"]
        RT["Router 选中 Expert 37"]
        OUT["收回 Expert 37 贡献"]
        TA --> RT
    end

    subgraph R2["Rank 2（Expert 37 所在卡）"]
        E37["Expert 37 本地前馈 GEMM"]
    end

    RT -->|"Dispatch 跨卡发送"| E37
    E37 -->|"Combine 传回结果"| OUT
```

### EP 管“归属”，Backend 管“搬运”

放到整组卡上，多张卡同时向彼此发数据、再收回结果，Dispatch 和 Combine 就构成了典型的 All-to-All 通信。以 DeepEP 这类 A2A backend 为例，整段执行会走完下面这条链路：

```mermaid
flowchart LR
    H["Hidden States"] --> R["Router / Top-K"]
    R --> D["Dispatch（All-to-All：token 到专家）"]
    D --> E["Local Expert GEMM"]
    E --> C["Combine（All-to-All：输出回 token）"]
    C --> O["MoE Output"]
```

固定版本的 EP 文档直接把 DeepEP 定义为专门面向 MoE token shuffling 的高效 A2A backend。这里要把两个概念分开：EP 决定的是“专家归谁管”，而 backend 决定的是“跨卡数据具体怎么搬”。比如 `none` backend 可以退回去走 AllReduce 或 AllGather，而 DeepEP、Ascend FuseEP 等 A2A backend 各自都有特定的准入前提。

在这个固定版本的文档里，使用 DeepEP 等 A2A backend 要求满足 `ep_size = tp_size`。如果给出一组 `TP16 + DPA8 + EP16`、`moe_dp_size=1` 的概念配置，同一批 16 个 Rank 在两个阶段呈现出的逻辑布局如下：

| 阶段 | 同一组 16 Rank 的逻辑布局 |
| --- | --- |
| Attention | `8 Attention-DP × 2 Attention-TP` |
| MoE | `1 MoE-DP × 16 EP × 1 MoE-TP` |

物理设备自始至终是那 16 张卡，只是组织视角跟着模块切换了：一会两两搭档协作算一条请求，一会各组独立跑自己的请求，一会又变成 16 个专家持有者接收来自全组的路由行。

## 六、从权重分布回到一次 Forward

把前面拆开的几个概念拼回同一层 Decoder Layer，用这组 16 Rank 的概念配置走一遍数据流：

```text
tp_size = 16
dp_size = 8
enable_dp_attention = True
attn_cp_size = 1
ep_size = 16
moe_a2a_backend = deepep
```

需要说明，这几行只用来示意逻辑数据流，并不是可直接粘贴运行的完整启动命令。这里略去了 PP、PD 分离和投机解码，实际部署还需要同时满足具体模型、量化精度和通信 backend 的约束。

请求进来之后，Attention 阶段按 `8 DP × 2 Attention-TP` 展开，8 个 Attention-DP 组各自处理自己的请求与 KV，每组内部的两个 Rank 协作完成分片矩阵计算。走出 Attention 切进 MoE 之前，先经过布局转换，随后 Router 为每个 Token 选出目标专家，DeepEP 通过 Dispatch 把隐藏状态送到持有对应专家的 Rank 做 `EP16` 计算，再用 Combine 收回各专家的输出，最后恢复成下一层 Attention 需要的布局。

```mermaid
flowchart TD
    Q["输入 Requests（分发到 8 个 Attention-DP 组）"]

    subgraph S1["阶段 1：Attention（同一套 16 卡 = DP8 × TP2）"]
        A0["DP 组 0..7 各自维护本地 KV，组内 2 卡协作 TP"]
    end

    B["Layout Bridge（切换至 MoE 视角）"]

    subgraph S2["阶段 2：MoE（同一套 16 卡 = EP16）"]
        R["MoE Router 选定 Top-K 专家"]
        D["DeepEP Dispatch（All-to-All 发送 Token）"]
        E["16 卡各自执行本地 Expert GEMM"]
        C["DeepEP Combine（All-to-All 收回输出）"]
        R --> D --> E --> C
    end

    G["Restore Layout（恢复回 Attention 视角）"]
    N["进入下一层 Decoder Layer"]

    Q --> A0 --> B --> R
    C --> G --> N
```

回头看整条链路，多卡从来不是“卡越多线性越快”的简单加法。TP 和 EP 帮单卡摊薄了不同维度的权重和算力压力，同时也在 Attention 和 MoE 布局切换之间引入了实实在在的跨卡数据交换。显存能不能装下、计算能省下多少、通信又额外花掉多久，把这三笔账合在一起算，才决定加卡之后到底有没有拿到正向收益。

### 继续阅读

顺着这篇的并行分工，下面三篇可以依次把 Rank 坐标、集合通信搬运和完整阶段转换接起来。

1. [SGLang Rank 与 Group：读懂 TP、DP Attention 和 EP 坐标](sglang-rank-group-deepseek-v4.md)
2. [SGLang 里的 AllReduce、AllGather、ReduceScatter、All-to-All 到底在搬什么？](sglang-collectives-deepseek-v4.md)
3. [DeepSeek-V4 分布式 Forward：Attention 与 MoE 怎样交换布局](../sglang/deepseek-v4-distributed-parallel-source-analysis.md)

### 主要资料

- [SGLang DeepSeek-V4 Cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx)
- [SGLang DP / DPA Guide](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/docs/docs/advanced_features/dp_dpa_smg_guide.mdx)
- [SGLang Expert Parallelism](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/docs/docs/advanced_features/expert_parallelism.mdx)
- [SGLang `runtime_context.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/runtime_context.py)
- [SGLang Ascend Model Support](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/reference/support_models.mdx)
- [SGLang Ascend Deployment Tutorial：64 GB / die 与双 die 卡的资源口径](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_5_397b.mdx)

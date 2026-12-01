# Prefill 与 Decode 为什么性能不同：从计算形状到执行开销

很多刚接触大模型推理的人，第一次看压测数据时都会觉得奇怪：跑的是同一套模型权重、同一批机器，为什么处理几千字 Prompt（Prefill）能把算力吃满，到了逐字吐结果（Decode）时，芯片利用率却掉了一大截？

把账摊开，差距就藏在“同一份权重每次服务多少行输入”里。把模型权重从显存搬进计算单元，2048 行 Prompt 能一次把它用满；而单条普通 Decode 请求在当前这一轮里，其实只有 1 行新输入。哪怕把 64 条活跃请求拼成同一个批次，Dense 线性层也只攒到 64 行；继续往后走进 MoE 层，按后文均匀路由的算例分给 256 个专家，平均每个专家分到的只剩约 1.5 行。

全篇会以 DeepSeek-V4-Flash 为具体样本，沿着下面四道逐层叠加的原因，把“为什么 Prefill 和 Decode 性能差这么多”从头到尾讲透：

```mermaid
flowchart LR
    W["同一份 DeepSeek-V4 权重"] --> C1["1. 新输入行数 M 缩水（几千行 -> 几十行或 1 行）"]
    C1 --> C2["2. MoE 路由二次切碎（64 行分给 256 专家 -> 平均 1.5 行）"]
    C2 --> C3["3. 长上下文反复扫历史（SWA / C4 Indexer / C128）"]
    C3 --> C4["4. 逐 Token 串行依赖（近千轮重复付调度与启动费）"]
    C4 --> R["Prefill 偏算力（看 TTFT），Decode 偏带宽与延迟（看 TPOT）"]
```

前两节聚焦新 Token 数与权重复用，适合刚看推理日志时建立直觉；第三节往后展开 MoE、长上下文压缩路径、优化映射与 Ascend 910C Profiling 验证方法。遇到陌生术语时，可随时查阅[推理基础设施名词表](ai-infra-working-glossary.md)。

<details markdown="1">
<summary>源码版本、模型参数与估算口径</summary>

本文涉及的源码固定在 `sgl-project/sglang @ b86a30afbae389eec8763f4bcf38f14904d2d00c`，模型参数以 DeepSeek-V4-Flash-0731 为准，核对日期为 2026-09-21。为了把形状对算术强度的影响单独看清，文中 GEMM 算例统一按 BF16 字节数估算。实际官方 checkpoint 包含 FP8 / FP4，Ascend 部署也可能启用 W8A8，dtype 会改变字节系数，但“大 \(M\) 容易摊薄权重搬运、小 \(M\) 难以摊薄”这条底层关系不会变。

</details>

## 一、新 Token 数怎样改变计算形状

先看一条具体请求。假设用户送进来 2048 个 Token 的 Prompt，期望模型生成 512 个 Token，整个生命周期会被切成节奏完全不同的两段：

```mermaid
flowchart LR
    subgraph P["Prefill 阶段（并行一次算完）"]
        A["Prompt：2048 个已知 Token"] --> B["一次性排成矩阵送入网络"] --> C["吐出 First Token"]
    end

    subgraph D["Decode 阶段（逐轮串行推进）"]
        D1["Step 1（+1 Token）"] --> D2["Step 2（+1 Token）"] --> D3["..."] --> D4["Step 511（+1 Token）"]
    end

    C --> D1
```

Prompt 里的 2048 个 Token 在请求到达那一刻已经全部就绪，彼此不用等谁先算完，Prefill 阶段可以把它们一次性排成大矩阵送进计算单元。普通自回归 Decode 则完全反过来：模型必须先采样出第 \(t\) 枚 Token，才知道下一轮要喂什么输入，单条请求在第 1、2、3 轮通常各新增一枚 Token，只能一轮压着一轮往前推。

这种前后咬死的约束就是自回归依赖（Autoregressive Dependency）。Batching 可以把多条不同请求“此刻已经算出来”的那一枚 Token 拼进同一轮一起算，却绕不开单条请求内部“未来 Token 必须等上一轮结束”的串行限制。

SGLang Runtime 在代码里也是按这套节奏划分执行模式的。在固定版本的 `forward_batch_info.py` 中，`ForwardMode.EXTEND` 对应通常意义上的 Prefill，`ForwardMode.DECODE` 对应每请求推进一枚 Token 的普通 Decode，`ForwardMode.MIXED` 则用于 Chunked Prefill 这类 Extend 与 Decode 混排的批次。准备 DP Attention batch 时，Scheduler 对这两种模式的 Token 计数直接走了两条分支：

```python
if local_batch.forward_mode.is_decode():
    num_tokens = local_batch.batch_size()
else:
    num_tokens = local_batch.extend_num_tokens
```

结果非常直白：普通 Decode 下，64 条活跃请求这一轮只贡献约 64 行新输入；而在 Prefill / Extend 阶段，一轮就可能涌进 512、2048、8192 行甚至更多。线性层矩阵乘法里的 \(M\) 维，首先由本轮送进来的**新输入行数**决定，再叠加各 Rank 的并行切分和 Graph padding 形成真正落到设备上的执行尺寸。

新手最容易踩的一个误区，是把“总上下文长度”直接代入 \(M\)。其实历史上下文老老实实待在 KV Cache 里，供 Attention 阶段检索读取，并不会变成这一轮线性层的输入行数。暂不计分片和 padding，Prefill 的 \(M\) 动辄几千，普通 Decode 的 \(M\) 大体只等于活跃请求数。

往下走到 Attention 层，Ascend 910C 的 DSV4 backend 同样按阶段组织 metadata：Extend 阶段根据每条请求的 `extend_seq_lens` 构造 Query prefix sum，普通 Decode 则用 `actual_seq_lengths_q_pa = [0,1,2,...,B]`，每条请求只对应 1 个 Query row。从 Scheduler 计数、`ForwardBatch` 输入到 Attention Query，三层代码刻画的其实是同一个物理事实：同一份模型权重在这一轮里，究竟同时面对多少行新输入。

## 二、Dense GEMM：M 与权重复用

为什么“行数 \(M\) 大小”对速度影响这么剧烈？先打个生活里的比方：把模型权重从 HBM 显存搬进计算单元，就像把一大箱食材搬上料理台。只炒 1 盘菜（\(M=1\)）和一口气炒 2048 盘菜（\(M=2048\)），搬箱子花的时间几乎一模一样，但每盘菜分摊到的搬运成本差出几百倍。

### 从 `wq_a` 算清算术强度

拿模型里最常见的矩阵乘来算一笔细账：

~~~math
\begin{aligned}
Y &= XW \\
X &:\ [M,K] \\
W &:\ [K,N] \\
Y &:\ [M,N]
\end{aligned}
~~~

其中 \(M\) 是共同使用这份权重的输入行数，\(K\) 和 \(N\) 分别是输入与输出特征维度。在 DeepSeek-V4-Flash 里，几项典型 Attention 投影的逻辑全局形状如下：

| 投影 | 输入 | 权重的逻辑全局形状 |
| --- | --- | --- |
| `wq_a` | [M,4096] | [4096,1024] |
| `wkv` | [M,4096] | [4096,512] |
| `wq_b` | [M,1024] | [1024,32768] |

实际落到单 Rank 时，`wq_b` 的输出维度 \(N\) 还会受 `attn_tp_size` 切分影响。对已经部署好的服务而言，\(K\) 和 \(N\) 已经被模型结构与并行策略锁死，每轮剧烈波动的只有 \(M\)。

固定 `wq_a` 的 \(K=4096\)、\(N=1024\)，按每元素 2 字节的 BF16 估算：这块权重本身的体积是 \(4096 \times 1024 \times 2 = 8\,\mathrm{MiB}\)。把输入、权重、输出各计一次读写，一次矩阵乘的计算量与总搬运量近似为：

$$
\begin{aligned}
\mathrm{FLOPs} &\approx 2MKN \\
\mathrm{Bytes} &\approx 2(MK + KN + MN)
\end{aligned}
$$

两者相除得到算术强度（Arithmetic Intensity，简称 AI，单位 FLOP/B），衡量**每从显存搬 1 字节数据，能换来多少次浮点计算**：

~~~math
\mathrm{AI} \approx \frac{2MKN}{2(MK + KN + MN)}
~~~

把 \(M=1\) 和 \(M=2048\) 的画面并排摆在一起，权重复用的差距立刻就出来了：

```mermaid
flowchart LR
    subgraph M1["Decode M = 1（带宽受限）"]
        W1["从 HBM 搬入 8 MiB wq_a 权重"] --> C1["只乘 1 行输入就丢弃"] --> A1["AI ≈ 1.0 FLOP/B（算力大半空转等显存）"]
    end

    subgraph M2K["Prefill M = 2048（算力受限）"]
        W2["从 HBM 搬入同一块 8 MiB 权重"] --> C2["连续复用计算 2048 行输入"] --> A2["AI ≈ 585 FLOP/B（权重搬运被大幅摊薄）"]
    end
```

只改 \(M\)，把中间几档也代进去看完整爬坡过程：

| M | 理想 Arithmetic Intensity | 物理直觉（以 8 MiB `wq_a` 权重为例） |
| ---: | ---: | --- |
| 1 | ≈ 1.0 FLOP/B | 搬 8 MiB 权重只乘 1 行，几乎全在等显存 |
| 8 | ≈ 7.9 FLOP/B | 8 行分摊同一份权重，依然严重受限于带宽 |
| 64 | ≈ 59 FLOP/B | 复用明显改善，开始向算力区间靠拢 |
| 512 | ≈ 315 FLOP/B | 权重搬运已被大幅摊薄 |
| 2048 | ≈ 585 FLOP/B | 同样 8 MiB 权重被 2048 行反复复用，算力跑得起来 |

从 \(M=1\) 到 \(M=2048\)，同一块 8 MiB 权重的算术强度跃升了近 600 倍。当然，表里的数值未计入 Cache 命中、Tiling、多卡通信和量化 Scale，属于理想上界估算。

### 小 M 下的量化与 Batching 转折点

再单独看 \(M\) 远小于 \(K\) 和 \(N\) 的 Decode 场景。此时权重项 \(KN\) 远大于激活项 \(MK\) 与 \(MN\)，显存流量几乎全被读权重占满，算术强度可以进一步简化为 \(\mathrm{AI} \approx 2M / b_w\)，其中 \(b_w\) 是每个权重元素的字节数。按此近似，BF16 权重下 \(\mathrm{AI} \approx M\)，INT8 权重下 \(\mathrm{AI} \approx 2M\)。

这也解释了为什么**量化对 Decode 往往更敏感**：小 \(M\) 时压低权重字节数能直接砍掉显存读取量。不过工程上不能只看纸面减半，比如启用 W8A8 会新引入 Dynamic Quant、Scale、Tiling、Launch 与 Epilogue 开销，只有省下来的权重搬运时间盖过这些新增成本，TPOT 才会真降下来。

Continuous Batching 走的是另一条路：把多条活跃请求当前的 Token 拼到同一轮，直接拉大 \(M\) 来提高权重复用。至于 \(M\) 要拉到多大，瓶颈才会从“搬数据太慢”切到“算得不够快”，Roofline 模型用转折点（Ridge Point）来刻画：

~~~math
R_{\mathrm{eff}} = \frac{\text{effective FLOP/s}}{\text{effective Byte/s}}
~~~

算术强度低于 \(R_{\mathrm{eff}}\) 时，算子更容易先撞上显存带宽上限；高于它，计算能力才更有可能成为限制。沿着刚才“权重流量主导”的近似反推，可以估出大致的转折行数：

~~~math
M_{\mathrm{crossover}} \approx \frac{R_{\mathrm{eff}} \, b_w}{2}
~~~

这个公式用来定数量级很顺手，但真实机器上的转折点还会受到 CANN Tiling、Weight Layout、Cache 复用、Quantization、Kernel Occupancy 以及 TP / DP 切分与通信的共同拉扯，最终必须回到目标配置的 batch sweep 里实测确认。

## 三、MoE：总 Token 怎样分散到 Expert

走到 Dense 线性层，新手很容易产生一个乐观错觉：既然 Decode 凑够 64 条甚至 128 条活跃请求就能把 `wq_a` 的算术强度拉到约 59 FLOP/B，那是不是加大 batch 就万事大吉了？一进 MoE 层，这个判断就会立刻失效。

Dense 层可以把本轮全部 \(M\) 行输入一口气吃掉；MoE 经过 Router 路由之后，每个 Expert `e` 的 GEMM 只能处理真正分给自己的 \(M_e\) 行。先对齐一个口径：估算平均 \(M_e\) 时，总 Token 数和专家总数必须取自同一个 EP 通信域。

对照 DeepSeek-V4-Flash 的公开配置来看：

```text
256 routed experts
每个 Token 激活 6 个 routed experts
moe_intermediate_size = 2048
hidden_size = 4096
```

单个 routed expert 里，Gate 和 Up 各输出 2048 维，拼成 4096 维组成 `W13`，紧接着再过 `W2` 投影回 4096 维：

~~~math
[M_e,4096] \times [4096,4096]
~~~

~~~math
[M_e,2048] \times [2048,4096]
~~~

按 BF16 估算，单单一个专家的 `W13` 权重就高达 \(4096 \times 4096 \times 2 = 32\,\mathrm{MiB}\)。每个 Token 激活 6 个 routed experts，因此 \(M\) 行输入总共产生约 \(6M\) 次 token-expert assignments。先按最理想的均匀路由算平均值，把 Prefill \(M=2048\) 与普通 Decode 64 条活跃请求放进同一张漏斗图对比：

```mermaid
flowchart LR
    subgraph MP["Prefill：M = 2048"]
        P1["2048 行 × 6 = 12288 次激活"] --> P2["分给 256 专家 -> 平均 M_e = 48"] --> P3["32 MiB W13 权重 -> AI ≈ 46.9 FLOP/B"]
    end

    subgraph MD["Decode：M = 64"]
        D1["64 行 × 6 = 384 次激活"] --> D2["分给 256 专家 -> 平均 M_e = 1.5"] --> D3["32 MiB W13 权重 -> AI ≈ 1.5 FLOP/B"]
    end
```

| 阶段 | M | Token–Expert assignments | 平均 M_e |
| --- | ---: | ---: | ---: |
| Prefill | 2048 | 2048×6=12288 | 12288/256=48 |
| Decode | 64 | 64×6=384 | 384/256=1.5 |

落到真实执行里，每个专家收到的行数只能是整数，有的专家本轮完全轮空，有的收到好几行。仍按 BF16 估算 `W13` 的算术强度（\(M_e=1.5\) 仅用来表示平均负载量级）：

| Expert M_e | AI |
| ---: | ---: |
| 1 | ≈ 1.0 FLOP/B |
| 1.5 | ≈ 1.5 FLOP/B |
| 6 | ≈ 6.0 FLOP/B |
| 48 | ≈ 46.9 FLOP/B |

把 Dense 和 MoE 摆在一起，反差非常刺眼：64 并发的 Decode 在 Dense 层 `wq_a` 还能稳在约 59 FLOP/B，一进 MoE 层，256 个专家把 384 次激活拆得支离破碎，平均 \(M_e\) 从 48 跌到 1.5，算术强度直接掉回 1.5 FLOP/B 附近。每激活一个专家，芯片都要从显存里搬动几十 MiB 权重，却只算一两行输入。

何况真实业务流量几乎从不均匀，路由经常出现明显偏斜：

```text
Expert 0: 0
Expert 1: 1
Expert 2: 7
Expert 3: 0
Expert 4: 13
...
```

GroupedMatmul 能把这堆大小不一的专家矩阵乘打包成一个分组算子，却改变不了单个分片过小、长短不一的硬件事实。一旦跨 Rank 叠加上 Dispatch / Combine 通信和同步等待，哪怕两轮总 Token 数完全相同，只要专家分布不同，耗时就会拉开差距。

因此分析 MoE 的 Decode 性能时，光报一个 global batch size 远远不够。必须把 Expert Token Histogram、mean / median / p90 / max \(M_e\) 和 empty expert ratio 一起拉出来看，才能看清专家们究竟在干什么活，也才能准确判断 EPLB 和 MoE runtime 改动到底改变了哪一段执行条件。

## 四、长上下文下的滑窗与压缩历史

除了模型权重，Decode 还要反复搬运第二座大山：历史上下文。教材里讲标准 MHA 的 Decode 历史读取通常很简单，每步拿着 `Q_new: [1, d]` 去扫全量 `K_cache[0:L]` 和 `V_cache[0:L]`，上下文长度 \(L\) 翻一倍，每生成一枚新 Token 要读的 KV Cache 就跟着翻一倍。

但在 DeepSeek-V4 身上，直接套用“总长线性翻倍”的直觉会算偏，因为 V4 引入了滑动窗口和两档压缩历史，不同子路径随 \(L\) 增长的曲线完全不同。先看 DeepSeek-V4-Flash 的公开配置：

```text
sliding_window = 128
index_head_dim = 128
index_topk = 512

compress_ratios =
[0, 0, 4, 128, 4, 128, ...]
```

对应到 SGLang Ascend DSV4 的实现，Attention 历史访问要拆成五块来算。先用一张分叉图把它们按“随上下文长度 \(L\) 涨不涨”分清阵营：

```mermaid
flowchart TD
    Q["Decode 当前 1 行 Query（上下文总长 L）"]

    subgraph CAP["封顶组（长上下文下不再线性膨胀）"]
        SWA["1. SWA 滑窗（≤ 128 行 ≈ 128 KiB）"]
        C4A["2. C4 最终 Sparse Attention（top-512 ≈ 512 KiB）"]
    end

    subgraph LIN["随 L 线性增长组（长上下文真正涨起来的部分）"]
        IDX["3. C4 Lightning Indexer（扫全量 L/4 行，增长最快）"]
        C128["4. C128 全量压缩历史（读 L/128 行，斜率压低 128 倍）"]
    end

    subgraph ST["状态维护组"]
        CMP["5. Compressor FP32 State（C4 8 KiB/行，C128 4 KiB/行）"]
    end

    Q --> SWA
    Q --> IDX -->|"选出 Top-512 索引"| C4A
    Q --> C128
    Q --> CMP
```

动手细算之前先统一度量尺。配置里 `qk_nope_head_dim=448`、`qk_rope_head_dim=64`，加起来一行 512 维。本文讨论的是 Ascend 910C 非 arch35 的 `PA_ND` 路径，KV row 为 BF16，单行 logical payload 约为 \(512 \times 2 = 1024\,\mathrm{B}\)，正好 **1 KiB**。这里留两道边界：较新的 `arch35` 路径采用 packed FP8 KV，不能照搬这套字节数；同时 logical payload 也不等于实际 HBM transaction，真实带宽消耗还受 Cache、Prefetch、Page Layout、Tiling、数据格式及多 Head 复用影响。

有了“1 行 = 1 KiB”这把尺子，下面把五块路径逐一称重。

### 1. SWA 滑窗与 C4 最终 Sparse Attention（均已封顶）

第一块是 SWA（滑动窗口注意力）。`sliding_window=128` 把窗口钉死在大约 128 行，粗估逻辑读取约 128 KiB。哪怕上下文从 32K 拉长到 128K 甚至 1M，SWA 这部分都不会继续线性膨胀。

第二块是 C4 层的最终 Sparse Attention。C4 的 `compress_ratio=4`，整段历史压缩后大约有 \(\lceil L/4 \rceil\) 行，但真正送进 Attention 的行要先经 `c4_topk_indices` 筛选，公开配置 `index_topk=512`，长上下文下最终消费的 compressed rows 上限大约就是 512 行。按每条查询、每个 C4 层合计，这两项加起来的逻辑 KV 读取同样封了顶：

~~~math
\begin{aligned}
\mathrm{SWA} &\approx 128 \times 1\,\mathrm{KiB} \\
\text{C4 top-}k &\approx 512 \times 1\,\mathrm{KiB} \\
\text{合计} &\approx 640\,\mathrm{KiB}
\end{aligned}
~~~

### 2. C4 Lightning Indexer：最容易被忽略的线性增长项

第三块是 C4 Lightning Indexer，也是最容易被“Top-K 封顶”遮住的一块。虽然最终 Attention 只挑走了 512 行，但要把这 512 行找出来，Indexer 必须先把全部约 \(\lceil L/4 \rceil\) 个压缩 key 扫一遍。公开配置 `index_head_dim=128`，在本文的 910C 路径里，storage 存放 INT8 key 和 FP16 scale，每行原始 payload 约 128 字节 key 加 2 字节 scale 共 130 字节，整段上下文的逻辑 key 数据量为 \(\lceil L/4 \rceil \times 130\,\mathrm{B}\)，随 \(L\) 线性攀升：

| Context L | C4 Index rows | Logical key payload |
| ---: | ---: | ---: |
| 8K | 2048 | ≈ 0.25 MiB |
| 32K | 8192 | ≈ 1.0 MiB |
| 128K | 32768 | ≈ 4.1 MiB |
| 1M | 262144 | ≈ 32.5 MiB |

这张表量的是候选筛选前面临的历史规模。真实 HBM 流量和耗时还要看缓存与算子访存，但结论很明确：最终 Top-K 有上限，绝不等于 Indexer 也封了顶。做 Profile 时务必把 Lightning Indexer 和最终 Sparse Attention 拆开记账，揉成一条总 Attention 耗时就看不出随长度爬升的真正元凶。

### 3. C128 全量压缩历史与 Compressor State

第四块是 C128 层的全量压缩历史。C128 的 `compress_ratio=128`，Ascend backend 设了 `cmp_sparse_indices=None`，不做二次稀疏挑选，直接读取约 \(\lceil L/128 \rceil\) 行的完整压缩历史。算上 128 KiB 的 SWA，逻辑读取近似为 \((128+\lceil L/128 \rceil)\,\mathrm{KiB}\)：

| Context | C128 Attention logical payload |
| ---: | ---: |
| 8K | ≈ 0.19 MiB |
| 32K | ≈ 0.38 MiB |
| 128K | ≈ 1.13 MiB |
| 1M | ≈ 8.13 MiB |

它同样随上下文线性增长，只是斜率被压低了 128 倍，每多 128 个原始 Token 才大约多读 1 行。

第五块是 Compressor 自身维护的 FP32 state cache。非 online state 的 `last_dim` 为 \(2(1 + \mathtt{overlap}) \times \mathtt{head\_dim}\)：C4 取 `overlap=True`，每行约 2048 个 FP32（8 KiB）；C128 取 `overlap=False`，每行约 1024 个 FP32（4 KiB）。每一步实际访问多少 state rows，取决于 Compressor Plan、Ring State、当前位置和融合算子实现，排查时需直接对照当步的 metadata 和 trace。

### 五块历史路径汇总

把这五块放进同一张表和成本分解式里，长上下文下 Decode Attention 的结构就清晰了（注意 C4 和 C128 分布在不同层，下面的分解是按模块汇总，不代表单层要跑完所有分支，也未展开计算与通信重叠）：

| 历史子路径 | 随上下文 L 的增长 | 单行 / 单层逻辑大小（910C `PA_ND`） | Profile 排查要点 |
| --- | --- | --- | --- |
| SWA 滑窗 | 封顶（\(\le 128\) 行） | 约 128 KiB | 长上下文下不再线性膨胀 |
| C4 最终 Sparse Attention | 封顶（top-512 行） | 约 512 KiB（含 SWA 约 640 KiB） | 需与 Indexer 分开统计 |
| C4 Lightning Indexer | 线性（\(\lceil L/4 \rceil\) 行） | 130 B/行（128K 约 4.1 MiB） | 随 \(L\) 爬升最快的扫描项 |
| C128 全量压缩历史 | 缓线性（\(\lceil L/128 \rceil\) 行） | 1 KiB/行（含 SWA，128K 约 1.13 MiB） | 斜率压低 128 倍 |
| Compressor State | 取决于 Plan 与位置 | C4 约 8 KiB/行，C128 约 4 KiB/行 | 对照当步 metadata 与 trace |

~~~math
\begin{aligned}
&T_{\mathrm{decode\ attention}}(L) \\
&\quad\approx T_{\mathrm{SWA}}(\le 128) \\
&\qquad + T_{\mathrm{C4\,attn}}(\mathrm{top}\,512) \\
&\qquad + T_{\mathrm{C4\,indexer}}(L/4) \\
&\qquad + T_{\mathrm{C128\,attn}}(L/128) \\
&\qquad + T_{\mathrm{compressor\,state}} \\
&\qquad + T_{\mathrm{metadata,\ page\ table,\ cache}}
\end{aligned}
~~~

上下文拉长确实会推高历史开销，但涨的到底是 \(L/4\) 的 Indexer、\(L/128\) 的 C128 压缩历史，还是页表与状态维护，必须逐条核对。标准 MHA 按总长线性估算的直觉，放在这套结构上已经不够用了。

## 五、跨 Token 依赖与重复开销

形状小、历史长之外，Decode 还要扛第三笔账：“每迈一步都得停下来确认结果”带来的重复固定开销。

单条请求每往前走一步，都要依次跑完 Forward、算 Logits、Sampling 采出 \(\mathrm{Token}_t\)，再把 \(\mathrm{Token}_t\) 送回 Embedding 进下一轮 Forward，才能拿到 \(\mathrm{Token}_{t+1}\)。Prefill 末尾吐出首 Token 之后，生成 1000 个 Token 通常还得串行跑约 999 轮 Decode（最终轮数受停止条件影响），这些尚未生成的 Token 没法像已知 Prompt 那样打包送进去。

问题在于，每一轮并不只有矩阵乘和 Attention 在干活：Scheduler 调度、`ForwardBatch` 准备、Graph replay 或 kernel launch、Attention metadata 更新、Collective、DeepEP、Sampling、State publication，全都要跟着跑一遍。单项拿出来也许只有几微秒到几十微秒，乘上几百上千轮，就会直接刻进 TPOT。

```mermaid
flowchart LR
    subgraph PF["Prefill：1 轮处理 2048 个 Token"]
        F1["1 次固定过路费（调度 / Launch / Metadata / 同步）"] --> F2["均摊到 2048 个 Token（单 Token 几乎可忽略）"]
    end

    subgraph DC["Decode：约 999 轮串行生成 1000 个 Token"]
        G1["每轮都重付一次固定过路费"] --> G2["乘以近千轮，直接刻进 TPOT"]
    end
```

所以看执行效率时，“每次 launch 完成了多少有效工作”比单数 Kernel 启动次数更有解释力。围绕这笔固定开销，工程上常用的手段各有分工：Graph Replay 把重复的 Host 算子下发压成一次回放；Fusion 合并相邻小算子，同时省下启动次数和中间结果回写显存；Host Overlap 与 Multi-Stream 试图把互不依赖的 Host 准备、设备计算和跨卡通信叠到一起跑。不过数据依赖和硬件资源竞争依然客观存在，这些手段到底有没有赚到，最终只能看整轮关键路径有没有真缩短。

Chunked Prefill 也在拨“单轮干多少活”这个旋钮：一个超大 Prefill 能把设备算力吃满，却会把正在流式吐字的 Decode 请求晾在一旁；把它切短能及时给 Decode 让路，代价则是增加了批次数和相应的重复准备开销。

## 六、常见优化分别作用在哪里

把前面拆完的矩阵形状、历史访问和执行开销收拢进一张因果图，平时听到的各类推理优化就能准确落位：

```mermaid
flowchart TD
    A["Same DeepSeek-V4 Weights"]

    subgraph PF["Prefill 路径"]
        P["Prefill"] --> P1["很多 Query Rows"]
        P1 --> P2["Dense M 大"]
        P1 --> P3["Expert M_e 相对更大"]
        P2 --> P4["Weight reuse ↑"]
        P3 --> P4
        P4 --> P5["更容易提高计算利用率"]
        P5 --> TTFT["决定 TTFT / Input Throughput"]
    end

    subgraph DC["Decode 路径"]
        D["Decode"] --> D1["每 Request 1 Query"]
        D1 --> D2["Dense M 小"]
        D1 --> D3["Expert M_e 更碎"]
        D1 --> D4["读取 SWA / C4 / C128 历史"]
        D4 --> D5["Indexer / compressed history 随 Context 增长"]
        D2 --> D6["固定 Launch 成本难摊薄"]
        D3 --> D6
        D --> D7["跨 Token 串行依赖"]
        D5 --> TPOT["共同决定 TPOT / Output Throughput"]
        D6 --> TPOT
        D7 --> TPOT
    end

    A --> P
    A --> D
```

对照这张图，把七类常见优化各自的发力点和代价并排摆出来：

| 优化手段 | 瞄准哪处卡点 | 核心机制 | 需同步核算的代价或边界 |
| --- | --- | --- | --- |
| KV / Paged / Radix Cache | 历史重复计算与碎片 | 避免重算历史、按页管理变长内存、跨请求共享相同前缀 | 显存容量上限、页尾碎片、前缀路由命中率 |
| Continuous Batching | Decode 阶段 \(M\) 太小 | 把多条活跃请求的当前 Token 拼进同一轮，拉高权重复用 | KV 占用增加、排队长尾上升 |
| Chunked Prefill | 大 Prefill 阻塞 Decode | 把单轮长 Prefill 切小块，及时给流式 Decode 让出空档 | 增加批次数与重复准备开销 |
| Quantization | 小 \(M\) 权重/激活搬运过重 | 压低单元素字节数 \(b_w\)，提高算术强度 | Dynamic Quant、Scale、Tiling、Launch 与 Epilogue 新增成本 |
| Speculative Decoding | 跨 Token 串行依赖 | 让 Target 一次验证推进多个位置，摊薄权重搬运与固定开销 | Draft、Verify、接受回滚与状态整理的整轮额外开销 |
| Graph Replay / Fusion / Overlap | 每轮重复固定启动开销 | 压缩 Host 算子下发、减少中间写回、重叠独立计算与通信 | 捕图显存与档位填充、硬件资源竞争 |
| PD Disaggregation | Prefill 与 Decode 互相牵制 | 拆成独立资源池，各自匹配最优并行度、显存与组批策略 | KV 跨机传输带宽与请求交接延迟 |

下手挑优化前，先查清时间主要烧在权重搬运、历史索引、调度排队还是每轮固定执行上，远比盲目叠加开关管用。

## 七、用 Profile 判断实际瓶颈

### Ascend 910C 的硬件流水指标

前面的公式和表格负责帮你缩小嫌疑范围，真正落到某一套 Ascend 910C 部署配置上，哪一块才是眼下的主瓶颈，必须把硬件流水指标、算子耗时和整轮时间对齐来看。

在 Ascend Profiling 中，`mac_ratio` 反映 Cube / Matrix 指令周期占比，`vec_ratio` 反映 Vector 指令占比，`mte2_ratio` 反映 MTE2 数据搬运相关周期。这些字段是否输出取决于具体芯片产品和工具版本，解读时也不能脱离算子总耗时单看比例。官方给出的 `memory_bound` 定义如下：

~~~math
\begin{aligned}
&\mathrm{memory\_bound} \\
&\quad= \frac{\mathrm{mte2\_ratio}}{\max(\mathrm{mac\_ratio},\,\mathrm{vec\_ratio})}
\end{aligned}
~~~

在支持该口径的环境里，\(\mathrm{memory\_bound} > 1\) 说明数据搬运相对主要计算流水形成了压力。不同产品和工具版本的字段与流水名称可能有差异，缺失项直接记为 `N/A`，具体支持范围可查阅[官方指标与产品支持说明](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0069.html)。另外，这个比值刻画的是单个算子内部的流水状态，并不能直接回答整轮 Decode 的端到端关键路径卡在哪里。

### 一套可直接照跑的验证矩阵（尚未执行清单）

如果你准备在目标机器上做一轮实证，可以按下面三步收口排查，避免只盯着某一个算子误判全局：

```mermaid
flowchart LR
    S1["1. 锁死模型 / 并行 / 量化，跑 Batch × Context 矩阵"] --> S2["2. 读单算子耗时与 memory_bound = mte2 / max(mac, vec)"]
    S2 --> S3["3. 分开定位三个转折点：Dense / MoE / 整轮 TPOT"]
```

下面这套尚未执行的验证方案可以直接当实验清单来用。开测前先锁死变量：固定 checkpoint、quantization、TP / DP / EP、CANN 版本、Attention backend 和 MoE 通信配置，并对齐上下文长度、缓存命中率、请求数和统计窗口。

| 实验方向 | 扫描变量 | 同步采集的核心指标 |
| --- | --- | --- |
| Prefill 侧 | \(M \in \{128, 512, 1024, 2048, 4096, 8192\}\) | Dense GEMM、GroupedMatmul、Attention、Lightning Indexer、Compressor 与 Collective 的 latency、`mac_ratio`、`vec_ratio`、`mte2_ratio`、`memory_bound` |
| Decode 侧 | 先固定 Context（8K / 32K / 128K），再扫活跃请求数 \(B \in \{1, 2, 4, 8, 16, 32, 64, 128\}\) | Dense \(M\)、Expert \(M_e\) histogram、Dense GEMM / GroupedMatmul / Attention / Indexer latency、DeepEP / HCCL、Host Gap，以及端到端 TPOT 与 output tok/s |

跑完这组 Batch × Context 矩阵，你通常会看到三个并不同步的转折点：Dense GEMM 自己的转折、随 \(M_e\) 分布移动的 MoE 转折，以及整轮 Decode 的端到端转折。哪怕 Dense GEMM 早就进了 Compute-heavy 区间，Attention、C4 Indexer、DeepEP 或 Host Gap 依然可能把整轮速度按在原地。放大 Batch 撬动的是权重复用，拉长 Context 牵动的是历史与索引，把算子流水指标直接接到端到端 TPOT 和吞吐上，找到的转折点才真正对线上服务有用。

### 源码与资料入口

| 分类 | 固定版本入口 |
| --- | --- |
| SGLang Runtime | [ForwardMode / ForwardBatch](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/model_executor/forward_batch_info.py)、[DP Attention batch token accounting](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/managers/scheduler_components/dp_attn.py) |
| DeepSeek-V4 | [SGLang DeepSeek-V4 model](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/models/deepseek_v4.py)、[DeepSeek-V4 MoE implementation base](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/models/deepseek_v2.py)、[DeepSeek-V4-Flash-0731 config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/main/config.json) |
| Ascend 910C DSV4 | [Ascend DSV4 Attention Backend](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py)、[Ascend DSV4 KV Pool](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py)、[DSV4 Compressor state](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/mem_cache/deepseek_v4_compress_state.py)、[DSV4 Compressor](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/layers/attention/dsv4/compressor.py) |
| Profiling | [Ascend AI Core utilization / memory_bound 指标](https://www.hiascend.com/document/detail/en/canncommercial/800/devaids/profiling/atlasprofiling_16_0069.html) |

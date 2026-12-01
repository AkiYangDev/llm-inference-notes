# 大模型集合通信完全入门：AllReduce、AllGather、ReduceScatter、AllToAll 到底怎么搬数据，Ring 和 Tree 算法差在哪？

把一个大模型从单卡切到 8 卡张量并行（TP8）跑起来，很多新手的第一个困惑是，算力明明翻了 8 倍，端到端吞吐却远没有 8 倍。打开 Profiling Trace 一看，时间线上密密麻麻横着一堆名字很长的紫色或橙色色块，比如 `ncclDevKernel_AllReduce_Ring`、`ncclDevKernel_AllReduce_Tree` 或者 `hccl_alltoall`，轻轻松松吃掉一个推理步 20% 到 40% 的时间。

这些色块背后的主角，就是**集合通信（Collective Communication）**。

如果只看英文名字，AllReduce、AllGather、ReduceScatter、AllToAll 长得太像了，刚入门时经常把“谁归约、谁拼接、谁发给谁”混成一团；再往深一层，日志里动不动冒出 Ring、Tree、BusBW、AlgoBW、NVLink、RoCE 这些词，更容易让人云里雾里。

这篇文章不堆晦涩的分布式理论，而是直接用 4 张卡的小例子，从头手推一遍：

1. 四大核心集合通信原语到底怎么搬数据，各自对应推理里的哪一步。
2. 为什么说 `AllReduce = ReduceScatter + AllGather`，以及这个等式怎样帮大模型省下显存和算力。
3. Ring 和 Tree 算法的带宽与延迟账单怎么算，为什么 Prefill 偏爱 Ring 而 Decode 偏爱 Tree。
4. 放到真实 GPU / NPU 集群里，机内与机间带宽、通信掩盖以及“假性通信慢”怎么排查。

在展开之前，先把**点对点通信**和**集合通信**区分开。点对点通信（Point-to-Point，如 `Send` / `Recv`）就像两个人私聊发快递，只涉及发送方和接收方两张卡，流水线并行（PP）把上一层的激活值传给下一张卡用的就是它。而集合通信是**整个通信组（Process Group）里所有卡一起参与的集体动作**，每张卡都在同一时间发出指令、同步交换数据。

```mermaid
flowchart LR
    G["4 张卡组成一个通信组<br/>Rank 0 / 1 / 2 / 3"] --> AR["AllReduce<br/>各卡部分和 -> 求和并广播<br/>典型场景：TP 层输出汇总"]
    G --> RS["ReduceScatter<br/>各卡部分和 -> 求和后各拿 1/N<br/>典型场景：TP 切到序列并行 SP"]
    G --> AG["AllGather<br/>各卡 1/N 分片 -> 拼成完整副本<br/>典型场景：SP 回到 TP / 权重聚合"]
    G --> A2A["AllToAll<br/>按目标重排 -> 私人定制互发<br/>典型场景：MoE 专家路由 Dispatch/Combine"]
```

## 一、用 4 张卡手推一遍：四大核心原语到底怎么搬数据？

为了把四个操作彻底分清，下面所有例子都固定在 **4 张卡（Rank 0、Rank 1、Rank 2、Rank 3）** 上。假设每张卡手里的数据都能切成 4 个等大的小块（下标 `0, 1, 2, 3`），我们直接看每张卡在通信**前后**手里到底握着什么。

### 1.1 AllReduce：把各卡的“半成品”加起来，再人手发一份完整版

在张量并行（TP）里，矩阵乘法会被切分到多张卡上并行算。比如一个 MLP 层的行切分线性层（RowParallelLinear），每张卡只负责一部分输入维度，算出来的结果只是最终输出矩阵的“部分和”（Partial Sum）。真实结果必须把 4 张卡的矩阵按元素相加，而且下一层 RMSNorm 和 Attention 需要每张卡都拿到完整的相加结果。

这个“**先按元素归约（通常是 Sum 求和），再让每张卡都拿到同一份完整结果**”的操作，就是 AllReduce。

假设通信前，Rank 0 拿着 `[a0, a1, a2, a3]`，Rank 1 拿着 `[b0, b1, b2, b3]`，Rank 2 拿着 `[c0, c1, c2, c3]`，Rank 3 拿着 `[d0, d1, d2, d3]`。

定义每一块的求和结果为 `S0 = a0+b0+c0+d0`，`S1 = a1+b1+c1+d1`，`S2 = a2+b2+c2+d2`，`S3 = a3+b3+c3+d3`。AllReduce 结束后，**4 张卡手里一模一样**，全是 `[S0, S1, S2, S3]`。

```mermaid
flowchart LR
    subgraph Before["通信前：每张卡只有部分和"]
        R0["Rank 0: a0, a1, a2, a3"]
        R1["Rank 1: b0, b1, b2, b3"]
        R2["Rank 2: c0, c1, c2, c3"]
        R3["Rank 3: d0, d1, d2, d3"]
    end
    OP["AllReduce (Sum)<br/>按位求和 + 全员同步"]
    subgraph After["通信后：每张卡拿到完整和"]
        A0["Rank 0: S0, S1, S2, S3"]
        A1["Rank 1: S0, S1, S2, S3"]
        A2["Rank 2: S0, S1, S2, S3"]
        A3["Rank 3: S0, S1, S2, S3"]
    end
    R0 --> OP
    R1 --> OP
    R2 --> OP
    R3 --> OP
    OP --> A0
    OP --> A1
    OP --> A2
    OP --> A3
```

在标准 Transformer 推理里，每个 Decoder Layer 在 TP 模式下通常会出现两次 AllReduce，一次在 Attention 的输出投影（`o_proj`）之后，一次在 FFN 的下投影（`down_proj`）之后。一个 64 层的模型，每生成一个 token 就要跑 128 次 AllReduce。

### 1.2 ReduceScatter：求和之后不发整份，每张卡只领自己那 `1/N`

再看同样的初始状态，4 张卡各自握着 4 块部分和 `[a0..a3]`、`[b0..b3]`、`[c0..c3]`、`[d0..d3]`。

但有时候，下一层并不需要每张卡都保存完整结果。比如紧跟在后面的 RMSNorm 是逐 token 独立计算的，每张卡只要处理属于自己的那 `1/4` 个 token 就够了。如果硬做 AllReduce，相当于把同一份数据复制了 4 份，既多占显存，又让 4 张卡把同一个 Norm 算了 4 遍。

**ReduceScatter** 把“求和（Reduce）”和“分散（Scatter）”合二为一。通信结束后，Rank 0 只拿第 0 块的和 `[S0]`，Rank 1 只拿 `[S1]`，Rank 2 只拿 `[S2]`，Rank 3 只拿 `[S3]`。每张卡的数据量直接缩小成原来的 `1/N`，而且已经完成了全局求和。

### 1.3 AllGather：每张卡掏出自己的 `1/N` 碎片，拼成完整版人手一份

AllGather 刚好是 Scatter 的逆过程，而且**不做任何加法或归约**，纯粹是把大家的碎片收集齐，拼成一条完整的张量，然后每张卡各留一份。

承接上面的例子，假设每张卡现在手里只有自己的那 1 块，Rank 0 有 `[S0]`，Rank 1 有 `[S1]`，Rank 2 有 `[S2]`，Rank 3 有 `[S3]`。跑完 AllGather 之后，4 张卡手里全部变成了 `[S0, S1, S2, S3]`。

```mermaid
flowchart TD
    subgraph RS["ReduceScatter：求和并按块分摊（数据量缩为 1/4）"]
        direction LR
        RS_In["4 卡各有 4 块部分和<br/>a0..a3 / b0..b3 / c0..c3 / d0..d3"] --> RS_Op["按块求和 + 分散"] --> RS_Out["Rank 0 拿 S0<br/>Rank 1 拿 S1<br/>Rank 2 拿 S2<br/>Rank 3 拿 S3"]
    end
    subgraph AG["AllGather：收集碎片并全员拼接（数据量恢复 4/4）"]
        direction LR
        AG_In["Rank 0 有 S0<br/>Rank 1 有 S1<br/>Rank 2 有 S2<br/>Rank 3 有 S3"] --> AG_Op["原样收集 + 拼接广播"] --> AG_Out["4 卡全部拿到<br/>S0, S1, S2, S3"]
    end
```

在大模型训练与推理里，AllGather 最常见于三个地方。一是序列并行（SP）算完 RMSNorm 后，需要把切散的 token 重新拼回完整序列送进下一层 QKV 投影；二是 ZeRO-3 / FSDP 训练时，权重平时拆散存在各卡上，前向计算前用 AllGather 临时拼出完整权重；三是 DP Attention（DPA）架构下，各 DP Rank 算完自己的 Attention 后，进入全局共享层或汇总输出时也会调用 AllGather。

### 1.4 AllToAll：每个人给其他人寄一份“私人定制”的快递

前面三个原语里，大家最后拿到的要么是同一份完整数据，要么是同一份总和的不同切片。**AllToAll** 完全不同，它是**点对点矩阵转置（Personalized Exchange）**。Rank `i` 把自己手里的数据分成 `N` 份，第 `j` 份**专门发给 Rank `j`**，别人不需要看。

还是用 4 张卡看一眼数据怎么换位置。假设 Rank 0 手里有 4 个包裹 `[a0, a1, a2, a3]`，分别寄给 Rank 0、1、2、3；Rank 1 的 `[b0, b1, b2, b3]` 也分别寄给 Rank 0、1、2、3，以此类推。

AllToAll 完成后，Rank 0 收到所有发给 0 号的包裹 `[a0, b0, c0, d0]`，Rank 1 收到 `[a1, b1, c1, d1]`，Rank 2 收到 `[a2, b2, c2, d2]`，Rank 3 收到 `[a3, b3, c3, d3]`。把通信前后的 4×4 方阵并排写出来，AllToAll 在数学上就是一次**跨卡矩阵转置**。

```mermaid
flowchart LR
    subgraph Before["Dispatch 前：按来源卡分组（每行是一张卡）"]
        T0["Rank 0 持有：给E0(a0) | 给E1(a1) | 给E2(a2) | 给E3(a3)"]
        T1["Rank 1 持有：给E0(b0) | 给E1(b1) | 给E2(b2) | 给E3(b3)"]
        T2["Rank 2 持有：给E0(c0) | 给E1(c1) | 给E2(c2) | 给E3(c3)"]
        T3["Rank 3 持有：给E0(d0) | 给E1(d1) | 给E2(d2) | 给E3(d3)"]
    end
    A2A["AllToAll / AllToAllv<br/>跨卡矩阵转置"]
    subgraph After["Dispatch 后：按目标专家分组"]
        E0["Rank 0 (专家 E0) 收到：a0, b0, c0, d0"]
        E1["Rank 1 (专家 E1) 收到：a1, b1, c1, d1"]
        E2["Rank 2 (专家 E2) 收到：a2, b2, c2, d2"]
        E3["Rank 3 (专家 E3) 收到：a3, b3, c3, d3"]
    end
    T0 --> A2A
    T1 --> A2A
    T2 --> A2A
    T3 --> A2A
    A2A --> E0
    A2A --> E1
    A2A --> E2
    A2A --> E3
```

在 MoE（混合专家）大模型推理里，AllToAll 是绝对的主角。每张卡先通过 Router 算出每个 token 要去哪几个专家，然后跑一次 **AllToAll Dispatch** 把 token 送到专家所在的卡；专家算完 FFN 之后，再跑一次 **AllToAll Combine** 把结果按原路送回原来的卡。

真实推理里还有一个关键细节。不同专家的热度并不均匀，可能发给 Rank 0 的有 120 个 token，发给 Rank 2 的只有 15 个 token。因此 MoE 实际调用的往往是变长版本的 **`AllToAllv`**（或 DeepEP / FuseEP 这类定制融合通信核），先交换每张卡要发多少条的元数据（`send_counts` / `recv_counts`），再按变长切片搬运。此外，在长上下文的 Ulysses Context Parallelism 里，把“按序列切分”转置成“按 Attention Head 切分”同样靠 AllToAll。

把四个原语放在一张表里对照，就能一眼区分它们的数据流向和成本（假设单卡输入张量总大小为 \(S\)，卡数为 \(N\)）：

| 原语 | 通信前每卡持有 | 通信后每卡持有 | 是否做计算（归约） | 单卡最小净收发量（理想下界） | 大模型推理典型位置 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AllReduce** | 完整尺寸的部分和（大小 \(S\)） | 完整尺寸的全局和（大小 \(S\)） | 是（Sum/Max 等） | \(2 \frac{N-1}{N} S\) | TP Attention `o_proj`、MLP `down_proj` |
| **ReduceScatter** | 完整尺寸的部分和（大小 \(S\)） | 全局和的 `1/N` 切片（大小 \(S/N\)） | 是 | \(\frac{N-1}{N} S\) | TP 切换到 SP、ZeRO-2 梯度切分 |
| **AllGather** | 各自独立的 `1/N` 切片（大小 \(S/N\)） | 拼接后的完整张量（大小 \(S\)） | 否（纯拼接） | \(\frac{N-1}{N} S\) | SP 切回 TP、ZeRO-3 权重聚合、DPA 聚合 |
| **AllToAll** | 发往各卡的 \(N\) 个私有切片（总大小 \(S\)） | 来自各卡的 \(N\) 个私有切片（均摊约 \(S\)） | 否（纯转置） | \(\frac{N-1}{N} S\)（均匀时） | MoE EP Dispatch/Combine、Ulysses CP |

## 二、藏在背后的黄金等式：`AllReduce = ReduceScatter + AllGather`

如果你把上一节里 ReduceScatter 的输出，直接接进 AllGather 的输入，会发现一件很巧妙的事。

初始状态下，4 张卡各有 `[a0..a3]`、`[b0..b3]`、`[c0..c3]`、`[d0..d3]`。第一步跑 **ReduceScatter**，Rank `i` 拿到求和后的第 `i` 块 `[Si]`，单卡净通信量是 \(\frac{N-1}{N} S\)。第二步紧接着跑 **AllGather**，4 张卡把自己手里的 `[Si]` 广播拼接，最后每张卡都拿到 `[S0, S1, S2, S3]`，单卡净通信量还是 \(\frac{N-1}{N} S\)。

两步合起来的最终结果，与直接做一次 **AllReduce** 完全等价；两步加起来的总通信量 \(2 \frac{N-1}{N} S\)，也和一次 Ring AllReduce 一字节不差。

这个等式绝不是数学游戏，它在工程上有两个极其关键的用途。

第一个用途是**底层算法实现**。主流通信库（NCCL、HCCL）里的 Ring AllReduce，内部就是把一次 AllReduce 拆成“先跑一轮 Ring ReduceScatter，再跑一轮 Ring AllGather”。

第二个用途是**零额外通信成本开启序列并行（Sequence Parallelism）**。在经典 TP 里，Linear 层后面做完 AllReduce，4 张卡拿着一模一样的完整激活值各自算一遍 RMSNorm 和 Residual Add，多占了 `N` 倍显存和算力。把那次 AllReduce 从中间劈开，把 RMSNorm 夹在 ReduceScatter 和 AllGather 之间，通信总量完全没涨，中间这段的激活显存和计算量却直接降到了 `1/N`。

```mermaid
flowchart LR
    subgraph PlainTP["传统 TP：RMSNorm 在所有卡上重复算 N 遍"]
        direction LR
        P1["RowParallel Linear<br/>各卡产出部分和"] --> P2["AllReduce<br/>通信量 2(N-1)/N * S"] --> P3["RMSNorm + Add<br/>每张卡存 100% 激活"] --> P4["ColumnParallel Linear"]
    end
    subgraph TPSP["TP + 序列并行 SP：把 AllReduce 劈开，把 Norm 夹进去"]
        direction LR
        S1["RowParallel Linear<br/>各卡产出部分和"] --> S2["ReduceScatter<br/>通信量 (N-1)/N * S"] --> S3["RMSNorm + Add<br/>每张卡只存 1/N 激活"] --> S4["AllGather<br/>通信量 (N-1)/N * S"] --> S5["ColumnParallel Linear"]
    end
```

在大模型推理框架（如 SGLang、vLLM）里，你还会看到这个等式的另一种变形。把 `RowParallel GEMM + ReduceScatter` 融合成单个算子，或者把 `AllGather + ColumnParallel GEMM` 融合成单个算子，一边搬一块数据一边算一块矩阵，直接把通信藏进计算时间里。

## 三、Ring 和 Tree 算法差在哪？一张账单算清带宽与延迟

明白了“搬什么数据”，接下来看“**怎么搬最快**”。

假设你要写一个最朴素的 AllReduce，第一反应大概是选 Rank 0 当“班长”（星型拓扑 / Parameter Server），让其他 `N-1` 张卡把数据全发给 Rank 0，Rank 0 加完再发回给所有人。

这个朴素方案为什么在 8 卡以上直接崩盘？因为 Rank 0 的网卡成了唯一的咽喉。当卡数 \(N\) 变成 8、16、64 时，Rank 0 要吞吐 \(2(N-1)S\) 的数据，通信时间随 \(N\) 线性暴涨，而其他卡之间的高速链路全在干瞪眼。

要对比真正高效的算法，只需要一个经典的 **\(\alpha\)-\(\beta\) 通信耗时模型**（Hockney 模型）。把任意一次集合通信的总耗时拆成两部分：

\[
T = \text{Steps} \times \alpha + \frac{V}{\text{BW}}
\]

公式里只有两个物理量。第一项里的 \(\alpha\) 是**单跳启动延迟**，即每次发起通信、同步握手、数据包走过一跳链路带来的固定开销，通常是微秒（\(\mu\text{s}\)）量级，走多少步（Steps）就要付多少次 \(\alpha\)。第二项里的 \(V / \text{BW}\) 是**带宽传输时间**，即单卡需要发出的总字节数 \(V\) 除以单向有效链路带宽 \(\text{BW}\)，数据量越大，这一项占比越高。

Ring 和 Tree 两种算法，本质上就是在这两项之间做取舍。

### 3.1 Ring AllReduce：把卡连成一圈，榨干每一条双向链路

Ring 算法的想法很巧妙，把 \(N\) 张卡首尾相接排成一个逻辑环（`0 -> 1 -> 2 -> 3 -> 0`），把每张卡手里大小为 \(S\) 的张量切成 \(N\) 份，每份大小 \(S / N\)。

整个过程严格分成两阶段，每张卡**同时**往右邻居发一块、从左邻居收一块，所有网卡满载并行。在阶段一的 **Ring ReduceScatter**（走 \(N - 1\) 步）里，第 1 步 Rank 0 把自己的第 0 块发给 Rank 1，Rank 1 收到后加到自己的第 0 块上，同时 Rank 1 把第 1 块发给 Rank 2，经过 \(N - 1\) 步后，每张卡手里刚好有一块累加齐了所有 \(N\) 张卡的数据。接着进入阶段二的 **Ring AllGather**（再走 \(N - 1\) 步），每张卡把自己手里那块完整的最终结果继续顺着环往右传，收到直接覆盖，再走 \(N - 1\) 步后，所有卡都集齐了全部 \(N\) 块。

现在套进 \(\alpha\)-\(\beta\) 公式算账。总步数是 \(2(N - 1)\) 步，每步发 \(S/N\)，单卡发送总字节数和总耗时分别为：

\[
V_{\text{Ring}} = 2 \cdot \frac{N - 1}{N} \cdot S
\]

\[
T_{\text{Ring}} = 2(N - 1)\alpha + \frac{2(N - 1)}{N} \cdot \frac{S}{\text{BW}}
\]

盯住公式右边那一项看。无论集群是 8 卡、32 卡还是 128 卡，\(\frac{N-1}{N}\) 永远小于 1，单卡的带宽传输量始终被按在 \(2S\) 以内，**几乎不随卡数 \(N\) 增长**。在数学上，这已经达到了理论带宽最优（Bandwidth-Optimal）。

但再看公式左边那一项，步数是 \(2(N - 1)\)。8 张卡要接力 **14 跳**，64 张卡要接力 **126 跳**。

如果传的是大张量（比如 Prefill 阶段 4096 个 token，FP16 下单卡张量有几十 MB），带宽传输时间占大头，14 跳的微秒级延迟可以忽略不计，Ring 是绝对王者。可一旦到了 **Decode 阶段**，batch 只有 8 或 16，每个请求每次只吐 1 个 token，隐藏维度 7168、BF16 下整个张量只有 **112 KB 到 224 KB**。在 400 GB/s 的 NVLink 上，传 224 KB 只要不到 1 微秒，结果 Ring 光是沿环传话的十几跳、几十跳固定延迟就把耗时拉大了好几倍。

### 3.2 Tree 与 Double Binary Tree：把线性接力折成对数级二叉树

为了治小消息在多卡下的高延迟，NCCL 和 HCCL 引入了 **Tree AllReduce**。

思路很直觉，不再排成一条长蛇传话，而是排成一棵二叉树。向上归约（Reduce）时，叶子节点把数据发给父节点，父节点边收边加，一路汇总到根节点，只需要 \(\log_2 N\) 跳；向下广播（Broadcast）时，根节点把最终结果沿树原路发回所有叶子节点，再走 \(\log_2 N\) 跳。

总跳数直接从线性的 \(2(N - 1)\) 降到对数级的 \(2 \log_2 N\)。64 张卡时，跳数从 **126 跳骤降到 12 跳**，延迟整整低了一个数量级。

不过，普通单棵二叉树有个硬伤。叶子节点只收发一次，而中间节点要同时对接子节点和父节点，带宽利用率只有 Ring 的一半左右。为此，NVIDIA 在 NCCL 2.4 引入了经典的 **Double Binary Trees（双二叉树）**，把同一批卡同时编排成树 A 和树 B 两棵互补的二叉树，让**在树 A 里当叶子节点的卡，在树 B 里当内部节点**，数据切成两半同时在两棵树上跑。这样每张卡的发送和接收通道都吃满，既保留了 \(O(\log N)\) 的低延迟，又把渐近带宽拉回到了和 Ring 同一个级别。

```mermaid
flowchart TD
    subgraph Ring["Ring AllReduce：逻辑环接力"]
        direction LR
        R0((Rank 0)) --> R1((Rank 1)) --> R2((Rank 2)) --> R3((Rank 3)) --> R0
    end
    subgraph Tree["Tree AllReduce：二叉树汇聚与广播"]
        direction TB
        TR((Root / Rank 0)) <--> TL((Rank 1))
        TR <--> TR2((Rank 2))
        TL <--> TL1((Rank 3))
    end
    MSG{"看单次通信消息大小 S<br/>与通信组卡数 N"}
    MSG -->|"大消息（Prefill / 大 Batch / 训练）<br/>带宽受限"| Ring
    MSG -->|"小消息（Decode / 大规模多卡）<br/>延迟受限"| Tree
```

现代硬件还往前多走了一步。在带 NVSwitch 的多卡节点（如 Hopper / Blackwell 的 **NVLS / NVLink Sharp**）或全互联拓扑上，交换机芯片本身具备在网计算（In-Network Reduction）能力，各卡直接把数据发给交换机，交换机当场求和再播回来，逻辑跳数进一步压缩到接近 1 跳。实际跑推理时，你不需要手动写死算法，NCCL / HCCL 内部维护着基于消息字节数和卡数的代价模型，会自动在 Ring、Tree、NVLS / CollNet 之间动态切换。

把三种算法拉到同一张对比表里：

| 算法 | 通信跳数（延迟项） | 单卡总流量（带宽项） | 最擅长的场景 | 短板 |
| :--- | :--- | :--- | :--- | :--- |
| **朴素星型（单点汇总）** | \(2\) | 中心卡 \(2(N-1)S\) | 几乎不用于大模型训练推理 | 中心卡网卡瞬间打爆，完全无法扩展 |
| **Ring AllReduce** | \(2(N - 1)\) | \(2 \frac{N-1}{N} S\) | Prefill、大 Batch、中大张量（MB 级以上） | 卡数 \(N\) 大且消息小时，跳数延迟过高 |
| **Double Binary Tree** | \(O(\log_2 N)\) | 渐近接近 \(2S\) | Decode 小张量（KB 级）、大规模跨机多卡 | 超大消息且流水线填充开销上略逊于 Ring |

> 顺手看懂测速工具里的两个指标。跑 `nccl-tests` 或 `hccl_test` 时，屏幕会打印 **AlgoBW**（算法带宽，直接用 `张量大小 S / 耗时` 算出来）和 **BusBW**（总线带宽，乘上算法流量系数，比如 AllReduce 乘以 \(2(N-1)/N\)）。要判断你的集合通信有没有跑满硬件链路，看 **BusBW** 才对得上网卡或 NVLink 的标称物理带宽。

## 四、回到真实推理现场：拓扑、掩盖与“假性通信慢”

教科书里的公式假设所有链路一样快、所有卡同时到达起跑线。可一进真实集群，下面三个现实约束往往比算法本身影响更大。

### 4.1 机内 NVLink / HCCS 与机间 IB / RoCE：差出一个数量级的带宽悬崖

单台 8 卡或 16 卡服务器内部，卡与卡之间通过 **NVLink**（NVIDIA GPU）或 **HCCS**（昇腾 NPU）直连，单卡双向带宽通常在 **400 GB/s 到 900 GB/s** 量级；而跨服务器走 **InfiniBand（IB）** 或 **RoCE** 网卡，单张 200G / 400G 网卡的有效单向带宽大约只有 **25 GB/s 到 50 GB/s**。

机内和机间，带宽直接差出 **8 到 15 倍**，延迟也要高出好几倍。

这条物理鸿沟直接决定了大模型部署的两条铁律。第一，高频、同步、强依赖的 TP AllReduce 尽量死锁在单机机内（比如 TP4 / TP8，或在超节点 HCCS / NVLink Domain 内跑 TP16），一旦把 TP 跨出普通 RoCE 机间网，Decode 延迟会立刻雪崩。第二，跨机链路优先留给通信频率低或可切分掩盖的并行维度，比如流水线并行（PP，只在层边界发点对点激活）、数据并行（DP），或者做了异步掩盖的 MoE 专家并行（EP）。

### 4.2 通信掩盖（Overlap）：别让几百 TFLOPS 的算力干等网卡

如果计算流（Compute Stream）和通信流（Comm Stream）傻傻地串行排队，那一步的总时间就是 `计算时间 + 通信时间`。现代推理引擎花了大量精力做 **Compute-Communication Overlap（计算与通信掩盖）**，把串行变成并行，目标是让总耗时趋近于 `max(计算时间, 通信时间)`。

工程里最常见的掩盖手法有两种。

第一种是**双微批次流水（Two-Batch Overlap，TBO）**。把当前一个大 batch 劈成 Micro-batch A 和 Micro-batch B 两半。当 A 正在跑 MoE 的跨机 `AllToAll` Dispatch/Combine 通信时，GPU / NPU 的计算核并不闲着，立刻切去算 B 的 Attention 和共享专家 GEMM；等 B 发起通信时，A 的数据刚好回来，立刻接上算 A。DeepSeek-V3/V4 配合 DeepEP 实现高吞吐推理，核心靠的就是这套乒乓流水。

第二种是**算子与通信融合（Tile 级流水，如 MC2 / GEMM-ReduceScatter）**。不把整个大矩阵全算完才开始通信，而是按输出块（Tile）切开。第 0 块矩阵乘法一落盘，通信引擎立刻把第 0 块推出去做 ReduceScatter，同时计算单元马不停蹄去算第 1 块。在昇腾 Ascend C 上，这类通算融合算子（MC2）能把大量 TP 通信直接藏在矩阵计算背后。

```mermaid
flowchart LR
    subgraph Serial["串行执行：算力与网卡轮流发呆"]
        direction LR
        C1["GEMM / Attention<br/>（网卡空闲）"] --> M1["AllReduce / AllToAll<br/>（算力空闲）"] --> C2["下一层计算"]
    end
    subgraph Overlap["双微批次 / 分块掩盖：两条流同时满载"]
        direction TB
        S_Comp["计算流：Micro-batch A 计算 ---> Micro-batch B 计算 ---> Micro-batch A 专家计算"]
        S_Comm["通信流：（准备）-----------> Micro-batch A AllToAll -> Micro-batch B AllToAll"]
    end
```

### 4.3 排查陷阱：Trace 里 AllReduce 占比很高，真的是网卡慢吗？

这是新手看 Profiling Trace 时最容易踩的坑。

因为集合通信本质上自带一道**全局栅栏（Barrier）**，只要通信组里有一张卡没到齐，先到的卡就只能停在通信核里空转等待。

举个真实场景。8 张卡跑 MoE 推理，Rank 0 到 Rank 6 都在 0.4ms 内算完了本地专家，冲进 AllReduce / Combine 等待同步；只有 Rank 7 因为分到了一个超级热点专家（或者宿主机 CPU 触发了一次 Python GC 卡顿），花了 2.0ms 才算完。

结果你在 Rank 0 的 Trace 上会看到一条长达 **1.6ms 的 AllReduce 紫色大长条**，占了整个 step 的一半以上。如果你只盯 Rank 0，很容易误判成网卡坏了或者带宽打满了。

正确的排查动作永远是**对齐所有 Rank 的时间线**，找最后进入集合通信的那张卡（**Straggler 慢节点**）。如果所有卡几乎同时进入通信、同时结束，且换算出的 BusBW 远低于硬件标称值，才是真正的网络拥塞、路由配置或算法选型问题；如果只有一张卡进得特别晚，其他卡都在等它，那通信本身一点都不慢，根因是计算负载不均（比如 MoE 专家热点）或 Host 侧调度气泡。

## 五、新手最容易踩的 4 个误区

把平时排障和评审里反复遇到的 4 个概念混淆收拢在这里，做一次快速自检。

1. 误以为“卡数 N 翻倍，AllReduce 的带宽通信量也会翻倍”。其实 Ring AllReduce 的单卡发送量是 \(2\frac{N-1}{N}S\)，8 卡是 \(1.75S\)，64 卡是 \(1.97S\)，带宽项几乎不随卡数膨胀。真正随卡数 \(N\) 变差的是 Ring 的跳数延迟 \(2(N-1)\alpha\)，所以大卡数小消息时才会切到 Tree 算法。
2. 误以为“AllGather 和 AllToAll 都是所有卡互相发数据，差不多是一回事”。AllGather 发出去的是**同一份公开数据**，最后所有卡拿到完全一样的拼图；AllToAll 发出去的是**按目标切好的私有数据**，每张卡最后拿到的是不同内容（矩阵转置）。尤其在 MoE 推理里，AllToAll 往往是变长非均匀的（`AllToAllv`），一张热点卡就能把整组拖慢。
3. 误以为“把一次 AllReduce 拆成 ReduceScatter + AllGather，多了一次通信调用，肯定更慢”。从通信字节数看，两者完全守恒；拆开之后反而能把夹在中间的 RMSNorm 激活显存和计算量压到 `1/N`，还更容易和前后的 GEMM 做分块融合掩盖。只有在极小 batch、延迟极度敏感且无法融合的场景下，多一次 kernel launch 才需要权衡。
4. 误以为“只要集合通信不报错，卡死了肯定是硬件或者驱动挂了”。多卡服务挂死（Hang）里，超过一半是业务代码违反了**集合通信契约**，比如某个分支条件（如提前 `break`、不同步的采样结束判断、投机解码接受长度不一致）导致 Rank 0 调用了 AllReduce，而 Rank 1 跳过了这次调用，或者两张卡传进同一个 Group 的张量 shape / dtype 不一致。遇到分布式卡死，先查各卡的调用序列和张量契约，比盲目重启机器快得多。

## 六、延伸阅读与实战入口

如果这篇图解帮你把四大原语、Ring / Tree 和硬件拓扑串了起来，接下来可以顺着这条路线进入真实推理框架与排障实战：

- 先建立多卡并行全景地图，阅读 [模型怎样跨多卡运行：从显存容量到 TP、DP Attention 与 EP](why-large-models-need-multi-card-tp-dp-ep.md)，把本文的集合通信原语一一对应回 TP、DPA 和 EP 的权重与激活切分。
- 想看 SGLang 真实通信组与源码，可以先读 [SGLang Rank 与 Group：读懂 TP、DP Attention 和 EP 坐标](sglang-rank-group-deepseek-v4.md)，再读 [SGLang Collective：从张量分片到 Attention 与 MoE 通信](sglang-collectives-deepseek-v4.md)，了解生产代码里怎么组织 Process Group 和 DeepEP / FuseEP。
- 想理解 MoE AllToAll 负载不均的根因与解法，可以配合阅读 [什么是 MoE 大模型推理？稀疏激活、路由与专家并行入门](../fundamentals/what-is-moe-inference.md) 与 [什么是 EPLB 和动态 EPLB？MoE 专家负载均衡入门指南](what-is-eplb-and-dynamic-eplb.md)。
- 想在 Trace 里实战揪出通信气泡与慢节点，直接看 [怎么看懂一张 GPU / NPU Profiling Trace？从时间线里一眼揪出 5 类常见性能瓶颈](../fundamentals/how-to-read-gpu-npu-profiling-trace.md)。
- 遇到分布式卡死或通信不匹配时，可以直接照着本站收录的 [Collective 契约核查技能（collective-contract-review）](../../skills/collective-contract-review/README.md) 逐项排查。

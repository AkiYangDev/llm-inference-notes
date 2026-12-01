# 什么是 FlashAttention 与长上下文瓶颈？从 O(N²) 显存墙、分块计算到 Context Parallelism

先算一笔很吓人的显存账。

假设你把一本 **128K Token** 的长文档丢进一个拥有 32 个注意力头（Attention Heads）、使用 BF16（每个数占 2 字节）的模型。如果按教科书上的标准 Attention 公式，老老实实先把每个 Token 对其他所有 Token 的相关性分数矩阵 \(S = QK^T\) 算出来存进显存，这一张 \(N \times N\) 的中间矩阵有多大？

`32 个头 × 131,072 × 131,072 × 2 字节 ≈ 1,099 GB`！

注意，这还只是**单条请求、单层网络**里的一张临时分数矩阵。一张 80 GB 显卡连这一层都还没算完，显存就已经炸穿十几倍了。

可现实中，今天的推理引擎不仅能在单机上稳稳跑完 128K Prefill，甚至还能做到和标准 Attention **数学上严格等价、不掉一点精度**。把这道 \(O(N^2)\) 显存墙推倒的核心算法，就是 **FlashAttention**；而当序列长度继续膨胀到单卡算力也扛不住时，把一条超长序列切给多张卡协同计算的，就是 **Context Parallelism（CP，上下文并行）**。

这篇文章面向零基础读者，用 7 张示意图和几笔简单的算术例子，把 HBM 与片上缓存、FlashAttention 分块、Online Softmax、FlashDecoding 和 Context Parallelism 一次串起来。

## 标准 Attention 为什么在长上下文上直接撞上 \(O(N^2)\) 显存墙？

标准自注意力（Self-Attention）只有三行公式，给定长度为 \(N\)、维度为 \(d\) 的 \(Q, K, V\)：

1. \(S = QK^T\)（生成 \(N \times N\) 的注意力分数矩阵）；
2. \(P = \text{softmax}(S)\)（对每一行做归一化，依然是 \(N \times N\) 的概率矩阵）；
3. \(O = PV\)（加权求和，得到 \(N \times d\) 的输出矩阵）。

在纸面上看这三步毫无毛病，但放到真实的 GPU 或昇腾 NPU 上，它踩中了硬件存储架构里最大的痛点：**片外显存和片上缓存的速度差了一个数量级**。

- **HBM（高带宽显存）**：容量大（如 64 GB 或 80 GB），但带宽相对慢（约 1.5–3 TB/s），相当于大仓库；
- **SRAM / 昇腾 UB（片上高速缓存）**：容量极小（几十 KB 到几十 MB），但带宽极快（十几到二十 TB/s），相当于紧贴计算核心的工作台。

标准 Attention 的致命问题，在于它把三步拆成了三次独立的算子执行：先算完整个 \(N \times N\) 的 \(S\) 写回 HBM 仓库；再从 HBM 把庞大的 \(S\) 整个搬回工作台算 Softmax，得到同样庞大的 \(P\) 再写回 HBM；最后再把 \(P\) 从 HBM 搬回来乘上 \(V\)。

```mermaid
flowchart LR
    HBM1["HBM（大容量，带宽慢）<br/>存 Q, K, V"] -- "1. 读 Q, K" --> C1["计算 S = QK^T"]
    C1 -- "2. 写回巨型 N×N 矩阵 S" --> HBM2["HBM 显存墙<br/>128K 单层即超 1 TB"]
    HBM2 -- "3. 再次读出 S" --> C2["计算 P = softmax(S)"]
    C2 -- "4. 写回巨型 N×N 矩阵 P" --> HBM3["HBM 反复读写<br/>算力核心全程干等搬数据"]
    HBM3 -- "5. 再次读出 P 与 V" --> C3["计算 O = PV 写回输出"]
```

序列越长，\(N \times N\) 膨胀得越夸张。显卡上强大的矩阵计算核心大部分时间都在干等数据从 HBM 搬进搬出，同时显存容量瞬间被中间矩阵撑爆。

## FlashAttention 的核心直觉：IO-Aware 分块（Tiling）

2022 年 Tri Dao 提出的 **FlashAttention** 换了一个完全不同的视角：既然 HBM 读写才是瓶颈，那**绝对不要把完整的 \(N \times N\) 矩阵写进 HBM**！

它的做法叫做 **IO-Aware Tiling（感知存储层级的分块计算）**：

1. 把 \(Q\)、\(K\)、\(V\) 按行切成很小的块（Tile，比如每块 64 或 128 个 Token），确保每一小块能**完全塞进极快的片上 SRAM / UB 工作台**；
2. 每次只把一小块 \(Q_i\) 搬上工作台，然后流式地把一小块一小块的 \(K_j, V_j\) 依次搬进来；
3. 在片上缓存里**一口气连续做完**局部的 \(Q_i K_j^T\)、局部 Softmax 和局部 \(P_{ij} V_j\) 累加，算完一小块立刻丢掉局部的 \(S_{ij}\) 和 \(P_{ij}\)；
4. 全部小块扫完之后，**只把最终体积很小的输出 \(O_i\)（形状为 \(N \times d\)）写回 HBM**。

```mermaid
flowchart TD
    HBM["HBM 显存<br/>仅存放 Q, K, V 与最终输出 O（显存降至 O(N)）"]
    HBM -- "按小块流式载入 Qi, Kj, Vj" --> SRAM["片上高速 SRAM / 昇腾 UB<br/>块内直接完成 QK^T → Online Softmax → PV 累加<br/>局部 Sij / Pij 算完即丢，永不写回 HBM"]
    SRAM -- "全部块累加完毕后，仅写回最终 Oi" --> HBM
```

这里有一个非常容易被误解的事实：**FlashAttention 并没有减少计算量（FLOPs 依然是 \(O(N^2)\)）**。它之所以能把速度拉快好几倍、同时让 128K 长文本不再 OOM，靠的是把 \(O(N^2)\) 级别的 HBM 读写和中间显存占用彻底消灭，让硬件终于能把算力花在计算而不是搬运上。

## 分块最大的数学拦路虎：Online Softmax 怎么在不看全行的情况下算准？

读到这里，细心的读者马上会提出一个尖锐的问题：

> 矩阵乘法可以分块累加，但 **Softmax 需要知道整行 128K 个数的最大值 \(m\) 和指数和 \(l = \sum e^{x_j - m}\)**！你每次只把 128 个 Key 搬进片上缓存，根本还没见过后面那 127,872 个 Key，怎么可能提前把 Softmax 算对？

这正是 FlashAttention 最巧妙的数学核心：**Online Softmax（在线动态重标定）**。不用背复杂推导，看一个只有两块、每块 2 个数字的小例子，你立刻就能看懂：

- **先算第 1 块**：假设 \(Q\) 和第 1 块 \(K_1\) 算出来的分数是 `[2, 4]`。此时我们只见过这一块，先记下当前局部最大值 \(m_1 = 4\)，算出局部指数和 \(l_1 = e^{2-4} + e^{4-4} = e^{-2} + 1\)，以及对应的加权分子输出 \(O_1\)。
- **再读第 2 块**：第 2 块 \(K_2\) 的分数是 `[1, 6]`。坏了，出现了更大的最大值 **6**，新的全局最大值变成 \(m_{\text{new}} = \max(4, 6) = 6\)！
- **原地修正，绝不返工**：我们完全不需要回头重读第 1 块的原始数据，只需要把第 1 块已经算好的 \(l_1\) 和 \(O_1\) 统统乘上一个极小的修正系数：
  \[\alpha = e^{m_1 - m_{\text{new}}} = e^{4 - 6} = e^{-2}\]
  因为 \(e^{x - 4} \times e^{4 - 6} = e^{x - 6}\)，乘完之后，第 1 块的旧结果瞬间就对齐到了新的基准 \(m_{\text{new}} = 6\) 上！接着直接把第 2 块的贡献加上去，更新 \(l_{\text{new}}\) 和 \(O_{\text{new}}\) 即可。

```mermaid
flowchart LR
    B1["第 1 块分数 [2, 4]<br/>记录 m1 = 4, l1, O1"] --> B2["第 2 块分数 [1, 6]<br/>发现新最大值 m_new = 6"]
    B2 --> FIX["无需重读第 1 块！<br/>将旧 l1, O1 乘修正因子 e^(4-6) 后<br/>直接叠加第 2 块结果"]
    FIX --> OUT["全部块扫完后除以最终 l<br/>结果与全局 Softmax 数学严格等价"]
```

只要在片上缓存里为每一行多维护两个小小的标量 \((m, l)\)，就能单趟流式扫完 128K 个 Key，算出**数学上严格精确**的 Attention 输出。

## 从 FlashAttention 到 FlashDecoding：长上下文 Decode 为什么还要拆 KV 轴？

FlashAttention 解决长上下文 **Prefill** 非常完美，可到了长上下文 **Decode** 阶段，它又会遇到一个新瓶颈。

FlashAttention 默认是沿着 `Batch × 注意力头数 × Q 的分块数` 来分配 GPU / NPU 计算核心的。在 Prefill 阶段，一条 128K 的请求光 Q 就能切出上千个块，能把整张卡上百个计算核心塞得满满当当。

但在 Decode 阶段，每条请求每次只生成 **1 个新 Token（Q 长度 = 1）**。如果当前并发很小（比如 Batch = 1，8 个 KV Head），按 Q 轴切分一共只能派出 **8 个计算任务块**，整张卡剩下 90% 的计算核心全部在干瞪眼，却让那 8 个核心苦苦去扫完 128K 长的历史 KV Cache！

为了解决这个问题，Tri Dao 团队又提出了 **FlashDecoding**。思路极其干脆：**既然 Q 轴太短切不开，那就把 128K 长的 KV 序列轴切开并行算！**

1. 把 128K 长的 KV Cache 切成比如 64 段（每段 2K），派发给 64 个计算核心**同时并行**算局部 Attention，每个核心各自输出一小份局部的 \((m_k, l_k, O_k)\)；
2. 最后跑一个极轻量的归约（Reduction）步骤，用刚才同一套 Online Softmax 修正公式把 64 份结果合并成最终输出。

```mermaid
flowchart LR
    subgraph FA["标准 FlashAttention（Decode 小批量）"]
        Q1["Q 长度 = 1，仅 8 个 Head<br/>只唤醒 8 个核心，90% 核心闲置"]
    end

    subgraph FD["FlashDecoding（沿 KV 长度切分并行）"]
        K1["KV 块 1 (0~2K) → 核心 1 算 (m1,l1,O1)"] --> RED["轻量归约合并<br/>Online Softmax 汇总输出"]
        K2["KV 块 2 (2K~4K) → 核心 2 算 (m2,l2,O2)"] --> RED
        K3["... 共 64 个核心满载并行 ..."] --> RED
    end
```

## 当单卡连 128K Prefill 都算太慢时：Context Parallelism（CP）登场

FlashAttention 把显存墙推倒了，但它并没有消灭 Attention 的 \(O(N^2)\) **计算量**。序列长度从 32K 翻四倍到 128K，Attention 的浮点计算量会暴涨 **16 倍**！单卡做一次 128K 甚至 512K 的冷 Prefill，首字延迟（TTFT）动辄几十秒，而且超长上下文的 KV Cache 和中间状态也可能超出一张卡的显存上限。

这时就需要多张卡联手分摊同一条长序列，也就是 **Context Parallelism（CP，上下文并行）**，专门沿着**序列长度维度 \(N\)** 把一条长输入切给多张卡一起算。

目前工业界最主流的 CP 实现有两条路线：

1. **Ring Attention（环形点对点传递）**：把 128K 序列切给 4 张卡，每卡拿 32K。各卡先用本地 Q 算本地 K/V，同时把自己的 K/V 沿着逻辑环发给下一张卡、接收上一张卡传来的 K/V；一共转 4 圈，每圈用 Online Softmax 累加结果。因为通信和本地计算可以高度重叠，非常擅长跨节点超长序列。
2. **DeepSpeed Ulysses（All-to-All 转成头并行）**：在进入 Attention 前做一次 All-to-All 通信，把张量布局从“每张卡拿 1/4 序列、全部 Head”转置成“**每张卡拿完整 128K 序列、但只算 1/4 的 Head**”。转置完直接调用现成的单卡 FlashAttention，算完后再做一次 All-to-All 转回序列切分。实现简单，但在跨机慢速网络下通信开销敏感，且并行度不能超过 KV Head 数量。

```mermaid
flowchart LR
    subgraph RING["路线 A：Ring Attention（P2P 环形接力）"]
        R0["卡 0 (Q0)"] -- "传 KV" --> R1["卡 1 (Q1)"]
        R1 -- "传 KV" --> R2["卡 2 (Q2)"]
        R2 -- "传 KV" --> R3["卡 3 (Q3)"]
        R3 -- "传 KV 环形接力" --> R0
    end

    subgraph ULY["路线 B：DeepSpeed Ulysses（All-to-All 转置）"]
        U1["按序列切分<br/>每卡 32K × 32 Heads"] -- "All-to-All" --> U2["按头切分<br/>每卡完整 128K × 8 Heads<br/>直接调用本地 FlashAttention"]
        U2 -- "All-to-All 还原" --> U3["回到按序列切分继续算 FFN"]
    end
```

### 因果掩码（Causal Mask）带来的隐形大坑：为什么不能直接按顺序切 4 段？

在大模型推理里，第 \(t\) 个 Token 只能看见它自己和前面的 Token（\(\le t\)），不能偷看后面的未来 Token。画成 \(N \times N\) 矩阵，只有**左下角三角形**需要真正计算，右上角全是被 Mask 掉的 0。

如果你把 128K 简单粗暴地按顺序切给 4 张卡：

- **卡 0** 拿 `0 ~ 32K`：只需要算最顶端那一个小三角形，计算量只占总面积的 **1/16**；
- **卡 3** 拿 `96K ~ 128K`：需要看遍前面全部 128K，计算量高达 **7/16**，是卡 0 的整整 **7 倍**！结果卡 0 早早算完干坐着，整组卡被迫等卡 3 一个人苦干。

成熟的 CP 实现（如 Striped Attention / Zigzag 切分）用了一个非常聪明的**头尾配对**办法：把 128K 切成 8 份，把最轻的第 1 份和最重的第 8 份打包给卡 0（`1 + 8 = 9`），第 2 份和第 7 份给卡 1（`2 + 7 = 9`），以此类推。这样 4 张卡拿到的下三角面积完全一样，计算负载均衡瞬间拉平！

```mermaid
flowchart TD
    subgraph NAIVE["朴素顺序切分（严重负载不均）"]
        N0["卡 0 (0~32K)：面积 1 份 → 极快结束干等"]
        N3["卡 3 (96K~128K)：面积 7 份 → 慢卡拖垮全场"]
    end

    subgraph ZIG["头尾配对 Zigzag 切分（完美均衡）"]
        Z0["卡 0：第 1 段 + 第 8 段 → 面积均衡"]
        Z1["卡 1：第 2 段 + 第 7 段 → 面积均衡"]
        Z2["卡 2：第 3 段 + 第 6 段 → 面积均衡"]
        Z3["卡 3：第 4 段 + 第 5 段 → 面积均衡"]
    end
```

## 长上下文优化全家桶全景与新手 4 大误区

把这篇长上下文 Prefill 机制和前面讲过的 [什么是 KV Cache](what-is-kv-cache.md) 拼在一起，长上下文推理的四道关口就全部打通了：

```mermaid
flowchart TD
    LC["128K+ 长上下文推理四大瓶颈"]
    LC --> B1["1. Prefill 中间分数矩阵 O(N²) 显存墙<br/>解法：FlashAttention（片上分块 + Online Softmax）"]
    LC --> B2["2. Decode 长 KV 扫描吃不满计算核心<br/>解法：FlashDecoding（沿 KV 轴并行 + 归约）"]
    LC --> B3["3. 单卡 O(N²) 计算太慢 / 超长显存放不下<br/>解法：Context Parallelism（Ring / Ulysses + Zigzag 均衡）"]
    LC --> B4["4. 历史 KV Cache 显存占用与带宽压力<br/>解法：MLA 压缩 + SWA 滑动窗口 + IndexCache + RadixCache"]
```

最后再避开四个新手最常混淆的误区：

1. **以为“FlashAttention 是近似算法，会损失模型精度”**：它通过 Online Softmax 实时修正分母和累加值，数学上与标准 Attention 严格等价，并不是稀疏近似或有损压缩。
2. **以为“FlashAttention 把计算复杂度降到了 \(O(N)\)”**：它把**中间显存占用**从 \(O(N^2)\) 降成了 \(O(N)\)，但**计算量（FLOPs）依然是 \(O(N^2)\)**。序列拉到 128K 以上时，算力耗时依然按平方级增长，所以才需要配合 CP、Prefix Cache、SWA 滑动窗口或稀疏 TopK 复用（如 IndexCache）。
3. **以为“CP 切分卡数越多，整机吞吐就越高”**：把 CP2 改成 CP4 确实能加快单条超长请求的 Prefill 速度，但它同时缩小了并发 DP 组数、增加了跨卡通信和页预算开销，在整体 PD 吞吐上未必更高（真实对比见 [CP2 替代 CP4：通信组变小了，为什么整体吞吐没有提高？](../performance/ascend-910c-cp2-vs-cp4-prefill-throughput.md)）。
4. **以为“开了 FlashAttention 和前缀缓存，90% 命中就等于省掉 90% 时间”**：哪怕 90% 的前缀 KV 已经命中缓存不用重算，剩下 10% 的新 Query 依然要和全部 128K 历史 KV 做一遍 Attention，再加上 PD 交接和尾块开销，实际耗时节省远小于 90%（实测拆解见 [前缀命中之后的剩余成本](../performance/128k-prefix-cache-remaining-costs.md)）。

## 下一步怎么接着读

如果你已经看清了 FlashAttention 和 Context Parallelism 的底层账，可以接着顺着本站的 128K 长上下文专题深入实战：

- **回看 KV Cache 压缩与复用全链**：读 [什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](what-is-kv-cache.md)。
- **看真实集群里 CP2 与 CP4 的吞吐取舍**：读 [CP2 替代 CP4：通信组变小了，为什么整体吞吐没有提高？](../performance/ascend-910c-cp2-vs-cp4-prefill-throughput.md)。
- **看 128K 上下文上限、SWA 与稀疏复用实战**：读 [128K 输入、1K 输出，SGLang 的上下文上限和 SWA 尾部预算怎么配？](../performance/sglang-swa-prefix-tails-and-context-length.md) 和 [DeepSeek-V4 IndexCache freq2：跨层 TopK 复用省了什么](../performance/deepseek-v4-indexcache-freq2-cross-layer-topk-reuse.md)。

## 参考资料

- Tri Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022；以及 *FlashAttention-2* (2023)、*FlashDecoding* (2023)。
- Hao Liu et al., *Ring Attention with Blockwise Transformers for Near-Infinite Context*, ICLR 2024；Sam Ade Jacobs et al., *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models*, 2023。

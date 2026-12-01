# 线性注意力与混合架构推理入门：SWA、Mamba 与 Gated DeltaNet 为什么能让显存 O(1)，推理引擎又为什么头疼？

如果你看过前面讲 [KV Cache](what-is-kv-cache.md) 和 [FlashAttention](what-is-flashattention-and-long-context.md) 的文章，一定对传统 Transformer 的死穴印象深刻：**上下文越长，KV Cache 显存越是线性暴涨（\(O(N)\)），Decode 阶段每吐一个字要从 HBM 搬运的数据也跟着线性暴涨。** 哪怕用上了 GQA 和 DeepSeek MLA 压缩，只要上下文拉到 128K 甚至 1M，历史缓存依然会迅速吞掉整机显存。

为了从根上打破这条 \(O(N)\) 魔咒，2025 到 2026 年的新一代大模型（比如 Qwen3-Next、Jamba、MiniMax、DeepSeek SWA 混合变体等）纷纷走向了同一条路：**用 SWA（滑动窗口注意力）和线性注意力 / 状态空间模型（Mamba、Gated DeltaNet）替换掉绝大部分传统全局注意力层，组成“混合架构（Hybrid Architecture）”。**

算法论文里，这听起来像一场完胜：显存复杂度直接变成常数 \(O(1)\)，100 万上下文和 1 千上下文占的状态大小一模一样！

但只要你问一句一线写 SGLang 或 vLLM 的推理引擎工程师，他们多半会苦笑一下：“省显存是真的香，但**前缀缓存、投机解码回滚、混合内存池和分块算子全得重写一遍**。”

这篇文章用 7 张图，把算法直觉和引擎痛点两面一次讲透：

1. Full Attention 为什么躲不开 \(O(N)\) 显存，SWA 和线性注意力分别是怎么把它压成 \(O(1)\) 的。
2. 从朴素线性注意力到 Mamba，再到最新的 Gated DeltaNet，每一代都在解决什么缺陷。
3. 既然 \(O(1)\) 这么省，为什么主流大模型都不做成纯线性，而是做成“3:1 或 7:1 混合架构”。
4. 放到真实推理引擎里，\(O(1)\) 循环状态为什么会把 Prefix Cache、投机解码和内存调度折腾得头疼，主流引擎又是怎么化解的。

```mermaid
flowchart LR
    CTX["上下文长度从 4K 拉到 128K / 1M"] --> FULL["Full Attention（全局注意力）<br/>保存全部历史 K/V<br/>显存 O(N)，Decode 访存 O(N)"]
    CTX --> SWA["SWA（滑动窗口注意力）<br/>只留最近 W 个 token（如 4096）<br/>显存 O(W) = 常数上限"]
    CTX --> LIN["Mamba / Gated DeltaNet（线性/SSM）<br/>历史折叠进固定尺寸状态矩阵 S<br/>显存 O(1)，Decode 算力 O(1)"]
```

## 一、为什么传统注意力绕不开 \(O(N)\)，而线性注意力能压成 \(O(1)\)？

想看懂线性注意力，只需要盯着标准注意力公式里最关键的那一步看。

在传统 Full Attention 里，第 \(t\) 个 token 拿着自己的查询向量 \(q_t\)，去和历史上每一个 token 的键 \(k_1, k_2, \dots, k_t\) 做点积，**先过一道非线性的 Softmax**，再用算出来的权重去加权求和所有历史值 \(v_1, \dots, v_t\)：

\[
o_t = \sum_{i=1}^{t} \frac{\exp(q_t k_i^\top)}{\sum_{j=1}^{t} \exp(q_t k_j^\top)} v_i
\]

坏就坏在这个 `exp(q_t k_i^T)` 上。因为 `q_t` 和 `k_i` 被死死锁在指数函数里面，**在不知道未来的 `q_t` 长什么样之前，你绝对无法把历史上的 `k_1, v_1` 和 `k_2, v_2` 提前合并成一个紧凑总结**。你只能像个强迫症档案管理员一样，把过去一百万个字对应的每一个 \(k_i, v_i\) 全部原封不动存进 HBM，每次新生成一个字，再从头到尾翻一遍档案柜。

### 思路 A：SWA（滑动窗口注意力），干脆只看最近 \(W\) 个字

第一种减负思路非常直接粗暴。绝大多数时候，预测下一个词最依赖的还是最近几千个字。**滑动窗口注意力（Sliding Window Attention，SWA）**规定每层只维护一个固定长度 \(W\)（比如 `4096`）的环形缓冲区（Ring Buffer）。第 `4097` 个字进来时，就把第 `1` 个字的 KV Cache 扔掉覆盖。

因为窗口大小 \(W\) 是常数，无论文章写到 10 万字还是 100 万字，SWA 层的显存和每步计算量永远被死死封顶在 \(O(W)\)。

### 思路 B：线性注意力与 SSM，拿掉 Softmax 用矩阵结合律折叠历史

第二种思路更彻底：如果把 Softmax 拿掉（或者换成一个可拆分的线性核函数），再利用矩阵乘法的结合律，把括号换个位置会怎样？

\[
o_t = \sum_{i=1}^{t} (q_t k_i^\top) v_i = q_t \underbrace{\left(\sum_{i=1}^{t} k_i^\top v_i\right)}_{S_t}
\]

盯着括号里那一项 \(S_t\) 看！假设每个头的键维度是 \(d_k = 128\)，值维度是 \(d_v = 128\)。每个历史 token 贡献的外积 \(k_i^\top v_i\) 都是一个 `128 × 128` 的小矩阵，**把过去一百万个 token 的 `128 × 128` 矩阵加在一起，结果依然只是一个 `128 × 128` 的矩阵 \(S_t\)！**

每来一个新 token，更新状态只需要做一步极其轻巧的增量累加：

\[
S_t = S_{t-1} + k_t^\top v_t, \qquad o_t = q_t S_t
\]

这就是 \(O(1)\) 显存和 \(O(1)\) 解码速度的全部秘密。模型不再保存越来越长的历史档案柜，而是把所有读过的内容实时压进一本**固定页数的“压缩笔记本” \(S_t\)** 里。读第 100 个字和读第 100 万个字，笔记本厚度纹丝不动，翻阅一次的时间也完全恒定。

```mermaid
flowchart LR
    subgraph Full["Full Attention：Softmax 锁死合并，档案柜越堆越长"]
        direction LR
        FK["历史 K1..Kt, V1..Vt<br/>随长度线性膨胀"] --> SM["Softmax(qt * K^T)"] --> FO["输出 ot"]
    end
    subgraph Linear["线性注意力 / SSM：结合律折叠，永远只有一块固定矩阵"]
        direction LR
        LS["固定尺寸状态矩阵 S_{t-1}<br/>(如 128 x 128)"] --> UP["增量更新<br/>S_t = Update(S_{t-1}, kt, vt)"] --> LO["直接相乘<br/>ot = qt * S_t"]
    end
```

## 二、从朴素线性注意力到 Mamba，再到 Gated DeltaNet：怎么给“笔记本”配橡皮擦？

如果上面那个 `S_t = S_{t-1} + k_t^T v_t` 真的那么完美，Transformer 早就退出历史舞台了。问题出在**记忆冲突**上：一本只有 `128 × 128` 大小的笔记本，只往里加字、从来不擦旧字，写满几百个词之后字迹就全糊成一团黑墨水，模型彻底失忆。

近两年线性注意力与状态空间模型（SSM）的飞速演进，本质上就是围绕“**怎么聪明地遗忘和精准覆写**”连跳了三级台阶。

### 第一代：朴素线性注意力（只写不擦）

纯累加 `S_t = S_{t-1} + k_t^T v_t`。所有旧信息一视同仁永久堆积，很快塞爆矩阵秩（Rank）的表达容量，长文检索和复杂推理效果很差。

### 第二代：Mamba / Mamba-2 / GLA（加上数据相关的“全局淡化遗忘门”）

Mamba（选择性状态空间模型）和 Gated Linear Attention（GLA）迈出了关键一步：给历史状态乘上一个由当前输入动态决定的衰减因子 \(\alpha_t \in (0, 1)\)：

\[
S_t = \alpha_t S_{t-1} + k_t^\top v_t
\]

你可以把 \(\alpha_t\) 想象成**会随时间淡化的墨水**。遇到重要转折或新话题时，模型把 \(\alpha_t\) 调小，主动把过时的旧上下文整体淡化腾出空间；遇到需要长久记住的信息时，把 \(\alpha_t\) 调近 `1.0` 尽量保留。Mamba-2 进一步证明了结构化状态空间对偶（SSD），让这套机制在底层也能像矩阵乘法一样高效利用 GPU Tensor Core。

### 第三代：Gated DeltaNet（淡化墨水 + 按 Key 精准擦除再覆写）

Mamba 的全局衰减门依然偏粗糙：它想忘掉某一条过时变量（比如代码里 `x = 1` 后来改成了 `x = 5`），只能把整张状态矩阵一起按比例冲淡，连带误伤其他还得记住的变量。

**Gated DeltaNet** 引入了经典的 **Delta Rule（误差修正法则）**，相当于给固定笔记本配了一把**精准橡皮擦**。每次准备把新键值对 \((k_t, v_t)\) 写进笔记本之前，它先拿着 \(k_t\) 去旧笔记本里查一下“现在 \(k_t\) 这个位置存着什么值”（即 \(S_{t-1} k_t\)），算出新值与旧值的差额（Delta），然后只擦掉旧值、写入差额：

\[
S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top
\]

看括号里那一项：\(\alpha_t\) 负责整体温和衰减，而 \((I - \beta_t k_t k_t^\top)\) 负责沿着当前键 \(k_t\) 的方向精准抹除旧记录，最后加上 \(\beta_t v_t k_t^\top\) 写上新值。这让 Gated DeltaNet 在多轮状态追踪、变量更新和长文关联召回上，把早期线性模型甩开了一大截。

```mermaid
flowchart LR
    G1["第一代：朴素线性注意力<br/>S_t = S_{t-1} + k^T v<br/>只写不擦，很快糊成一团"] --> G2["第二代：Mamba / GLA<br/>S_t = α_t * S_{t-1} + k^T v<br/>全局淡化旧墨水，腾出容量"] --> G3["第三代：Gated DeltaNet<br/>全局淡化 + 按 Key 精准擦除再覆写<br/>擅长变量更新与状态追踪"]
```

## 三、既然 \(O(1)\) 这么香，为什么主流大模型都要做成“混合架构”？

哪怕进化到了 Gated DeltaNet，信息论里还有一道绕不过去的物理铁律：**你不可能把一本 10 万字的电话簿无损塞进一张 128×128 的固定矩阵里。**

如果要让模型精准复述 5 万字前出现过的一串随机 UUID、或者把前文某段代码逐字符原样搬运过来（即大海捞针 / In-Context Exact Recall），必须能直接“回头翻原始档案”。纯线性模型因为没有保留原始 token 的 K/V，这类精确检索任务天生不如 Full Attention。

工程界给出的最优解非常务实，那就是**混合架构（Hybrid Architecture）**。比如把模型按 **3:1**（如 Qwen3-Next 每 3 层 Gated DeltaNet 配 1 层 Full Attention）或者 **7:1**（7 层 SWA/线性 + 1 层 Full Attention）交错叠在一起：

```mermaid
flowchart TD
    IN["输入 Token 隐状态"] --> L0["Layer 0：Gated DeltaNet / SWA<br/>状态 O(1) — 负责局部与流式记忆"]
    L0 --> L1["Layer 1：Gated DeltaNet / SWA<br/>状态 O(1)"]
    L1 --> L2["Layer 2：Gated DeltaNet / SWA<br/>状态 O(1)"]
    L2 --> L3["Layer 3：Full Global Attention<br/>保留完整 KV — 负责跨 128K 大海捞针精准检索"]
    L3 --> NEXT["下一组 3:1 混合 Block 循环..."]
```

算一笔直白的显存账。如果 75% 的层换成了 \(O(1)\) 状态的线性层（或小窗口 SWA），只有 25% 的层保留 Full Attention，那在 128K 长上下文下，**全模型的 KV Cache 显存直接砍掉 75%（省出 4 倍并发容量）**，而那 25% 的全局注意力层刚好兜住了精确回忆与复杂推理的上限。如果再把这 25% 的全局层叠上 GQA 或 [MLA 压缩](rope-and-mla-decoupled-rope-primer.md)，长上下文推理成本甚至能压低一个数量级。

## 四、算法很美好，推理引擎为什么头疼？三大一线工程难题

站在论文视角，混合架构简直完美；可一旦要塞进 SGLang、vLLM 这类高吞吐在线推理引擎里跑生产服务，工程师立刻会撞上三堵原本在纯 Transformer 里根本不存在的墙。

### 痛点 1：Prefix Cache（前缀缓存）不能再按 Token 免费切片复用了

在传统 Full Attention 里，PagedAttention 和 RadixCache 之所以能玩出花来，靠的是一个隐含前提，即 **KV Cache 是按 token 追加（Append-Only）的**。请求 A 算完 `[0..1000]` 之后，哪怕它继续生成到了 `2000`，第 `0..700` 个 token 的 KV Page 依然原封不动躺在显存里。新请求 B 只要命中前 700 个字，直接把页表指针指过去就行，零拷贝、零额外显存。

但到了 Mamba / Gated DeltaNet 这里，规则全碎了。循环状态 \(S_t\) 是**原地覆写（In-Place Mutation）**的！请求 A 算到第 1000 个字时，显存里只剩 \(S_{1000}\)，第 700 个字时的中间状态 \(S_{700}\) 早就被覆盖蒸发了，**你根本无法把 \(S_{1000}\) 切一刀还原回 \(S_{700}\)**。

就连 SWA 也会让前缀复用踩坑。比如窗口 \(W = 4096\)，请求 A 算到第 10,000 个字时，环形缓冲里只留着 `[5904..10000]`，前面 `[0..5903]` 已经驱逐掉了；此时新请求 B 带着 `[0..5000]` 过来想复用前缀，会发现对应窗口早空了（我们在 [SGLang SWA 前缀长尾分析](../performance/sglang-swa-prefix-tails-and-context-length.md) 里也专门拆过这类长尾约束）。

```mermaid
flowchart TD
    subgraph FullKV["传统 Full KV Cache：按页追加，任意位置零成本切片"]
        direction LR
        P1["Page 0..700"] --> P2["Page 701..1000"] --> P3["Page 1001..2000"]
        B1["新请求 B 匹配 0..700"] -.->|"直接共享指针"| P1
    end
    subgraph SSMState["线性循环状态 S_t：原地覆写，历史状态已蒸发"]
        direction LR
        S0["S_700（已被覆盖丢失）"] -.-> S1["S_1000（已被覆盖丢失）"] -.-> S2["显存只剩 S_2000"]
        B2["新请求 B 匹配 0..700"] -.->|"无法切片还原！<br/>只能重算或依赖定期 Snapshot"| S0
    end
```

推理引擎怎么化解？目前主流方案是**块边界状态快照（Periodic State Checkpointing）**，即在 RadixTree 的节点边界（比如每 256 或 512 个 token）专门拷贝一份 \(S_t\) 的快照存进状态池里。这样下次有请求命中到对应前缀节点时，直接从那个节点拷贝快照出来继续递推。代价则是显存里要额外养一批历史快照，需要在“快照粒度”和“额外状态显存”之间精打细算。

### 痛点 2：投机解码（Speculative Decoding）的验证与回滚变重了

在 [投机解码](../speculative-decoding/what-is-speculative-decoding.md) 里，草稿模型一口气猜出 5 个 token，主模型并行验证后可能只接受前 2 个、拒掉后 3 个。

对 Full Attention 来说，回滚几乎零成本：5 个位置写进去了，拒掉后 3 个只需要把请求的长度指针 `seq_len` 往前拨 3 格，下次覆盖写就行。

但对线性注意力层来说，主模型验证这 5 个草稿 token 时，状态会一口气从 \(S_t\) 滚到 \(S_{t+5}\)。如果第 3 个草稿被拒掉了，必须把状态精准退回到 \(S_{t+2}\)！如果不提前保存中间态，状态一旦被原地改写就再也回不去了。

```mermaid
flowchart LR
    D["验证 5 个草稿 Token<br/>期望只接受前 2 个"] --> FKV["Full KV：改 seq_len 指针即可<br/>O(1) 无痛回滚"]
    D --> FSSM["线性状态：必须显式落盘每步候选状态<br/>S_{t+1}, S_{t+2}, ..., S_{t+5}<br/>接受第 2 个后把 S_{t+2} 拷贝回主状态槽"]
```

因此，支持混合架构做投机解码的引擎，必须在验证 Kernel 里增加一个“**多步候选状态缓存（Intermediate State Cache）**”路径：并行验证 \(K\) 个草稿时，同时吐出 \(K\) 份中间状态，Accept 判定完再把被接受位置对应的那份状态拷贝回请求的主状态槽。树状投机解码（如 EAGLE Tree）甚至要在树分支上管理父子状态索引，实现复杂度比纯 Transformer 高出一大截。

### 痛点 3：Prefill 与 Decode 彻底分裂成两套算子，且混合层必须维护“异构内存池”

在线性注意力里，还有一个有趣的算力悖论。

Decode 阶段每次只来 1 个 token，用单步递推公式 `S_t = Update(S_{t-1}, k_t, v_t)` 极其轻快，显存访存极小。可到了 **Prefill 阶段**（一次性进来 8,192 个 token），如果你傻傻地写个 `for t in range(8192)` 串行循环更新 \(S_t\)，每步都是小向量运算，几百 TFLOPS 的 GPU Tensor Core 或昇腾 Cube 单元 99% 都在发呆！

为了在 Prefill 阶段吃满矩阵算力，所有现代线性模型在工程上都采用**分块并行算法（Chunkwise Parallel Scan / WY 表示法）**，把 8,192 个 token 切成 128 块（每块 64 个 token），**块内**展开成稠密矩阵乘法甩给 Tensor Core / Cube 满载并行算，**块间**才用递推公式传递状态 \(S\)。

与此同时，在混合架构的推理引擎内部，内存管理器也不再是单一的 `KV Cache Pool`，而是必须同时维护**异构多池**：
- 全局 Attention 层走传统的 **Paged KV Pool**（按 Page 分配，随长度动态增长）。
- SWA 层走带驱逐边界的 **Sliding Window Pool**（超过窗口自动回收旧页）。
- Mamba / Gated DeltaNet 层走固定槽位的 **Recurrent State Pool**（每条活跃请求占 1 个固定大小的 `State Slot` + 1D 卷积历史 `Conv State`）。

```mermaid
flowchart LR
    subgraph Engine["混合架构推理引擎内部双轨执行"]
        direction TB
        OP1["Prefill 阶段：Chunkwise 分块矩阵并行<br/>吃满 Tensor Core / Cube 算力"]
        OP2["Decode 阶段：Fused Recurrent 单步递推<br/>极低访存，吃满带宽"]
    end
    subgraph Pools["异构内存管理器（按层类型分池）"]
        direction TB
        P1["Full Attn 层 -> Paged KV Pool（动态页表）"]
        P2["SWA 层 -> 环形窗口 Pool（超窗驱逐）"]
        P3["Linear / SSM 层 -> 固定 State Pool + Snapshot 槽"]
    end
    Engine --> Pools
```

这种异构结构也给 **Continuous Batching（Chunked Prefill 混批）** 和 **CUDA / ACL Graph 捕图** 带来了额外工程量：同一个 Batch 里既有需要走 Chunkwise 算子的 Prefill 请求、又有走单步递推的 Decode 请求，调度器必须把它们精准拆流或用变长分块内核统一处理，且状态槽地址同样必须满足静态图地址不变的铁律。

把三类核心注意力/序列层放在一张表里做一次全景对照：

| 维度 | Full Attention（含 GQA/MLA） | SWA（滑动窗口） | Mamba / Gated DeltaNet（线性/SSM） |
| :--- | :--- | :--- | :--- |
| **单层显存复杂度** | \(O(N)\)（随长度线性暴涨） | \(O(W)\)（封顶于窗口大小） | \(O(1)\)（固定状态矩阵） |
| **Decode 单步访存** | \(O(N)\) | \(O(W)\) | \(O(1)\) |
| **大海捞针精确回忆** | 最强（保留全部原始 K/V） | 仅限最近 \(W\) 窗口内 | 较弱（受固定矩阵容量限制） |
| **Prefix Cache 复用** | 原生按页任意切片，最友好 | 受窗口驱逐边界限制 | 无法原地切片，需靠块级 Snapshot |
| **投机解码回滚** | 极简（回退 `seq_len` 即可） | 较简（窗口内回退指针） | 较复杂（需缓存中间状态再拷贝回滚） |
| **Prefill 执行形态** | FlashAttention 分块矩阵乘 | 带窗口 Mask 的 FlashAttention | Chunkwise 分块矩阵并行 + 块间递推 |

## 五、新手最容易踩的 4 个误区

1. 误以为“用了 Mamba 或 Gated DeltaNet，模型就完全不需要 KV Cache 了”。2025–2026 年绝大多数生产级强模型都是**混合架构**，依然保留了 12.5%–25% 的 Full Attention 层；只是 KV Cache 缩小了 4 到 8 倍，再加上线性层自身的 Recurrent State 与 Conv State，算显存预算时要把两块池子加在一起算。
2. 误以为“\(O(1)\) 状态一定比 Full Attention 快”。在短上下文（比如 512–2K token）和小 Batch 场景下，Full Attention 配合 FlashAttention 已经极度成熟，而线性层的状态矩阵读写和 Chunkwise 额外开销未必占便宜；线性与混合架构真正的杀手锏是在 **32K–1M 超长上下文与大并发 Decode** 下把显存墙和带宽墙彻底推远。
3. 误以为“开了前缀缓存，混合模型也能像纯 Transformer 一样随便命中任意前缀长度”。如果引擎没有开启或不支持 SSM State Snapshot，遇到线性层时前缀缓存只能跳过重算，或者只能对齐到预设的快照块边界（比如每 512 token 一个快照点），命中率特性和纯 Transformer 完全不同。
4. 误以为“Prefill 阶段线性注意力也是逐 token 串行算的”。如果真是串行算，8K Prefill 会慢到不可用；真实推理引擎在 Prefill 阶段一定走的是 Chunkwise 并行算法（把局部递推转成大矩阵乘法），只有 Decode 阶段才切回单步递推。

## 六、延伸阅读与实战入口

想把混合架构与站内已有的长上下文、缓存和投机解码深度内容连起来读，可以沿着这条路线继续：

- 回顾传统 Transformer 为什么会撞上 \(O(N)\) 显存墙和 \(O(N^2)\) 计算墙：[什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](what-is-kv-cache.md) 与 [什么是 FlashAttention 与长上下文瓶颈？](what-is-flashattention-and-long-context.md)。
- 看看真实 SGLang 生产环境里 SWA 滑动窗口对前缀缓存与长尾延迟的具体影响：[SGLang SWA 前缀长尾与上下文长度分析](../performance/sglang-swa-prefix-tails-and-context-length.md)。
- 对比“靠算法改架构省显存（混合架构）”与“靠系统分层卸载扛显存（L1/L2/L3）”两条互补路线：[多级 KV Cache 与 Offloading 入门：HiCache / Mooncake / LMCache 怎么用内存和 SSD 扛流量？](../sglang/hierarchical-kv-cache-and-offloading-primer.md)。
- 理解投机解码原本的验证与回滚机制，对照为什么循环状态会让它变复杂：[什么是投机解码（Speculative Decoding）？](../speculative-decoding/what-is-speculative-decoding.md)。

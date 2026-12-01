# 什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩

刚部署大模型推理服务时，很多人以为把模型权重塞进显存就万事大吉了。结果服务一上线，用户发来几条 32K 或 128K 的长文档，并发刚拉起来一点，显存就立刻报警，新请求卡在队列里动弹不得，甚至直接 OOM。

把显存吃干抹净的头号元凶，几乎总是 **KV Cache**。

用一句话概括，KV Cache 是大模型推理里最核心的“**用空间换时间**”机制：把已经算过的历史 Token 的 Key 和 Value 向量存进显存，这样生成第 1001 个词时，就不用把前面 1000 个词从头再算一遍。但这份“缓存账”一旦遇上长上下文和高并发，体积会迅速超过模型权重本身。过去几年里，从系统层的 **PagedAttention**、**RadixCache**，到模型架构层的 **GQA**、**DeepSeek MLA**，几乎半部大模型推理优化史，都是在想方设法把 KV Cache 管好、压小、用省。

```mermaid
flowchart LR
    S0["无 KV Cache（每生成 1 词重算全部历史）"] -->|"空间换时间"| S1["标准 KV Cache（快了，但显存随 长度 × 并发 爆炸）"]
    S1 -->|"系统层治浪费"| S2["PagedAttention（分页去碎片）+ RadixCache（跨请求复用前缀）"]
    S2 -->|"架构层砍体积"| S3["GQA / DeepSeek MLA / 滑窗压缩（从源头压缩单 Token 体积）"]
```

下面不堆公式黑话，顺着这条演进路线，用具体数字和图示把 KV Cache 的底层逻辑、显存账、分页与前缀复用，以及 MLA 压缩一次讲透。

<details markdown="1">
<summary>源码基线与估算口径说明</summary>

文中涉及的 SGLang 实现入口固定在 `sgl-project/sglang @ 2914be608009b65099c4c52ba118a597bf1b1421`。第 2 节使用典型 70B 级标准 MHA 尺寸做教学对照，第 5 节的 MLA 算例采用 DeepSeek-V3 的公开维度（61 层、512 维 latent + 64 维 RoPE、BF16），实际部署的最终容量以启动日志打印为准。

</details>

## 一、为什么需要 KV Cache？用空间换时间的直觉

在自回归生成里，模型每生成一个新 Token，Attention 层都要让当前新词去回看前面所有历史词。以第 4 步（准备生成第 5 个词）为例，当前词的查询向量 \(q_4\) 需要和前面所有词的键向量 \([k_1, k_2, k_3, k_4]\) 算相关性分数，再对值向量 \([v_1, v_2, v_3, v_4]\) 加权求和。

如果不做任何缓存，每往前推一步，系统都得把前面所有历史词重新送进网络，把 \(k_1, v_1, k_2, v_2, \dots\) 一遍遍重复投影出来，总计算量会随生成长度平方级膨胀。而仔细一看，历史词的 \(k\) 和 \(v\) 一旦算出来，在后面的生成步里**完全不会改变**。把它们老老实实存进显存，第 4 步就只需要投影当前新词的 \(q_4, k_4, v_4\)，把 \(k_4, v_4\) 追加到缓存末尾，直接和缓存里的历史拼在一起算就行。

```mermaid
flowchart TD
    subgraph NO["没有 KV Cache（第 4 步）"]
        A1["重新输入全部 4 个词：[t1, t2, t3, t4]"] --> A2["重复投影全部 K1..K4 和 V1..V4"] --> A3["大量重复计算，生成越长越慢"]
    end

    subgraph YES["开启 KV Cache（第 4 步）"]
        B1["只输入当前 1 个新词：t4"] --> B2["只投影 q4, k4, v4"]
        B2 --> B3["把 k4, v4 追加到 KV Cache"]
        CACHE["显存中已存的 K1..K3, V1..V3"] --> B4["Attention 读取全部 K1..K4, V1..V4"]
        B3 --> B4
    end
```

这里有一个新手常问的好问题：**为什么只缓存 K 和 V，不缓存 Q？**

答案藏在因果掩码（Causal Mask）里。第 1 个词的 \(q_1\) 只在算第 1 步时用来看它自己，第 2 个词的 \(q_2\) 只在第 2 步用来看前两个词；因为过去的位置永远不会回头去看未来新生成的词，历史词的 `Q` 算完当步输出后就彻底退休了，后面再也用不到。真正会被每一个未来新词反复读取的，只有历史词的 `K` 和 `V`。

## 二、KV Cache 到底占多少显存？亲手算一笔“显存爆炸”账

存下历史换来了计算量暴降，代价是显存占用开始跟着“上下文长度”和“并发请求数”双双起飞。标准多头注意力（MHA）下，单个 Token 的 KV Cache 占用非常容易手算：

```text
单 Token KV 字节数 = 2 (K 和 V) × 层数 × KV Head 数 × 单 Head 维度 × 每元素字节数
```

代入一个经典的 70B 级标准 MHA 尺寸（`80` 层、`64` 个 KV Head、单 Head `128` 维、BF16 每元素 `2` 字节）：

```text
单 Token = 2 × 80 × 64 × 128 × 2 字节 = 2,621,440 字节 = 2.5 MiB
```

单看 `2.5 MiB` 好像不大，把长度和并发乘上去，画风立刻突变：

| 负载形态 | 总历史 Token 数 | 标准 MHA KV 显存占用 | 直观感受 |
| --- | ---: | ---: | --- |
| 1 条 4K 请求 | 4,096 | 10 GiB | 还能轻松塞下 |
| 1 条 32K 长文请求 | 32,768 | 80 GiB | **单条请求直接撑爆一整张 64 GB / 80 GB 卡** |
| 16 条 32K 并发请求 | 524,288 | 1,280 GiB | 远超 70B 模型 BF16 权重（约 140 GB）数倍 |

而且 KV Cache 带来的不只是**容量压力**，还有**带宽压力**：在 Decode 阶段，每生成 1 个新词，Attention 都要把这条请求的整段历史 KV 从 HBM 显存搬出来读一遍。历史越长，每步搬运的数据越多，生成速度（TPOT）就越慢。

## 三、系统层优化（一）：PagedAttention 怎样消灭显存碎片

在显存本来就金贵的前提下，早期的推理引擎还把大量显存白白浪费在了“连续内存预分配”上。因为用户发来一条请求时，系统根本不知道模型最后会吐 200 个词还是 4000 个词，只能按最大允许长度（比如 `max_seq_len = 4096`）提前给每条请求划出一整块连续显存。

这种粗暴切法同时制造了三种浪费：预留了 4096 槽位却只生成到 500 词，剩下 3596 槽位一直空着没人能用（预留浪费）；请求之间释放出来的零散空隙拼不成一大块连续空间（外部碎片）；真实可用的 KV 显存往往不到总量的一半。

2023 年 vLLM 提出的 **PagedAttention** 直接借用了操作系统的虚拟内存分页思想，把这个问题彻底治好了：

1. 把物理显存里的 KV 池切成固定大小的 **Page / Block**（例如每页装 16 或 64 个 Token 的 KV）；
2. 对模型而言，一条请求的逻辑上下文依然是从 0 到 `L-1` 连续排列的，但它在物理显存里可以拆散存到任意空闲的 Page 里，用一张 **Page Table / Block Table** 记录映射关系（在 SGLang 里对应 [memory_pool.py](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/mem_cache/memory_pool.py) 中的 `ReqToTokenPool` 与 `KVCache`）；
3. 请求一边生成一边按需领新页，用完立刻归还给公共显存池。

```mermaid
flowchart TD
    subgraph OLD["传统连续预分配（大量空间白白闲置）"]
        O1["Req A 预留 4096 槽：[已用 500 槽 | 空置 3596 槽（别人不能用）]"]
        O2["Req B 预留 4096 槽：[已用 1200 槽 | 空置 2896 槽（别人不能用）]"]
    end

    subgraph NEW["PagedAttention 分页管理（按需领页，近乎零碎片）"]
        L1["Req A 逻辑序列（Page 0, 1）"] --> PT["Page Table / ReqToTokenPool 映射表"]
        L2["Req B 逻辑序列（Page 0, 1, 2）"] --> PT
        PT --> P1["物理 HBM：Page 0(A) | Page 1(B) | Page 2(A) | Page 3(B) | Page 4(B) | 空闲页"]
    end
```

分页之后，外部碎片直接归零，每条请求最多只浪费最后一页没填满的那几个尾槽，同一张卡能塞下的并发请求数往往直接翻倍。

## 四、系统层优化（二）：Prefix Cache 与 RadixCache 怎样跨请求复用历史

PagedAttention 治好了“单条请求内的显存浪费”，但线上服务还有另一种巨大浪费：**跨请求的重复前缀**。

想想多轮对话、Agent 工具调用或者带长系统提示词的客服场景：50 条并发请求开头带着完全一样的 8000 字 System Prompt 和背景文档，只有最后 100 字的用户提问不同。如果没有前缀复用，这 50 条请求会把那 8000 字重复算 50 遍 Prefill，还在显存里存 50 份一模一样的 KV。

**Prefix Cache** 的思路很自然：既然这些前缀对应的物理 KV Page 已经算好躺在显存里了，后来请求只要前缀对得上，直接把 Page Table 指过去共享同一批物理页就行，只算后面那 100 字的新后缀。

SGLang 用一棵 **Radix Tree（基数树 / 压缩前缀树）** 把这件事做成了自动管理的 **RadixCache**（源码入口见 [radix_cache.py](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/mem_cache/radix_cache.py)）：

```mermaid
flowchart LR
    subgraph REQS["两条共享前缀的请求"]
        R1["Req A：系统提示词 + 背景文档 + 问题 1"]
        R2["Req B：系统提示词 + 背景文档 + 问题 2"]
    end

    subgraph TREE["RadixCache 前缀树"]
        N0["共享前缀节点（命中直接复用，跳过 Prefill）"] --> NA["问题 1 分支"]
        N0 --> NB["问题 2 分支"]
        N0 --> NC["冷门历史分支（无活跃引用 -> 显存紧张时 LRU 淘汰）"]
    end

    subgraph HBM["物理 KV Pool"]
        M0["Page 0, 1, 2（共享前缀，只存 1 份）"]
        MA["Page 7（Req A 独有）"]
        MB["Page 11（Req B 独有）"]
    end

    R1 --> N0
    R2 --> N0
    N0 --> M0
    NA --> MA
    NB --> MB
```

这样做一举两得：既省下了重复存储的显存，又让第二条请求的 Prefill 几乎跳过 99% 的计算，首字延迟（TTFT）直接腰斩甚至降一个数量级。等显存紧张时，RadixCache 会按 LRU 策略优先淘汰那些已经没有活跃请求引用的叶子节点，把物理页腾给新任务。

新手落地前缀缓存时有一个极易踩中的坑：**前缀匹配必须从第 0 个 Token 开始严格逐个对齐**。如果你顺手在 System Prompt 开头塞了一个动态时间戳或随机 Request ID，哪怕后面 8000 字一字不差，整条前缀缓存也会瞬间全部失效。把变化的信息尽量往 Prompt 末尾放，是享受 Prefix Cache 红利的第一铁律。

## 五、架构层瘦身：从 MHA、GQA 到 DeepSeek MLA 与滑窗压缩

PagedAttention 和 RadixCache 解决的是“怎么不浪费显存”，但如果单个 Token 的原始 KV 本身就高达 `2.5 MiB`，遇到 128K 长上下文依然捉襟见肘。因此模型架构本身也沿着一条清晰路线，把单 Token 的 KV 体积从源头压低了一个多数量级。

### 1. 从 MHA 到 GQA：多个 Query 共享一组 KV

标准 MHA 给每个 Query Head 都配了独立的 Key 和 Value Head。**GQA（Grouped-Query Attention，分组查询注意力）** 发现其实没必要这么奢侈：把 64 个 Query Head 分成 8 组，每组 8 个 Query 共享同一份 K 和 V。这一刀直接把 KV Cache 显存和读取带宽砍到了原来的 `1/8`（刚才的 `2.5 MiB/token` 直接降到 `320 KiB/token`），且模型效果几乎无损，成了 Llama-3、Qwen 等主流稠密模型的标配。

### 2. DeepSeek MLA：只缓存低秩压缩后的潜向量

DeepSeek-V2 / V3 提出的 **MLA（Multi-head Latent Attention）** 走得更彻底。它不再直接缓存展开后的多头 K 和 V，而是先通过一个降维投影，把每个 Token 的 K 和 V 信息共同压缩进一个极窄的**潜向量（Compressed Latent `c_KV`）**里，再额外附带一小段用于位置编码的 RoPE key。

在推理时，KV Cache 里只存这份压缩后的潜向量与 RoPE key。拿 DeepSeek-V3 的公开维度（`61` 层、`512` 维 latent + `64` 维 RoPE key、BF16 2 字节，对应 SGLang 的 [MLA pool](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/mem_cache/memory_pool.py#L4864-L4885)）算一下：

```text
单 Token = 61 × (512 + 64) × 2 字节 = 70,272 字节 = 68.625 KiB
```

相比前面 `2.5 MiB` 的标准 MHA，单 Token 体积暴降了约 **37 倍**，一条 32K 长序列的 KV 从 `80 GiB` 直接瘦身到约 `2.14 GiB`！更巧妙的是，在 Decode 阶段 MLA 还支持**矩阵吸收（Weight Absorption）**：算子不必把缓存里的潜向量先还原成庞大的多头 K/V 再算注意力，而是利用矩阵乘法结合律，把升维矩阵直接吸收到 Query 和输出投影里，让显存读取量始终保持在压缩后的极小体量。

### 3. 更进一步：滑窗、分级压缩与 KV 量化

走到 DeepSeek-V4 这类面向超长上下文的架构，单靠 MLA 还不够，又叠加了**滑动窗口（SWA）**（只保留最近固定窗口的精细 KV，长上下文下不再膨胀）和**分级压缩历史（如 C4 / C128）**，再配合工程层的 FP8 / INT8 KV 量化，进一步压低百 K 甚至百万上下文的显存与带宽开销。

```mermaid
flowchart LR
    MHA["标准 MHA（64 Q / 64 KV）约 2.5 MiB / token"] -->|"8 个 Q 共享 1 组 KV"| GQA["GQA（64 Q / 8 KV）约 320 KiB / token"]
    GQA -->|"低秩压缩成潜向量 c_KV"| MLA["DeepSeek-V3 MLA（512 latent + 64 RoPE）68.625 KiB / token"]
    MLA -->|"叠加 SWA 滑窗 / 压缩 / FP8 量化"| V4["超长上下文混合缓存（封顶滑窗 + 压缩历史）"]
```

把这四类缓存架构并排放在一起，选型与估算口径一目了然：

| 架构形态 | KV Cache 存什么 | 单 Token 体积量级（BF16） | 核心特点 |
| --- | --- | --- | --- |
| MHA | 每个 Head 独立的完整 K、V | 数 MiB（如 2.5 MiB） | 表达力强，但长上下文显存与带宽极易爆炸 |
| GQA | 分组共享的 K、V | 数百 KiB（如 320 KiB） | 主流稠密模型标配，按组数线性压缩 KV |
| DeepSeek MLA | 低秩联合潜向量 `c_KV` + 少量 RoPE key | 几十 KiB（如 68.625 KiB） | 压缩率极高，Decode 可做矩阵吸收省带宽 |
| SWA + 压缩历史（如 DSV4） | 固定滑窗 KV + 压缩历史 + 索引与状态 | 随层与压缩比分化 | 滑窗部分封顶，长上下文需额外关注 Indexer 扫描 |

## 六、落到真实服务：KV Cache 怎样决定你的并发上限与排障思路

回到 SGLang 真实启动的一张卡上，KV Pool 并不是凭空变出来的。查看 SGLang 的 [KV 预算计算](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3027-L3097)就能看到，框架在加载完模型权重（包含任何 MoE 冗余专家）并扣除运行时安全余量后，才会把 `mem_fraction_static` 范围内剩下的显存全部切给 KV Pool，并在启动日志里打印出最终的 **KV 总 Token 容量**。

```mermaid
flowchart LR
    HBM["单卡总 HBM 显存"] --> W["模型权重 + MoE 冗余专家"]
    HBM --> RT["运行时余量（Graph / Activation / 通信缓冲）"]
    HBM --> KV["剩余显存 -> KV Cache Pool"]
    KV --> CAP["启动日志打印：KV 总 Token 上限"]
    CAP --> SERVE["硬约束：所有在跑请求当前长度之和 <= 上限（撞墙则排队或抢占重算）"]
```

这条硬约束把服务里很多看似奇怪的现象全串起来了。日常排查时，可以对照下面这张速查表快速定位：

| 线上观察到的现象 | 背后常见原因 | 下一步排查动作 |
| --- | --- | --- |
| 服务一启动或预热就 OOM | `mem_fraction_static` 设得太满，没给 Graph / Workspace / 通信留足余量 | 适当调低 `mem_fraction_static`，检查单卡启动后与首次运行时的真实峰值 |
| 算力没跑满，但 TTFT 突然飙升 | 所有在跑请求的总长度撞上了 KV Token 上限，新请求被迫在队列外等空位 | 核对启动日志的 KV 总 Token 容量、当前并发与平均长度，检查是否触发抢占/重算 |
| 开启 RadixCache 后命中率一直是 0% | Prompt 最开头混入了变化字段（时间戳、随机 ID）或模板拼接不一致 | 对比两条请求分词后的前几十个 Token ID，把动态字段移到 Prompt 尾部 |
| 加了 MoE 冗余专家后，能扛的长序列并发变少了 | 固定 `mem_fraction_static` 下，多出来的常驻专家权重直接挤小了 KV Pool | 对比改动前后启动日志里的实际 KV Token 容量，评估专家提速是否补得回并发损失 |

### 延伸阅读

搞懂了 KV Cache 的容量账、分页、前缀复用和压缩架构，接着可以顺着下面几篇把缓存放到完整推理链路和实战调优里继续深挖：

1. [Prefill 与 Decode 为什么性能不同：从计算形状到执行开销](prefill-vs-decode-performance.md)（看 KV 读取如何塑造 Decode 的带宽瓶颈，以及 DeepSeek-V4 的五路历史成本）
2. [从一次 Decode 读懂 SGLang：Tensor、缓存与下一枚 Token](sglang-decode-source-reading-primer.md)（顺着真实代码看 `out_cache_loc` 怎么分配、页表怎么查历史）
3. [多放一份专家，还是多留一点 KV Cache？显存应该花在哪里](../performance/eplb-expert-kv-memory-budget.md)（算清冗余专家与 KV Cache 之间的真实显存置换账）
4. [DeepSeek-V4 Attention 源码解析](../sglang/deepseek-v4-attention-source-analysis.md)（深入源码看 SWA、C4 与 C128 缓存池在 Ascend 上的实现）
5. [AI 推理基础设施名词表：从 Token 到 Ascend Kernel](ai-infra-working-glossary.md)（随时回查全链路术语与源码入口）

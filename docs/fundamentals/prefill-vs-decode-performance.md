# Prefill 与 Decode 为什么性能不同：从计算形状到执行开销

把一份模型权重从显存搬进计算单元，2048 行 Prompt 可以把这份权重一次用完，但单条普通 Decode 请求在这一轮里，手头只有 1 行新输入。就算把 64 条活跃请求拼成一个批次，Dense 线性层也才攒到 64 行；再往后走进 MoE，按后文均匀路由的算例分给 256 个专家，平均每个 Expert 实际分到的还剩约 1.5 行。

Prefill 和 Decode 的性能差异，根源就在这些形状变化里。一份权重能被多少行输入同时复用、路由之后每个专家真正领到多少行、每次生成新 Token 又要回头翻多少历史，这三件事共同决定了算力和显存搬运的比例。下面以 DeepSeek-V4-Flash 为具体样本，从最直观的矩阵形状一路拆到 MoE、滑窗压缩历史、跨轮执行开销，以及如何在 Ascend 910C 上用 Profile 验证真实瓶颈。

前两节聚焦新 Token 数与权重复用，适合刚开始读推理日志时拿来建立直觉；后半部分再展开 MoE 分散、长上下文压缩路径与 Profiling 对照。读到不熟悉的术语时，可以随时对照[推理基础设施名词表](ai-infra-working-glossary.md)。

本文涉及的主要源码固定在 SGLang commit `b86a30afbae389eec8763f4bcf38f14904d2d00c`，模型参数以 DeepSeek-V4-Flash-0731 为准，核对日期为 2026-09-21。为了把形状对算术强度的影响单独看清楚，文中 GEMM 算例统一按 BF16 字节数估算。实际官方 checkpoint 包含 FP8 / FP4，Ascend 部署也可能启用 W8A8，dtype 会改变字节系数，但“大 M 容易摊薄权重搬运、小 M 难以摊薄”这条底层关系不会变。

## 一、新 Token 数怎样改变计算形状

先看一条具体请求。假设用户送进来 2048 个 Token 的 Prompt，期望模型生成 512 个 Token。整个过程会分成明显不同的两段。

~~~mermaid
flowchart TD
    A["Prompt · 2048 Tokens"]
    B["Prefill · 一次处理很多新 Token"]
    C["First Token"]
    D["Decode Step 1"]
    E["Decode Step 2"]
    F["..."]
    G["Decode Step 511"]

    A --> B --> C --> D --> E --> F --> G
~~~

Prompt 里的 2048 个 Token 在请求到达那一刻就已经全部给定，模型不需要等谁算完，Prefill 阶段可以把它们一次性排成矩阵推进计算。普通自回归 Decode 则完全不同，模型必须先采样出第 \(t\) 个 Token，才知道下一轮要喂什么输入。单条请求在第 1、2、3 轮通常各新增一枚 Token，只能一轮压着一轮往前推。

这种先后约束，就是自回归依赖（Autoregressive Dependency）。Batching 能把不同请求“当前已经算出来”的那一枚 Token 拼到同一轮里一起算，却绕不开单条请求内部“未来 Token 必须等上一轮结束”的限制。

SGLang Runtime 在代码层面也是按这套节奏区分阶段的。在固定版本的 `forward_batch_info.py` 里，`ForwardMode.EXTEND` 对应通常意义上的 Prefill，`ForwardMode.DECODE` 对应每请求推进一个 Token 的 Decode，`ForwardMode.MIXED` 则用于 Chunked Prefill 这类 Extend 与 Decode 混排的批次。准备 DP Attention batch 时，Scheduler 对这两种模式的 Token 计数直接走两条分支。

~~~python
if local_batch.forward_mode.is_decode():
    num_tokens = local_batch.batch_size()
else:
    num_tokens = local_batch.extend_num_tokens
~~~

结果非常直接。在普通 Decode 下，64 条活跃请求本轮只贡献约 64 行新输入；而在 Prefill / Extend 阶段，一轮就可能涌进 512、2048、8192 行甚至更多。矩阵乘法里的 \(M\) 维，首先由本轮送进来的新输入行数决定，再叠加各 Rank 的切分和 Graph padding 形成真正落到设备上的执行尺寸。一个常见的误区是把“总上下文长度”直接代入 \(M\)，其实历史上下文待在 KV Cache 里，并不会变成这一轮线性层的输入行数。暂不计分片和 padding，Prefill 的 \(M\) 动辄几千，普通 Decode 的 \(M\) 大体等于活跃请求数。

到了 Attention 层，Ascend 910C 的 DSV4 backend 同样按阶段准备 metadata。Extend 阶段根据每条请求的 `extend_seq_lens` 构造 Query prefix sum，普通 Decode 则使用 `actual_seq_lengths_q_pa = [0,1,2,...,B]`，每条请求对应一个 Query row。从 Scheduler 计数、`ForwardBatch` 输入到 Attention Query，三层代码描述的其实是同一件事，也就是同一份模型权重在这一轮里究竟面对多少行输入。

## 二、Dense GEMM：M 与权重复用

拿模型里最常见的矩阵乘来算一笔账。

~~~math
\begin{aligned}
Y &= XW \\
X &:\ [M,K] \\
W &:\ [K,N] \\
Y &:\ [M,N]
\end{aligned}
~~~

其中 \(M\) 是共同使用这份权重的输入行数，\(K\) 和 \(N\) 分别是输入和输出特征维度。在 DeepSeek-V4-Flash 里，几项典型的 Attention 投影逻辑形状如下。

| 投影 | 输入 | 权重的逻辑全局形状 |
| --- | --- | --- |
| `wq_a` | [M,4096] | [4096,1024] |
| `wkv` | [M,4096] | [4096,512] |
| `wq_b` | [M,1024] | [1024,32768] |

实际落到单 Rank 时，`wq_b` 的输出维度 \(N\) 还会受 `attn_tp_size` 切分影响。对已经部署好的服务而言，\(K\) 和 \(N\) 由模型结构与并行策略钉死，每轮真正剧烈波动的只有 \(M\)。

固定 `wq_a` 的 \(K=4096\)、\(N=1024\)，假设 \(X\)、\(W\)、\(Y\) 全是每元素 2 Byte 的 BF16。把输入、权重、输出各计一次读写，一次矩阵乘的计算量与总搬运量可近似写成下面两式。

$$
\begin{aligned}
\mathrm{FLOPs} &\approx 2MKN \\
\mathrm{Bytes} &\approx 2(MK + KN + MN)
\end{aligned}
$$

两者相除，就得到算术强度（Arithmetic Intensity，简称 AI，单位 FLOP/B），衡量每从显存搬 1 字节数据能换来多少次浮点计算。

~~~math
\mathrm{AI} \approx \frac{2MKN}{2(MK + KN + MN)}
~~~

只改 \(M\)，把不同行数代入上面这个式子，差异马上跳出来。

| M | 理想 Arithmetic Intensity |
| ---: | ---: |
| 1 | ≈ 1.0 FLOP/B |
| 8 | ≈ 7.9 FLOP/B |
| 64 | ≈ 59 FLOP/B |
| 512 | ≈ 315 FLOP/B |
| 2048 | ≈ 585 FLOP/B |

把这几个数字放回硬件里看，物理画面非常清晰。\(M=1\) 时，芯片把整块 \(4096 \times 1024\) 的权重从显存搬进计算单元，只拿它乘了 1 行向量就扔掉了，每搬 1 字节只做了约 1 次浮点运算，计算单元大半时间都在干等数据。等 \(M\) 涨到 2048，同样一份权重搬进来一次，可以被 2048 行输入反复复用，算术强度跃升到约 585 FLOP/B，算力才真正跑得起来。当然，表里的数字没有计入 Cache 命中、Tiling、多卡通信和量化 Scale，属于理想上界估算。

再看 \(M\) 远小于 \(K\) 和 \(N\) 的 Decode 场景。此时 \(KN\) 远大于 \(MK\) 与 \(MN\)，数据搬运几乎全被权重读出占满，算术强度可以直接简化成 \(\mathrm{AI} \approx 2M / b_w\)，其中 \(b_w\) 是每个权重元素占用的字节数。按这个近似，BF16 权重下 \(\mathrm{AI} \approx M\)，INT8 权重下 \(\mathrm{AI} \approx 2M\)。这也解释了为什么量化往往更受 Decode 欢迎。小 \(M\) 时压低权重字节数能直接削减显存流量，但如果换成 W8A8，额外引入的 Dynamic Quant、Scale、Tiling、Launch 和 Epilogue 同样会吃掉时间，只有省下来的显存读取覆盖掉这些新开销，TPOT 才会真正降下来。

Continuous Batching 走的是另一条路，它把多条请求当前的 Token 凑到同一轮里，直接拉大 \(M\) 来提高权重复用。至于 \(M\) 要拉到多大，瓶颈才会从“搬数据太慢”切到“算得不够快”，Roofline 模型用转折点（Ridge Point）来刻画。

~~~math
R_{\mathrm{eff}} = \frac{\text{effective FLOP/s}}{\text{effective Byte/s}}
~~~

算术强度低于 \(R_{\mathrm{eff}}\) 时，算子更容易先撞上显存带宽上限；超过它，计算能力才更有可能成为限制。沿着刚才“权重流量主导”的简化模型反推，就能估出大致的转折行数。

~~~math
M_{\mathrm{crossover}} \approx \frac{R_{\mathrm{eff}} \, b_w}{2}
~~~

不过这个公式只给量级，真正的转折点还会受到 CANN Tiling、Weight Layout、Cache 复用、Quantization、Kernel Occupancy、TP / DP 切分与通信的共同拉扯，最终还得回到目标配置的 batch sweep 里实测确认。

## 三、MoE：总 Token 怎样分散到 Expert

走到 Dense Linear 这一步，很容易产生一个乐观的错觉，以为 Decode 只要攒够 64 条甚至 128 条活跃请求，矩阵足够大，算力就能跑满。放到 MoE 层，这个判断就会失效。

Dense 线性层能把本轮所有 \(M\) 行输入一口气吃掉，MoE 在路由之后，每个 Expert `e` 的 GEMM 只能处理真正分给自己的 \(M_e\) 行。在估算平均 \(M_e\) 之前，有一个口径必须对齐，总 Token 数和专家总数必须取自同一个 EP 通信域。

对照 DeepSeek-V4-Flash 的公开配置来看。

~~~text
256 routed experts
每个 Token 激活 6 个 routed experts
moe_intermediate_size = 2048
hidden_size = 4096
~~~

单个 routed expert 里，Gate 和 Up 各输出 2048 维，拼成 4096 维组成 `W13`，逻辑形状近似为如下矩阵乘。

~~~math
[M_e,4096] \times [4096,4096]
~~~

紧接着的 `W2` 投影形状如下。

~~~math
[M_e,2048] \times [2048,4096]
~~~

每个 Token 激活 6 个 routed experts，因此 \(M\) 行输入总共产生约 \(6M\) 个 token-expert assignments。先按最理想的均匀路由算平均值，对比 Prefill \(M=2048\) 和普通 Decode 64 条活跃请求。

| 阶段 | M | Token–Expert assignments | 平均 M_e |
| --- | ---: | ---: | ---: |
| Prefill | 2048 | 2048×6=12288 | 12288/256=48 |
| Decode | 64 | 64×6=384 | 384/256=1.5 |

平均值可以算出 1.5，落到真实执行里，每个专家收到的行数只能是整数，有的专家这一轮完全轮空，有的专家收到好几行。还是按 BF16 估算 `W13` 的算术强度（\(M_e=1.5\) 仅用来衡量平均负载量级），结果落差非常明显。

| Expert M_e | AI |
| ---: | ---: |
| 1 | ≈ 1.0 FLOP/B |
| 1.5 | ≈ 1.5 FLOP/B |
| 6 | ≈ 6.0 FLOP/B |
| 48 | ≈ 46.9 FLOP/B |

把 Dense 和 MoE 放在一起对比就很清楚了。从 Prefill 切到 Decode，Dense 层的 \(M\) 从 2048 降到 64，`wq_a` 的理想算术强度还有约 59 FLOP/B；但到了 MoE，256 个专家把这 64 条请求的 384 次激活拆得支离破碎，平均 \(M_e\) 从约 48 骤降到约 1.5，算术强度直接掉回接近 1.5 FLOP/B 的极低区间。

而且真实流量几乎从不均匀，路由经常出现明显偏斜。

~~~text
Expert 0: 0
Expert 1: 1
Expert 2: 7
Expert 3: 0
Expert 4: 13
...
~~~

GroupedMatmul 可以把这一大堆专家计算打包组织起来，却改变不了每个分片本身过小、长短不一的事实。一旦跨 Rank 叠加上 Dispatch / Combine 通信和同步等待，哪怕两轮总 Token 数完全一样，只要专家分布不同，最终耗时也可能拉开明显差距。

正因为如此，分析 MoE 的 Decode 性能时，光报一个 global batch size 远远不够。把 Expert Token Histogram、mean / median / p90 / max \(M_e\) 和 empty expert ratio 拉出来看，才能真正看清专家们在干什么活，也才能准确评估 EPLB 和 MoE runtime 改动到底改变了哪一部分执行条件。

## 四、长上下文下的滑窗与压缩历史

除了模型权重，Decode 还有另一座要反复搬运的大山，就是历史上下文。教材里讲标准 MHA 的 Decode 历史读取，通常画成下面这样。

~~~text
Q_new: [1,d]

读取:
K_cache[0:L]
V_cache[0:L]
~~~

在这套经典模型里，上下文长度 \(L\) 翻一倍，每生成一枚新 Token 要读的 KV Cache 就差不多翻一倍。可放到 DeepSeek-V4 身上，直接套用“总长线性翻倍”的直觉就会算偏，因为 V4 用了滑窗和两档压缩历史，不同子路径随 \(L\) 的增长曲线并不一样。

先看 DeepSeek-V4-Flash 的公开配置。

~~~text
sliding_window = 128
index_head_dim = 128
index_topk = 512

compress_ratios =
[0, 0, 4, 128, 4, 128, ...]
~~~

对应到 SGLang Ascend DSV4 的实现，Attention 历史访问可以拆成五块来算，分别是 SWA、C4 compressed history、C128 compressed history、C4 Lightning Indexer 和 Compressor state。

先统一单行 KV 的逻辑大小。配置里 `qk_nope_head_dim=448`、`qk_rope_head_dim=64`，加起来一行 512 维。本文讨论的是 Ascend 910C 非 arch35 的 `PA_ND` 路径，KV row 采用 BF16，单行 logical payload 约为 \(512 \times 2 = 1024\,\mathrm{B}\)，正好 1 KiB。这里要留两个边界，较新的 `arch35` 路径采用 packed FP8 KV，不能直接沿用这套字节数；另外，logical payload 也不等于实际 HBM transaction，真实带宽消耗还会受到 Cache、Prefetch、Page Layout、Tiling、数据格式以及多 Head 复用的影响。

有了“1 行 = 1 KiB”这把尺子，五块历史路径就可以逐一称重。

第一块是 SWA（滑动窗口注意力）。`sliding_window=128` 把窗口钉死在大约 128 行，粗估逻辑读取约 128 KiB。哪怕上下文从 32K 拉长到 128K 再拉到 1M，SWA 这部分都不会跟着无限线性膨胀。

第二块是 C4 层的最终 Sparse Attention。C4 的 `compress_ratio=4`，整段历史压缩后大约有 \(\lceil L/4 \rceil\) 行，但最终进入 Attention 的行要经过 `c4_topk_indices` 筛选，公开配置 `index_topk=512`，也就是说长上下文下真正被消费的 compressed rows 上限大约是 512 行。单算最终 Attention 的逻辑 KV 读取，它同样封顶了。

~~~math
\begin{aligned}
\mathrm{SWA} &\approx 128 \times 1\,\mathrm{KiB} \\
\text{C4 top-}k &\approx 512 \times 1\,\mathrm{KiB} \\
\text{合计} &\approx 640\,\mathrm{KiB}
\end{aligned}
~~~

这里的 640 KiB 按每条查询、每个 C4 层计算。

第三块最容易被“Top-K 封顶”掩盖，这就是 C4 Lightning Indexer。虽然最终 Attention 只拿走了 512 行，但要把这 512 行挑出来，Indexer 得先把全部约 \(\lceil L/4 \rceil\) 个压缩 key 扫一遍。公开配置 `index_head_dim=128`，在本文的 910C 路径里，storage 存放 INT8 key 和 FP16 scale，每行原始 payload 约为 128 字节的 key 加 2 字节的 scale，共 130 字节。整段上下文的逻辑 key 数据量是 \(\lceil L/4 \rceil \times 130\,\mathrm{B}\)，随长度线性增长。

| Context L | C4 Index rows | Logical key payload |
| ---: | ---: | ---: |
| 8K | 2048 | ≈ 0.25 MiB |
| 32K | 8192 | ≈ 1.0 MiB |
| 128K | 32768 | ≈ 4.1 MiB |
| 1M | 262144 | ≈ 32.5 MiB |

这张表刻画的是候选筛选之前要面对的历史规模。虽然真实 HBM 流量和耗时还要看缓存与算子访存方式，但有一点必须明确，最终 Top-K 有上限，绝不等于 Indexer 的工作也封了顶。做 Profile 时，务必把 Lightning Indexer 和最终 Sparse Attention 拆开统计，混成一条 Attention 耗时就看不出随长度爬升的元凶了。

第四块是 C128 层的全量压缩历史。C128 的 `compress_ratio=128`，Ascend backend 设置了 `cmp_sparse_indices=None`，也就是不做二次稀疏挑选，直接读取大约 \(\lceil L/128 \rceil\) 行的完整压缩历史。加上 128 KiB 的 SWA，逻辑读取近似为 \((128+\lceil L/128 \rceil)\,\mathrm{KiB}\)。

| Context | C128 Attention logical payload |
| ---: | ---: |
| 8K | ≈ 0.19 MiB |
| 32K | ≈ 0.38 MiB |
| 128K | ≈ 1.13 MiB |
| 1M | ≈ 8.13 MiB |

这一项确实随上下文增长，但斜率被压低了 128 倍，每多出 128 个原始 Token，才大约多读 1 行压缩历史。

第五块是 Compressor 自身维护的 FP32 state cache。非 online state 的 `last_dim` 为 \(2(1 + \mathtt{overlap}) \times \mathtt{head\_dim}\)。其中 C4 取 `overlap=True`，每行约 2048 个 FP32，合 8 KiB；C128 取 `overlap=False`，每行约 1024 个 FP32，合 4 KiB。具体每一步会访问多少 state rows，取决于 Compressor Plan、Ring State、当前位置和融合算子的实现，落地排查时需要直接对照该步的 metadata 和 trace。

把这些路径写进同一张成本分解表，就能看出长上下文下 Decode Attention 的真实结构。需要说明的是，C4 和 C128 分布在不同层，下面的写法只是按模块汇总，并不代表每一层都要依次跑完所有分支，也没有展开计算与通信之间的重叠。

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

上下文拉长确实会推高历史相关开销，但涨的到底是 \(L/4\) 的 Indexer、\(L/128\) 的 C128 压缩历史，还是页表与状态维护，得逐条路径核对。标准 MHA 按总长线性估算的那套直觉，放到这套结构上已经不够用了。

## 五、跨 Token 依赖与重复开销

形状小、历史长之外，Decode 还要扛第三笔账，那就是“每走一步都得停下来确认结果”带来的重复固定开销。

单条请求每往前迈一步，都要依次走完 Forward、算 Logits、Sampling 采出 \(\mathrm{Token}_t\)，再把 \(\mathrm{Token}_t\) 送回 Embedding 进入下一轮 Forward，才能拿到 \(\mathrm{Token}_{t+1}\)。只要 Prefill 末尾吐出第一个输出 Token，生成 1000 个 Token 通常还要串行跑完约 999 轮 Decode（最终轮数受停止条件影响），这些尚未出炉的 Token 没法像已知 Prompt 那样打包送进去。

问题在于，每一轮并不只有矩阵乘和 Attention 在干活。Scheduler 调度、`ForwardBatch` 准备、Graph replay 或 kernel launch、Attention metadata 更新、Collective、DeepEP、Sampling、State publication，全都要跟着跑一遍。单项拿出来可能只有几微秒到几十微秒，可乘上几百上千轮，就会直接进入 TPOT。

Prefill 同样要提交任务、填 metadata、跑 collective，但一次 2048-token 的 Prefill 能把这套固定过路费平摊到 2048 个 Token 头上，平均到每个 Token 几乎可以忽略。所以评价执行效率时，“每次 launch 完成了多少有效工作”比单看 Kernel 启动次数更有解释力。

围绕这笔固定开销，工程上常用的几种手段各有分工。Graph Replay 把重复的 Host 算子下发压成一次回放；Fusion 把多个小算子合并，既省启动次数又省中间结果回写显存；Host Overlap 和 Multi-Stream 则试图把互不依赖的 Host 准备、设备计算和跨卡通信叠到一起跑。但数据依赖和硬件资源竞争依然客观存在，这些手段到底有没有赚到，最终只能看整轮关键路径有没有真正缩短。

Chunked Prefill 也在调节“单轮干多少活”这个旋钮。一个超大 Prefill 能把设备算力吃得很满，却会把正在流式吐字的 Decode 请求晾在一边；把它切短，能及时把调度空档让给 Decode，代价则是增加了批次数和对应的重复准备开销。

## 六、常见优化分别作用在哪里

把前面拆完的矩阵形状、历史访问和执行开销收拢到一张因果图里，平时听到的各种推理优化就能准确对号入座。

~~~mermaid
flowchart TD
    A["Same DeepSeek-V4 Weights"]

    A --> P["Prefill"]
    A --> D["Decode"]

    P --> P1["很多 Query Rows"]
    P1 --> P2["Dense M 大"]
    P1 --> P3["Expert M_e 相对更大"]
    P2 --> P4["Weight reuse ↑"]
    P3 --> P4
    P4 --> P5["更容易提高计算利用率"]

    D --> D1["每 Request 1 Query"]
    D1 --> D2["Dense M 小"]
    D1 --> D3["Expert M_e 更碎"]
    D1 --> D4["读取 SWA / C4 / C128 历史"]
    D4 --> D5["Indexer / compressed history 随 Context 增长"]
    D2 --> D6["固定 Launch 成本难摊薄"]
    D3 --> D6
    D --> D7["跨 Token 串行依赖"]

    P5 --> TTFT["TTFT / Input Throughput"]
    D5 --> TPOT["TPOT / Output Throughput"]
    D6 --> TPOT
    D7 --> TPOT
~~~

沿着这张图看，每类优化瞄准的其实不是同一处卡点。KV Cache、Paged Cache 和 Radix Cache 解决的是状态存储与复用问题，分别避免重复计算历史、管好变长请求的物理页碎片，以及在多条请求之间共享相同前缀。Continuous Batching 和 Chunked Prefill 都在改组批，但方向相反，前者把多个 Decode Token 拼大来拯救 \(M\)，后者把单轮 Prefill 切小来给 Decode 让路。

Quantization 瞄准的是权重和激活的字节数，能不能落地省时间，取决于当时的 \(M\)、\(M_e\)、Tiling 效率以及量化反量化自身的成本。Speculative Decoding 试图打破“每轮只走 1 步”的自回归束缚，让 Target 模型一次验证多推进几个位置，但也要同步支付 Draft、Verify 和状态整理的整轮开销。PD Disaggregation 则承认 Prefill 和 Decode 在形状、并行度和组批诉求上互相牵制，干脆拆成两套资源池各自配置，同时把 KV 跨机传输和请求交接的新成本纳入总账。下手挑优化之前，先弄清楚时间主要烧在权重、历史、调度还是每轮重复执行上，远比盲目叠加开关有效。

## 七、用 Profile 判断实际瓶颈

前面的公式和表格只是帮你缩小嫌疑范围，真正落到某一套 Ascend 910C 部署配置上，哪一块才是眼下的主瓶颈，必须把硬件流水指标、算子耗时和整轮时间对齐来看。

在 Ascend Profiling 里，`mac_ratio` 反映 Cube / Matrix 指令周期占比，`vec_ratio` 反映 Vector 指令占比，`mte2_ratio` 反映 MTE2 数据搬运相关周期。这些字段是否输出取决于具体芯片产品和工具版本，解读时也不能脱离算子总耗时单看比例。官方给出的 `memory_bound` 定义如下。

~~~math
\begin{aligned}
&\mathrm{memory\_bound} \\
&\quad= \frac{\mathrm{mte2\_ratio}}{\max(\mathrm{mac\_ratio},\,\mathrm{vec\_ratio})}
\end{aligned}
~~~

在支持该口径的环境里，\(\mathrm{memory\_bound} > 1\) 表示数据搬运相对主要计算流水形成了压力。不同产品和工具版本的字段与流水名称可能有差异，缺失项直接记为 `N/A`，具体范围可查阅[官方指标与产品支持说明](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0069.html)。还要记住，这个比值刻画的是单个算子内部的流水状态，它回答不了整轮 Decode 的关键路径到底卡在哪里。

如果你准备在目标机器上做一轮实证，下面这套尚未执行的验证方案可以直接当实验清单来用。动手前先锁死变量，固定 checkpoint、quantization、TP / DP / EP、CANN 版本、Attention backend 和 MoE 通信配置，并对齐上下文长度、缓存命中率、请求数和统计窗口。

Prefill 侧可以让 \(M\) 分别取 128、512、1024、2048、4096、8192，同步记录 Dense GEMM、GroupedMatmul、Attention、Lightning Indexer、Compressor 和 Collective 的 latency、`mac_ratio`、`vec_ratio`、`mte2_ratio` 以及 `memory_bound`。

Decode 侧则先固定 Context（如 8K、32K、128K），再依次把活跃请求数 \(B\) 设为 1、2、4、8、16、32、64、128，同步采集 Dense \(M\)、Expert \(M_e\) histogram、Dense GEMM / GroupedMatmul / Attention / Indexer latency、DeepEP / HCCL、Host Gap，以及端到端的 TPOT 和 output tok/s，把算子层面的变化直接接到真实吞吐产出上。

跑完这组对照，你会看到三个并不同步的转折点，分别是 Dense GEMM 自己的转折、随 \(M_e\) 分布变化的 MoE 转折，以及整轮 Decode 的端到端转折。哪怕 Dense GEMM 已经早早进入 Compute-heavy 区间，Attention、C4 Indexer、DeepEP 或 Host Gap 依然可能把整轮速度按在原地。Batch 放大撬动的是权重复用，Context 拉长牵动的是历史与索引，把 Batch × Context 拼成一张完整的实验矩阵，再盯紧整轮端到端指标，找到的转折点才真正对线上服务有用。

### 源码与资料入口

SGLang Runtime

- [ForwardMode / ForwardBatch](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/model_executor/forward_batch_info.py)
- [DP Attention batch token accounting](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/managers/scheduler_components/dp_attn.py)

DeepSeek-V4

- [SGLang DeepSeek-V4 model](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/models/deepseek_v4.py)
- [DeepSeek-V4 MoE implementation base](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/models/deepseek_v2.py)
- [DeepSeek-V4-Flash-0731 config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/main/config.json)

Ascend 910C DSV4

- [Ascend DSV4 Attention Backend](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py)
- [Ascend DSV4 KV Pool](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py)
- [DSV4 Compressor state](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/mem_cache/deepseek_v4_compress_state.py)
- [DSV4 Compressor](https://github.com/sgl-project/sglang/blob/b86a30afbae389eec8763f4bcf38f14904d2d00c/python/sglang/srt/layers/attention/dsv4/compressor.py)

Profiling

- [Ascend AI Core utilization / memory_bound 指标](https://www.hiascend.com/document/detail/en/canncommercial/800/devaids/profiling/atlasprofiling_16_0069.html)

# 稀疏注意力与长上下文新范式入门：NSA、DSA、Lightning Indexer 与 YOCO 怎么打破 128K 带宽墙

把模型上下文从 4K 拉到 128K，哪怕已经用上 DeepSeek MLA 把单 token 的单层 KV 压到只剩 576 字节（512 维潜在向量加 64 维解耦 RoPE，按 FP8 计），Decode 阶段照样会撞死在 HBM 带宽墙上。算一笔直白账：1 条 128K 请求的 60 层 MLA KV Cache 约 4.4 GB；单卡并发开到 64 条请求，每生成 1 个新 token 时，如果每层注意力都要老老实实扫一遍全部 128K 历史，单这一步就要从 HBM 搬出超过 **280 GB** 数据。在 3.35 TB/s 带宽的 H100 上，光搬 KV 就要花掉 80 多毫秒，还没算 MoE 专家权重读写和跨卡通信。

FlashAttention 解决的是 Prefill 的 \(O(N^2)\) 中间矩阵显存爆炸，救不了 Decode 必须全量扫描历史 KV 的带宽硬账；线性注意力（Mamba、Gated DeltaNet）把状态压成了 \(O(1)\)，但在长文档精确检索、代码跨文件引用和大海捞针任务上天然吃亏。于是新一代长上下文模型走出了一条新路，**原生稀疏注意力配合跨层 KV 共享**。

从 DeepSeek 的 **NSA**（Native Sparse Attention），到 DeepSeek-V3.2-Exp 的 **DSA**（DeepSeek Sparse Attention）与 **Lightning Indexer**，再到微软提出、并在 DeepSeek-V4.1-Flash 线上落地的 **YOCO**（You Only Cache Once）和 140-token 有界重放，它们瞄准的都是同一个物理杠杆。横向按 token 挑出真正有用的 Top-K 历史，把每次读取量从 128K 砍到 2K；纵向按层复用全局 KV 甚至复用 Top-K 索引，把显存占用和 Prefill 算力直接砍半。

## 为什么上了 FlashAttention 和 MLA，128K 还是会撞带宽墙

先拆清长上下文在 Prefill 和 Decode 两个阶段各自撞上的墙。

在 **Prefill 阶段**，稠密自注意力的计算量按序列长度的平方 \(O(N^2)\) 增长。输入长度从 4K 涨到 128K，长度放大 32 倍，注意力的矩阵乘计算量直接暴涨 **\(32^2 = 1024\) 倍**。到了 128K，原本占比不高的注意力层反客为主，吃掉整个 Prefill 耗时的大头，把首字延迟（TTFT）拖到几十秒。FlashAttention 靠片上分块（Tiling）省掉了 \(N \times N\) 的中间显存占用，但一个乘加运算都没省。

在 **Decode 阶段**，计算量变成了线性的 \(O(N)\)，但问题更致命。每生成一个新 token，当前 Query 只有 1 行，却要把前面 128K 个历史 token 的 K 和 V 全部从 HBM 搬进片上 SRAM，只做极少几次乘加就扔掉，算术强度低到贴地。MLA 已经把单 token 的 KV 压到了标准 MHA 的几十分之一，可一旦上下文冲上 128K 再叠加高并发，全量扫描依然会把 HBM 带宽榨干。

既然每个新词其实只和历史里极少数关键段落有关，早年学术界试过很多“训练后裁剪（Post-Training Pruning）”的稀疏注意力方案（例如推理时按注意力分数扔掉旧 KV，只留热点和窗口）。这些外挂方案在生产里大多行不通，原因有两条。一是模型在预训练阶段习惯了看完整历史，推理时强行丢词会在多跳推理和长程细节回忆上大幅掉点；二是按单个零散 token 跳着读 HBM，彻底破坏了 GPU/NPU 的合并访存和矩阵计算块对齐，理论算力省了 80%，实测耗时反而比 FlashAttention 还慢。

```mermaid
flowchart LR
    DENSE["稠密注意力（FlashAttention + MLA）<br/>精度与长程回忆最好<br/>128K 撞上 O(N^2) Prefill 算力与 O(N) Decode 带宽墙"]
    LINEAR["线性注意力（Mamba / Gated DeltaNet）<br/>状态恒定 O(1)，显存与带宽极省<br/>压缩状态在精确检索与跨页引用上天然吃亏"]
    SPARSE["新一代范式（NSA / DSA + YOCO）<br/>原生可训练 + 硬件块对齐稀疏 + 跨层共享<br/>保留精确 Top-K 回忆，同时把 128K 读取压到常量级"]

    DENSE --> SPARSE
    LINEAR --> SPARSE
```

*图 1　三种长上下文路线的能力与代价位置。原生稀疏注意力配合跨层共享试图在不丢精确回忆的前提下，同时打掉算力和带宽天花板。*

真正能进千亿模型主干的新一代方案，必须同时满足三个条件：**从预训练或持续训练阶段原生可学、访存按硬件块对齐、在 128K 下把读取量锁成常数**。

## NSA 怎么把稀疏注意力做成“原生可训练 + 硬件友好”

2025 年初，DeepSeek 提出了 **NSA（Native Sparse Attention，`arXiv:2502.11089`）**，第一次把“算法稀疏”和“硬件加速”在训练和推理两端同时跑通。

NSA 的核心做法是把一段超长历史拆成**三条并行注意力分支**，分别负责粗粒度全局脉络、细粒度关键细节和局部紧邻上下文，最后用可学习的门控把三路输出合在一起：

1. **压缩分支（Compression Branch）**。把长序列按块长 \(l\)、滑动步长 \(d\) 切成一块块连续区间，用一个轻量 MLP 配合块内位置编码，把整块 token 压缩成 1 个粗粒度摘要向量。Query 扫描全部压缩块，花极小代价就能看清整篇 128K 文档的全局结构。
2. **选择分支（Selection Branch）**。光看粗粒度摘要会丢掉具体人名、数字和代码行。选择分支直接复用压缩分支刚算出来的块级注意力分数，按重要性挑出得分最高的 **Top-K 个历史块**，把这些块里未经压缩的原始细粒度 K 和 V 完整读出来做精确注意力。为了照顾 GPU 的 Tensor Core 效率和 GQA 架构，NSA 强制**同一个 GQA 分组里的所有 Query Head 共享同一份选块清单**，这样加载一次连续 KV 块就能喂饱整组头，彻底消灭零散随机访存。
3. **滑动窗口分支（Sliding Window Branch）**。保留紧挨着当前位置的最近 \(w\) 个局部 token，做完整稠密注意力。把局部语法和紧邻依赖单独拆进这一路，可以防止训练时局部梯度过强，干扰压缩分支和选择分支去学习真正的长程依赖。

为了避免三条分支互相抢特征、走捷径，NSA 给压缩、选择、滑窗三路各自配了**独立的 K/V 投影权重**，最后由当前输入动态算出三个介于 0 和 1 之间的门控标量 \(g_t^{\text{cmp}}, g_t^{\text{slc}}, g_t^{\text{win}}\) 加权汇总：

\[
o_t = g_t^{\text{cmp}} o_t^{\text{cmp}} + g_t^{\text{slc}} o_t^{\text{slc}} + g_t^{\text{win}} o_t^{\text{win}}
\]

```mermaid
flowchart LR
    Q["当前查询 Query q_t"]
    HIST["128K 历史 KV 序列"]

    HIST --> CMP["分支 1：块压缩（Compression）<br/>整块压成摘要向量，扫描全局脉络"]
    HIST --> SLC["分支 2：细粒度选块（Selection）<br/>只搬 Top-K 关键块的原始 KV<br/>同 GQA 组共享选块，块连续访存"]
    HIST --> WIN["分支 3：滑动窗口（Sliding Window）<br/>最近 w 个局部 token 稠密注意力"]

    CMP -. "复用块级重要性分数选 Top-K" .-> SLC

    Q --> CMP
    Q --> SLC
    Q --> WIN

    CMP --> GATE["可学习三路门控融合<br/>o_t = g_cmp·o_cmp + g_slc·o_slc + g_win·o_win"]
    SLC --> GATE
    WIN --> GATE
    GATE --> OUT["当前层注意力输出 o_t"]
```

*图 2　NSA 的三路并行分支与硬件对齐机制。通过压缩分支免费给出块级重要性分数，再由 GQA 组共享选块把稀疏读取对齐到连续内存块。*

凭借原生训练和定制硬件分块核，NSA 在 64K 长上下文实测中不仅在常规评测、代码和大海捞针上追平甚至超过全量稠密注意力，还在前向、反向和 Decode 阶段都拿到了成倍的实测加速。

## 从 NSA 演化到 DSA，Lightning Indexer 怎么用 FP8 快速筛出 Top-K

NSA 适合从零预训练一个新模型，但如果手里已经有一个训练好的超大规模 MLA 模型（例如 DeepSeek-V3.1），想低成本升级成高效长上下文稀疏注意力，从头重训的代价太高。DeepSeek-V3.2-Exp 给出的工程升级方案叫 **DSA（DeepSeek Sparse Attention）**，它的核心部件是 **Lightning Indexer（闪电索引器）**。

DSA 的设计思想极其干脆，**把“找哪些 token 有用”和“做昂贵的主注意力计算”彻底拆成两阶段**。

第一阶段跑 **Lightning Indexer**。它是一套极其轻量的打分头，头数少（\(H^I\) 很小）、单头维度低，而且完全不需要做昂贵的 Softmax 归一化，直接用 ReLU 点积加权求和给历史里每一个位置 \(s\) 打出相关性分数：

\[
I_{t, s} = \sum_{j=1}^{H^I} w_{t, j}^{I} \cdot \text{ReLU}\!\left(q_{t, j}^{I} \cdot k_{s}^{I}\right)
\]

它之所以敢叫“Lightning（闪电）”，靠两招压榨硬件效率。一是整套打分矩阵乘直接跑在 **FP8** 精度下（借助 DeepGEMM 等原生低比特核），在 H100 / Blackwell 或昇腾 Cube 核上吞吐极高；二是用 ReLU 替代 Softmax，省掉了指数运算和全序列归约，哪怕依然扫描全部 128K 索引键，总耗时也只占主注意力的零头。

第二阶段做 **细粒度 Top-K 选词与稀疏主 MLA**。拿到全部 128K 位置的索引打分 \(I_{t, s}\) 后，选出得分最高的 **Top-K 个 token**（例如从 128K 里挑出 \(K = 2,048\) 个关键 token），随后昂贵的主干 MLA 注意力**只去 HBM 里抓取这 2,048 个位置的 KV 缓存**来算正式注意力。

直接算一笔带宽账就能看出威力。当上下文是 128K（131,072 token）、Top-K 取 2,048 时，主 MLA 每步读取的历史 KV 数量直接缩减为原来的 **1/64**。哪怕上下文继续拉长到 256K 甚至 1M，主 MLA 的 Decode 读取量被钉死在常数 \(K = 2,048\)，Prefill 主注意力的计算复杂度也从 \(O(N^2)\) 降成了 \(O(N \cdot K)\)。

更进一步，既然相邻两层注意力关注的历史段落高度重合，推理引擎还可以做一层横向加纵向的联动优化，也就是 **IndexCache（跨层复用 Top-K 索引）**。以站内实测过的 DeepSeek-V4 Ascend 910C 路径为例，模型里有 21 个压缩比为 4 的稀疏层（`c4` 层），开启 `IndexCache freq2` 后，第 1 个 `c4` 层算完 Top-K 位置清单写入共享缓冲区，紧接着的第 2 个 `c4` 层跳过索引器计算直接沿用这份位置清单去读**本层自己的 KV**（同时保留本层压缩状态的正常更新，避免后续轮次状态断档）。21 个 `c4` 层里省掉了 10 层的索引选择，在 N640、C64 同负载对照下，单卡吞吐直接从 `164.10` 提到 `172.99 tok/s`（+5.41%），平均 TPOT 从 `18.9 ms` 压到 `17.7 ms`。

```mermaid
flowchart LR
    Q["当前 Query"]
    HIST_IDX["128K 轻量 FP8 Indexer Keys"]
    HIST_KV["128K 主干 MLA KV Cache<br/>（FP8 / FP4 压缩存储）"]

    Q --> IDX["阶段 1：Lightning Indexer<br/>FP8 低维少头 + ReLU 快速打分"]
    HIST_IDX --> IDX
    IDX --> TOPK["Top-K 筛选器<br/>128K 中挑出 Top 2,048 位置<br/>（可选 IndexCache freq2 供下层复用）"]

    TOPK -->|"仅传递 2,048 个索引下标"| GATHER["阶段 2：稀疏 MLA 注意力<br/>只从 HBM 搬运命中的 2,048 份 KV<br/>主注意力带宽降为 1/64"]
    HIST_KV --> GATHER
    Q --> GATHER
    GATHER --> OUT["精确长程注意力输出"]
```

*图 3　DSA 与 Lightning Indexer 的两阶段执行流。极轻量的 FP8 索引器负责全量粗筛，昂贵的主干 MLA 只消费 Top-K 稀疏子集。*

## YOCO（You Only Cache Once）怎么把全局 KV 和 Prefill 算力再砍一半

NSA 和 DSA 解决的是“横向每层扫太多 token”的问题。接下来看纵向维度，也就是“40 层或 60 层网络里，每一层都要单独存一份 128K 全局 KV”的问题。

微软研究院提出的 **YOCO（You Only Cache Once，`arXiv:2405.05254`）** 给出了一个非常利落的解法，把传统等宽堆叠的 Transformer 沿深度一刀劈成前后两半：

- **前半段（编码器层 / Producer Layers）**。负责消化整段输入，使用局部高效注意力（如滑动窗口 SWA 或门控留存）配合稀疏块注意力，并在前半段最后一层输出一份全序列共享的**全局 KV 缓存**。
- **后半段（解码器层 / Consumer Layers）**。不再各自缓存一套 128K 全局 KV，而是所有后半段层统一通过交叉注意力（Cross-Attention）**共享复用**前半段产出的那一份全局 KV；后半段每一层唯一需要自己维护的私有状态，只是一个极小的局部滑动窗口（例如 128-token SWA）。

这一刀先省掉了一大半全局 KV 显存。如果前半段占一半层数、后半段占一半层数，后半段全免全局 KV 缓存，单条长上下文请求的显存脚印直接腰斩，HBM 能装下的并发请求数立刻翻倍。

真正把 YOCO 在线上推理推向极致的，是 DeepSeek-V4.1-Flash / DeepInfer 里配套落地的 **解码器 SWA 有界重放（140-token Compact）**，它直接把整个模型的 **Prefill 计算量砍掉了近一半**。

道理算起来非常震撼。在 Prefill 阶段，用户输入一段 128K 提示词，前半段编码器老老实实把 128K 算完，全局 Block KV 已经全产出来了。这时进入后半段 20 层解码器，我们其实只需要算出最后一个 token 的输出 logits，以及这 20 层在序列末尾的 128-token 局部滑窗状态（好让紧接着的 Decode 接着往后吐词）。

如果按数学精确重建去推，第 20 层末尾的 128-token 滑窗依赖第 19 层末尾 256 个位置，一路倒推 20 层，精确感受野高达 `20 × 128 = 2,560` 个 token。在线上高前缀命中（平均未命中后缀约 2.76K）的场景下，后半段 20 层几乎要把整段新输入全算一遍，白白浪费算力。

DeepInfer 的**有界重放（Bounded Replay）**直接切断了这层感受野扩张。在编码器通往解码器的交界处，引擎直接把激活张量裁短，只保留序列最末尾的 **140 个 token**（为什么是 140 而不是 128？因为 128 是滑窗长度，投机解码 DSpark `nextn=5` 最多回退 6 个 token，下限是 `128 + 6 = 134`，再留 6 个 token 安全裕度正好取 140），同时规定后半段每一层的滑窗注意力不准越过这个截断起点。

不管用户提示词是 8K 还是 128K，前半段编码器算完全长后，后半段 20 层解码器在 Prefill 阶段永远只需要算 **140 个 token**。这不仅把总 Prefill 算力削掉了近一半，还顺手让后半段 20 层的 SWA 状态永远无需写入磁盘前缀缓存（因为每次 Prefill 结尾花极小代价现算 140 个 token 就重建好了），把每条请求的落盘状态体积（`StateBlock`）也直接砍半到约 **1.35 MB**。

```mermaid
flowchart TD
    IN["Prefill 输入：128K 提示词"]

    subgraph ENC["前半段：编码器层（如前 20 层 Producer）"]
        E1["对未命中前缀完整计算<br/>产出全序列共享 Block KV + 前 20 层编码器 SWA"]
    end

    COMP["YOCO 边界 Compact 截断<br/>只保留序列最末尾 140 token<br/>（128 滑窗 + 6 投机回退 + 6 安全裕度）"]

    subgraph DEC["后半段：解码器层（如后 20 层 Consumer）"]
        D1["Prefill 仅计算这 140 个 token<br/>后半段算力几乎归零，总 Prefill 算力省近一半"]
        D2["Decode 阶段：全部 20 层共享复用编码器 Block KV<br/>仅各自维护极小的 134 槽位 SWA 环形缓冲"]
    end

    IN --> ENC --> COMP --> DEC
```

*图 4　YOCO 架构与 140-token 有界重放协同机制。前半段产全局 KV，边界一刀裁成 140 token，后半段既省掉近半 Prefill 算力，又省掉后半段全局 KV 显存与落盘体积。*

## 把稠密、线性、NSA、DSA 和 YOCO 摆进一张全景对照表

把五类长上下文注意力方案放进同一张表，各自省的是算力、带宽还是显存，以及靠什么代偿，能一次看清：

| 方案 | 核心机制 | Prefill 主注意力复杂度 | Decode 每步 HBM 读取量 | 128K 精确回忆能力 | 全局 KV 显存占用 | 典型代表与定位 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 稠密注意力（FlashAttention + MLA） | 全量精确点积 + 低秩 KV 压缩 | \(O(N^2)\) | 随长度线性增长 \(O(N)\) | 最强（无损基准） | 低（MLA 压缩）但每层一份 | DeepSeek-V2 / V3 经典基线 |
| 线性 / 混合注意力（SWA + Mamba / GDN） | 固定尺寸递归状态 + 少量全注意层 | \(O(N)\) | 常量 \(O(1)\) | 依赖穿插的全注意力层补救 | 极低（近似 \(O(1)\)） | Qwen3-Next、Jamba、MiniMax |
| NSA（Native Sparse Attention） | 块压缩 + GQA 组共享选块 + 局部滑窗三分支 | 显著低于 \(O(N^2)\)（块稀疏） | 近似常量（Top-K 块 + 压缩块） | 强（原生训练保精确选块） | 按全层保留主 KV + 压缩 KV | 从零预训练原生稀疏模型 |
| DSA（Lightning Indexer + 稀疏 MLA） | FP8 轻量 ReLU 索引粗筛 + 主 MLA 只读 Top-K | 索引 \(O(N^2)\) 极轻，主 MLA \(O(N \cdot K)\) | 常量 \(O(K)\)（如 \(K = 2048\)） | 强（细粒度词级精确抓取） | 全层保留 MLA KV + 轻量 FP8 索引键 | DeepSeek-V3.2-Exp / V4 主干 |
| YOCO + 有界重放 | 前半段产共享全局 KV，后半段复用且 Prefill 截断至 140 | 后半段降至常数，总算力省近半 | 全局 KV 跨层复用 + 稀疏读取 | 强（保留全局 Cross-Attention） | 全局 KV 显存与落盘状态再砍半 | 微软 YOCO、DeepSeek-V4.1-Flash |

把上面这些技术放到二维坐标系里，会发现新一代大模型打破 128K 带宽墙并不是靠某一个单项魔法，而是沿着**横向（Token 维）**和**纵向（Layer 维）**两条轴叠加出来的：

```mermaid
flowchart LR
    subgraph H_AXIS["横向削减（Token 维度：少读没用的历史词）"]
        H1["全量 128K 扫描"] --> H2["NSA 块稀疏 / DSA Lightning Indexer<br/>每步只抓 Top 2,048 关键 token<br/>Decode 读取量降为 1/64"]
    end

    subgraph V_AXIS["纵向削减（Layer 维度：少存少算重复层）"]
        V1["每层独立 KV + 每层独立选 Top-K"] --> V2["YOCO 后半段共享全局 KV + 140-token 有界重放<br/>IndexCache freq2 跨层复用 Top-K 索引<br/>显存、落盘与 Prefill 算力再砍半"]
    end

    H_AXIS --> COMB["新一代长上下文推理引擎<br/>高精确回忆 + 常量 Decode 带宽 + 减半 Prefill 与显存"]
    V_AXIS --> COMB
```

*图 5　横向 Token 稀疏（NSA / DSA）与纵向 Layer 共享（YOCO / IndexCache）叠加，构成新一代长上下文推理的完整架构底盘。*

## 落进推理引擎和分布式缓存时，绕不开的四道工程难题

论文里的复杂度下降非常漂亮，但真把 DSA、IndexCache 和 YOCO 塞进 SGLang 或 DeepInfer 跑 128K 高并发集群，有四个躲不开的系统工程坑必须亲手填平。

第一，**稀疏读取绝不能退化成零散随机访存，必须配块对齐核与低比特 KV**。如果按单个不连续 token 下标去 HBM 零散读，内存带宽利用率会断崖下跌。生产上必须三管齐下：在算法和布局上按块组织（如 128-token Block KV 与 GQA 组共享选块），在算子层用专门的稀疏分页融合核（如 `FlashMLA`、`DeepSelect`）把索引收集与矩阵计算揉在一起，在存储精度上把主稀疏 KV 进一步压成低比特（例如 DeepInfer 在 Ascend 950DT 上将稀疏主 KV 存成 per-16 E4M3 scale 的 **FP4，仅 288 B/token**，而局部 SWA KV 存成 MXFP8，528 B/token）。

第二，**Chunked Prefill 遇上 YOCO 140-token 截断时的“空 chunk 保护”**。在线上开启 Chunked Prefill 把 128K 请求切成 8K 一段一段喂给模型时，前面 15 个 chunk 整体都落在末尾 140 token 之前。如果在编码器到解码器的边界直接把整个 chunk 裁成 0 行，后半段所有按请求数对齐的变长注意力、采样和图调度张量都会直接崩溃。DeepInfer 的做法是把裁剪长度 `clip_prefix` 上限钳位在 `q_len - 1`，强制留下 **1 个占位 token** 穿过后半段，同时把它的 SWA 写回槽位 `slot_mapping_store_swa` 显式置为 `-1`，既保住后半段张量不空，又绝不往 SWA 环形缓冲里写脏数据。

第三，**分布式前缀缓存里 Block KV 命中了，但 SWA 状态被内存淘汰了怎么办**。在超大规模集群里（如 DeepSeek 的 100 PiB 3FS 持久缓存），Block KV 可以在分布式存储里躺上 72 小时甚至 7 天，而 SWA 状态只留在产出它的机器内存中，淘汰得快得多。经常出现“3FS 命中了 90K Block KV，但对应位置的编码器 SWA 状态已经没了”的尴尬局面。如果因此作废 90K 缓存全量重算，前缀命中率会直接崩盘。生产引擎靠**编码器有界重放**解耦了两者：先在 `L - 134` 上限内查出 3FS 命中的对齐长度 `L1`；若内存目录里缺 SWA 状态，只把命中位置往回退 **1 个 128 块**变成 `L1 - 128`，让这短短 128 个 token 走一遍编码器重建 SWA，前面 90K 的 Block KV 全部原封不动复用。

```mermaid
flowchart TD
    REQ["收到 128K 请求（总长 L）"]
    CAP["受 YOCO 截断约束，最大允许前缀命中封顶为 L - 134<br/>确保末尾留足 128 滑窗 + 6 投机回退位"]
    HIT["查 3FS 持久缓存：Block KV 命中至对齐位置 L1"]
    CHK{"内存目录里 [L1 - 128, L1]<br/>编码器 SWA 状态还在吗？"}

    REQ --> CAP --> HIT --> CHK

    CHK -->|"命中"| DIRECT["直接复用 L1 的 Block KV 与编码器 SWA<br/>只计算未命中后缀"]
    CHK -->|"已淘汰缺失"| ROLLBACK["仅回退 1 个 128 块到 L1 - 128<br/>重放 128 token 重建编码器 SWA<br/>原有 Block KV 全部保留不重算"]

    DIRECT --> TAIL["编码器边界 Compact 截断为末尾 140 token<br/>后 20 层解码器现算重建解码器 SWA"]
    ROLLBACK --> TAIL
```

*图 6　生产集群里 3FS 持久 Block KV 与内存 SWA 状态生命周期不同步时的低成本恢复链路。SWA 淘汰最多只多算 128 个 token，绝不废掉 90K 前缀命中。*

第四，**投机解码回退与 `IndexCache` 跨层复用的边界约束**。只要同时开了投机解码（例如 DSpark 一次草稿 5 个 token，最多回退 6 个位置），SWA 环形缓冲区的槽位数就绝对不能只开 `128`，必须开成 `128 + 6 = 134` 槽，否则一次草稿被拒就会把旧滑窗里仍然需要的历史 token 覆写掉。同样，开启 `IndexCache freq2` 跳过一半 `c4` 层的索引选择时，必须确认 `skip_compressor = False` 保持本层压缩状态照常更新，并且必须补做长上下文大海捞针与下游精度回归，不能把跨层复用当成无损等价变换。

把上面所有机制拼到同一条 128K 请求的前向时间线上，就能看到新一代长上下文推理引擎的全貌：

```mermaid
flowchart LR
    S1["128K 输入 + 3FS 前缀命中<br/>最多回退 128 token 补齐编码器 SWA"]
    S2["前半段编码器层<br/>FP8 Lightning Indexer + IndexCache<br/>产出共享 Block KV（FP4）与编码器 SWA"]
    S3["YOCO 边界 Compact<br/>裁短至末尾 140 token<br/>Chunked Prefill 留 1 占位行防空"]
    S4["后半段解码器层<br/>Prefill 仅算 140 token<br/>Decode 共享全局 Block KV + 134 槽 SWA"]
    S5["稳态 Decode 输出<br/>每步只抓 Top-K 稀疏块<br/>打破 128K HBM 带宽与显存双墙"]

    S1 --> S2 --> S3 --> S4 --> S5
```

*图 7　一条 128K 请求穿过前缀缓存、DSA 闪电索引、YOCO 有界重放和稀疏 Decode 的完整执行链路。*

## 站内延伸阅读

- 想先补齐 MHA、GQA、PagedAttention、RadixCache 与 DeepSeek MLA 压缩基础，看 [什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](what-is-kv-cache.md)。
- 想看清稠密注意力为什么在 128K 遇上显存墙、以及 FlashAttention Tiling 和 Context Parallelism 原理，看 [什么是 FlashAttention 与长上下文瓶颈？从 O(N²) 显存墙、分块计算到 Context Parallelism](what-is-flashattention-and-long-context.md)。
- 想对照另一条长上下文路线（SWA、Mamba 与 Gated DeltaNet 混合架构的引擎难题），看 [线性注意力与混合架构推理入门：SWA、Mamba、Gated DeltaNet 的 O(1) 显存与引擎难题](linear-attention-and-hybrid-architecture-primer.md)。
- 想逐行看懂 YOCO 140-token 有界重放、`clip_prefix` 占位保护和 `StateBlock` 低高地址落盘布局的真实源码，看 [Prefill 计算量减半的底层实现：DeepInfer YOCO SWA 有界重放（140-token Compact）与 StateBlock 落盘布局](../performance/deepinfer-ascend-950dt-yoco-swa-bounded-replay-source-analysis.md)。
- 想看 `IndexCache freq2` 在 Ascend 910C 上的完整实测数据、跨层 Top-K 复用路径与未尽精度边界，看 [DeepSeek-V4 IndexCache freq2：跨层 TopK 复用省了什么，又改变了什么](../performance/deepseek-v4-indexcache-freq2-cross-layer-topk-reuse.md)。
- 想算清 128K 开启前缀缓存后，剩下的成本花在哪些环节上，看 [128K Prefill 开启前缀缓存后，剩下的耗时还在哪？](../performance/128k-prefix-cache-remaining-costs.md)。

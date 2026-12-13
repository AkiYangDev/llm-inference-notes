# 什么是 mHC（多流超连接）与 Engram（条件查表记忆）？新一代模型架构为什么不只是加宽 MoE

打开新一代 DeepSeek 模型的配置和推理源码，除了熟悉的 MLA 和 MoE，还会多出两个此前少见的模块，`mHC`（Manifold-Constrained Hyper-Connections，流形约束超连接）和 `Engram`（条件查表记忆）。

过去三年，给大模型扩容量几乎只走一条路，就是把稠密 FFN 换成 MoE，再不断增加专家总数，从 8 个、64 个一路拉到 256 个甚至更高。这条路走到后面，模型会撞上两件和“专家够不够多”无关的墙。一是层与层之间只靠一条宽度为 \(H\) 的单路残差往上传信息，几十层叠下来，所有注意力输出和专家输出都往同一根通道里硬写，早晚互相挤占。二是模型每次遇到人名、固定词组、历史年份或标准库 API 名字，都要把激活值送进庞大的矩阵乘法里从头算一遍，拿最贵的张量算力去干哈希查表的活。

`mHC` 改的是残差干线，`Engram` 拆出来的是静态记忆。这两个改动在训练侧分别补上了信息通道宽度和静态知识存储，放到推理引擎里则直接改写了硬件账本。mHC 把残差干线加宽了 4 倍，不把层边界揉成一个融合核，HBM 带宽就会先吃满；Engram 挂了一张动辄几十 GB 的静态查表参数，但查表下标只取决于输入 token、不依赖前序隐藏状态，推理引擎反倒能在第 0 层还没跑之前，把这一步用到的极少几行提前从主机内存拽进显存。

## 只靠加宽 MoE，会卡在哪两件事上

先看一眼标准 MoE Transformer 的单层结构。每个 token 进入第 \(l\) 层时，手里攥着一根维度为 \(H\)（例如 \(H = 5120\)）的隐藏向量 \(R_l\)。它先过一次注意力模块，把结果加回 \(R_l\)；再由门控网络挑出 Top-K 个专家做矩阵乘法，把结果再次加回 \(R_l\)，送进下一层。

把专家总数从 64 扩到 384，每个 token 每次仍然只激活其中 8 个，单步计算量（FLOPs）几乎不变，模型容量却大了一大截。这个办法非常有效，但它只动了 FFN 这一块，留下了两个结构性瓶颈。

第一堵墙是**单路残差通道过窄**。无论 60 层网络里塞了多少个专家，层与层之间传递信息的主干道始终只有那一根 \([n, H]\) 的向量。语法结构、实体指代、长距离上下文线索、当前步骤的推理草稿，全挤在同一个 \(H\) 维空间里不断叠加覆盖。如果直接把 \(H\) 加倍来拓宽通道，Attention 的投影矩阵和所有 MoE 专家的权重都会按 \(H^2\) 暴涨，计算量和显存一起翻四倍，账完全算不过来。

第二堵墙是**拿动态矩阵算力去硬背静态词典**。大语言模型要处理的语言现象其实是两类截然不同的活。一类是动态推理与组合（读一段代码找 Bug、把多段约束拼成一个结论），需要深度网络逐层交互计算；另一类是静态局部模式召回（看到 `"亚历山大"` 接 `"大帝"`、看到 `"torch.cuda."` 补全 `"synchronize"`、记住某条实体属性或固定成语），干的就是一次键值查表。传统 Transformer 和纯 MoE 都没有原生的查表原语，只能靠前几层的注意力和专家 MLP 反复用矩阵乘法去模拟一本词典，既白耗算力，又占用了本该留给复杂推理的浅层网络容量。

```mermaid
flowchart LR
    subgraph OLD["传统 MoE Transformer 的两堵墙"]
        direction TB
        R1["单路残差干线 [n, H]<br/>60 层信息挤在同一根通道里互相覆盖"]
        A1["Attention 子层"]
        M1["MoE 路由专家<br/>动态推理与静态背词典全靠矩阵乘法硬算"]
        R1 --> A1 --> M1 --> R2["写回同一根 [n, H]"]
    end

    subgraph NEW["新一代架构的三路分工"]
        direction TB
        MHC["mHC 多流残差 [n, 4, H]<br/>单独拓宽层间主干道，不把 Attention / MoE 维度放大 4 倍"]
        ENG["Engram 静态查表记忆<br/>把局部 N-gram 事实召回拆出去，O(1) 哈希直接取"]
        MOE["MoE 条件计算<br/>专心处理需要上下文推理的动态计算"]
        MHC --> MOE
        ENG -. "门控注入 4 路干线" .-> MHC
    end

    OLD --> NEW
```

*图 1　只扩 MoE 专家数解决不了单路残差过窄和“拿矩阵乘法背静态词典”的问题，mHC 与 Engram 分别从残差主干道和条件记忆两条正交轴切入。*

看清这两堵墙，就能明白 mHC 和 Engram 为什么会同时出现。MoE 负责的是**条件计算（Conditional Computation）**，按输入激活不同算子；mHC 负责在不撑爆 Attention 和 MoE 宽度的前提下，把层间残差主干道单独扩成多车道；Engram 负责补上**条件记忆（Conditional Memory）**，把静态模式查表从矩阵乘法里剥出来。

## 把单路残差扩成四股的 mHC

### 单路残差为什么不够用，普通超连接又为什么会炸

如果既想让层间通道变宽，又不想把 Attention 和 MoE 内部维度一起放大 4 倍，最直观的想法是把单根残差 \(R \in \mathbb{R}^{n \times H}\) 扩成 \(m\) 条并行支流（DeepSeek 论文与线上模型取 \(m = 4\)，即配置里的 `hc_mult = 4`），残差张量形状从 `[n, H]` 变成 `[n, 4, H]`。当 \(H = 5120\) 时，残差主干的总宽度从 `5,120` 拉宽到 `20,480`，而送进 Attention 或 MoE 计算的输入依然压回 `[n, H]`，子层本身的计算量一分不涨。

这套思路的前身叫 **Hyper-Connections（HC，超连接）**。在每个子层（Attention 或 MoE）前后，模型会根据当前 token 的 4 路残差状态，通过一个很小的线性层动态算出三组混合系数：

1. `pre_layer_mix`（记作 \(H_{\text{pre}} \in \mathbb{R}^{4 \times 1}\)），把 4 条支流加权汇总成 1 条 `[n, H]` 向量，喂给 Attention 或 MoE。
2. `post_layer_mix`（记作 \(H_{\text{post}} \in \mathbb{R}^{4 \times 1}\)），子层算完吐出 1 条 `[n, H]` 结果 \(x\) 后，按这 4 个权重分别撒回 4 条支流。
3. `comb_res_mix`（记作 \(H_{\text{res}} \in \mathbb{R}^{4 \times 4}\)），让 4 条旧残差支流彼此交换信息、重新混合。

把 `4 + 4 + 4×4 = 24` 个系数拼在一起，整个动态投影权重 `fn` 的形状只有 `[24, 4H]`。以 \(H = 5120\) 算，这一层线性投影只有不到 50 万个参数，相对几十亿参数的 MoE 层微乎其微。单子层的残差更新写成公式非常干净：

\[
u = H_{\text{pre}}^{\top} R, \qquad x = \mathcal{F}\!\left(\text{RMSNorm}(u)\right), \qquad R_{\text{new}} = H_{\text{res}} R + H_{\text{post}} x
\]

```mermaid
flowchart LR
    R["4 路输入残差 R<br/>shape: [n, 4, H]"]
    FN["轻量 FP32 投影 fn [24, 4H]<br/>生成三组动态系数"]
    R --> FN

    FN --> PRE["H_pre [4, 1]<br/>4 路汇成 1 路"]
    FN --> RES["H_res [4, 4]<br/>Sinkhorn 投影为双随机矩阵"]
    FN --> POST["H_post [4, 1]<br/>1 路撒回 4 路"]

    R --> MIX1["加权汇聚 u = H_pre^T · R<br/>shape: [n, H]"]
    PRE --> MIX1
    MIX1 --> SUB["RMSNorm + Attention / MoE<br/>输出 x: [n, H]"]

    R --> MIX2["支流混合 H_res · R<br/>shape: [n, 4, H]"]
    RES --> MIX2

    SUB --> SCAT["广播加权 H_post · x<br/>shape: [n, 4, H]"]
    POST --> SCAT

    MIX2 --> ADD(("逐元素相加"))
    SCAT --> ADD
    ADD --> ROUT["4 路输出残差 R_new<br/>shape: [n, 4, H]"]
```

*图 2　单子层内的 mHC 数据流。残差主干保持 4 路并行，子层本身仍按单路 `[n, H]` 计算，三组系数把四进一出、支流互混与一进四出接在一起。*

问题出在中间那个 \(4 \times 4\) 矩阵 \(H_{\text{res}}\) 上。

传统 ResNet 和 Transformer 之所以能叠到上百层还稳定收敛，全靠残差公式 \(R_{l+1} = R_l + \mathcal{F}(R_l)\) 里隐含的**恒等映射（Identity Mapping）**。无论网络多深，旧信号乘的系数严格等于 \(1\)，前向激活不会凭空翻倍，反向梯度也能原封不动传回底层。

无约束的超连接把恒等系数 \(1\) 换成了自由学习的矩阵 \(H_{\text{res}}^{(l)}\)。信号从第 1 层传到第 \(L\) 层，残差路径上经历的是几十个矩阵连乘：

\[
\prod_{l=1}^{L} H_{\text{res}}^{(l)} = H_{\text{res}}^{(L)} H_{\text{res}}^{(L-1)} \cdots H_{\text{res}}^{(1)}
\]

只要每一层的最大奇异值稍微偏离 1（哪怕每层只放大 1.15 倍），连乘 60 次就会变成 \(1.15^{60} \approx 4384\) 倍；反过来只要偏小一点，信号就会指数级衰减归零。DeepSeek 在 mHC 论文里用 27B 规模模型实测无约束 HC，复合残差路径的信号增益峰值直接飙到 **3000 附近**，训练中期频繁出现 Loss 尖峰甚至直接炸掉。

### 用 Sinkhorn-Knopp 把 4×4 混合矩阵锁进双随机流形

既然根因是 \(H_{\text{res}}\) 破坏了信号守恒，DeepSeek 的解法直接从矩阵几何下手，把 \(H_{\text{res}}\) 强制约束在**双随机矩阵（Doubly Stochastic Matrix）**构成的流形上。这个几何集合在数学里叫 **Birkhoff 多胞体（Birkhoff Polytope）**。

一个 \(4 \times 4\) 矩阵要成为双随机矩阵，必须同时满足三条硬规则：

1. 矩阵里的每一个元素都非负（\(H_{ij} \ge 0\)）。
2. 每一行之和严格等于 1（\(\sum_{j} H_{ij} = 1\)）。
3. 每一列之和严格等于 1（\(\sum_{i} H_{ij} = 1\)）。

看一个具体的 \(4 \times 4\) 数值例子就能直观理解它的物理含义：

\[
H_{\text{res}} =
\begin{pmatrix}
0.70 & 0.15 & 0.10 & 0.05 \\
0.10 & 0.65 & 0.15 & 0.10 \\
0.15 & 0.10 & 0.60 & 0.15 \\
0.05 & 0.10 & 0.15 & 0.70
\end{pmatrix}
\]

每一行加起来都是 `1.00`，每一列加起来也是 `1.00`。这三条规则一下锁死了三件最关键的数学性质。

第一是**严格凸组合与双向能量守恒**。行和为 1 且非负，表示输出的每一条支流都是输入 4 条支流的加权平均，不会凭空造出更大的数值幅值；列和为 1 且非负，表示每一条输入支流分流到下游 4 条支流的权重总和恰好是 100%，不会把某一条支流反复复制放大，也不会把它凭空抹掉。

第二是**谱范数上限锁死为 1**（\(\|H_{\text{res}}\|_2 \le 1\)）。矩阵最大奇异值永远不会超过 1，从根源上切断了指数级放大。

第三是**乘法封闭性**。任意两个双随机矩阵相乘，结果依然是一个双随机矩阵。不管网络叠 40 层、60 层还是 120 层，连乘产物 \(\prod_{l=1}^{L} H_{\text{res}}^{(l)}\) 始终落在 Birkhoff 多胞体内部，跨层信号增益被数学结构牢牢按住，不再随深度失控。

在神经网络前向传播里，怎么把无约束的 16 个原始输出 logits 变成双随机矩阵，同时还能正常求导做反向传播？DeepSeek 用了 1967 年提出的 **Sinkhorn-Knopp 迭代算法**，先对原始 \(4 \times 4\) logits 逐元素取指数（保证严格为正），再在固定迭代轮数内交替做“每行除以行和”与“每列除以列和”。每一步都是普通加减乘除，天然可微，在 FP32 下迭代十几到二十轮就收敛到高精度双随机矩阵；同时 `H_pre` 与 `H_post` 经由 Sigmoid 映射保持非负（`H_post` 再乘系数 2 调节写回幅度），防止正负抵消引发数值震荡。

```mermaid
flowchart TD
    subgraph HC["无约束 HC：自由 4x4 矩阵连乘"]
        direction LR
        H1["层 1: 增益约 1.15"] --> H2["层 20: 增益约 16"] --> H3["层 60: 峰值冲上约 3000<br/>Loss 尖峰 / 训练发散"]
    end

    subgraph MHC["mHC：Sinkhorn-Knopp 投影到 Birkhoff 多胞体"]
        direction LR
        L0["原始 4x4 Logits"] --> EXP["exp() 保证全正"]
        EXP --> ITER["交替行归一 + 列归一<br/>(Sinkhorn 迭代 20 轮)"]
        ITER --> DS["双随机矩阵 H_res<br/>行和=1，列和=1，谱范数 <= 1"]
        DS --> DEEP["60 层连乘仍为双随机矩阵<br/>增益稳定受控"]
    end
```

*图 3　无约束 HC 的深层增益失控与 mHC 经 Sinkhorn-Knopp 投影后的乘法封闭稳定性对比。*

### Shifted mHC 为什么把 pre 边界往前错半层

看 DeepSeek 实际推理代码时，还会遇到一个叫 `hc_shifted = True`（Shifted mHC）的配置，新手很容易在这里看晕。

在朴素写法里，每个子层入口都要先算一遍 `pre`，出口算一遍 `post`。Shifted mHC 把 `pre_layer_mix` 的边界往前错开了半个子层，让上一子层的 `fn` 投影提前把下一个子层需要的 `pre_layer_mix` 一起算出来存好。这么错开半步立刻带来三个工程收益。第 0 层启动时不需要单独跑一次投影，直接取第 0 路残差就行；全模型最后一个子层结束时，直接用最后一份 `pre_layer_mix` 把 4 路残差折回 1 路喂给 `lm_head`，省掉一个额外的 `HCHead` 模块；到了下一个子层入口，推理引擎手头同时握着上一子层的 `post` 和本子层的 `pre`，正好可以把两者揉进同一个融合核。

## 把静态记忆从矩阵乘法里剥出来的 Engram

### 为什么固定参数预算下，MoE 和 Engram 会走出 U 型曲线

先看一个日常例子。当模型读到 `"Diana, Princess of Wales"` 或 `"torch.cuda.synchronize"` 时，前几个词一旦出现，后面这个实体的语义组合几乎是确定的。在纯 MoE 模型里，为了把 `"Diana"`、`"Princess"`、`"Wales"` 拼成“威尔士王妃戴安娜”这一组静态特征，前 4 到 6 层的 Attention 和 MoE 专家必须老老实实走完一整套矩阵乘法，把好几层宝贵的非线性变换能力消耗在拼装固定词组上。

DeepSeek 与北京大学团队在 Engram 论文（`arXiv:2601.07372`）里正式把这件事建模成了**稀疏参数分配问题（Sparsity Allocation Problem）**。给定相同的总参数预算和相同的每 token 激活计算量（iso-parameter, iso-FLOPs），把稀疏参数全部交给 MoE 专家，还是划出一部分做成静态 N-gram 查表记忆（Engram），其余继续做 MoE？

实验测出了一条清晰的 **U 型缩放曲线（U-shaped Scaling Law）**：

- 100% 给 MoE、0% 给 Engram 时，模型被迫拿昂贵的专家算力模拟静态词典，容量利用率偏低。
- 给 Engram 的比例过高、把 MoE 压缩过狠时，模型记住了大量局部词组，却缺乏足够动态计算去组合推理，效果同样变差。
- 把大约 **20%–25%** 的稀疏参数预算划给 Engram、剩余 75%–80% 留给 MoE 时，验证集 Loss 落到 U 型谷底，显著击败同参数量、同 FLOPs 的纯 MoE 基线。

最反直觉的结果出现在下游评测上。在 27B 规模对照实验里，加入 Engram 不仅让知识类榜单（MMLU、CMMLU）提升，连纯推理、数学和代码任务（BBH、ARC-Challenge、MATH、HumanEval）也同步涨点，长上下文多查询大海捞针（Multi-Query NIAH）更是从 **84.2** 直接跃升到 **97.0**。背后的机制并不玄乎，静态实体和局部短语的拼装被 Engram 在浅层用 \(O(1)\) 查表直接端上来了，原本用来“背词典”的浅层 Attention 和 MoE 腾出了手脚，整个深层网络的有效推理深度和长程注意力容量跟着变大了。

```mermaid
flowchart LR
    subgraph ALLOC["固定总参数与 FLOPs 预算下的 U 型规律"]
        direction TB
        P1["100% MoE / 0% Engram<br/>浅层浪费矩阵算力硬背词典 → Loss 偏高"]
        P2["约 75% 到 80% MoE + 20% 到 25% Engram<br/>动态计算与静态查表分工互补 → Loss 最低"]
        P3["过度压缩 MoE / 堆满 Engram<br/>动态组合与逻辑推理不足 → Loss 反弹"]
        P1 --> P2 --> P3
    end

    subgraph GAIN["为什么连推理和长上下文也跟着变强"]
        direction TB
        G1["静态短语 / 实体由 Engram O(1) 查表直出"]
        G2["浅层不再充当词典模拟器"]
        G3["Attention 与 MoE 专注长程依赖与逻辑组合"]
        G1 --> G2 --> G3
    end

    P2 -. "机制传导" .-> G1
```

*图 4　稀疏参数在 MoE 与 Engram 之间的 U 型分配规律。给静态记忆留出合适比例，反而释放了主干网络的推理与长上下文能力。*

### 从原始 Token 到 4 路干线门控的四步流水线

直接把二十年前的传统 N-gram 词表硬塞进现代大模型，会立刻撞上三个坑。现代 BPE 词表有十多万 token，2-gram 和 3-gram 组合数是个天文数字；大小写和空格差异会把同一个词拆成多个 token，稀释命中率；更麻烦的是，静态表分不清一词多义（`"Apple"` 既可以是苹果公司也可以是水果），哈希冲突还会把毫不相干的词撞进同一行。

Engram 用四步流水线把这三个坑逐个填平。

第一步是**词表归一压缩（Canonical Vocabulary Compression）**。在现代 BPE 分词器里，`"Apple"`、`" apple"`、`"APPLE"` 和带重音符的变体各自占着不同的 token ID。Engram 在启动时离线扫一遍原始词表，顺序做 NFKC 规范化、NFD 拆解去重音、转小写和空白折叠，把语义等价的表面变体合并到同一个规范 ID 上，生成一张轻量静态映射表 `old2new`（常能把有效词表压缩两成以上，大幅提高 N-gram 命中密度）。对于切碎的多字节非法 UTF-8 片段（解码带 `\ufffd`），保留原始拼写避免错误塌缩；对于多模态模型里的图像占位 token，直接映射到哨兵值 `-1`（`IMAGE_SENTINEL`），后续查表和门控阶段整段跳过。

第二步是**多头素数 N-gram 哈希（Multi-Head Prime Hashing）**。拿到当前位置 \(t\) 及其前几个 token 的压缩 ID 后，Engram 对每个挂载层提取局部 N-gram 窗口（例如 2-gram \((c_{t-1}, c_t)\) 与 3-gram \((c_{t-2}, c_{t-1}, c_t)\)）。为了不建天文数字级别的精确词典，也为了压低哈希碰撞，Engram 给每一阶 N-gram 配了多个独立哈希头。每个 `(layer_id, ngram_order, head)` 在初始化时都会用 `sympy.nextprime` 分配一个**跨所有层和所有头全局不重复的素数**作为表长，再配一个 64 位奇数乘子，用极轻量的整数乘法与异或取模直接算出查表下标：

\[
\text{idx}_{n, k} = \varphi_{n, k}\!\left(c_{t-n+1}, \dots, c_t\right) \bmod P_{l, n, k}
\]

这一步时间复杂度严格为 \(O(1)\)，没有矩阵乘法，也不看任何隐藏状态，几个整数指令就算完了。

第三步是**低比特嵌入读取与多分支投影**。拿算出的下标去超大查表数组里把对应行取出来拼接成一条原始记忆向量 \(e_t\)。因为整张表非常大，线上推理把表权重存成 FP8（配极小的 UE8M0 块缩放因子）来压体积。取出的 \(e_t\) 经过一次融合线性投影，直接生成 **1 份 Key** 和 **4 份 Value**（正好对齐 mHC 的 4 条残差干线，即 `[n, hc_mult + 1, H]`）。

第四步是**上下文门控融合（Context-Aware Gated Fusion）**。这一步决定了 Engram 不会退化成死记硬背的噪音注入器。模型用当前层的隐藏状态 \(h_t\) 当查询（Query），和查表得到的 Key \(k_t\) 分别做 RMSNorm 后算内积，再过 Sigmoid 得到一个介于 0 和 1 之间的门控标量 \(\alpha_t\)：

\[
\alpha_t = \sigma\!\left(\frac{\text{RMSNorm}(h_t)^{\top}\text{RMSNorm}(k_t)}{\sqrt{H}}\right)
\]

直觉非常清楚。如果查表撞上了哈希冲突，或者当前上下文是“水果食谱”而查表偏重“科技公司财报”，\(k_t\) 和当前隐藏态 \(h_t\) 方向对不上，\(\alpha_t\) 就会趋近于 0，门控自动把这条静态记忆关掉；如果语境完全吻合，\(\alpha_t\) 接近 1，Value 就会被放行。论文架构在门控后还接了一层短因果深度卷积 `Conv1d` 扩大局部感受野并平滑特征；生产融合核 `engram_gate_fwd` 则直接把合并后的门控结果**原地加回** 4 路残差干线，同时按 `images_seq_mask` 跳过图像 token。

```mermaid
flowchart LR
    T["离散输入 Token 序列<br/>如: ' Apple', ' Inc', '.'"]
    COMP["第 1 步：词表归一压缩 old2new<br/>小写 + 去重音 + 空白折叠<br/>图像 token 标为 -1 跳过"]
    HASH["第 2 步：多头素数 N-gram 哈希<br/>2-gram / 3-gram x 多 Head<br/>全局唯一素数表长, O(1) 取下标"]
    LUT["第 3 步：FP8 超大静态表查行<br/>每 token 只取极少几行"]
    PROJ["第 4 步：融合投影<br/>1 路 Key + 4 路 Value"]
    H["当前层隐藏态 h_t"]
    GATE["上下文门控 alpha = sigmoid(norm(h)·norm(k)/sqrt(H))<br/>压制多义词错配与哈希碰撞噪音"]
    TRUNK["原地写回 4 路 mHC 残差干线<br/>[n, 4, H]"]

    T --> COMP --> HASH --> LUT --> PROJ
    PROJ -->|"Key"| GATE
    H --> GATE
    PROJ -->|"4 路 Value"| GATE
    GATE --> TRUNK
```

*图 5　Engram 端到端数据流。从离散输入 token 归一、多头素数哈希，到 FP8 查表、上下文门控筛选，最终写回 4 路 mHC 残差干线。*

## 放到推理引擎里，mHC 吃带宽，Engram 吃显存

在论文里看公式，mHC 只有几十万参数的投影，Engram 只有几步整数哈希和极少几行查表，算力开销都小得惊人。但真把它们放进 SGLang 或 DeepInfer 跑高并发在线推理时，如果按 PyTorch 默认 Eager 写法直接上线，性能照样会摔得很惨。

因为推理阶段的瓶颈分布和论文里的 FLOPs 账本完全不一样，**mHC 撞的是 HBM 带宽墙，Engram 撞的是 HBM 容量墙**。

### 4 倍宽残差的 HBM 搬运账，以及 Lazy Post 五合一融合

先手算一笔字节账。设模型隐藏维度 \(H = 5120\)，残差精度 BF16（每元素 2 字节），Decode 批次 \(n = 128\)：

- 传统单路残差 `[128, 5120]` 的体积是 \(128 \times 5120 \times 2 \approx 1.31\text{ MB}\)。
- mHC 四路残差 `[128, 4, 5120]` 的体积直接翻了 4 倍，变成 **\(5.24\text{ MB}\)**。

如果把子层边界拆成五个独立小算子依次执行，即 `hc_post`（把上层结果写回 4 路）→ `hc_pre`（算 24 个系数和 Sinkhorn）→ `apply_mix`（4 路汇成 1 路）→ `RMSNorm` → `MXFP8 量化`，每一次独立 kernel 都要把这坨 5.24 MB 的 4 路残差从 HBM 搬进片上 SRAM，算几下再写回 HBM。单个子层边界的 4 路主干读写就会重复 4 到 5 趟，来回搬运超过 35–40 MB 数据；一个 60 层模型有 120 个子层边界（每层 Attention 和 MoE 各一次），单步 Decode 光残差胶水就能平白制造出近 5 GB 的额外 HBM 流量。在 3.35 TB/s 带宽的 H100 上，这已经接近 1.5 ms 的纯带宽时间，还不算上百次小 kernel 的发射延迟。

这就是 DeepSeek 在 mHC 论文和 DeepInfer 生产代码里死磕 **Lazy Post + `mega_mhc` 五合一融合** 的原因。整套融合分三步落地。

首先是延迟合并（`HCLazyPostData`）。Attention 或 MoE 算完输出 `[n, H]` 的 `x` 之后，**不要立刻执行 `hc_post` 去动 HBM 里的 4 路干线**，只把轻量结果指针和上一轮预存的系数打包进一个对象 `HCLazyPostData`，顺手传给下一个子层。

接着在进入下一个子层入口时，启动单核五合一算子 `mega_mhc`。这个核把 4 路残差只从 HBM 读进片上缓存 **1 次**，在寄存器和 SRAM 里一口气做完 `prev_post` 更新 4 路干线、`curr_pre` 投影与 Sinkhorn 20 轮迭代、4 路汇总成 1 路、`RMSNorm` 与 `MXFP8` 量化，再把新 4 路干线写回 HBM **1 次**。

最后一步是直写下游通信缓冲区。在进入 MoE 层之前，DeepInfer 的 `mega_mhc` 直接按指针契约把量化好的 `(y_fp8, y_routed_sf)` 原地写进 MegaMoE 的通信缓冲 `sym_buffer`，连下游整理输入的那趟显存拷贝（在昇腾 950DT 现行未融合路径上实测约 0.89 ms/步）都一并省掉了；核启动前还立刻释放旧 `prev_lazy_data` 引用，避免新旧两份 `[n, 4, H]` 干线同时占住 HBM 峰值显存。

```mermaid
flowchart TD
    subgraph SLOW["未融合写法：每子层边界 4 到 5 趟 HBM 往返"]
        direction LR
        S1["hc_post<br/>读写 [n,4,H]"] --> HBM1[("HBM")]
        HBM1 --> S2["hc_pre + Sinkhorn<br/>读 [n,4,H]"] --> HBM2[("HBM")]
        HBM2 --> S3["apply_mix<br/>读 [n,4,H]"] --> HBM3[("HBM")]
        HBM3 --> S4["RMSNorm<br/>读写 [n,H]"] --> HBM4[("HBM")]
        HBM4 --> S5["FP8 Quant<br/>写 sym_buffer"]
    end

    subgraph FAST["生产写法：Lazy Post + mega_mhc 单核融合"]
        direction LR
        F0["上一子层输出 x [n,H]<br/>暂存为 HCLazyPostData<br/>不碰 HBM 4 路干线"] --> F1["进入下子层: 单核 mega_mhc<br/>仅 1 读 1 写 [n,4,H]<br/>片上连做 post+pre+Sinkhorn+RMSNorm+MXFP8"]
        F1 --> F2["新 4 路干线写回 HBM<br/>y_bf16 给路由门控<br/>y_fp8 直写 MegaMoE sym_buffer"]
    end
```

*图 6　mHC 在推理引擎里的带宽博弈。把 4 路干线的多次 HBM 搬运压缩为 1 读 1 写，并把量化激活直接落进下游 MegaMoE 缓冲区。*

### 为什么 Engram 能在第 0 层前预取、卸载到 Host，又会在挂载层打断融合

再看 Engram 的推理账本。Engram 单步的算力几乎为零，真正的痛点是**显存容量**。整张跨层静态 N-gram 表即使压成 FP8，也动辄占掉几十 GB。如果把它硬塞在 GPU 或 NPU 的 HBM 里，挤掉的全是长上下文 KV Cache 池空间，并发数会立刻掉一截。

好在 Engram 有一个 MoE 梦寐以求的天然优势，**它的查表地址是确定性的，完全不依赖模型中间层的隐藏状态**。

对比一下就能看清差别。MoE 必须等第 \(l-1\) 层把隐藏向量算出来，第 \(l\) 层的 Router 才知道当前 token 要找哪 8 个专家，所以无法跨多层提前预取权重；而 Engram 第 2 层、第 15 层要查哪几行，只取决于离散输入 token ID。只要这一步的 batch 输入就位，**在第 0 层开始计算之前**，引擎就能把所有 Engram 挂载层的哈希下标一次性全算出来。

这条“零前序依赖”的性质，直接打开了两项极其值钱的推理系统优化。

第一是把几十 GB 大表请出 HBM，放进主机内存做单边 RDMA 或 UVA 异步预取。每步 Decode 的 batch 哪怕有 128 个 token，实际命中的查表行也只是整张大表的万分之一，读带宽极小（几 MB 量级），完全不需要占着寸土寸金的 HBM。在 DeepInfer 的 NVIDIA GPU 集群路径里，Engram 建了独立的词表并行组 **ENP**（Prefill 用 `ENP8`，Decode 与 `DP/EP` 齐平如 64 卡），每张卡对应的本地 Host DRAM 只存 `1 / ENP` 的 FP8 分片并注册为 RDMA 可读区，只有体积很小的 UE8M0 scale 留在 HBM 走 NVLink；第 0 层启动前，引擎一口气发出异步单边 RDMA Read，网卡在后台把命中行悄悄搬进 HBM，等前向算到 Engram 挂载层时数据早已落地，整个跨总线或跨网卡传输耗时被前面的编码器层完全盖住。

第二是能不能卸载，直接决定线上并发天花板。拿 DeepInfer 线上实测数据对照最直观。在 Ascend 950DT 路径里，DeepInfer 目前仍写死 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 把整张 Engram 表常驻在 HBM，没有打通 Host 卸载，这直接导致 950DT 稳态单卡并发停在约 **53.7 req/卡**，相比打通主机卸载的 SM100（约 **74.7 req/卡**）少了 28%。这也是为什么 SGLang 社区在 Ascend 950 上抢先并行推进 Mapped Host UVA（`mapped_engram_gather`）和 MemFabric `acc_offload` 两条主机卸载路线。

最后看一个极易忽略、却在真实源码里非常精彩的交汇细节，**当 mHC 遇上 Engram，两者会在层边界上“撞车”**。

普通层里，mHC 靠 `mega_mhc` 把上一子层的 `post` 和本子层的 `pre` 焊死在同一个大核里。但挂载了 Engram 的那几层不行，因为 Engram 必须在上一子层 `post` 完成之后读取最新的 4 路干线状态，做完门控原地写回，然后才能让本子层的 `pre` 去把 4 路干线汇总进 Attention。这个插入点正好卡在 `mega_mhc` 的融合窗口正中间。

因此，在 DeepInfer 的 `decoder_layer.py` 和 `hc.py` 里，Engram 挂载层会传进一个回调 `hc_post_intervention`，主动绕过 `mega_mhc`，先显式跑 `hc_post` 把 4 路干线物化出来并清掉旧 lazy 包，再跑 `engram_gate_fwd` 原地更新 4 路干线，接着跑独立的 `hc_pre` 生成下一份 `HCLazyPostData`。好在 Engram 只挂在少数特定编码器层上，出了这几层，其余绝大多数层立刻无缝切回五合一的 `mega_mhc` 快路径。

```mermaid
flowchart LR
    T0["Step 开始<br/>离散 Token ID 就位"]
    PRE["第 0 层前一次性哈希<br/>发后台异步预取 (Host DRAM / 单边 RDMA)"]

    L0["Layer 0 .. k-1<br/>普通层走单核 mega_mhc<br/>算力与后台查表传输重叠"]
    ARRIVE["命中 FP8 行提前落地 HBM<br/>传输延迟被完全隐藏"]

    SPLIT["Layer k (Engram 挂载层)<br/>hc_post_intervention 打断 mega_mhc:<br/>hc_post -> engram_gate_fwd (4路原地门控) -> hc_pre"]
    RESUME["Layer k+1 .. L<br/>立刻恢复 mega_mhc 五合一快路径"]

    T0 --> PRE
    T0 --> L0
    PRE -. "后台异步拉取" .-> ARRIVE
    L0 --> SPLIT
    ARRIVE --> SPLIT
    SPLIT --> RESUME
```

*图 7　mHC 与 Engram 在整条推理前向时间线上的协作与交汇。第 0 层前发起异步查表藏掉主机读取延迟，到 Engram 挂载层精准拆开 `mega_mhc` 插入 4 路门控，随后恢复融合快路径。*

## MoE、mHC 与 Engram 工程对照

把 MoE、mHC 和 Engram 摆在同一张表里，各自解决的短板、硬件代价和系统解法可以一次对齐：

| 对比维度 | MoE（混合专家） | mHC（流形约束超连接） | Engram（条件查表记忆） |
| :--- | :--- | :--- | :--- |
| 解决的核心短板 | 稠密 FFN 扩容量导致算力同步暴涨 | 单路残差通道过窄、深层信息挤占 | 拿昂贵矩阵乘法硬背静态词典与局部实体 |
| 扩展的架构轴 | 条件计算（Conditional Computation） | 多流残差拓扑与信息路由 | 条件记忆（Conditional Memory） |
| 额外增加的 FLOPs | 按 Top-K 控制，每 token 激活占比低 | 极小（仅 `[24, 4H]` 投影与 4×4 Sinkhorn） | 极小（\(O(1)\) 素数哈希 + 轻量投影门控） |
| 推理期首要硬件瓶颈 | 专家权重显存 + EP 跨卡 All-to-All + 负载热点 | 4 倍宽残差 `[n, 4, H]` 的 HBM 读写带宽 | 几十 GB 静态大表的 HBM 容量占用 |
| 路由 / 寻址依赖 | 依赖当前层运行时隐藏态 \(h_l\)（无法跨多层预取） | 依赖当前层 4 路残差状态（层边界实时计算） | 只依赖离散输入 token ID（第 0 层前即可全量预取） |
| 推理引擎关键解法 | GroupedMatmul、EP 通信重叠、动态 EPLB | Lazy Post + `mega_mhc` 五合一融核直写 `sym_buffer` | Host DRAM 分片（ENP）+ 异步单边 RDMA / UVA 预取 |
| 没优化时的典型症状 | 热点卡拖尾、小批量矩阵算力利用率低 | Decode 步间出现大量残差胶水带宽空转 | HBM 被大表吃满，KV Cache 萎缩、并发骤降 |

## 上线前要算清的四笔现实账

如果准备把带 mHC 和 Engram 的新一代架构跑进自己的推理集群，下面四笔账必须提前算清。

第一，**mHC 在没有融合核的平台上会直接变成负优化**。如果推理框架还没补齐 `post + pre + Sinkhorn + RMSNorm + 量化` 的单核融合，只是照着论文公式拆成几个 PyTorch 或独立算子来跑，4 倍宽残差会在每一层边界反复冲刷 HBM 带宽。评测新硬件或移植新引擎（比如把 DeepSeek-V4 路径迁到 SGLang 不同后端）时，查 Profiling Trace 里的层间胶水核占比，往往比盯 GEMM 算力更能看出真实差距。

第二，**Engram 的部署成败不看查表算多快，而看大表放哪里、怎么凑批读**。把几十 GB 的 FP8 查表常驻 HBM 固然写起来最省事，但在长上下文高并发场景下，每多占 1 GB 静态表就会直接少装一批 KV Cache；卸载到 Host DRAM 后，又要靠第 0 层前异步预取藏住 PCIe 或 RDMA 延迟，在没有硬件地址转换（ATS）或需要 CPU 暂存的平台上，还得配合按行号排序聚合主机读（如 SGLang 里的 `sort_ids` 与 `EngramRowStager`），避免细碎随机读把总线拖慢。

第三，**Engram 的挂载层必须避开 YOCO 等截断边界**。新一代混合长上下文架构（如 DeepSeek-V4.1-Flash 的 YOCO 编码-解码分段设计）会在前半段编码器结束时截断部分序列状态、让后半段解码器复用冻结 KV。Engram 只挂在前半段编码器层（producer-only），绝不跨过截断边界去碰后半段层，这样才不会把清空后的 mHC lazy 状态和静态查表语义带偏。

第四，**多模态哨兵与低比特反量化指令细节不能漏**。多模态请求里的图像 patch token 没有任何自然语言 N-gram 意义，词表映射必须把它们统一标成 `-1` 并在门控核里按掩码跳过，否则查出来的全是随机哈希垃圾；另外，FP8 静态表搭配 UE8M0 指数缩放因子在不同芯片上的指令代价差别极大，例如在 Ascend 950 上直接对 E8M0 做 `int64` 左移还原浮点就会触发慢路径，必须改写为乘法等价实现才能跑满吞吐。

## 站内延伸阅读

- 想先补齐 MoE 路由、All-to-All 通信与 GroupedMatmul 基础，看 [什么是 MoE 模型推理？从稠密 MLP 到路由、All-to-All 通信与 GroupedMatmul](what-is-moe-inference.md)。
- 想深入看单核融合为什么能省掉四五趟 HBM 往返，看 [算子融合与手写 Kernel 入门：从 PyTorch Eager 到 torch.compile、Triton 与 Ascend C](operator-fusion-and-custom-kernel-primer.md)。
- 想看懂 Engram Host 卸载背后的单边 RDMA READ 原理，看 [大模型跨机高速网络入门：RDMA、RoCEv2、UDMA 与单边 GET 怎么让 KV 和专家权重绕过 CPU 直飞对端显存](../distributed/rdma-roce-udma-high-speed-network-primer.md)。
- 想逐行对照 DeepInfer 与 SGLang 的真实 mHC / Engram 源码、融合核状态与 Ascend 950DT 卸载 PR，看 [DeepInfer 的 mHC 五合一融合与 Engram 异步预取源码拆解](../performance/deepinfer-mhc-and-engram-inference-source-analysis.md)。
- 想看一个真实芯片指令级优化案例（Engram UE8M0 缩放因子在 Ascend 950 上的坑），看 [为什么 Engram 在 Ascend 950 上用乘法替代左移？](../performance/engram-e8m0-int64-leftshift-ascend-950.md)。

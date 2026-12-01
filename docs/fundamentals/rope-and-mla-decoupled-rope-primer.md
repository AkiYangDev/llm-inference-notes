# RoPE 旋转位置编码与长上下文外推入门：大模型怎么感知词序，为什么 DeepSeek MLA 要把 RoPE 单独拆出来？

先看两件看起来毫不相干、其实同源的事。

第一件是：“猫追狗”和“狗追猫”由完全相同的三个字组成，查出来的 Embedding 向量一模一样。如果你把它们直接送进最原始的 Self-Attention，模型根本分不清谁在追谁，因为点积运算天生没有先后顺序。

第二件是：当你读到 DeepSeek-V2 / V3 的 MLA（Multi-Head Latent Attention）结构时，会看到一个很怪的设计。它好不容易把庞大的 K 和 V 压缩成了一个只有 512 维的潜向量 \(c_{\text{KV}}\)，却偏偏在外面多挂了一个不压缩的 64 维向量 \(k^R\)，专门用来存位置编码（Decoupled RoPE）。为什么不能把位置编码一起压进那 512 维里？

这两件事背后的主角，正是当今开源大模型几乎清一色采用的 **RoPE（Rotary Position Embedding，旋转位置编码）**。这篇文章不堆复数推导，用 6 张示意图和“多速时钟”的几何直觉，带你从零看懂大模型怎么感知词序、为什么超长文本会“失忆”，以及 DeepSeek MLA 为什么非得把 RoPE 单独拆出来。

## 为什么 Attention 天生没有“词序感”？

在 Self-Attention 里，每个 Token 都要和句中所有其他 Token 做一次点积 \(q_m \cdot k_n\) 来算相关性。点积只关心两个向量长什么样，完全不在乎谁排在第 1 位、谁排在第 3 位。把句子的词序全部打乱，Attention 算出来的集合结果是完全一样的（数学上叫做**排列不变性**）。

为了让模型分清前后，早期 Transformer 用的是**绝对位置编码（Absolute Position Embedding）**：给第 \(m\) 个位置配一个固定向量 \(p_m\)，直接加到词嵌入上变成 \(x_m + p_m\)。

这种加法虽然简单，却有两个硬伤：第一，如果训练时最长只见过第 2,048 个位置，推理时来了第 4,096 个词，模型连 \(p_{4096}\) 都没见过，外推能力很差；第二，做点积 \((x_m + p_m)(x_n + p_n)^T\) 时，绝对位置和词义混在一起，模型很难干净地只提取“两个词之间隔了几个字”（相对距离 \(m - n\)）。

```mermaid
flowchart LR
    S1["无位置编码<br/>“猫追狗”与“狗追猫”等价<br/>Attention 天生盲于词序"] --> S2["绝对位置编码（加性 x + p）<br/>位置与语义混在一起<br/>超过训练长度极难外推"]
    S2 --> S3["旋转位置编码 RoPE（乘性旋转）<br/>按绝对位置旋转，点积自动只看相对距离 m - n"]
```

## RoPE 的几何直觉：给每个词的向量转一个角度

2021 年苏剑林提出的 **RoPE** 用了一个极其巧妙的几何办法：**不再给向量“加”一个位置偏置，而是把 Query 和 Key 向量按各自所在的位置“转”一个角度。**

先看最简单的二维平面（2D 向量，就像钟表上的一根指针）：

- 排在第 \(m\) 个位置的 Query 向量 \(q\)，逆时针旋转 \(m\theta\) 角度；
- 排在第 \(n\) 个位置的 Key 向量 \(k\)，逆时针旋转 \(n\theta\) 角度；
- 现在对旋转后的两个向量做点积！高中几何告诉我们，两个二维向量的点积只取决于它们的长度，以及**它们之间的夹角**：
  \[(m\theta) - (n\theta) = (m - n)\theta\]

```mermaid
flowchart LR
    Q["位置 m 的向量 q<br/>逆时针旋转 mθ"] --> DOT["做点积 q' · k'"]
    K["位置 n 的向量 k<br/>逆时针旋转 nθ"] --> DOT
    DOT --> REL["夹角差 = (m - n)θ<br/>绝对位置自动抵消，结果只依赖相对距离 m - n！"]
```

这正是 RoPE 最优雅的地方：**计算时只需要按各自的绝对位置 \(m\) 和 \(n\) 独立旋转（天然适配 KV Cache，历史 Key 转一次存起来就行），可算完点积后，结果却严格只取决于相对距离 \(m - n\)！**

那真实的 128 维 Attention Head 怎么转呢？非常简单：把 128 个数两两配对，拆成 **64 个独立的二维平面**，给每对平面分配不同的旋转角速度 \(\theta_i\)（从快到慢呈几何级数衰减），就像一块拥有 **64 根不同转速指针的超级时钟**：

- **高频快针（前几维）**：每走一个 Token 就转很大一个角度，对“紧挨着的前后 1~5 个词”极其敏感，专门抓局部语法和词组搭配；
- **低频慢针（后几维）**：走几千上万个 Token 才转过一点点角度，专门用来分辨“5 万字以前”和“10 万字以前”的宏观远距离关系。

```mermaid
flowchart TD
    VEC["单个 128 维 Head 向量 → 拆成 64 对 2D 指针"]
    VEC --> FAST["高频快针（前几对维度）<br/>角速度大：精准区分相距 1~5 个词的局部语法"]
    VEC --> MID["中频指针（中间维度）<br/>负责段落级与句子级的相对位置"]
    VEC --> SLOW["低频慢针（末尾维度）<br/>角速度极小：分辨数万 Token 外的远距离上下文"]
```

## 为什么超过训练长度模型会“失忆”？PI、NTK 与 YaRN 外推

既然 RoPE 这么好，那如果一个模型在训练时只见过 4K 或 32K 长度，推理时我们硬塞给它 128K 文本，会发生什么？

拿着刚才的“64 根时钟指针”一想就明白了：训练在 4K 以内时，那些低频慢针最多只转过比如 0° 到 60°。现在突然塞进第 100,000 个词，低频指针一下子转到了 300° 甚至转过好几圈，这些角度组合模型在训练时**从未见过**，算出来的 Attention 分数立刻失控，模型直接开始胡言乱语或“失忆”。

为了把短上下文模型平滑扩展到 128K 甚至更长，业界演进出了三代经典外推方法：

1. **线性位置插值（PI，Position Interpolation）**：把所有 64 根指针的转速**统一放慢 \(s\) 倍**（比如扩 4 倍长度，就把位置 \(m\) 压缩成 \(m / 4\)），强行把新长度塞回训练见过的角度区间内。代价是高频快针也被放慢了，相邻两个词的角度差变小，局部精细理解容易变糊。
2. **NTK-Aware Scaling（调大基频 `rope_theta`）**：不均匀地拉慢转速，例如 Llama-3 把基准频率 `rope_theta` 从 `10,000` 一口气调大到 `500,000`。效果相当于**重点放慢低频慢针，尽量少干扰高频快针**，无需或只需极少微调就能明显拓宽上下文。
3. **YaRN（分频段精细调控，DeepSeek / Qwen 广泛采用）**：更进一步，按波长把 64 根指针明确切成三段，**高频快针完全不动**（保住局部精准度）、**低频慢针大幅线性插值**（安全撑开超长距离）、**中频平滑过渡**，再配一个温和的注意力缩放系数。配合少量长文本继续训练，就能高质量稳定外推到 128K。

```mermaid
flowchart LR
    PI["1. 线性插值 PI<br/>64 根指针全部等比减速<br/>能撑长，但高频局部变糊"] --> NTK["2. NTK-Aware（调大 rope_theta）<br/>重点放慢低频慢针<br/>尽量保留高频分辨率"]
    NTK --> YARN["3. YaRN 分频段调控<br/>高频不动 · 中频过渡 · 低频插值<br/>配合轻量微调稳推 128K+"]
```

## 为什么 DeepSeek MLA 非要把 RoPE 单独拆出来（Decoupled RoPE）？

现在回到开头最硬核的问题：**DeepSeek 的 MLA（Multi-Head Latent Attention）为什么不能把 RoPE 和压缩后的 \(c_{\text{KV}}\) 揉在一起？**

先回顾一下 MLA 为什么既省显存又跑得快（详见 [什么是 KV Cache](what-is-kv-cache.md)）。在没有位置编码时，MLA 的 Attention 分数可以写成：

\[q_t^T k_j = (h_t W_Q) \cdot (W_{UK}^T c_j^T)\]

注意中间紧挨着的两个静态权重矩阵 \(W_Q\) 和 \(W_{UK}^T\)！推理时它们都是固定不变的常量，于是 MLA 可以玩一招**矩阵吸收（Matrix Absorption）**：提前把 \(W_{UK}^T\) 乘进 \(W_Q\) 里合成一个矩阵 \(W_Q'\)。这样在 Decode 阶段，**显存里只需要存极小的 512 维 \(c_j\)，而且算 Attention 时根本不用把 \(c_j\) 解压回庞大的多头 Key**，省显存又省算力！

可一旦你把 RoPE 的旋转矩阵 \(R_{t-j}\) 塞进标准 MLA 里，公式瞬间变成了：

\[q_t^T k_j = (h_t W_Q) \cdot \mathbf{R_{t-j}} \cdot (W_{UK}^T c_j^T)\]

**灾难发生了！**因为 \(R_{t-j}\) 取决于运行期动态变化的位置差 \(t - j\)，而且矩阵乘法不满足交换律，\(R_{t-j}\) 像一颗钉子一样死死楔在 \(W_Q\) 和 \(W_{UK}^T\) 中间，**彻底卡死了矩阵吸收**！如果吸收不了，每一步 Decode 都得把历史所有 128K 个 \(c_j\) 重新解压成巨型多头 Key，MLA 的带宽和算力优势就全毁了。

DeepSeek-V2 团队给出的 **Decoupled RoPE（解耦旋转位置编码）** 解法非常干脆：既然合在一起互相打架，那就**把“内容”和“位置”拆成两路独立算，最后把分数加起来**：

1. **内容路（NoPE，不加位置编码）**：继续走完整的 MLA 低秩压缩与矩阵吸收，KV Cache 里每 Token 只存 **512 维** \(c_{\text{KV}}\)；
2. **位置路（共享 RoPE）**：额外分出极窄的 **64 维**专门用来施加 RoPE，而且**所有注意力头共享同一份 64 维的 Key 位置向量 \(k^R\)**，不参与压缩也不参与吸收；
3. **最终 Attention 分数** = `内容路得分（512 维吸收直算） + 位置路得分（64 维 RoPE 直算）`。

```mermaid
flowchart TD
    subgraph FAIL["直接给 MLA 加 RoPE（行不通）"]
        F1["W_Q"] --> F2["动态旋转矩阵 R(t-j) 卡在中间！"] --> F3["W_UK^T 无法被 W_Q 吸收<br/>Decode 必须解压全部历史 KV"]
    end

    subgraph OK["DeepSeek Decoupled RoPE（解耦双路）"]
        N1["内容路 NoPE（无 RoPE）<br/>W_UK^T 完美吸收进 W_Q · 只存 512 维 c_KV"] --> ADD["两路分数直接相加<br/>KV 总计仅存 512 + 64 = 576 维"]
        R1["位置路 RoPE（64 维多头共享 k^R）<br/>独立施加 RoPE · 不压缩、不阻塞吸收"] --> ADD
    end
```

用区区多出 64 维的极小代价，同时保住了 RoPE 强大的相对位置外推能力和 MLA 极致的矩阵吸收速度。

## 推理引擎里的 3 个 RoPE 实战细节与 4 大误区

在 SGLang 和 vLLM 的真实推理代码里，RoPE 还有三个和性能、缓存息息相关的工程细节：

```mermaid
flowchart LR
    INIT["启动期：按最大长度预计算 cos/sin 查找表<br/>运行期绝不实时算三角函数"] --> APPLY["前向时：按真实 position_ids 查表旋转 Q 和 K<br/>（V 不施加 RoPE）"]
    APPLY --> CACHE["KV Cache 存的是已旋转后的 K<br/>换了上下文位置就无法直接复用"]
```

1. **启动期预计算 `cos/sin` 查找表**：三角函数在硬件上很慢，引擎启动时会一次性把 `[max_seq_len, head_dim]` 的 `cos` 和 `sin` 表算好常驻显存，运行期只需按 `position_ids` 查表做融合向量乘加。
2. **KV Cache 里存的是“转过之后”的 K**：历史 Token 的 Key 在写进 KV Cache 之前就已经按当时位置 \(n\) 转好了 \(n\theta\)。因此，如果一段历史文本被搬到了新位置（前面插入了新字导致位置偏移改变），旧 KV Cache 就不能直接拼接复用，这也是 Prefix Cache 要求严格前缀一致的底层数学原因之一。
3. **Context Parallelism 下的 `position_ids` 对齐**：在多卡 CP 做 Zigzag 头尾配对切分时（见 [什么是 FlashAttention 与长上下文瓶颈](what-is-flashattention-and-long-context.md)），虽然物理上把第 1 段和第 8 段拼在了同一张卡上，但喂给 RoPE 算子的 `position_ids` 必须是它们在原句中的真实逻辑下标，绝不能用卡内局部下标 `0, 1, 2...`。

最后收拢四个新手最容易混淆的误区：

1. **以为“RoPE 是直接加在词嵌入 Embedding 上的”**：RoPE 只作用在每一层 Attention 的 **Query 和 Key** 上，既不加到 Embedding 上，也不作用在 Value（\(V\)）上。
2. **以为“改大配置文件里的 `max_position_embeddings` 就能直接跑 128K”**：不搭配 YaRN / NTK 频率缩放及对应的长文本微调，超出原训练长度后未见过的低频旋转角会让输出迅速崩坏。
3. **以为“DeepSeek MLA 存的 576 维全是压缩后的内容潜向量”**：其中 512 维是无位置编码的压缩内容 \(c_{\text{KV}}\)，另外 64 维是所有头共享的解耦 RoPE 位置向量 \(k^R\)。
4. **以为“任意两段缓存好的 KV Cache 可以像乐高一样自由拼接”**：由于 KV Cache 里的 Key 已经烤进了各自当时的绝对位置旋转角，直接拼接错位片段会导致相对距离 \((m-n)\theta\) 全部错乱。

## 下一步怎么接着读

把 RoPE 和 Decoupled RoPE 弄明白之后，再回头看本站的 KV Cache 与 Attention 源码文章会非常通透：

- **看 MLA 压缩与显存账全景**：读 [什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](what-is-kv-cache.md)。
- **看 DeepSeek-V4 Attention 在 SGLang 里的真实代码实现**：读 [DeepSeek-V4 Attention 与 KV Cache 源码解析](../sglang/deepseek-v4-attention-source-analysis.md)。
- **看 128K 长上下文里 SWA 尾部预算与上下文上限怎么配**：读 [128K 输入、1K 输出，SGLang 的上下文上限和 SWA 尾部预算怎么配？](../performance/sglang-swa-prefix-tails-and-context-length.md)。

## 参考资料

- Jianlin Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021（提出 RoPE 旋转位置编码）。
- Bowen Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models*, ICLR 2024（提出分频段长上下文外推）。
- DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*, 2024（提出 MLA 与 Decoupled RoPE 解决矩阵吸收冲突）。

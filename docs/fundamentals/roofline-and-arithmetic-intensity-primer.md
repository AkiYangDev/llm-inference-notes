# Roofline 模型与算术强度入门：一张图算清你的算子是卡算力还是卡显存带宽

你在读大模型推理文章时，肯定反复见过这两个词：**Compute-bound（算力受限）** 和 **Memory-bandwidth-bound（显存带宽受限）**。

可到了自己分析问题时，很多人还是会犯难：手头有一块标称 **989 TFLOPS** 的 H100，为什么跑单用户 Decode 时算力利用率连 **0.5%** 都不到？为什么把权重从 BF16 量化成 FP8，单用户 Decode 立刻提速接近一倍，可有时候在低并发下把激活也量化了，速度却纹丝不动？为什么 Prefill 和 Decode 跑的是同一个模型，优化手法却截然相反？

回答这一连串问题，其实只需要一把通用的工程尺子：**Roofline 模型（屋顶线模型）** 和 **算术强度（Arithmetic Intensity）**。这篇文章不堆复杂公式，用 6 张示意图和两笔手算账，带你把这把尺子彻底用起来。

## 厨师与传菜员：三句话建立 Roofline 物理直觉

把一张 GPU 或昇腾 NPU 想象成一间只有两个岗位的后厨：

- **计算核心（Tensor Core / Ascend Cube）** 是手速极快的厨师，每秒最多能炒出 \(\pi\) 盘菜（**峰值算力，单位 TFLOPS**）；
- **显存总线（HBM）** 是从冷库往灶台搬菜的传菜员，每秒最多搬运 \(\beta\) 斤食材（**显存带宽，单位 TB/s**）。

任何一道算子（比如一次矩阵乘法或一次 Softmax），既有固定的“炒菜量”（总浮点计算量 **FLOPs**），也有固定的“搬菜量”（从 HBM 读入和写出的总字节数 **Bytes**）。这道菜最少需要多久做完，永远取决于**较慢的那一方**：

\[T_{\text{min}} = \max\left(\frac{\text{FLOPs}}{\pi},\; \frac{\text{Bytes}}{\beta}\right)\]

为了把“这道菜到底更费厨师还是更费传菜员”浓缩成一个数字，我们定义 **算术强度（Arithmetic Intensity，简称 AI）**：

\[\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}} \quad (\text{单位：FLOP/Byte})\]

它的物理含义非常直白：**传菜员每从 HBM 搬来 1 字节数据，厨师能拿着它做多少次浮点计算？**

而硬件本身也有一个天然的平衡点，叫做 **屋脊点（Ridge Point，记为 \(I^*\)）**：

\[I^* = \frac{\text{峰值算力 }\pi}{\text{显存带宽 }\beta}\]

把算术强度放在横轴、实际达到的算力放在纵轴，画出来就像一座带斜坡和平顶的房子（这就是 Roofline 名字的由来）：

```mermaid
flowchart LR
    L["左半区：AI < 屋脊点 I*<br/>屋顶斜坡（显存带宽受限）<br/>传菜员跑断腿，厨师在发呆<br/>实际算力 = 带宽 β × AI"] --> R["屋脊平衡点 I* = π / β<br/>搬数据时间刚好等于算数据时间"]
    R --> H["右半区：AI ≥ 屋脊点 I*<br/>屋顶平顶（峰值算力受限）<br/>食材管够，厨师满负荷狂炒<br/>实际算力触及峰值 π"]
```

只要把你的算子算术强度 **AI** 和硬件屋脊点 **\(I^*\)** 比一下大小，瓶颈瞬间水落石出：

- **\(\text{AI} < I^*\)**：落在**斜坡区（显存带宽受限）**。此时哪怕把算力翻 10 倍也没用，唯一的出路是**减少 HBM 搬运字节数**，或者**提高数据复用率把 AI 往右推**。
- **\(\text{AI} \ge I^*\)**：落在**平顶区（算力受限）**。此时显存带宽已经够用了，优化重点要转向**提高计算核心效率、使用更低比特原生矩阵算力或减少总 FLOPs**。

## 动手算第一个真实数字：H100 的屋脊点为什么这么高？

以公开规格最常见的 **NVIDIA H100 SXM**（HBM3 显存带宽 \(\beta = 3.35\text{ TB/s}\)）为例，算一下它在两种常用精度下的屋脊点：

| 精度模式 | 稠密峰值算力 \(\pi\) | HBM3 显存带宽 \(\beta\) | 硬件屋脊点 \(I^* = \pi / \beta\) |
|---|---|---|---|
| **BF16 / FP16** | `989 TFLOPS` | `3.35 TB/s` | **约 `295 FLOP/Byte`** |
| **FP8（Dense Tensor）** | `1,979 TFLOPS` | `3.35 TB/s` | **约 `591 FLOP/Byte`** |

这里藏着一个非常关键的工程直觉：**从 BF16 切到 FP8 时，峰值算力翻了一倍（989 → 1,979 TFLOPS），但 HBM 物理带宽依然是 3.35 TB/s，结果硬件屋脊点直接翻倍右移到了 591！**

```mermaid
flowchart LR
    B16["BF16 模式<br/>峰值 989 TFLOPS · 带宽 3.35 TB/s<br/>屋脊点 I* ≈ 295 FLOP/Byte"] -- "算力翻倍，显存带宽不变" --> F8["FP8 模式<br/>峰值 1,979 TFLOPS · 带宽 3.35 TB/s<br/>屋脊点 I* 右移至 ≈ 591 FLOP/Byte"]
```

也就是说，硬件算力跑得越快，就越容易“饿肚子”。如果你的算子没能提供超过几百 FLOP/Byte 的数据复用率，再强的低比特算力单元也只能干坐着等显存。

## 手算一次矩阵乘法：为什么 BF16 下算术强度约等于 `M`？

在大模型推理里，占大头的是线性层矩阵乘法：`输入 X [M, K]` × `权重 W [K, N]` → `输出 Y [M, N]`。其中 `M` 是当前这一步一起算的 Token 总数（比如 Decode 时的批量大小，或 Prefill 时的输入序列长度）。

用 **BF16（每个数占 2 字节）** 手算一次它的 FLOPs 和 Bytes：

- **总计算量 FLOPs**：输出矩阵有 \(M \times N\) 个元素，每个元素要做 \(K\) 次乘加（\(2K\) 次浮点运算），合计 \(2 M K N\)；
- **总 HBM 访存 Bytes**：读入 \(X\)（\(2MK\) 字节）+ 读入 \(W\)（\(2KN\) 字节）+ 写出 \(Y\)（\(2MN\) 字节），合计 \(2(MK + KN + MN)\) 字节。

把两式相除：

\[\text{AI}_{\text{BF16}} = \frac{2 M K N}{2(MK + KN + MN)} = \frac{M K N}{MK + KN + MN}\]

当处于 Decode 阶段，\(M\) 很小（比如 `M = 1` 到 `64`），而隐藏维度 \(K, N\) 很大（比如 `8192`）时，分母里 \(KN\) 这一项占绝对主导（\(MK\) 和 \(MN\) 小到可以忽略），公式瞬间化简成一个极其好记的经验法则：

- **BF16 矩阵乘法的算术强度 \(\approx M\)（FLOP/Byte）**；
- **FP8 / INT8 矩阵乘法**（每个权重占 1 字节，分母减半）的算术强度 **\(\approx 2M\)（FLOP/Byte）**。

把不同场景的 `M` 往 H100 的屋脊点（BF16 约 295）上一套，整个大模型推理的性能密码立刻解开：

```mermaid
flowchart LR
    D1["单用户 Decode (M = 1)<br/>AI ≈ 1 FLOP/Byte<br/>算力利用率 < 0.4%（极度卡带宽）"] --> D2["中并发 Decode (M = 32)<br/>AI ≈ 32 FLOP/Byte<br/>仍在斜坡区（增批可近线性提吞吐）"]
    D2 --> D3["超高并发 Decode (M ≈ 300)<br/>AI ≈ 295 FLOP/Byte<br/>逼近屋脊点，开始吃满算力"]
    D3 --> P1["长文本 Prefill (M = 4096)<br/>AI ≈ 2000+ FLOP/Byte<br/>稳稳落在平顶区（纯算力受限）"]
```

看到这里，你不需要死记硬背就能自己推出结论：**为什么单用户 Decode 只用了不到 0.5% 的算力？因为 \(M = 1\) 时算术强度只有 1，连屋脊点 295 的零头都够不到！**

## 用 Roofline 一眼看穿大模型推理的 5 大核心优化

回头看本博客前面写过的所有推理优化技术，其实无一例外都在围绕 Roofline 干两件事：**要么把落点往右推，要么在斜坡区砍掉搬运字节数。**

```mermaid
flowchart TD
    RF["Roofline 优化三个方向"]
    RF --> R1["1. 沿斜坡向右推 AI（提高数据复用）<br/>Continuous Batching 增批 · 投机解码多 Token 验证 · DP+EP 汇流"]
    RF --> R2["2. 在斜坡区砍 Bytes（降低分母）<br/>权重量化（FP8 / INT4）· FlashAttention 片上分块 · 算子融合"]
    RF --> R3["3. 在平顶区抬高算力屋顶 π<br/>原生 FP8 / INT8 / FP4 矩阵单元（Prefill 与超大并发收益最大）"]
```

对照五个具体技术，你会发现全串起来了：

1. **Continuous Batching（增批）**：把 `M` 从 1 拉到 64、128，读一次权重摊给更多请求，直接沿着斜坡向右爬，系统吞吐近线性上升（详见 [什么是 Continuous Batching 与 Chunked Prefill](what-is-continuous-batching-and-chunked-prefill.md)）。
2. **权重量化（BF16 → FP8 / W4A16）**：在 Decode 斜坡区，耗时几乎等于 \(\text{Bytes} / \beta\)。把权重字节数砍半（FP8）或砍成四分之一（W4A16），就算计算单元依然用 FP16 算，搬运字节数减半也会直接让单用户 Decode 提速接近 \(2\times\)（详见 [推理量化入门](what-is-llm-quantization.md)）。
3. **投机解码（MTP / EAGLE / DSpark）**：每条请求一次验证 \(1 + \gamma\) 个候选 Token，等于把有效 \(M\) 放大 \((1+\gamma)\) 倍。因为原本还在斜坡左端，算力核心本来就闲着，多算几个候选 Token 的时间几乎被 HBM 读权重的时间盖住（详见 [什么是投机解码](../speculative-decoding/what-is-speculative-decoding.md)）。
4. **FlashAttention 与算子融合**：像 `RMSNorm`、`SiLU` 或标准 Attention 写回 \(N \times N\) 矩阵，原本算术强度低到不足 1；把多个小算子融进片上 SRAM / 昇腾 UB 里一口气算完，大幅削减 HBM 读写 `Bytes`，直接把落点往右拉（详见 [什么是 FlashAttention 与长上下文瓶颈](what-is-flashattention-and-long-context.md)）。
5. **为什么 MoE Decode 容易滑回斜坡区**：虽然整机批量很大，但 256 个专家把 Token 打散之后，落到每个专家头上的有效行数 \(M_e\) 掉回个位数，每个子矩阵的算术强度瞬间缩水回斜坡最左端（详见 [什么是 MoE 模型推理](what-is-moe-inference.md)）。

## Roofline 的现实边界：为什么算出来还有 3 倍空间，实测却提不上来？

Roofline 是一把极好的理论尺子，但老工程师从不会只凭理论峰值拍胸脯。因为真实的 GPU / NPU 服务里，往往有**四道比理论屋顶更矮的现实天花板**：

```mermaid
flowchart TD
    THEO["理论 Roofline 天花板（峰值算力 π & 标称带宽 β）"]
    THEO --> W1["现实墙 1：CPU 发射开销（Host-bound）<br/>小算子间全是空白缝隙 → 需开 CUDA / ACL Graph"]
    THEO --> W2["现实墙 2：多卡通信耗时（Communication-bound）<br/>AllReduce / All-to-All 盖过本地计算 → 需 MC2 / DeepEP / Overlap"]
    THEO --> W3["现实墙 3：真实算子效率折扣（Attainable Roof）<br/>小矩阵、非对齐形状与 Tiling 损耗，通常只能吃到标称峰值的 50%~75%"]
    THEO --> W4["现实墙 4：热点倾斜与慢卡拖尾（Straggler）<br/>7 张快卡干等 1 张热门专家卡 → 需 EPLB 负载均衡"]
```

因此，做性能评估时更稳妥的做法是先用**实测可达带宽和实测矩阵峰值（Attainable Roof）**画屋顶，再对照实际 Profiling Trace 确认时间到底花在计算、搬运、通信还是发射空泡上。

## 三步实战法与下一步怎么接着读

以后只要拿到一个新模型或新算子，按下面三步在草稿纸上花 1 分钟算完，就能定出八成准确的优化方向：

```mermaid
flowchart LR
    S1["第 1 步：算清 FLOPs 与 Bytes<br/>得到当前形状下的算术强度 AI"] --> S2["第 2 步：对照硬件屋脊点 I*<br/>判断落在斜坡区还是平顶区"]
    S2 --> S3["第 3 步：选对优化杠杆<br/>斜坡区 → 砍字节 / 增批 / 融合 / 投机<br/>平顶区 → 原生低比特算力 / 降计算量"]
```

如果你已经把 Roofline 这把尺子握在手里，可以顺着这几篇文章看它在真实生产环境里的具体应用：

- **看 Prefill 与 Decode 真实计算形状对照**：读 [Prefill 与 Decode 为什么性能不同：从计算形状到执行开销](prefill-vs-decode-performance.md)。
- **看量化在斜坡区与平顶区的真实收益差异**：读 [推理量化入门：BF16、W8A8、FP8、MXFP8、FP4 到底省了什么](what-is-llm-quantization.md) 和 [W8A8 性能与 CANN Tiling](../performance/deepseek-v4-w8a8-ascend-910c-performance.md)。
- **看如何用真实时间线验证瓶颈到底在不在算子本身**：读 [NPU 时间线里有 19% 空隙，为什么不能直接得到 19% 加速？](../performance/npu-timeline-gaps-and-recoverable-speedup.md)。

## 参考资料

- Samuel Williams, Andrew Waterman, David Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, Communications of the ACM, 2009（Roofline 模型原始论文）。
- Horace He, *Making Deep Learning Go Brrrr From First Principles*, 2022（从计算、显存带宽与主机开销三维度拆解深度学习算子瓶颈）。
- JAX / Google *How to Scale Your Model*（Roofline 与大模型矩阵算术强度推导参考）。

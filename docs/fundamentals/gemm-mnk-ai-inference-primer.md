# 矩阵乘法 GEMM 完全入门：为什么整个 AI 推理都绕不开 M、N、K？

随便抓一份 Llama、Qwen 或 DeepSeek 模型的 Profiling Trace，把耗时最长的算子按时间从高到低排个序，排在前面占掉 80% 到 90% 时间的，几乎全叫同一个名字，**GEMM（General Matrix Multiplication，通用矩阵乘法）**。

无论是注意力里的 QKV 投影和输出投影、FFN 里的 Gate/Up/Down 矩阵乘、MoE 里的 GroupedMatmul，还是最后把隐藏向量映射到十万级词表的 `lm_head`，扒掉 PyTorch 层的各种封装名字，送到 NVIDIA Tensor Core 或华为昇腾 Cube Core 里的全都是同一道算术题，拿一个 `[M, K]` 的激活矩阵乘上一个 `[K, N]` 的权重矩阵，算出一个 `[M, N]` 的输出矩阵。

也正因为整个大模型推理的骨架都是由一连串 `(M, N, K)` 拼起来的，这三个字母直接决定了一切性能现象。Prefill 吃满算力而 Decode 只能干等显存带宽，batch size 换一个数字吞吐就翻倍，矩阵宽多出 1 列（从 128 变成 129）或者输出块多出 1 个（在 132 个 SM 的 H100 上从 132 块变成 133 块）耗时就平白多出一大截，根源全在这三个维度里。

## 大模型里到处都是 GEMM，M、N、K 分别对应什么

在经典 BLAS 线性代数库定义里，GEMM 的完整公式写成：

\[
C_{[M, N]} = \alpha \cdot A_{[M, K]} B_{[K, N]} + \beta \cdot C_{[M, N]}
\]

在大模型推理的线性层（`nn.Linear`）里，通常取 \(\alpha = 1, \beta = 0\)，直接简化成 \(C = A \cdot B\)（按 PyTorch 权重存成 `[N, K]` 的惯例写成 \(Y = X W^{\top}\)）。这里三个字母各司其职：

- **`M` 是动态变化的 Token 数量**。在 Prefill 阶段，`M = batch × seq_len`，动辄几千甚至几万；在 Decode 阶段，每条请求每步只吐 1 个新 token，`M = batch_size`，往往只有 1 到 256；到了 MoE 专家层，总 token 被路由打散到上百个专家里，每个专家看到的变成更小的局部 `M_e`。
- **`K` 是被加总消掉的归约维度（输入特征维）**。输出矩阵里的每一个数，都是把 `A` 的一整行和 `B` 的一整列按位置相乘再全部加起来，一共要做 \(K\) 次乘法和 \(K\) 次加法。
- **`N` 是输出特征维度**。权重矩阵里有多少列，输出向量就会被投影成多宽。

只要给定 `(M, N, K)`，一道 GEMM 的总计算量和总访存量就能立刻手算出来。输出一共 \(M \times N\) 个元素，每个元素做 \(2K\) 次浮点运算（\(K\) 乘 + \(K\) 加），总计算量就是整个 AI 基础设施里最著名的一条公式：

\[
\text{FLOPs} = 2 M N K
\]

如果按 BF16（每元素 2 字节）读入 `A`、`B` 并写出 `C`，最小理论访存字节数则是 \(2(MK + KN + MN)\)。

把大模型一层 Transformer 拆开，看看每个线性算子的 `(M, N, K)` 到底长什么样（以典型 \(H = 5120\)、FFN 中间维 `13824`、词表 `152064` 为例）：

| 模型模块 | 输入 `A [M, K]` | 权重 `B [K, N]` | `M`（运行时动态） | `K`（归约维） | `N`（输出维） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 融合 `QKV_proj` | 隐藏态 `[M, 5120]` | 权重 `[5120, N_qkv]` | 本步总 token 数 | `5120` | `Q + K + V` 总宽 |
| 注意力 `O_proj` | 注意力输出 `[M, H_o]` | 权重 `[H_o, 5120]` | 本步总 token 数 | `H_o` | `5120` |
| 融合 `Gate_Up_proj` | 隐藏态 `[M, 5120]` | 权重 `[5120, 27648]` | 本步总 token 数 | `5120` | `2 × 13824` |
| FFN `Down_proj` | 激活态 `[M, 13824]` | 权重 `[13824, 5120]` | 本步总 token 数 | `13824` | `5120` |
| MoE 单专家 GEMM | 路由到该专家的 token | 单专家权重 | 单专家实收 `M_e` | `5120` / `d_exp` | `2 × d_exp` / `5120` |
| 输出层 `lm_head` | 末层隐藏态 `[B, 5120]` | 词表权重 `[5120, 152064]` | 需采样序列数 `B` | `5120` | `152064` |

```mermaid
flowchart LR
    A["激活输入 A<br/>shape: [M, K]<br/>M 随请求并发与长度动态变化"]
    B["模型权重 B<br/>shape: [K, N]<br/>K 与 N 由模型架构静态决定"]
    OP["核心算子 GEMM<br/>总计算量 = 2 * M * N * K<br/>沿 K 维做乘加归约"]
    C["输出激活 C<br/>shape: [M, N]<br/>送往下一子层或 lm_head"]

    A --> OP
    B --> OP
    OP --> C
```

*图 1　大模型所有线性层的统一几何视图。`K` 和 `N` 写死在模型权重里，真正让推理性能千变万化的变量是运行期动态变化的 `M`。*

## 为什么朴素三重循环跑不快，GPU 和 NPU 怎么靠三级分块算 GEMM

学过 C 语言的人都会写最朴素的三重循环矩阵乘法：外两层遍历 `(i, j)`，最内层遍历 `k = 0..K-1` 做 `C[i][j] += A[i][k] * B[k][j]`。如果把这套代码原样扔到 H100 上跑，实测算力连芯片峰值的 **1%** 都摸不到。

算一笔账就知道为什么。朴素写法每算 1 个输出元素 `C[i][j]`，都要从慢速 HBM 显存里读 `K` 个 `A` 和 `K` 个 `B`，算出 `2K` 次浮点运算。BF16 下读 `2K` 个元素是 `4K` 字节，算术强度只有 `2K / 4K = 0.5 FLOPs/Byte`。而 H100 BF16 的算力带宽比（屋脊点）高达 **295 FLOPs/Byte**，朴素写法把 99.8% 的时间全浪费在了反反复复从 HBM 重复搬运同一批数字上。

GPU 和 NPU 把 GEMM 跑出接近理论峰值，靠的核心技术只有四个字，**三级分块（Tiling）**，把从 HBM 搬进来的一次数据在高速片上内存里反复榨干。

第一级是 **Block Tile（片上 SRAM / L1 分块，`BM × BN × BK`）**。把输出矩阵 `C [M, N]` 切成一块块 `128 × 128` 的大方块，每个 SM（NVIDIA）或 AI Core（昇腾）认领一块。接着沿 `K` 维按步长 `BK = 32` 往前推进，每一步从 HBM 只搬一小条 `A_tile [128, 32]` 和一小条 `B_tile [32, 128]` 进片上 Shared Memory（或昇腾 L1 缓存）。算一下这步的复用率，从 HBM 总共只搬了 `(128 + 128) × 32 = 8,192` 个元素，但在片上做这俩小块的矩阵乘却完成了 `128 × 128 × 32 × 2 = 1,048,576` 次浮点运算！平均每个读进片上的数字被复用了 **64 次**（复用倍率等于 \(BM \cdot BN / (BM + BN)\)），HBM 带宽压力直接砍掉了 64 倍。

第二级是 **Warp / 寄存器分块（Register / L0 分块）**。就算放进了 Shared Memory，全 SM 的线程一起抢也会撞片上带宽上限。于是 SM 里的每个 Warp 再从 Shared Memory 领一块更小的分片（例如 `64 × 64`）装进离算术单元零距离的寄存器文件（在昇腾 Cube 核上对应 `L0A / L0B` 输入缓冲和 `L0C` 累加器），再把 Shared Memory 的访问次数压缩一个数量级。

第三级是 **硅片矩阵原语（Tensor Core / Cube Core）**。寄存器和 L0 缓冲里的数据直接灌进专用矩阵乘法电路，一拍完成整块小矩阵乘累加，例如 NVIDIA Hopper 的 `wgmma` 单指令吃下 `64 × N × 16` 矩阵块，昇腾 Cube Core 的 `MMAD` 单拍直接算完 **`16 × 16 × 16`**（4,096 次乘加一拍出结果）。

最后再套一层 **多级双缓冲流水线（Software Pipelining）**。当 Tensor Core / Cube Core 正在埋头算第 `k` 块时，硬件异步搬运引擎（NVIDIA `TMA / cp.async`，昇腾 `MTE2 / MTE1`）已经在后台把第 `k+1`、`k+2` 块从 HBM 拉进另一块片上缓冲，把搬运耗时彻底藏进计算里。

```mermaid
flowchart LR
    HBM["HBM 全局显存<br/>大矩阵 A [M, K] 与 B [K, N]<br/>带宽最慢，必须最大限度复用"]
    L1["第一级：Block Tile (BM x BN x BK)<br/>搬入 Shared Memory / 昇腾 L1<br/>128x128 分块把 HBM 流量压低 64 倍<br/>配 TMA / MTE 多级异步预取"]
    L2["第二级：Warp / L0 分块<br/>从片上缓存切入寄存器 / L0A, L0B, L0C<br/>进一步放大局部复用"]
    L3["第三级：硅片矩阵乘指令<br/>Tensor Core (wgmma) / 昇腾 Cube (16x16x16)<br/>单拍完成数千次乘加并累加回 C"]

    HBM --> L1 --> L2 --> L3
```

*图 2　现代 AI 芯片计算 GEMM 的三级分块流水线。每一级缓存都在成倍放大数据复用率，让底层矩阵乘电路不被显存拖饿。*

## 同样的 M、N、K，Prefill、Decode 和 MoE 怎么跑出三种截然不同的形态

拿同一层权重矩阵 `B [5120, 13824]`（BF16 体积固定为 **141.6 MB**）做个对比，就能看清为什么光改一个 `M`，算子的硬件瓶颈会彻底反转。

第一种形态是 **Prefill 大 `M` 方阵 GEMM**。假设这一步 Prefill 拼了 `M = 4096` 个 token。输入 `A` 占 41.9 MB，权重 `B` 占 141.6 MB，输出 `C` 占 113.2 MB，总读写合计 `296.7 MB`；而总计算量高达 \(2 \times 4096 \times 13824 \times 5120 \approx 580\text{ GFLOPs}\)。一除得到算术强度高达 **1,955 FLOPs/Byte**，是 H100 屋脊点（295）的 6.6 倍！此时权重 `B` 读进来一次被 4,096 个 token 共同摊薄，算子牢牢卡在 **Compute-Bound（算力受限）**，Tensor Core 和 Cube Core 跑得冒烟。

第二种形态是 **Decode 极小 `M` 瘦高 GEMM / GEMV**。当 `M = 1`（单请求 Decode），矩阵乘法退化成矩阵乘向量（**GEMV**）。算这一步依然必须把 141.6 MB 的完整权重从 HBM 原封不动搬一遍，总计算量却只有 `0.14 GFLOPs`，算术强度跌到可怜的 **1.0 FLOP/Byte**！哪怕把并发提到 `M = 64`，算术强度也只有约 **63 FLOPs/Byte**，离 295 还差一大截，全程死死卡在 **Memory-Bound（显存带宽受限）**。这正是为什么 Decode 阶段加 batch 几乎白嫖吞吐（多塞几倍 token，搬权重的固定时间几乎没变），也解释了为什么把权重压成 FP8 或 W4A16 能直接让 Decode 提速。

第三种形态是 **MoE 的 `GroupedGEMM` 碎片 `M_e`**。在 256 个路由专家、每 token 激活 Top-8 的 MoE 模型里，就算 Decode 总 batch 辛辛苦苦攒到了 `M = 256`，经过路由器一打散，平均分到每个专家手里的有效行数只有 `M_e = 256 × 8 / 256 = 8`！更棘手的是，256 个专家收到的 `M_e` 极不均匀，热门专家拿到 60 个 token，冷门专家只拿到 1 个甚至 0 个。如果用 `for` 循环调 256 次独立 GEMM，光发射 256 个小核的 CPU 开销就能把步长拖垮，所以推理引擎必须把这 256 个不同 `M_e` 的小矩阵乘打包进单次发射的 **`GroupedGEMM`（GroupedMatmul）**，并靠 DP Attention、Wide-EP 和动态 EPLB 拼命把每个专家的 `M_e` 拉高、拉齐。

```mermaid
flowchart LR
    subgraph PRE["形态 1：Prefill（大 M = 4096）"]
        P1["激活 [4096, 5120] x 权重 [5120, 13824]<br/>算术强度 1,955 FLOPs/Byte<br/>权重复用极高，稳稳卡算力（Compute-Bound）"]
    end

    subgraph DEC["形态 2：Decode（小 M = 1 到 64）"]
        D1["瘦高激活 [16, 5120] x 141.6 MB 权重<br/>算术强度仅约 16 FLOPs/Byte<br/>每步搬全量权重，卡死在 HBM 带宽（Memory-Bound）"]
    end

    subgraph MOE["形态 3：MoE GroupedGEMM（碎片化 M_e）"]
        M1["256 个专家各自拿到不等的小 M_e（0 到 60）<br/>单核打包发射防 Launch 爆炸<br/>仍受限于极小 M_e 带宽墙与热点拖尾"]
    end
```

*图 3　同一份权重在不同推理阶段的几何形态。`M` 的量级决定了算子是吃满算力、卡死带宽，还是落进 MoE 的碎片化困境。*

## 为什么相同 FLOPs 的两个 GEMM，实测能差出两三倍

看懂三级分块和 `M` 的影响之后，再来拆解四个让新手最摸不着头脑的真实硬件现象。在 NVIDIA 官方矩阵乘法调优指南和线上压测里，几乎所有“算力差不多、耗时却差两倍”的怪事，都逃不出下面四条物理原因。

### 分块量化（Tile Quantization），多出 1 列就多干一整块活

假设底层 GEMM 核选用的分块宽度是 `BN = 128`。

当输出宽度 `N = 128` 时，沿着 `N` 维刚好切出 **1 个分块**，128 列全部是有效计算。如果你把模型输出维设成 `N = 129`，分块核没法只算半块，只能向上取整切出 **2 个分块**（覆盖 256 列），第二块里足足 **127 列全在补零做无用功**！总工作量凭空翻倍。

同样的事发生在 Decode 的 `M` 维上。很多推理内核的最小 `BM` 是 `16`、`32` 或 `64`。如果你的 Decode 批次刚好是 `65`，在 `BM = 64` 的核上它会立刻跳过台阶，付出和 `M = 128` 一模一样的分块计算量。这就是为什么线上配置 CUDA Graph / ACL Graph 图档时，老手永远挑 `1, 2, 4, 8, 16, 32, 64, 128` 这类分块整倍数。

### 波次量化（Wave Quantization），132 块变 133 块吞吐直接腰斩

Tile Quantization 浪费的是**单个分块内部**的边角料，而 **Wave Quantization（波次量化）** 浪费的是**整张芯片上的 SM 核心**。

拿 H100（一共 **132 个 SM**）举一个极其直观的例子。假设每个 SM 同时驻留 1 个 `128 × 128` 的输出分块：

- 如果整道 GEMM 切出来恰好是 **132 个输出分块**，132 个 SM 每人领 1 块，同时开工、同时收工，整道算子 **1 个波次（Wave）** 就跑完了，SM 利用率 **100%**。
- 现在把矩阵稍微拉宽一点，让输出分块数从 132 变成 **133 个**。第 1 波次，132 个 SM 满载跑完前 132 块；到了第 2 波次，剩下那 **1 个孤零零的分块** 只能交给 1 个 SM 去跑，**其余 131 个 SM 全程坐在旁边干瞪眼**！总计算量只多了不到 0.8%，实际墙钟耗时却直接翻了将近 **2 倍**。

```mermaid
flowchart TD
    subgraph TQ["分块量化（Tile Quantization，以 BN = 128 为例）"]
        direction LR
        T1["N = 128：切出 1 个块<br/>100% 有效列"]
        T2["N = 129：被迫切出 2 个块<br/>第 2 块 127 列全为补零浪费"]
        T1 --> T2
    end

    subgraph WQ["波次量化（Wave Quantization，以 H100 132 SM 为例）"]
        direction LR
        W1["132 个输出块 = 1 个满载波次<br/>132 个 SM 全部干活（利用率 100%）"]
        W2["133 个输出块 = 1 个满波 + 1 个尾波<br/>第 2 波仅 1 个 SM 干活、131 个 SM 空转<br/>总耗时接近翻倍"]
        W1 --> W2
    end
```

*图 4　分块量化与波次量化如何用不到 1% 的多余尺寸把实测性能打对折。*

### Split-K 与 Stream-K 怎么救活小 M 场景下闲置的 SM

回到 Decode 场景。假设 `M = 16, N = 2048, K = 8192`，用 `16 × 128` 的分块去切输出矩阵 `C [16, 2048]`，一共只能切出 `1 × 16 = 16` 个输出分块！扔到有 132 个 SM 的 H100 上，哪怕 1 个 SM 领 1 块，也还有 **116 个 SM 彻底闲着没活干**，连 HBM 带宽都拉不满。

为了救活这批闲置 SM，现代 GEMM 库（cuBLAS、CUTLASS、DeepGEMM）引入了两种打破 `(M, N)` 切分局限的调度策略：

1. **Split-K**。既然 `M` 和 `N` 切不出足够多的块，那就沿着很长的归约维 `K = 8192` 动刀，把 `K` 切成 `S = 8` 段（每段 1024），让 8 个 SM 一起协作算同一个输出块的部分和。总任务块数瞬间从 `16` 涨到 `16 × 8 = 128` 块，全卡 SM 几乎全员上岗！算完后只需追加一次极轻量的归约内核（或信号量累加），把 8 份部分和加起来就是最终结果。
2. **Stream-K**。Split-K 虽然多切出了块，但如果总块数依然不是 132 的整数倍，还是会留下一条波次尾巴。**Stream-K** 直接把整道 GEMM 里的全部内层乘加迭代总数（`tiles_M × tiles_N × tiles_K`）看作一条连续任务流，按固定公式**严格均分给全部 132 个 SM**，允许相邻 SM 共同拼完跨边界的单个输出块，让 132 个 SM 在同一微秒齐刷刷完工，把 Wave Quantization 的尾波清零。

```mermaid
flowchart LR
    OUT_ONLY["仅按 (M, N) 切分<br/>M=16, N=2048 仅得 16 块<br/>H100 上 116 个 SM 闲置"]
    SPLITK["Split-K（S = 8）<br/>沿长 K=8192 维切 8 段 -> 128 块<br/>唤醒全卡 SM，末尾轻量合并部分和"]
    STREAMK["Stream-K<br/>把全部 M*N*K 迭代均分给 132 SM<br/>消灭 Wave 尾波，全卡同时收工"]

    OUT_ONLY --> SPLITK --> STREAMK
```

*图 5　小 `M` 长 `K` 场景下从 `(M, N)` 切分演进到 Split-K 与 Stream-K 的调度思路。*

### 维度对齐（Alignment）与转置布局（NN / NT / TN）

芯片底层的宽向量加载指令（如 GPU 的 128-bit 加载一次读 8 个 BF16 或 16 个 FP8）以及矩阵单元（Tensor Core / 昇腾 `16 × 16` 分形 `FRACTAL_NZ`），都要求 `K`、`N` 和行主序步长（`stride`）对齐到 **8 / 16 字节甚至 128 字节边界**（对应元素数按 8、16、32、64 对齐）。如果模型词表或隐藏维没对齐（比如 `151,643` 这种奇数词表没 Pad 到 64 的倍数），底层库无法走向量化 Tensor Core / Cube 快路径，会静默退回到慢 2 到 4 倍的非对齐回退核。

另外，在 cuBLAS 或 Trace 名字里经常会看到 `gemm_tn`、`gemm_nt`、`gemm_nn` 后缀，里面的 `N` 表示不转置（No-transpose）、`T` 表示转置（Transpose）。PyTorch 的 `nn.Linear` 刻意把权重存成 `[N, K]` 并在前向做 \(Y = X W^{\top}\)，就是为了让 `X [M, K]` 和 `W [N, K]` 的归约维 `K` **同时落在最内层连续维度（`stride = 1`）上**，加载点积所需的两行数据时都能做到 100% 连续合并访存。

## 看懂 Profiling Trace 里的 GEMM，三步判断它有没有跑满

拿到一份 Nsight Systems、PyTorch Profiler 或昇腾 msprof Trace，看到某个耗时 300 微秒的 GEMM 算子，怎么一眼判断它是已经跑到硬件极限了，还是大有优化空间？直接按三步手算核查：

第一步，算出**实测算力（TFLOPS）和有效带宽（GB/s）**：

\[
\text{实测 TFLOPS} = \frac{2 M N K}{t_{\text{秒}} \times 10^{12}}, \qquad \text{有效带宽 (GB/s)} = \frac{\text{bytes}(A) + \text{bytes}(B) + \text{bytes}(C)}{t_{\text{秒}} \times 10^{9}}
\]

第二步，按 `M` 大小**选对标尺**。如果 `M` 很大（Prefill），看实测 TFLOPS 是否达到芯片该精度标称算力的 **70% 到 85%**（比如 H100 BF16 标称 989 TFLOPS，能跑到 700+ TFLOPS 就已经非常优秀）；如果 `M` 很小（Decode），千万别盯着 5% 的算力利用率惊慌，改看**有效带宽**是否达到 HBM 标称带宽的 **70% 到 85%**（H100 标称 3.35 TB/s，能跑到 2.5 TB/s 以上就说明已经吃满硬件了）。

第三步，如果实测数字远低于上述红线，顺着下面这棵诊断树逐项排查：

```mermaid
flowchart TD
    START["从 Trace 读出 GEMM 的 (M, N, K) 与耗时 t<br/>算出实测 TFLOPS 与有效带宽 GB/s"]
    BRANCH{"当前是大 M（Prefill）<br/>还是小 M（Decode / MoE）？"}

    START --> BRANCH

    BRANCH -->|"大 M：盯 TFLOPS"| C1{"实测达标称算力 70% 以上吗？"}
    C1 -->|"是"| OK1["已接近算力上限<br/>继续提速需切低精度（BF16 -> FP8/FP4）"]
    C1 -->|"否"| FIX1["依次排查：K/N 是否未按 16/32 对齐<br/>是否踩中 Tile/Wave 量化尾波<br/>权重是否未转硬件原生布局（如 FRACTAL_NZ）"]

    BRANCH -->|"小 M：盯有效带宽 GB/s"| M1{"实测达 HBM 带宽 70% 以上吗？"}
    M1 -->|"是"| OK2["已吃满显存带宽上限<br/>继续提速需压权重位宽或增大有效 batch M"]
    M1 -->|"否"| FIX2["依次排查：是否未开 Split-K / Stream-K 致 SM 闲置<br/>Q/K/V 或 Gate/Up 是否未合并拆成多个小核<br/>MoE 单专家 M_e 是否过小且负载严重不均"]
```

*图 6　看到 Trace 里的 GEMM 耗时后，快速判断是已跑满硬件还是存在可挖空间的诊断流程。*

## 设计模型参数和推理配置时，最值钱的四条 M、N、K 经验

把底层原理收回到日常研发和上线配置里，有四条直接换钱的经验每次都用得上。

第一，**词表、隐藏维和中间维一律按 64 或 128 对齐**。哪怕真实词表只有 `151,643` 个词，宁可多补 293 个占位空词 Pad 到 `151,936`（或 `TP × 64` 的整倍数），也要确保 `lm_head` 稳稳走在对齐的向量化 Tensor Core / Cube 路径上。

第二，**共享同一份输入 `A [M, K]` 的线性层，尽量沿 `N` 维焊成单个大 GEMM**。推理引擎在加载权重时千方百计把 `q_proj + k_proj + v_proj` 拼成 `qkv_proj`、把 `gate_proj + up_proj` 拼成 `gate_up_proj`，一举拿下三笔红利：输入激活 `A` 只从 HBM 读 1 次而不是 3 次，Kernel 发射从 3 次减成 1 次，输出分块数直接乘以 3，大大缓解小 `M` 下的 SM 喂不饱问题。

```mermaid
flowchart LR
    subgraph SPLIT["拆开跑：3 次独立小 GEMM"]
        direction TB
        S1["Q = A @ W_q（读 1 次 A，小 N 块少）"]
        S2["K = A @ W_k（再读 1 次 A，小 N 块少）"]
        S3["V = A @ W_v（再读 1 次 A，小 N 块少）"]
    end

    subgraph FUSED["沿 N 维拼接：1 次大 GEMM"]
        direction TB
        F1["QKV = A @ [W_q | W_k | W_v]<br/>A 仅读 1 次，Launch 仅 1 次<br/>输出块数翻 3 倍，显著压低波次空转"]
    end

    SPLIT -->|"推理加载期 packed_modules_mapping 合并"| FUSED
```

*图 7　把共享输入的 `Q/K/V` 沿 `N` 维合并成单次大 GEMM，同时省下激活重复读取、核发射次数与 SM 空转。*

第三，**配置 Decode 图档（CUDA / ACL Graph）踩着 `BM` 整倍数选**。把 batch 档位设在 `1, 2, 4, 8, 16, 32, 64, 128` 而不是 `50, 70, 100`，可以贴合底层矩阵核的分块边界，避免为多出来的几个请求平白多付一整块 Tile Quantization 代价。

第四，**调优 MoE 模型时，不要被总并发数字骗了，盯着单专家平均 `M_e`**。总 batch 开到 64 看着不小，但在 256 专家 Top-8 的模型里，单专家平均 `M_e` 只有 2，跑出来就是纯 GEMV。通过 DP Attention + Wide-EP 汇集跨卡 token 抬高单专家 `M_e`，再配动态 EPLB 拉平热点专家，本质都是在修补 `GroupedGEMM` 的 `M` 维度。

## 站内延伸阅读

- 想把 `2MNK` 与 `2(MK + KN + MN)` 直接画到屋脊图上，一眼看穿各类推理优化的加速上限，看 [Roofline 模型与算术强度入门：一张图算清你的算子是卡算力还是卡显存带宽](roofline-and-arithmetic-intensity-primer.md)。
- 想深入看 SM、Warp、Tensor Core、32-Bank 冲突与昇腾 Cube Core 硅片构造，看 [NVIDIA GPU 架构完全入门：SM、Warp、Tensor Core、HBM/SRAM 与 NVLink 到底怎么协同工作？](nvidia-gpu-architecture-primer.md)。
- 想搞懂 `Y = X @ W.T` 为什么让最内维 `stride == 1` 连续合并访存，以及昇腾 `FRACTAL_NZ` 物理排布，看 [PyTorch Tensor 内存布局入门：Shape、Stride、View、Reshape 与 Contiguous](pytorch-tensor-memory-layout-primer.md)。
- 想直接动手看一段 25 行代码怎么写出带三级分块和 `T.Pipelined` 异步流水的跨 GPU/NPU GEMM，看 [TileLang 入门：为什么新一代算子 DSL 能在 NVIDIA GPU 和昇腾 NPU 上一套写法通吃？](tilelang-gpu-npu-dsl-primer.md)。
- 想看 Prefill 与 Decode 在真实 Dense / MoE shape 下的性能对照和昇腾 910C 实测指标，看 [Prefill 与 Decode 为什么性能不同：从计算形状到执行开销](prefill-vs-decode-performance.md)。
- 想继续深入 MoE 里 `GroupedMatmul` 的小 `M_e` 瓶颈和热点木桶效应，看 [什么是 MoE 模型推理？从稠密 MLP 到路由、All-to-All 通信与 GroupedMatmul](what-is-moe-inference.md)。

# 什么是算子融合（Operator Fusion）与手写 Kernel？从 PyTorch Eager 到 torch.compile、Triton 与 Ascend C

在大模型推理代码里，RMSNorm 加上残差连接（Residual Add）看起来再普通不过，用 PyTorch 写出来也就四五行：

```python
x = x + residual
var = x.pow(2).mean(dim=-1, keepdim=True)
y = x * torch.rsqrt(var + eps) * weight
```

从数学上看，这几行代码几乎不花什么算力，没有大矩阵乘法，每个元素不过做几次加减乘除。可一旦放到 GPU 或 NPU 上拉起 Profiling Trace，你会发现这段看似人畜无害的代码，耗时高得离谱。时间线上不是一个干净的色块，而是密密麻麻排着六七个细碎的小 Kernel，中间还夹着明显的空隙。

把这几步揉进同一个融合算子（Fused Kernel）之后，总计算量一个 FLOP 没少，端到端耗时却经常直接快出 **3 到 5 倍**。

这就是大模型推理里无处不在的**算子融合（Operator Fusion）**。翻开 SGLang、vLLM 或 TensorRT-LLM 的源码，你会反复撞见 `fused_add_rms_norm`、`silu_and_mul`、`flash_attn`、`fused_moe` 这些名字；继续往下挖，又会遇到 `torch.compile`、Triton、CUDA C++ 和昇腾 Ascend C 四种完全不同的实现方式。

这篇文章从零开始，用具体的显存搬运账和 7 张图，把整条链路讲透：

1. 算子融合到底省了哪几笔账，为什么计算量没变却能快好几倍。
2. 哪些算子能融、哪些不能融，融过头了为什么反而会变慢。
3. PyTorch Eager、`torch.compile`、Triton、CUDA C++ 与 Ascend C 四条路线分别站在什么抽象层，各自解决什么问题。
4. 真实工程里拿到一个慢模型，怎么按收益从高到低决定用现成算子、开编译还是亲自手写 Kernel。

```mermaid
flowchart LR
    subgraph Unfused["未融合（PyTorch Eager）：每步都要进出慢速 HBM"]
        direction LR
        H1[(HBM)] -->|读 x, res| K1["Kernel 1: Add"] -->|写回| H2[(HBM)]
        H2 -->|再读| K2["Kernel 2: Pow2"] -->|写回| H3[(HBM)]
        H3 -->|再读| K3["Kernel 3: Mean/Rsqrt"] -->|写回| H4[(HBM)]
        H4 -->|再读| K4["Kernel 4: Mul weight"] -->|写 y| H5[(HBM)]
    end
    subgraph Fused["融合后（Fused Kernel）：一次读入片上，算完一次写回"]
        direction LR
        FH1[(HBM)] -->|读一次 x, res, w| FK["单个 Fused Kernel<br/>全部中间结果留在高速 SRAM / UB"] -->|写一次 y| FH2[(HBM)]
    end
```

## 一、算子融合到底省了哪三笔账？拿 `Add + RMSNorm` 手算一遍

在 [Roofline 模型与算术强度入门](roofline-and-arithmetic-intensity-primer.md) 里我们算过一笔核心账：现代 AI 芯片的计算速度远远快于 HBM（高带宽显存）的读写速度。把数据从 HBM 搬进芯片内部的片上缓存（GPU 上叫 SRAM / 寄存器，昇腾 NPU 上叫 Unified Buffer），比做一次加法或乘法慢上百倍。

PyTorch Eager 模式默认“逐行执行、逐个发射”。每执行一个基本算子，GPU / NPU 就必须把输入从 HBM 搬进片上算完，再把中间结果老老实实写回 HBM，紧接着下一个算子再把它从 HBM 搬回来。

拿一个真实尺寸手算一下差距。假设 Prefill 阶段输入 `4096` 个 token，隐藏维度 `4096`，数据类型为 `BF16`（每元素 2 字节），单张激活张量 `[4096, 4096]` 的体积刚好是 **32 MB**。

### 第一笔账：把 HBM 来回搬运量直接砍掉大半

先看未融合的 Eager 路径（按 5 个独立算子估算，忽略仅 8 KB 的 `weight` 和标量均值）：
- `Add`（`x + residual`）：读 `x` 32 MB + 读 `residual` 32 MB + 写 `x_add` 32 MB，合计 **96 MB**。
- `Pow2`（平方）：读 `x_add` 32 MB + 写 `x_sq` 32 MB，合计 **64 MB**。
- `Mean + Rsqrt`（求均方根倒数）：读 `x_sq` 32 MB，写极小的方差向量，合计约 **32 MB**。
- `Mul`（乘以倒数）：读 `x_add` 32 MB + 写 `x_norm` 32 MB，合计 **64 MB**。
- `Mul weight`（乘以缩放权重）：读 `x_norm` 32 MB + 写最终输出 `y` 32 MB，合计 **64 MB**。

五步加起来，HBM 总吞吐高达 **320 MB**。

再看融合后的 `FusedAddRMSNorm`。芯片把 `x`（32 MB）和 `residual`（32 MB）从 HBM 读进片上 SRAM / UB，在片上顺手把加法、平方、行内归约求均值、开方倒数、乘权重一口气全做完，中间产物 `x_sq` 和 `x_norm` 根本不落 HBM，最后只把输出 `y`（32 MB）和更新后的 `residual`（32 MB）写回 HBM。总访存量骤降到 **128 MB**（如果不需要输出更新后的残差，纯 RMSNorm 甚至只要 **64 MB**）。

在显存带宽受限（Memory-Bound）的场景里，算力本来就在闲着，HBM 搬运量从 320 MB 降到 128 MB，**理论加速比直接就能达到 2.5 倍**，纯 RMSNorm 更是达到 **3 到 4 倍**。

```mermaid
flowchart TD
    subgraph CostUnfused["未融合 Eager（单张量 32 MB）"]
        U1["5 次独立 Kernel 发射"] --> U2["中间张量反复落地 HBM<br/>总计约 320 MB 读写"]
    end
    subgraph CostFused["融合 FusedAddRMSNorm"]
        F1["1 次 Kernel 发射"] --> F2["中间状态全留片上 SRAM / UB<br/>总计 128 MB 读写（降幅 60%）"]
    end
    U2 --> RES["Memory-Bound 场景下<br/>端到端耗时直接缩短 2.5x - 4x"]
    F2 --> RES
```

### 第二笔账：大幅削减 CPU 发射开销（Launch Overhead）

把视角切到 Decode 阶段，情况更夸张。假设 `Batch = 8`，每个请求只吐 1 个 token，张量形状只有 `[8, 4096]`，总大小 **64 KB**。

在 3 TB/s 的 HBM 上，搬运 64 KB 只要 **0.02 微秒**，几乎等于零。可 CPU 从 Python 侧调度、下发一个 CUDA / CANN Kernel 到设备执行队列，单次固定开销往往在 **5 到 15 微秒**。把 6 个小算子分开下发，GPU / NPU 99% 的时间都在空等 CPU 派活；融成 1 个 Kernel 后，发射次数直接砍掉 80% 以上，再叠加上 [CUDA Graph / ACL Graph](what-is-cuda-graph-and-acl-graph.md)，就能彻底抹平小算子空泡。

### 第三笔账：顺手省掉峰值激活显存

未融合时，框架为了把 `x_add`、`x_sq`、`x_norm` 传给下一个算子，必须在 HBM 里给它们分配临时缓冲区；算子融合之后，这些中间张量只存在于片上寄存器或 SRAM 里，压根不会在 HBM 落地。

最极致的例子就是 [FlashAttention](what-is-flashattention-and-long-context.md)。常规 Attention 要先把 \(N \times N\) 的注意力分数矩阵写进 HBM 再跑 Softmax，128K 上下文下直接炸显存；FlashAttention 通过分块融合，让这块 \(O(N^2)\) 的矩阵永远只活在片上 SRAM 里，把显存占用直接从 \(O(N^2)\) 压到了 \(O(N)\)。

## 二、不是所有算子都能随便融：三种融合形态与四道硬件红线

新手听完融合的好处，常会冒出一个直觉问题：既然融合这么省带宽，干嘛不把整个 64 层 Transformer 融成 1 个超级大 Kernel？

答案藏在数据依赖和片上物理空间里。工程里常见的融合大致分三个台阶，难度和收益逐级递增。

第一级是**逐元素链融合（Elementwise + Elementwise）**，比如 SwiGLU 里的 `SiLU(gate) * up`，或者 `Bias + Dropout + Residual`。每个输出元素只依赖同一位置的输入元素，互不干扰，既不需要跨线程通信，也不怎么吃片上内存，编译器全自动就能融得很好。

第二级是**归约与逐元素融合（Reduction + Elementwise）**，典型代表是 `Add + RMSNorm`、`Causal Mask + Softmax`、`Softmax + TopK`。因为求均值或最大值需要看到一整行的数据，只要单行长度（比如 4096 或 8192 个元素）能塞进单个线程块（Thread Block）或单核 UB 的片上缓存，就能一次拉进来做完归约再写回。

第三级是**矩阵乘前后融合与分块重算融合（GEMM Epilogue / Online Tiling）**。矩阵乘法本身是计算密集型，把紧跟在后面的 `Bias`、`GeLU` 或动态量化 `Cast to FP8/INT8` 直接塞进矩阵乘的收尾阶段（Epilogue），在结果离开寄存器写回 HBM 前顺手算完，能白嫖掉一整趟访存。更进一步的 FlashAttention 甚至用 Online Softmax 改写了数学递推顺序，把原本夹着一次全局归约的两次矩阵乘（\(QK^T\) 和 \(PV\)）强行融进同一个分块循环里。

```mermaid
flowchart LR
    L1["第一级：逐元素链<br/>SiLU + Mul / Cast + Scale<br/>编译器自动搞定"] --> L2["第二级：归约 + 逐元素<br/>Add + RMSNorm / Mask + Softmax<br/>单行装进片上缓存"] --> L3["第三级：矩阵乘 Epilogue / 分块重算<br/>GEMM+Quant / FlashAttention / MC2<br/>需要算法与硬件协同"]
    L3 -.->|撞上红线| B1["红线 1：全局同步依赖<br/>需等全卡或全矩阵算完"]
    L3 -.->|撞上红线| B2["红线 2：片上 SRAM / UB 容量溢出<br/>或寄存器 Spill 退回 HBM"]
    L3 -.->|撞上红线| B3["红线 3：单 Block 资源吃太满<br/>并发度 Occupancy 腰斩"]
```

撞上下面四道红线时，融合就必须停下来，否则不仅快不了，还会倒退：

1. 跨块全局同步边界。比如这一层刚算完一个大矩阵乘，下一层需要沿着另一维做全量归约，或者要跨多卡做一次 `AllReduce` / `AllToAll`。GPU 的不同线程块之间默认没有廉价的全局栅栏，强行在一个 Kernel 里死等很容易死锁或严重降速。
2. 片上内存与寄存器溢出（Register Spilling）。融进去的算子越多，每个线程需要同时记住的中间变量就越多。一旦超过硬件每线程的寄存器上限，编译器只能把多余变量偷偷塞回慢速 HBM（称为 Local Memory Spill），原本为了省 HBM 的融合反而凭空多出一堆随机 HBM 读写。
3. 并发活跃度（Occupancy）暴跌。单个线程块吃掉太多 Shared Memory 或寄存器后，同一个 SM 上原本能同时常驻 4 个 Block 来互相掩盖访存延迟，现在只能塞下 1 个 Block，算力利用率直接掉头向下。
4. 动态 Shape 带来的编译与维护税。大模型的序列长度和 Batch 随时在变，过于激进的特化融合可能导致每种组合都要重新编译，冷启动时间飙升。

## 三、从 PyTorch 到硬件底层：四条落地路线全景对比

明确了“为什么融”和“融到哪为止”，接下来看工程里到底怎么把融合写出来。从最高层的 Python 框架到最贴近芯片的硬件编程，正好排成四个梯队。

```mermaid
flowchart LR
    E["PyTorch Eager<br/>逐行执行，几乎无跨算子融合<br/>上手最快 / 推理开销最大"] --> C["torch.compile<br/>编译器自动抓图 + 自动融合<br/>一行代码覆盖 70% 零碎算子"]
    C --> T["Triton<br/>Python 块级（Tile）编程<br/>手写定制融合算子的甜点区"]
    T --> H["CUDA C++ / CUTLASS / Ascend C<br/>线程级与硬件流水线直控<br/>榨干芯片最后 15% 极限性能"]
```

### 3.1 PyTorch Eager：开发最舒服，但不适合直接扛线上推理

Eager 模式下，Python 解释器走到哪一行，PyTorch Dispatcher 就查表调一个对应的底层库函数（比如 cuBLAS、aclnn 或 ATen 内核）。它的优势是所见即所得，随时可以 `print(x.shape)` 打断点调试；代价是每个算子只看得到自己这一亩三分地，完全不知道下一行代码紧接着又要读它刚写回 HBM 的张量。

### 3.2 `torch.compile`（TorchDynamo + TorchInductor）：一行代码自动做融合

PyTorch 2.0 推出的 `torch.compile(model)`，核心目标就是“**让算法工程师继续写干净的 Python 代码，把算子融合的脏活累活交给编译器**”。

它内部走的是非常清晰的三段流水：

```mermaid
flowchart LR
    PY["Python 模型代码"] --> DYN["1. TorchDynamo<br/>拦截字节码，抓取 FX 计算图"]
    DYN -->|"遇到不支持的动态控制流<br/>触发 Graph Break"| FALL["回退 Eager 执行<br/>图被截断，无法跨段融合"]
    DYN -->|"顺利捕获整段子图"| AOT["2. AOTAutograd<br/>算子拆解为标准基础原语"]
    AOT --> IND["3. TorchInductor<br/>循环分析 + 自动算子融合"]
    IND --> GEN["自动生成 Triton / C++ / 后端融合 Kernel"]
```

1. **TorchDynamo** 在 Python 字节码层面拦截执行，把连续的张量计算抓成一张静态 **FX Graph**。如果中间夹杂了无法追踪的 Python 副作用（比如拿张量值做 `if x.item() > 0:` 分支或调用外部 C 扩展），就会发生 **Graph Break（图打断）**，把一张大图劈成两段，跨断点的算子就融不到一起了。
2. **AOTAutograd** 负责把上层复杂算子拆解（Decomposition）成统一的基础原语，消除接口差异。
3. **TorchInductor** 是真正干融合活的后端。它会扫描图里相邻的逐元素和归约操作，自动合成一个循环，在 GPU 上直接吐出 **Triton 代码**并编译成机器码（在昇腾 NPU 上，也有配合 TorchAir / GE 图模式实现类似自动融合的路径）。

`torch.compile` 的甜点区非常明确：它几乎能零成本吃掉模型里 70% 的零碎胶水代码（各种 Norm、Activation、Scale、Residual）。但它也有硬边界，因为编译器只能做等价变换，**变不出算法级的新发明**。像 FlashAttention 的 Online Softmax、PagedAttention 的非连续页表寻址、或者 MoE 的动态变长路由打包，编译器自动推不出来，还是得靠人手写。

### 3.3 Triton：用 Python 写“块级”高性能 Kernel 的甜点区

在 Triton 出现之前，想自己写一个融合算子只能硬啃 CUDA C++。写 CUDA 最折磨人的地方在于你必须站在**单条线程（SIMT）**的视角思考：自己算线程号 `blockIdx * blockDim + threadIdx`、手工把数据搬进 Shared Memory、小心翼翼避开 Bank Conflict、手工做 Warp Shuffle 跨线程归约，写完一个带边界检查的 Softmax 动辄上百行。

OpenAI 推出的 **Triton** 把编程抽象往上抬了一整级，变成了**块级（Block / Tile-level）编程**。你不再操心单个线程怎么配合，只需要用类似 NumPy 的 Python 语法描述“每个程序块（Program）一次性加载一整块数据、在片上怎么算、最后怎么写回”，剩下的内存合并访问（Coalescing）、Shared Memory 分配和 Warp 调度全交给 Triton 编译器。

看一段精简版的 Triton `FusedAddRMSNorm` 核心逻辑，就能直观感受到它为什么让无数推理工程师爱不释手：

```python
@triton.jit
def fused_add_rms_norm_kernel(X_ptr, Res_ptr, W_ptr, Y_ptr, stride, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)                       # 每个 Program 负责一整行 token
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # 1. 一次从 HBM 读入片上（寄存器 / SRAM）
    x = tl.load(X_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(Res_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # 2. 加法、平方均值、开方倒数、乘权重全部在片上完成，零 HBM 落盘
    x_add = x + res
    var = tl.sum(x_add * x_add, axis=0) / N
    y = x_add * tl.rsqrt(var + eps) * w

    # 3. 结果一次写回 HBM
    tl.store(Y_ptr + row * stride + cols, y, mask=mask)
    tl.store(Res_ptr + row * stride + cols, x_add, mask=mask)
```

不到 20 行 Python，就把 5 个 Eager 算子合成了 1 次 HBM 读写，而且在片上全程自动升到 `FP32` 做累加保证精度。在 SGLang 和 vLLM 里，大量的定制小算子（融合 RoPE + KV Cache 写入、各种量化反量化、定制 Attention 变体）都优先用 Triton 写，甚至很多昇腾生态也在通过 Triton-Ascend 复用这套块级抽象。

### 3.4 CUDA C++ / CUTLASS 与昇腾 Ascend C：榨干芯片最后 15% 的硬件直控

当某个算子在 Profiling 里独占 20% 以上耗时，或者需要动用芯片最底层的专属硬件特性时，Triton 的自动调度就够不着了，这时必须下潜到原生硬件编程层。

在 NVIDIA GPU 上，这一层是 **CUDA C++ / CUTLASS / CuTe**。你能直接操控 Hopper / Blackwell 的异步张量搬运引擎（TMA）、Warp Specialization（让一部分 Warp 专职搬数据、另一部分专职喂给 Tensor Core 做 WGMMA 矩阵乘），以及定制的 FP8 / FP4 指令布局。FlashAttention-3、FlashMLA 和 DeepGEMM 全都诞生在这里。

在华为昇腾 NPU 上，对应的原生语言则是 **Ascend C**。正如我们在 [昇腾 Ascend NPU 架构入门](../ascend/ascend-npu-architecture-primer.md) 里拆解过的，昇腾采用的是**达芬奇架构（DaVinci）**，把矩阵计算单元（Cube）和向量计算单元（Vector）物理分离，并且配了独立的搬运引擎（MTE2 负责把数据从外部 GM 搬进片上 UB/L1，MTE3 负责搬回 GM）。

因此写 Ascend C 的心智模型和 CUDA 的线程模型截然不同，核心围绕两件事展开：
- 由 Host 侧根据输入形状提前算好每颗核分多少数据、切几块（TilingData），Device 侧按块领任务，做到 Host / Device 协同 Tiling。
- 用显式三级流水线与双缓冲（Ping-Pong）把搬运藏进计算里。代码结构固定拆成 `CopyIn`、`Compute`、`CopyOut` 三个阶段，用内存队列（`TQue`）把片上 UB 切成两半（Ping 和 Pong）。当 Vector / Cube 正在算 Ping 块时，MTE2 已经在后台把下一块数据搬进 Pong 块，MTE3 同时把上一块算好的结果写回 GM，三条硬件流水线严丝合缝叠在一起跑。

```mermaid
flowchart LR
    subgraph GPU["GPU 路线（CUDA C++ / Triton）"]
        direction TB
        G1["按 Block / Warp / Thread 划分任务"] --> G2["SM 内共享 Shared Memory 与寄存器"] --> G3["Tensor Core + SIMT 并发掩盖延迟"]
    end
    subgraph NPU["昇腾 NPU 路线（Ascend C 达芬奇架构）"]
        direction LR
        GM1[(外部 GM)] -->|MTE2 CopyIn| UB["片上 UB / L1<br/>Ping-Pong 双缓冲"] -->|Cube / Vector Compute| UB2["片上结果队列"] -->|MTE3 CopyOut| GM2[(外部 GM)]
    end
```

把四条技术路线放进一张表里，选型边界一目了然：

| 技术路线 | 编程抽象层级 | 谁负责做融合 | 典型耗时 / 性能上限 | 工程开发与维护成本 | 真实推理框架里的常见落点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PyTorch Eager** | 算子级（Python 逐行） | 无跨算子融合 | 基准（大量 HBM 往返与发射空泡） | 极低 | 模型原型开发、快速调试验证 |
| **`torch.compile`** | 计算图级（FX Graph） | 编译器（Inductor）自动融合 | 吃掉绝大部分逐元素/归约开销 | 低（加一行装饰器，修 Graph Break） | 零碎胶水代码、Norm/Activation 链 |
| **Triton** | 块级（Tile / Program） | 开发者写块逻辑，编译器管线程与访存 | 逼近手写 CUDA 80%–95% 性能 | 中（几十行 Python，迭代快） | 融合 RoPE+KV 写入、定制量化、轻量 Attention |
| **CUDA C++ / Ascend C** | 线程级 / 硬件流水线级 | 开发者精细控制指令、内存与双缓冲 | 贴近硬件理论屋脊（95%–100%） | 高（需深懂芯片架构，移植成本高） | FlashAttention / FlashMLA、GroupedMatmul、MC2 通算融合 |

## 四、工程选型决策树：什么时候开编译，什么时候自己手写 Kernel？

刚入行做推理优化，最容易犯的错就是还没看 Profiling，一上来就想写个 CUDA 或 Ascend C 算子秀一把。老练的系统工程师永远按**投入产出比（ROI）**从上往下逐层推进：

```mermaid
flowchart TD
    S["1. 先拉 Profiling Trace<br/>定位真正的热点区间"] --> Q1{"热点是零碎小算子 / Memory-Bound 链吗？"}
    Q1 -->|"否（例如大 GEMM 已跑满 80% 算力，或慢卡通信等待）"| STOP["别做算子融合！<br/>转去查量化、并行切分或通信瓶颈"]
    Q1 -->|"是"| Q2{"社区 / 框架里已有成熟融合算子吗？<br/>（FlashAttention / sgl-kernel / torch_npu）"}
    Q2 -->|"有"| REUSE["优先直接复用现成算子<br/>零维护成本，性能经过千锤百炼"]
    Q2 -->|"没有"| Q3{"属于常规逐元素 / 归约拼接吗？"}
    Q3 -->|"是"| COMP["先上 torch.compile + Graph 捕图<br/>顺手清理 Graph Break"]
    Q3 -->|"否（含特殊索引/页表/算法改写）"| Q4{"该算子占端到端耗时 > 10% 且需硬件专属指令吗？"}
    Q4 -->|"否"| TRI["用 Triton 写块级融合 Kernel<br/>开发快、易读易改"]
    Q4 -->|"是"| NATIVE["下潜 CUDA C++ / CUTLASS / Ascend C<br/>精细打磨 Tiling、双缓冲与通算融合"]
```

记住一条简单的经验线：在大模型推理服务里，真正值得投入重兵手写 CUDA C++ 或 Ascend C 的核心热点，通常就集中在 4 到 5 个地方，即 Attention（FlashAttention / MLA / PagedAttention）、量化矩阵乘（W8A8 / FP8 / FP4 GEMM）、MoE 路由与分组矩阵乘（GroupedMatmul）以及通算融合（MC2 / DeepEP）。其余大量外围算子，靠复用成熟库、`torch.compile` 和少量 Triton 就能拿到 90% 以上的收益。

## 五、新手最容易踩的 4 个误区

1. 误以为“只要把两个算子融在一起，速度就一定会变快”。融合只能救显存带宽受限（Memory-Bound）和发射开销受限（Launch-Bound）的场景。如果把两个本来就已经吃满算力的大矩阵乘硬凑在一起，不仅省不了多少带宽，还可能因为寄存器溢出（Spill）或 Occupancy 暴跌，让融合后反而比分开跑更慢。
2. 误以为“加了一行 `torch.compile`，整个模型就全自动融合成一个大 Kernel 了”。真实推理代码里到处是动态条件分支、词表采样、KV 页表管理，很容易在关键位置触发 Graph Break。开完编译一定要用 `TORCH_LOGS="graph_breaks"` 或拉一次 Trace 核对，确认目标热路径真的融进了同一块。
3. 误以为“融合算子和 PyTorch Eager 对比出现 `1e-3` 左右的数值差异，肯定是 Kernel 写错了”。在 BF16 / FP16 下，未融合路径每一步都要把中间结果截断回 16 位写进 HBM，而融合 Kernel 全程留在片上用 FP32 累加，最后才截断一次。融合版的数值往往**更接近真实数学精度**，只是因为截断次数和加法结合顺序不同，与 Eager 基线产生了微小漂移。当然，如果出现大面积偏差、NaN 或全零，那就属于真实的越界、同步竞态或 Tiling 边界 Bug，必须按精度排查流程做隔离验证。
4. 误以为“手写底层 C++ / Ascend C 越多，系统就越高级”。手写原生 Kernel 的隐性成本极高：每换一代芯片架构（比如从 Hopper 到 Blackwell，或从 Ascend 910B/910C 到新一代架构），Tiling 参数、对齐约束和指令流水都可能推倒重来。把底层精力死磕在占时最高的 3 到 5 个核心原语上，其余交给编译器和块级 DSL，才是能长期演进的工程架构。

## 六、延伸阅读与实战入口

想把算子融合与上下游的硬件、调度和排障知识串起来，可以顺着这几篇文章继续往下读：

- 先搞懂为什么“少搬一次 HBM 比少算一百次乘法更值钱”，回顾 [Roofline 模型与算术强度入门：一张图算清你的算子是卡算力还是卡显存带宽](roofline-and-arithmetic-intensity-primer.md)。
- 看算子融合在算法与硬件结合上的巅峰案例，阅读 [什么是 FlashAttention 与长上下文瓶颈？从 O(N²) 显存墙、分块计算到 Context Parallelism](what-is-flashattention-and-long-context.md)。
- 理解如何把融合后的 Kernel 进一步消除 CPU 发射空泡，配合阅读 [什么是 CUDA Graph / ACL Graph？为什么 Decode 开图能变快，图档又为什么要手算？](what-is-cuda-graph-and-acl-graph.md)。
- 想深入昇腾达芬奇核的 Cube / Vector、UB / L1 与 MTE 搬运机制，直接看 [昇腾 Ascend NPU 架构入门：达芬奇核、Cube/Vector 分离、UB/L1 与 HCCS](../ascend/ascend-npu-architecture-primer.md)。
- 在实际项目里通过时间线发现未融合小算子链和发射空泡，参考 [怎么看懂一张 GPU / NPU Profiling Trace？从时间线里一眼揪出 5 类常见性能瓶颈](how-to-read-gpu-npu-profiling-trace.md)。
- 如果在手写 Ascend C 算子时遇到精度偏差、NaN 或全零问题，可以直接参考本站收录的排障指南 [Ascend C 算子精度排障技能（ascendc-operator-precision-debug）](../../skills/ascendc-operator-precision-debug/README.md)。

# TileLang 入门：为什么新一代算子 DSL 能在 NVIDIA GPU 和昇腾 NPU 上一套写法通吃？

打开 DeepInfer 的算子目录，能看到两个并排的文件夹 `tilelang_ops/cuda/` 和 `tilelang_ops/asc/`。左边跑在 NVIDIA GPU 上，右边跑在昇腾 950DT 上，装的是 33 个真实生产算子模块，从 FP4/FP8 KV 量化、YOCO 滑窗索引到无状态批不变采样全在里面。写这两套核的人用的不是 CUDA C++ 和 Ascend C 两套彻底割裂的语言，而是同一个 Python 算子 DSL，**TileLang**。

写算子的人以前长期被卡在两头。往底层走，手写 CUTLASS 或 Ascend C 能榨干硬件峰值，但光算 Shared Memory 防 Bank Conflict 的 Swizzle 排布、配片上寄存器分片、填异步流水线同步信号就能写出上千行模板代码，模型架构一改就得推倒重来。往高层走，Triton 把片上内存和同步全藏进黑盒编译器，写普通融合算子很省事，一旦碰上 Hopper 的 WGMMA / TMA、DeepSeek MLA 那种非对称维度切块，或者昇腾 NPU 的 Cube 与 Vector 物理分离架构，黑盒编译器接不住，开发者想伸手微调又找不到入口。

TileLang 占的正是这两端中间的空位。它把“数据在哪一级片上内存之间搬运”交给开发者用显式 Tile 语法说清楚，把“具体怎么编排线程映射、怎么消 Bank Conflict、怎么插异步屏障”交给基于 Apache TVM TIR 的编译器自动推演。它的“一套写法通吃”并不等于同一份代码一字不改就能在两类芯片上跑出满血性能，而是统一了 Tile 级抽象、前端语法与编译底座，把芯片真正不同的硬件机制留到可下潜的专家层去表达。

## 为什么有了 CUDA、Ascend C 和 Triton，还要再造一个 TileLang

先看算子开发语言过去十年走过的两条路线。

第一条是**贴近硅片的原生 C++ 路线**，代表是 NVIDIA 的 CUDA C++ / CUTLASS（CuTe）和华为昇腾的 Ascend C。它们的优点是零抽象损耗，芯片说明书上有的每条硬件指令都能直接调出来；代价是工程复杂度爆炸。写一个能跑满 H100 的 FlashAttention 或 DeepSeek MLA，开发者必须手工设计每个分块在 Shared Memory 里的 Swizzle 交错公式防止 32-Bank 冲突，手工管理 Producer Warp 与 Consumer Warp 之间的 `mbarrier` 环形队列，还要把寄存器分片精准对齐到 `wgmma.mma_async` 的矩阵指令格式。换到昇腾 NPU 上，又得重写一套完全不同的 `TPipe`、`TQue`、Cube `L1 / L0A / L0B / L0C` 与 Vector `UB` 搬运同步逻辑。维护成本高到只有极少数专职算子团队啃得动。

第二条是**把片上内存完全黑盒化的块级 DSL 路线**，代表是 OpenAI 的 **Triton**。在 Triton 里，开发者看不到 Shared Memory，也看不到寄存器分片，只管写 `tl.load`、`tl.dot` 和 `tl.store`，编译器全权决定数据怎么驻留片上、怎么切流水、怎么排布布局。在 Ampere（A100）时代，这套黑盒抽象非常好用，几十行 Python 就能写出跑得很快的融合核。

到了新一代硬件和新一代大模型架构，纯黑盒抽象撞上了两堵硬墙。

第一堵墙在 **NVIDIA Hopper / Blackwell 侧**。新一代 GPU 引入了 TMA（硬件异步张量搬运引擎）、WGMMA（Warp Group 级异步矩阵指令）和 Warp Specialization（同一个 SM 里的不同 Warp 分别专职搬运和计算）。遇到 DeepSeek MLA 这种 `Q_nope`（512 维）与 `Q_pe`（64 维）非对称拼接的注意力形状，或者细粒度 FP8/FP4 块缩放矩阵乘时，Triton 编译器自动生成的片上缓存分配和流水策略经常出现寄存器溢出或 Shared Memory 浪费，但因为语言层压根没有暴露片上内存和布局接口，开发者无从下手干预。

第二堵墙在 **昇腾 NPU 侧**。昇腾不是 NVIDIA 那种所有线程共用一套 SM 寄存器和 Shared Memory 的 SIMT 架构，而是把矩阵计算单元 **Cube Core（配 L1 / L0A / L0B / L0C）** 和向量计算单元 **Vector Core（配 240 KB Unified Buffer）** 在物理上拆开的异构架构。数据在 GM、L1、L0 和 UB 之间靠专门的 MTE 搬运引擎异步流动，Cube 和 Vector 之间还要靠显式 Workspace 和硬件同步信号衔接。完全隐藏内存层级的黑盒模型硬往昇腾上套，很难自然表达多版本 UB 流水线和 CV 核间拆分。

TileLang（由北京大学、微软研究院与 TileAI 团队发起）的破局思路很直接，**别把片上内存藏起来，而是把“分块数据流”和“底层调度细节”拆开**。开发者用显式、可读的 Python 语法声明数据块在全局内存、片上缓存和寄存器分片之间的流动，其余繁琐的线程绑定、防 Bank Conflict 布局、异步屏障插入全部交给编译器推导；如果碰到极限优化场景，还能逐级下潜，手动加布局注解甚至直接调用硬件向量原语。

```mermaid
flowchart LR
    A["PyTorch Eager / torch.compile<br/>极易上手，控制力最弱<br/>复杂新算子难以榨干片上缓存"]
    B["Triton<br/>块级黑盒抽象，隐藏 SRAM 与寄存器<br/>常规融合高效，异构 NPU 与 WGMMA 难微调"]
    C["TileLang（开发者层 + 专家层）<br/>显式声明片上内存与流水阶段<br/>编译器自动做布局推演与屏障注入<br/>可下潜至 SimdVF / 自定义 Layout"]
    D["CUDA C++ / CUTLASS / Ascend C<br/>贴近硅片极限控制<br/>手写 Swizzle 与同步，代码动辄上千行"]

    A --> B --> C --> D
```

*图 1　四代算子开发工具在“硬件控制力”与“开发成本”之间的位置。TileLang 切中了 Triton 黑盒太死与手写 C++ 太重之间的空白地带。*

## 读懂一段 25 行的 TileLang 矩阵乘法

光讲抽象层次容易发虚，直接看一段最经典的 TileLang 矩阵乘法（\(C = A \times B\)），把每一行对应的硬件动作拆开看，就能摸清它的编程模型。

```python
import tilelang
import tilelang.language as T

@tilelang.jit
def matmul_kernel(M, N, K, block_M=128, block_N=128, block_K=32, dtype="float16", accum_dtype="float"):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])
    return main
```

这 25 行代码里，一共只出现了四个核心原语，却完整描述了现代 AI 芯片最高效的三级存储流水线。

第一个原语是 `T.Kernel(grid_x, grid_y, threads=128)`。它声明启动多少个计算块，每个块里有多少个协作线程。在 GPU 上，`(bx, by)` 对应一个 Thread Block 负责输出矩阵 `C` 里一块 `128 × 128` 的结果；在昇腾 NPU 上，外层则直接按 AI Core / Vector Core 数量启动任务块。

第二个原语是**显式分层内存分配** `T.alloc_shared` 和 `T.alloc_fragment`。注意它和 Triton 的本质区别。`A`、`B`、`C` 住在全局显存（HBM / GM）里，带宽慢但容量大；`A_shared` 和 `B_shared` 明确声明住在片上 SRAM（GPU 的 Shared Memory，或昇腾的 L1 / UB）里，用来承接从 HBM 搬进来的输入小块；`C_local` 明确声明住在计算核心紧贴着的寄存器分片（GPU 的 Tensor Core Register Fragment，或昇腾 Cube 的 `L0C` 累加缓冲）里，用 `float32` 累加防精度溢出。开发者把“谁住哪一层”说得一清二楚，彻底消灭了黑盒编译器猜错存储位置的风险。

第三个原语是 `T.Pipelined(num_k, num_stages=3)`。如果不做流水线，硬件就得傻傻地“先搬第 0 块数据 → 等搬完 → 算第 0 块 → 再搬第 1 块”，计算单元和搬运单元轮流干等。加上 `num_stages=3` 之后，编译器会自动把 `A_shared` 和 `B_shared` 扩成 3 份片上环形缓冲：当计算核心正在算第 `ko` 块矩阵乘时，异步搬运引擎已经在后台把第 `ko + 1`、`ko + 2` 块的数据从 HBM 往片上拉，把访存延迟藏进计算时间里。

第四个原语是块级声明式操作 `T.copy` 和 `T.gemm`。代码里一行 `threadIdx.x` 偏移计算都没有，也没有手写 `mma.sync` 或 `cp.async`。你只声明“把 `A` 的这一块拷进 `A_shared`”、“拿 `A_shared` 和 `B_shared` 做矩阵乘累加进 `C_local`”，至于 128 个线程每人负责哪几个字节、怎么打散地址避开 Bank Conflict、怎么塞进硬件矩阵指令，全部交由编译器生成。

```mermaid
flowchart LR
    subgraph HBM["全局显存 HBM / GM"]
        GA["矩阵 A [M, K]"]
        GB["矩阵 B [K, N]"]
        GC["输出 C [M, N]"]
    end

    subgraph SRAM["片上 SRAM：Shared Memory / L1 / UB"]
        RING["T.Pipelined num_stages=3<br/>三份环形缓冲 A_shared 与 B_shared<br/>后台异步预取第 ko+1, ko+2 块"]
    end

    subgraph REG["核心寄存器 / L0C 累加器"]
        FR["C_local = T.alloc_fragment<br/>FP32 累加第 ko 块 T.gemm"]
    end

    GA -->|"T.copy 异步搬运"| RING
    GB -->|"T.copy 异步搬运"| RING
    RING -->|"T.gemm 喂入矩阵单元"| FR
    FR -->|"循环结束 T.copy 写回"| GC
```

*图 2　25 行 TileLang GEMM 对应的三级存储数据流。开发者显式指定数据落点与流水级数，线程索引、Swizzle 布局与异步同步由编译器接管。*

## 编译器在背后干了哪三件脏活

很多人第一次看上面的 25 行代码都会起疑，写得这么简短，性能怎么可能追平上千行的手写 CUTLASS 或 Ascend C？秘密全在 TileLang 基于 **Apache TVM TIR（Tensor Intermediate Representation）** 构建的编译管线里。

### 自动布局推演（Layout Inference）

在现代加速器上，决定一个算子能跑出 30% 算力还是 90% 算力的，往往不是公式本身，而是**片上内存布局（Memory Layout）**和**线程到数据的映射（Thread-Data Fragment Layout）**。

举个具体例子。NVIDIA GPU 的 Shared Memory 被切成 32 个独立的存储体（Bank），每个 Bank 宽 4 字节。如果一个 Warp 里的 32 个线程按列读取一块 `128 × 32` 的矩阵，所有线程的地址可能恰好落在同一个 Bank 上，触发 32 路 Bank Conflict，片上读写带宽瞬间暴跌 32 倍；而且 Tensor Core 的 `wgmma` 指令对输入块在 Shared Memory 里的排列有严格的 **Swizzle（异或交错）** 要求。昇腾 Cube 核同样要求矩阵块按特定分形格式（如 `zZ` / `nZ`）放进 L0A / L0B。

在 CUTLASS / CuTe 里，这些布局代数全靠人脑手算；而在 TileLang 里，编译器会把整个 kernel 建造成一张**块级数据流图（Tile Dataflow Graph）**，然后跑一遍自顶向下的 **Layout Inference**：

1. 先锁定**硬约束锚点**。像 `T.gemm` 这种调用硬件矩阵指令的算子，输入和输出的物理布局是由芯片指令集焊死的，编译器首先把这些刚性布局钉在 `A_shared`、`B_shared` 和 `C_local` 上。
2. 再沿数据流向上下游**传播推导**。`T.copy` 会根据目标 `A_shared` 需要的 Swizzle 格式自动生成向量化搬运或 TMA 描述符；跟在 `T.gemm` 后面的逐元素激活（如 `T.Parallel` 里的 ReLU / Softmax / Scale 乘法）会自动顺应 `C_local` 的寄存器分片布局，做到零额外转置、零寄存器溢出。
3. 保留专家逃生口。如果某类极端算子需要非默认排布，开发者可以调用 `T.annotate_layout` 手动钉死某块缓冲区的 Swizzle 或分形格式，编译器再围绕这份人工指定继续推演其余部分。

### 软件流水与异步屏障自动注入

有了 `T.Pipelined(..., num_stages=3)` 之后，编译器会自动完成三重改写。它先把单份片上缓冲区按 `num_stages` 扩展为多版本循环槽位（在昇腾 UB 场景下也支持显式配合 `T.annotate_buffer_versions` 精确控制多版本数）；接着把循环拆成序言（Prologue，先填满前两级缓冲）、稳态主循环（Mainloop，一边算第 \(k\) 级一边搬第 \(k+2\) 级）和尾声（Epilogue，排空剩余块）；最后针对目标硬件自动插入异步搬运指令和细粒度同步屏障，在 NVIDIA Hopper 上落地为 `TMA` + `wgmma.mma_async` + `mbarrier`，在昇腾 NPU 上落地为 `MTE` 搬运指令配合 `SET_FLAG` / `WAIT_FLAG` 事件同步。

### 同一套 TVM TIR，切出不同的后端代码生成

TileLang 之所以能跨 NVIDIA GPU、AMD GPU 和华为昇腾 NPU，核心架构支撑在于**前后端彻底解耦**。Python 写的 `@T.prim_func` 先被解析成统一的 TileLang 前端 AST，降级为 Apache TVM 的 **TIR 中间表示**；布局推演、缓冲区版本管理、循环流水化、内存复用这些核心优化都在 TIR 层完成；直到最后一步代码生成（Codegen），才按 `target` 分叉成不同硬件的底层源程序与编译链：

- NVIDIA GPU 后端生成带 TMA / WGMMA / Swizzle 指针运算的 CUDA C++ 或 PTX，交给 `nvcc` / NVRTC 编译为 `.cubin` 动态加载。
- AMD GPU 后端生成适配 CDNA 矩阵指令（MFMA）的 HIP 代码，交给 `hipcc` 编译。
- 华为昇腾 NPU 后端（TileLang-Ascend）把 TIR 降级为 **Ascend C** 或 **AscendNPU IR**，注入 Cube / Vector 核划分、L1/L0/UB 存储作用域以及 MTE 同步原语，再调用华为毕昇编译器（`bisheng`）和 `ld.lld` 链接成 `.aibin` 设备二进制，由 `torch_npu` 或 Cython 启动器直接调起，并缓存到本地磁盘（如 `~/.tilelang/cache`）。

```mermaid
flowchart TD
    PY["Python 前端 DSL<br/>@T.prim_func / T.Kernel / T.alloc_shared / T.Pipelined"]
    TIR["统一中间表示：Apache TVM TIR<br/>块级数据流图（Tile Dataflow Graph）"]
    PASS["核心编译优化 Pass<br/>Layout Inference 自动布局推演<br/>Buffer Versioning 多级环形缓冲<br/>Software Pipelining 异步流水与同步注入"]

    PY --> TIR --> PASS

    PASS --> NV["NVIDIA GPU 后端<br/>生成 CUDA C++ / PTX<br/>nvcc / NVRTC 编译<br/>映射至 TMA + WGMMA + mbarrier"]
    PASS --> AMD["AMD GPU 后端<br/>生成 HIP 代码<br/>hipcc 编译<br/>映射至 MFMA 矩阵单元"]
    PASS --> ASC["华为昇腾 NPU 后端<br/>生成 Ascend C / AscendNPU IR<br/>bisheng + ld.lld 编译为 .aibin<br/>映射至 Cube L1/L0 + Vector UB + MTE"]
```

*图 3　TileLang 基于 TVM TIR 的跨平台编译管线。前端语言与中端优化复用同一套基建，代码生成按芯片后端分叉。*

## 同一个 Tile 模型，落到 NVIDIA GPU 和昇腾 NPU 上怎么映射

搞清楚编译管线之后，再往硬件深处走一步。NVIDIA GPU 和昇腾 NPU 的微架构长得并不一样，TileLang 的概念在这两块硅片上分别对应什么物理部件？把这张映射表拉齐，你以后看 `cuda/` 和 `asc/` 两套代码就不会串台。

| TileLang 抽象概念 | NVIDIA GPU（Hopper / Blackwell）物理映射 | 昇腾 NPU（Ascend 910C / 950DT）物理映射 |
| :--- | :--- | :--- |
| 计算网格 `T.Kernel` | Grid of Thread Blocks，调度到各个 SM 上 | 按设备实际 AIC / AIV 核心数启动，常用 `T.Persistent` 静态分块 |
| 全局输入输出 `T.Tensor` | HBM 全局显存（Global Memory） | HBM 全局显存（Global Memory，简称 GM） |
| 片上共享缓冲 `T.alloc_shared` | SM 内的 Shared Memory（SRAM，如 H100 单 SM 最高 228 KB） | 依核类型映射：Cube 侧对应 `L1`（`T.alloc_L1`），Vector 侧对应 `UB`（240 KB，亦可写 `T.alloc_ub`） |
| 核心累加分片 `T.alloc_fragment` | SM 寄存器文件（Register File，供 Tensor Core 直接消费） | Cube 侧对应 `L0C`（`T.alloc_L0C`），Vector 侧对应向量寄存器文件 |
| 异步块搬运 `T.copy` | `cp.async` 或硬件 `TMA` 异步张量引擎 | `MTE2`（GM→L1/UB）、`MTE1`（L1→L0A/L0B）、`MTE3`（UB→GM） |
| 矩阵乘原语 `T.gemm` | Tensor Core（Ampere `mma` / Hopper `wgmma` / Blackwell `tcgen05`） | Cube Core 矩阵指令（`MMAD`） |
| 核内并行计算 | SIMT Warp 线程模型（`T.Parallel` 自动绑定线程） | 异构拆分：Cube 跑矩阵，Vector 在 950DT 上切分为 `T.SimdVF()`（64 路 SIMD）与 `T.SimtVF()` |
| 流水同步机制 | `__syncthreads` / `mbarrier` 异步到达等待 | 硬件流水同步 `SET_FLAG` / `WAIT_FLAG` 与 CV 核间同步 |

这张表背后藏着两类芯片最核心的架构差异。

在 **NVIDIA GPU** 上，一个 SM 里所有 Warp 共享同一片 Shared Memory 和同一个寄存器文件，Tensor Core 指令和标量/向量 ALU 指令交错跑在同一个 SM 内部。做 FlashAttention 时，Warp 算完 \(Q \cdot K^{\top}\) 留在寄存器里，顺手就能在原地做 Softmax，再直接喂给下一个矩阵乘，不需要把中间结果倒腾到别的物理核心去。

在 **昇腾 NPU** 上，矩阵算力（Cube Core）和向量算力（Vector Core）是**物理分离的两个核心**，各有各的片上内存池，Cube 守着 `L1 / L0A / L0B / L0C`，Vector 守着 240 KB 的 `UB`。Cube 算完矩阵乘不能直接让 Vector 伸手去读它的 `L0C`，必须经过片上搬运或中间 Workspace 交接，并打上明确的硬件同步旗标。同时，像昇腾 950DT 的 Vector Core 还同时提供了两种执行模式，规则连续的向量算术（量化、Softmax、前缀和、Bitmask）塞进 `T.SimdVF()`，直接驱动 64 路（256 字节宽）SIMD 向量寄存器，吞吐极高；不规则的间接寻址、动态 scatter 和二分定位则放进 `T.SimtVF(threads=...)`，换取灵活的线程级分支能力。

```mermaid
flowchart LR
    subgraph GPU["NVIDIA GPU（统一 SM 架构）"]
        direction TB
        G_HBM["Global Memory (HBM)"]
        G_TMA["TMA / cp.async 异步搬运"]
        G_SMEM["Shared Memory<br/>自动 Swizzle 防 32-Bank 冲突"]
        G_REG["Register File + Tensor Core<br/>同一 SM 内完成 WGMMA 与 Softmax"]
        G_HBM --> G_TMA --> G_SMEM --> G_REG
    end

    subgraph NPU["华为昇腾 NPU（Cube + Vector 异构分离）"]
        direction TB
        N_GM["Global Memory (GM)"]
        N_CUBE["Cube Core<br/>MTE2/MTE1 -> L1 -> L0A/L0B -> MMAD -> L0C"]
        N_SYNC["Workspace 与 SET_FLAG / WAIT_FLAG 同步"]
        N_VEC["Vector Core<br/>MTE2 -> 多版本 UB (240 KB)<br/>T.SimdVF (64路SIMD) + T.SimtVF (不规则访存)"]
        N_GM --> N_CUBE
        N_GM --> N_VEC
        N_CUBE <--> N_SYNC <--> N_VEC
    end
```

*图 4　NVIDIA GPU 统一 SM 与昇腾 NPU Cube/Vector 分离架构的硬件映射差异。TileLang 把两者的显式片上存储抽象统一进了同一套语言骨架里。*

## 什么能一套写法共享，什么必须按芯片拆开

读到这里，必须把标题里“一套写法通吃”的真实含义说死，绝不含糊其辞。

如果有人告诉你“写一份 50 行的 TileLang 代码，一行不改扔到 H100 和昇腾 950DT 上，两边都能跑出 95% 硬件峰值”，那是违背硅片物理规律的吹牛。真正跑在大规模线上推理集群里的工程现实（直接以 `deepseek-ai/DeepInfer` 的 `tilelang_ops/cuda/` 与 `tilelang_ops/asc/` 以及 `sgl-kernel-npu #1134` 为证），是**三层共享、四处分离**。

先看真正共享的三层。

第一，**思维模型与语言语法完全统一**。写算子的工程师在 GPU 和 NPU 之间切换时，不再需要从一套 CUDA 模板元编程脑回路硬切到另一套 Ascend C `TQue/TPipe` C++ 宏语法。两边都是 Python `@T.prim_func`，都是 `T.Kernel` + 片上缓冲显式分配 + `T.Pipelined` 流水线。

第二，**编译基础设施与中端优化统一**。前端解析、TVM TIR、内存作用域规划、流水线展开、缓存管理走同一套工具链，不再维护两套互不兼容的算子编译器。

第三，**上层 Python 算子契约与标准块级算子写法统一**。像标准分块 GEMM、常规逐元素融合或开发者模式（Developer Mode）下的注意力骨架，用 `T.alloc_shared` + `T.copy` + `T.gemm` + `T.Pipelined` 写完，切换 `target` 就能分别编译到不同后端；而在 DeepInfer 这种生产引擎里，上层模型代码只调用统一的 Python 分发接口，靠 `PLATFORM.tilelang_ops_backend` 在 `cuda` 和 `asc` 之间无缝切换。

再看生产级性能必须按芯片拆开的四处。

第一，**Vendor 底层库与 TileLang 的职责分工**。DeepInfer 在昇腾 950DT 上并没有拿 TileLang 重写一切。把 Cube 矩阵算力和超节点通信吃干抹净的重型固定算子（`DeepGEMM-Ascend`、`FlashMLA`、`DeepEP-Ascend`、`DeepSelect` 和 `cann_shmem` UDMA）全部留在 Vendor 底层库；而跟着模型架构和调度策略天天变的 **33 个非 GEMM Vector 算子模块**（FP4/FP8 KV 量化、YOCO 滑窗索引、ZOS 设备端长度修补、结构化输出 bitmask、批不变采样、EPLB 图内统计），全部收口到 `tilelang_ops/asc/` 用 TileLang-Ascend 编写。原因很简单，手写 33 个 Ascend C 算子维护不起，拼几十个 PyTorch 小算子又会在 aarch64 主机上拉出几毫秒发射空泡还破坏 ACLGraph，TileLang 正好把这块最痛的长尾胶水吃干抹净。

```mermaid
flowchart LR
    DISP["统一 Python 模型层分发<br/>PLATFORM.tilelang_ops_backend"]

    subgraph VENDOR["留在 Vendor 底层库（极重固定热点）"]
        V1["DeepGEMM-Ascend / FlashMLA<br/>榨干 Cube 峰值算力"]
        V2["DeepEP-Ascend / cann_shmem UDMA<br/>榨干超节点跨卡通信带宽"]
    end

    subgraph TL["全部交给 TileLang（33 个快速演进的 Vector 核）"]
        T1["FP4 / FP8 KV 量化与反量化"]
        T2["YOCO 滑窗索引与 StateCache"]
        T3["ZOS 异步调度修补与 MTP 准备"]
        T4["结构化输出 Bitmask 与无状态批不变采样"]
        T5["动态 EPLB 图内专家计数与规划"]
    end

    DISP --> VENDOR
    DISP --> TL
```

*图 5　DeepInfer 在 Ascend 950DT 上的真实生产边界。把重型矩阵和跨卡通信留在 Vendor 库，把 33 个变化最快的非 GEMM 算子统一收进 TileLang。*

第二，**片上内存对齐与流水骨架按硬件定制**。在 GPU 上，开发者重点关心 Shared Memory 128 字节 Swizzle 和 Warp 占用率；而在昇腾 950DT 的 33 个生产 TileLang 核里，形成了一套高度一致的 NPU 骨架。外层固定按设备实际 Vector Core 数量起 `T.Kernel`，配合 `T.Persistent` 静态瓜分全部任务块，避免为动态 batch 反复改 grid；片上 UB 严格按 **32 字节**（8 个 `int32/float32`）行宽对齐，并用 `T.annotate_buffer_versions` 配合 `T.Pipelined` 开 3 到 8 级软件流水掩盖 GM 延迟；核内按访问规律性明确切分 `T.SimdVF()`（64 路 SIMD）和 `T.SimtVF()`（不规则访存）。

```mermaid
flowchart LR
    K["外层启动：T.Kernel(num_vec_cores)<br/>绑定设备实际 Vector Core 数"]
    P["任务分配：T.Persistent<br/>静态循环瓜分动态 Batch 任务块"]
    UB["片上流水：T.alloc_shared + T.annotate_buffer_versions<br/>32 字节行对齐，开 3 到 8 级 UB 流水隐藏 GM 延迟"]
    SIMD["规则连续计算：T.SimdVF()<br/>64 路 256B 向量寄存器<br/>量化 / Softmax / Bitmask / 前缀和"]
    SIMT["不规则访存：T.SimtVF(threads=...)<br/>间接寻址 / 动态 Scatter / 槽位定位<br/>需扣减可用 UB 预算"]

    K --> P --> UB
    UB --> SIMD
    UB --> SIMT
```

*图 6　DeepInfer Ascend 950DT 上 33 个生产 TileLang Vector 算子的通用硬件映射骨架。*

第三，**芯片级数据打包与指令技巧不可强行拉齐**。例如同样是 MXFP8 / FP4 的 UE8M0 块缩放系数，CUDA 侧按 `torch.int32` 每 4 个打一包，Ascend 950DT 上按 `torch.int16` 每 2 个打一包；再比如 950DT 的 `kv_quant.py` 为了省掉慢速浮点除法 `vdiv`，在 `T.SimdVF()` 里用 1 个向量寄存器建了 8 项 E4M3 精确倒数表（靠 `vselr` 零除法算 `1 / sf`），又用 5 行指令把 FP32 低 16 位压成 1 位粘滞位塞进 BF16 尾部，根治了 `FP32 → BF16 → FP4` 的二次舍入误差。这些贴着芯片指令集压榨出来的极限优化，放到 `tilelang_ops/asc/` 里写比写裸 Ascend C 快几倍，但绝不可能硬塞进一份通用代码里和 CUDA 混在一起。

第四，**运行时启动器与主机直访路径差异**。在 DeepInfer 的 33 个昇腾核里，有 5 个核（如 `structure_output`、`sampler`、`prepare_verification_input`）需要直接跨总线读锁页 CPU 内存，它们在 TileLang 装饰器里显式指定了 `execution_backend="cython"`，绕过 PyTorch 层设备类型拦截、把 `MappedHostMemoryTensor` 的指针直接透传给设备核。这种系统级胶水，也必须按平台特征分别配置。

## PyTorch、Triton、TileLang、CUDA C++ / Ascend C 怎么选

团队里新来一个算子需求，到底该停在 PyTorch、上 Triton、切 TileLang，还是咬牙写原生 C++？把四类工具的适用边界放进一张对照表和一棵决策树，选型标准非常明确：

| 对比维度 | PyTorch + `torch.compile` | Triton | TileLang | CUDA C++ / CUTLASS / Ascend C |
| :--- | :--- | :--- | :--- | :--- |
| 编程抽象粒度 | 张量级（全图自动融合） | 块级（隐藏片上内存与寄存器） | 块级 + 显式三级内存层级 | 线程 / 指令级（手管全部细节） |
| 片上 SRAM / UB 可见性 | 不可见 | 隐藏（编译器全权托管） | 显式可见（`alloc_shared` / `alloc_L1` / `alloc_ub`） | 完全可见（手写地址与偏移） |
| 布局与流水自动化 | 全自动 | 全自动（难手动干预） | 自动推演为主，支持专家注解接管 | 几乎全手工编写 |
| Hopper WGMMA / 昇腾异构适配 | 依赖底层后端覆盖 | 常规算子好，新硬件深水区受限 | 原生面向 WGMMA/TMA 与 Cube/Vector | 零限制，第一时间支持最新指令 |
| 实现 FlashAttention / MLA 代码量 | 无法直接表达定制分块 | 约 100–200 行（极限调优难） | 约 60–100 行（兼顾性能与可读性） | 常超过 1,000–3,000 行 |
| 最佳生产落点 | 简单逐元素算子、原型验证 | 常规 GPU 融合核、中小团队提效 | 前沿注意力变体、FP4 量化、批不变采样、跨 GPU/NPU 胶水核 | 极致峰值 GEMM、跨机集合通信、芯片厂商基础库 |

```mermaid
flowchart TD
    Q1{"算子属于标准逐元素<br/>或常见融合组合吗？"}
    Q1 -->|"是"| A1["先用 torch.compile 或 Triton<br/>开发最快，无需操心片上内存"]
    Q1 -->|"否"| Q2{"属于芯片级极限热点<br/>（主力 GEMM / 超节点集合通信）吗？"}
    Q2 -->|"是"| A2["优先直接调用 Vendor 底层库<br/>如 cuBLAS / DeepGEMM / FlashMLA / DeepEP"]
    Q2 -->|"否"| Q3{"需要细粒度控制片上缓存、新硬件特性<br/>或同时维护 NVIDIA GPU 与昇腾 NPU？"}
    Q3 -->|"是"| A3["首选 TileLang<br/>显式控片上流水，一套 DSL 覆盖双平台长尾算子"]
    Q3 -->|"否"| A4["纯单平台常规自定义算子<br/>Triton 与 TileLang 均可，按团队栈选择"]
```

*图 7　大模型推理团队的算子工具选型路径。不要用一把锤子敲所有钉子，把 TileLang 用在变化快、要控片上内存、又跨 GPU/NPU 的核心战场。*

## 踩坑前先记下的四条实战经验

如果准备把 TileLang 引进自己的推理框架（像 `sgl-kernel-npu #1134` 把 TileLang-Ascend `arch35` 后端接入 SGLang 那样），下面四个一线踩出来的坑提前防住能省掉大量排障时间。

第一，**在昇腾主机上必须显式钉死编译目标，防 `transfer_to_npu` 劫持探测**。很多昇腾推理项目会引入 `torch_npu.contrib.transfer_to_npu`，把代码里的 `torch.cuda.*` 自动重定向到 `torch.npu.*`。这会带来一个隐蔽的副作用，纯 NPU 机器上 `torch.cuda.is_available()` 也会返回 `True`。如果 TileLang 核没有显式指定 `target`，自动探测逻辑会误以为自己在 NVIDIA 卡上，直接把它往 CUDA 后端编译报错。DeepInfer 在初始化阶段显式注入 `TILELANG_DEFAULT_TARGET="ascend"` 才彻底掐断这个问题。

第二，**昇腾端首次 JIT 冷编译极慢，上线前必须打进预编译缓存**。在 NVIDIA GPU 上编译一套几十个 TileLang 核通常只要几分钟，但在昇腾端走完整的 TIR 降级 + Ascend C + 毕昇编译链，首次冷启动编译全套 33 个生产核会超过 **20 分钟**（DeepInfer 专门把 Ascend 回归超时设到 60 分钟，NVIDIA 只设 10 分钟）。生产环境绝不能等容器拉起来接流量时现场 JIT，必须走 AOT 预编译，或者在构建镜像阶段提前预热并打包 `~/.tilelang/cache`。

第三，**拉高流水级数前先算清片上 SRAM / UB 与栈预算**。片上内存不是无限大的。在 GPU 上把 `num_stages` 或 `block_M × block_K` 堆得太大，Shared Memory 会立刻超限或把单 SM 常驻 Block 数压死，反而掉性能；在昇腾 950DT 上，每个 Vector Core 的 UB 总量只有 240 KB，而且只要核里开了 `T.SimtVF`，运行时就会扣掉一部分可用 UB。DeepInfer 的 `fused_sample.py` 和 `store_kv_cache.py` 都会在 JIT 期调用 `get_max_ub_per_vector_core(use_simt=...)` 反算安全流水级数，FP4/e4m3 量化核还显式把并行行数压在 `rows_per_step=2`（拉到 4 行会直接撑爆 VF 栈）。

第四，**写完自定义矢量核要警惕编译器多余 Pass 的负作用**。当开发者在专家模式下已经手工用 64 路 `T.SimdVF()` 原语和多版本 UB 把向量化与同步全管起来时，编译器自带的通用自动向量化和保守数据竞争检查反而会插入冗余指令或破坏紧凑调度。这也是 DeepInfer 绝大多数 950DT TileLang 核都会显式打开 `TIR_DISABLE_VECTORIZE: True` 和 `TL_DISABLE_DATA_RACE_CHECK: True` 的原因，前提是开发者自己对每条多版本缓冲区的读写顺序负全责。

## 站内延伸阅读

- 想先补齐算子融合为什么省带宽与发射开销、以及 Eager / `torch.compile` / Triton 的基础对照，看 [算子融合与手写 Kernel 入门：从 PyTorch Eager 到 torch.compile、Triton 与 Ascend C](operator-fusion-and-custom-kernel-primer.md)。
- 想把 SM、Warp、Tensor Core、Shared Memory Bank Conflict、TMA 和昇腾 Cube/Vector 硬件底座彻底吃透，看 [NVIDIA GPU 架构完全入门：SM、Warp、Tensor Core、HBM/SRAM 与 NVLink 到底怎么协同工作？](nvidia-gpu-architecture-primer.md)。
- 想学会判断一个算子到底卡在显存带宽还是峰值算力，再决定值不值得重写，看 [Roofline 模型与算术强度入门：一张图算清你的算子是卡算力还是卡显存带宽](roofline-and-arithmetic-intensity-primer.md)。
- 想直接看 33 个真实生产级 TileLang-Ascend 算子源码（含免除法 8 项寄存器 LUT、粘滞位 FP4 打包和 16 轮四分搜索批不变采样），看 [DeepInfer 在 Ascend 950DT 上的 33 个 TileLang 算子模块：从免除法 LUT 量化到无状态批不变采样](../performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis.md)。
- 想看 5 个 `execution_backend="cython"` 的 TileLang 核如何与三图共享内存池、ZOS 异步调度咬合，看 [三图共享内存池与 ZOS 异步调度源码剖析](../performance/deepinfer-ascend-950dt-three-graph-zos-source-analysis.md)。

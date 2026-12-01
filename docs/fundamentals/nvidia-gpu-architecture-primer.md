# NVIDIA GPU 架构完全入门：SM、Warp、Tensor Core、HBM/SRAM 与 NVLink 到底怎么协同工作？

做大模型推理优化，不管你看 Roofline、算子融合、FlashAttention 还是 Profiling Trace，绕来绕去总会撞见一连串 GPU 硬件黑话：SM、Warp、Occupancy、Tensor Core、Shared Memory Bank Conflict、TMA、NVLink。

很多新手把这些词拆开背过几遍，却依然拼不出整张卡是怎么干活的。结果看 `nvidia-smi` 显示 `GPU-Util 100%` 就以为算力吃满了，或者写了个带 `if` 分支的 Kernel 却想不明白为什么速度直接腰斩。

其实 NVIDIA GPU 的设计哲学非常统一，所有看似繁杂的部件只服务于一件事：**用极致的并行吞吐，把慢速显存的访问延迟彻底藏起来。**

这篇文章以数据中心最经典的 **NVIDIA H100 SXM5** 为解剖样本（穿插 Blackwell B200 的最新演进），用 7 张图从芯片内部一路讲到多卡互联：

1. GPU 和 CPU 的设计基因到底差在哪，为什么 GPU 不靠大缓存抗延迟。
2. 一张 H100 里 132 个 SM、CUDA Core、Tensor Core、寄存器、SRAM 和 HBM 怎么排布。
3. Grid、Block、Warp 与 SIMT 怎么映射到物理硬件，零开销 Warp 切换怎么隐藏 500 周期的显存延迟。
4. 显存金字塔里的两条铁律（内存合并访问与 Bank Conflict），以及 Hopper / Blackwell 的 TMA、Warp Specialization 与 NVLink。
5. 和我们站里的 [昇腾 Ascend NPU 架构入门](../ascend/ascend-npu-architecture-primer.md) 横向对照，一眼看清两种 AI 芯片的异同。

```mermaid
flowchart LR
    subgraph CPU["CPU：少数精英教授（追求单线程低延迟）"]
        direction TB
        C1["16 - 64 个超强通用核"] --> C2["大面积 L1/L2/L3 缓存<br/>+ 复杂分支预测与乱序执行"]
    end
    subgraph GPU["GPU：超级并行工厂（追求极致总吞吐）"]
        direction TB
        G1["132 个 SM 车间 + 数万轻量线程"] --> G2["精简控制逻辑，硅片全给算力与寄存器<br/>靠零开销切换藏住访存延迟"]
    end
```

## 一、从整卡钻进单核：SM、CUDA Core、Tensor Core 与 HBM 都在哪？

如果把整张 NVIDIA H100 SXM5 看成一座芯片工厂，最外围是 **80 GB HBM3 高带宽显存**（带宽约 **3.35 TB/s**），相当于全厂共享的外部大仓库；往里走一层是 **50 MB L2 Cache**，所有车间共享的二级中转站；真正干活的核心区域，是密密麻麻排开的 **132 个 SM（Streaming Multiprocessor，流多处理器）**。

把放大镜直接怼到 **1 个 SM 内部**，你会看到它的核心家当分成 4 个完全对称的子分区（Sub-partition），一共装着这几样宝贝：

- 4 个 **Warp Scheduler（调度器）**，每个时钟周期负责从一堆排队的小队（Warp）里，各挑一个数据就绪的小队派发一条指令。
- **256 KB 寄存器堆（Register File）**，全芯片最快、零额外延迟的私有桌面，共 65,536 个 32-bit 寄存器，分给当前常驻在这个 SM 上的所有线程私有使用。
- **256 KB 片上 SRAM（Shared Memory + L1 Cache 共用）**，同一车间内线程可以互通有无的高速工作台，延迟只有二三十个时钟周期，聚合片上带宽高达 HBM 的十倍以上。
- 128 个 **FP32 CUDA Core**，负责标量加减乘除、激活函数、索引计算等通用运算。
- 4 个**第四代 Tensor Core**，真正的大模型算力发动机。CUDA Core 一拍只能算 1 个标量乘加，而 Tensor Core 一条指令（如 Hopper 上的 `WGMMA`）就能直接吞下一整块小矩阵乘加，硬生生把 H100 的峰值算力推到了 **989 TFLOPS（BF16）** 和 **1,979 TFLOPS（FP8）**。

```mermaid
flowchart TD
    HBM["HBM3 显存（80 GB | ~3.35 TB/s）<br/>整张卡共享的大仓库"] <--> L2["L2 Cache（50 MB）<br/>所有 SM 共享中转站"]
    L2 <--> SM_ALL["132 个 SM（流多处理器车间）"]
    subgraph SM["放大看单个 SM 内部结构"]
        direction TB
        SCH["4 × Warp Scheduler（指令调度器）"]
        REG["256 KB Register File（线程私有寄存器）"]
        SRAM["256 KB Shared Memory / L1 Cache（块内共享 SRAM）"]
        CORE["128 × CUDA Core（标量） + 4 × Tensor Core（矩阵乘发动机）"]
        SCH --> CORE
        REG <--> CORE
        SRAM <--> REG
    end
    SM_ALL --- SM
```

看到这张图，你就能立刻明白一个常被误解的事实：**大模型里的绝大部分矩阵乘法（GEMM）和 Attention 计算，跑的都是 Tensor Core，而不是 CUDA Core。** 如果某个算子因为形状不对齐或数据类型不对退化回 CUDA Core 去算，峰值算力会瞬间从近千 TFLOPS 跌到几十 TFLOPS，慢出十几倍。

## 二、执行模型：Grid、Block、Warp 与“靠并发藏延迟”

硬件摆好了，软件写出来的 CUDA / Triton Kernel 是怎么派发到这 132 个 SM 上的？

CUDA 定义了一套非常规整的四级软件抽象，每一级都严丝合缝地落在对应的硬件物理单元上：

```mermaid
flowchart LR
    G["Grid（整次 Kernel 启动）"] -->|映射到| HW1["整张 GPU（132 个 SM）"]
    B["Thread Block（线程块）"] -->|绑定到| HW2["单个 SM（共享一块 Shared Memory）"]
    W["Warp（固定 32 条线程）"] -->|由硬件派发| HW3["SM 内的 Warp Scheduler（最小调度单元）"]
    T["Thread（单条线程）"] -->|独占| HW4["私有寄存器 + ALU 通道"]
```

这四级里，最核心、新手也最容易卡壳的概念有两个：**Warp（线程束）** 和 **Occupancy（活跃度）**。

### 2.1 Warp 与 SIMT：32 条线程同生共死的“方阵”

在 NVIDIA GPU 上，线程从来不是一条一条单独调度的，硬件永远把 **32 条连续线程打包成一个 Warp**，采用 **SIMT（单指令多线程）** 模式执行：同一个时钟周期里，这 32 条线程执行完全相同的指令，只是各自处理不同地址的数据。

这就引出了经典的性能杀手，即 **Warp 分化（Warp Divergence）**。假设你在 Kernel 里写了一段 `if (tid < 16) { do_A(); } else { do_B(); }`。因为 32 条线程共用同一条指令流，硬件没法让前 16 条跑 A 的同时让后 16 条跑 B，只能先屏蔽后 16 条、跑完 A，再屏蔽前 16 条、跑完 B。原本并行的两段代码被迫串行，吞吐直接腰斩。所以写 GPU Kernel 时，尽量让判断条件以 32 的倍数对齐（按 Warp 边界分支），避免同一个 Warp 内部“意见不合”。

### 2.2 零开销切换与 Occupancy：GPU 怎么吞掉 500 周期的显存延迟？

从 HBM 读一次数据到 SM，大约需要 **400 到 600 个时钟周期**。换成 CPU，这 500 个周期足够发呆很久，所以 CPU 拼命堆几十 MB 的大缓存和复杂的乱序执行电路。

GPU 的解法截然不同：**我干脆在同一个 SM 里同时养几十个 Warp（比如 48 或 64 个），而且把它们每个人的寄存器状态全部常驻在 256 KB 寄存器堆里。** 当 Warp 0 发出一条 HBM 读取指令卡住等待时，Warp Scheduler 不需要保存上下文到内存，**下一个时钟周期（0 周期切换开销）**直接把执行权切给已经就绪的 Warp 1、Warp 2、Warp 3……等轮了一圈回来，Warp 0 等的那批 HBM 数据刚好到了，无缝接着算。

```mermaid
flowchart LR
    W0A["Warp 0：发 HBM 读请求<br/>进入等待（~500 周期）"] --> W1["0 周期切换 -> Warp 1 执行计算"] --> W2["0 周期切换 -> Warp 2 执行计算"] --> W3["0 周期切换 -> Warp 3 执行计算"] --> W0B["Warp 0 数据到达<br/>无缝切回继续算！"]
```

**Occupancy（活跃度）**衡量的就是“每个 SM 上实际常驻的活跃 Warp 数，占硬件理论最大 Warp 数（如 64 个）的比例”。

这也直接呼应了我们在 [算子融合与手写 Kernel 入门](operator-fusion-and-custom-kernel-primer.md) 里讲过的红线：如果一个融合算子太贪心，每个线程吃掉 128 个寄存器，或者每个 Block 吃掉 160 KB Shared Memory，那一个 SM 里能同时塞下的活跃 Warp 数量就会暴跌。一旦活跃 Warp 少到撑不住那 500 周期的访存等待，计算单元就会被迫停下来干等 HBM，性能反而断崖下滑。

## 三、显存金字塔与访存两条铁律

把 GPU 内部四级存储摆在一张金字塔图里，就能直观感受到为什么所有高性能算子都在拼命把数据留在片上：

```mermaid
flowchart TD
    L0["Level 0：Registers（寄存器）<br/>256 KB / SM | 延迟 ~1 周期 | 线程私有，全片最快"]
    L1["Level 1：Shared Memory / L1 Cache（片上 SRAM）<br/>256 KB / SM | 延迟 ~20-30 周期 | 块内共享，带宽超 30 TB/s"]
    L2["Level 2：L2 Cache<br/>50 MB / 卡 | 延迟 ~200 周期 | 全卡 SM 共享"]
    L3["Level 3：HBM3 Global Memory（主显存）<br/>80 GB / 卡 | 延迟 ~400-600 周期 | 带宽 ~3.35 TB/s"]
    L0 --> L1 --> L2 --> L3
```

要想跑满 3.35 TB/s 的 HBM 带宽和片上几十 TB/s 的 SRAM 带宽，写算子时必须守住两条访存铁律。

第一条是 **HBM 合并访问（Memory Coalescing）**。HBM 每次搬运数据不是按 1 字节零卖，而是按 **32 字节（Sector）或 128 字节缓存行**整箱搬运。如果一个 Warp 里的 32 条线程正好去读连续排在一起的 32 个 FP32 数据（共 128 字节），硬件 1 趟车就全拉回来了；如果 32 条线程按大步长跳着读（比如按列读一个行主序存储的矩阵），1 次读请求会被撕碎成 32 趟独立搬运，每趟车只用上 4 字节、浪费 28 字节，有效带宽瞬间跌成原来的 1/8。

第二条是 **Shared Memory 避开 Bank Conflict（存储体冲突）**。为了撑起极高的片上并发带宽，Shared Memory 在物理上被切成了 **32 个独立的 Bank**（每 4 字节轮询落到下一个 Bank）。理想情况下，一个 Warp 的 32 条线程各自访问不同 Bank，1 个周期同时读完；但如果因为矩阵转置或步长刚好是 32 的倍数，导致 32 条线程全挤在同一个 Bank 门口排队（32-way Bank Conflict），这 32 次访问会被硬生生拆成 32 拍串行执行。工程里最经典的解法是在 Shared Memory 里加 1 列 Padding 错开步长，或者用 **Swizzling（地址异或错位排布）**把冲突彻底打散。

## 四、Hopper 与 Blackwell 的三大现代武器：TMA、Warp 分工与 NVLink

理解了传统 SM + Warp 模型，再往前看一步，就能明白为什么像 FlashAttention-3、FlashMLA 和 DeepGEMM 在 Hopper（H100/H800）和 Blackwell（B200/GB200）上比老架构快出一大截。

第一个武器是 **TMA（Tensor Memory Accelerator，张量内存加速器）**。在老一代 Ampere（A100）上，要把 HBM 里的二维分块（Tile）搬进 Shared Memory，必须让 SM 里的线程亲自算每个元素的地址、做越界判断再发起拷贝，既占寄存器又耗指令。Hopper 新增了硬件级 TMA 引擎：只需要**单个线程发一条异步指令**，TMA 就会在后台自动把整块多维张量从 HBM 搬进 Shared Memory，顺带帮你做好越界补零和 Swizzling 防冲突，把线程彻底解放出来。

第二个武器是 **Warp Specialization（Warp 专职分工）**。有了 TMA 之后，同一个 Thread Block 里不再让所有 Warp 既搬砖又砌墙，而是直接角色分工：专门留 1 到 2 个 **Producer Warp** 专职调 TMA 往片上运数据，其余 **Consumer Warp** 专职喂 Tensor Core 做 `WGMMA` 矩阵计算。因为两拨人需要的寄存器数量不同，Hopper 甚至允许把 Producer 省下来的寄存器动态让给 Consumer，把搬运和计算重叠推到极致。

第三个武器是决定多卡推理上限的 **NVLink 与 NVSwitch**。单靠主板上的 PCIe Gen5，每张卡的双向带宽只有约 128 GB/s；而通过 **NVLink + NVSwitch** 组成机内全互联交换网络，H100 单卡双向互联带宽飙到 **900 GB/s**，到了 Blackwell NVLink 5.0 更是达到 **1,800 GB/s**，GB200 NVL72 甚至把 72 颗 GPU 全部拉进同一个超大规模 NVLink 域内。

```mermaid
flowchart LR
    subgraph Node1["单机 / 超节点内部（NVSwitch 全互联）"]
        direction TB
        G0["GPU 0"] <-->|"NVLink 900 - 1800 GB/s"| SW["NVSwitch 交换芯片<br/>支持 NVLS 在网归约"]
        G1["GPU 1"] <-->|"NVLink 900 - 1800 GB/s"| SW
        G7["GPU 2..7"] <-->|"NVLink 900 - 1800 GB/s"| SW
    end
    subgraph Cross["跨机网络（InfiniBand / RoCE）"]
        direction TB
        NIC["每卡对应 1 张 400G/800G 网卡<br/>单向 ~50 - 100 GB/s"]
    end
    Node1 <-->|"机间带宽比机内低约一个数量级"| Cross
```

再配合交换机芯片内置的 **NVLS（NVLink Sharp 在网归约）**，多卡做 TP `AllReduce` 时数据发给 NVSwitch 当场求和播回，延迟和流量大幅下降。这也解释了我们在 [大模型集合通信完全入门](../distributed/collective-communication-primer.md) 里反复强调的部署铁律：**高频同步的 TP 并行尽量锁在 NVLink 域内，跨机 IB/RoCE 优先留给 PP、DP 或可掩盖的 MoE EP。**

## 五、横向一眼对照：NVIDIA GPU 与昇腾 Ascend NPU 差在哪？

如果你同时在读或适配 CUDA 和昇腾 CANN 两条生态，把 [昇腾 Ascend NPU 架构入门](../ascend/ascend-npu-architecture-primer.md) 和本文并排放在一起，会发现两者的底层思路其实非常有意思，就像“全自动流水工厂”与“显式节拍精密车间”的区别：

```mermaid
flowchart LR
    subgraph NV["NVIDIA GPU（SIMT + 硬件隐式调度）"]
        direction TB
        N1["SM 内含 CUDA + Tensor Core"] --> N2["硬件自动 Warp 切换藏延迟"] --> N3["Shared Memory + L1/L2 缓存体系"]
    end
    subgraph HW["华为昇腾 NPU（达芬奇显式流水线）"]
        direction TB
        H1["AIC（Cube 矩阵核）与 AIV（Vector 向量核）物理分离"] --> H2["软件显式编排 MTE2/MTE3 + Ping-Pong 双缓冲"] --> H3["软件直管片上 L1 / L0 / UB（无传统自动数据缓存）"]
    end
```

用一张 6 行对照表，方便平时跨平台看源码或排障时随手查：

| 对比维度 | NVIDIA GPU（以 H100 为例） | 华为昇腾 NPU（以 Ascend 910C 为例） |
| :--- | :--- | :--- |
| **基本计算单元** | SM（流多处理器），内部集成标量与矩阵单元 | AI Core（达芬奇架构），AIC（矩阵）与 AIV（向量）分离部署 |
| **矩阵与向量分工** | Tensor Core 与 CUDA Core 在同一 SM 内协同 | Cube 单元专攻 16×16 矩阵块，Vector 单元专攻逐元素/归约 |
| **片上高速存储** | 寄存器 + Shared Memory / L1 + L2 缓存层级 | 显式软件管理的 L1 / L0A / L0B / L0C（Cube）与 UB（Vector） |
| **延迟掩盖机制** | 硬件依靠高 Occupancy + 0 周期 Warp 切换自动掩盖 | 软件依靠显式三级流水（`CopyIn/Compute/CopyOut`）+ 双缓冲掩盖 |
| **机内高速互联** | NVLink + NVSwitch（支持 NVLS 在网归约） | HCCS 全互联 / 超节点高速总线 |
| **原生与高级编程** | CUDA C++ / CUTLASS / Triton | Ascend C / CANN / Triton-Ascend |

## 六、新手最容易踩的 4 个 GPU 认知误区

1. 误以为“看显卡参数只要看 CUDA Core 数量，核心越多大模型推理越快”。在大模型推理里，Prefill 阶段吃的是 **Tensor Core 矩阵算力**（BF16/FP8 TFLOPS），Decode 阶段吃的是 **HBM 显存带宽**（TB/s）。纯 FP32 CUDA Core 数量和推理吞吐几乎不成正比。
2. 误以为“`nvidia-smi` 显示 `GPU-Util 100%`，说明这张卡已经榨干了”。`nvidia-smi` 里的 `GPU-Util` 统计的仅仅是“过去采样周期内，有多少比例的时间**至少有一个 Kernel 在 GPU 上跑**”。哪怕某个写得很烂的算子只用上了 1 个 SM、剩下 131 个 SM 全在空转等 HBM，`GPU-Util` 照样理直气壮地显示 100%。真要判断硬件有没有吃满，必须看 Nsight Compute / Profiling Trace 里的 SM Active、Tensor Core 利用率和 HBM 带宽利用率。
3. 误以为“Shared Memory 越用得多越快，恨不得把所有张量全塞进去”。Shared Memory 和寄存器是所有常驻 Block 瓜分的有限池子。单个 Block 吃得太撑，SM 上能同时驻留的 Block 数量就会被迫降到 1 个，活跃 Warp 不足导致访存延迟藏不住，整体速度反而倒退。
4. 误以为“买 8 张 PCIe 卡拼在一起，跑 TP8 大模型和 SXM NVLink 差不多”。TP8 每层都有两次强制同步的 AllReduce，PCIe 带宽只有 NVLink 的 1/7 到 1/14，而且还要绕 CPU Root Complex。在 PCIe 机器上硬开 TP8，大量时间会白白烧在通信等待上，往往不如缩小 TP（比如 TP2/TP4）或改用量化压进更少卡里跑。

## 七、延伸阅读与实战入口

把 GPU 硬件底座装进脑子后，站里前面几篇性能、算子与分布式入门篇就会瞬间全部串成一条线：

- 想横向对比另一条主流 AI 芯片路线，直接阅读对称篇 [昇腾 Ascend NPU 架构入门：达芬奇核、Cube/Vector 分离、UB/L1 与 HCCS](../ascend/ascend-npu-architecture-primer.md)。
- 把本文的 HBM 带宽和 Tensor Core TFLOPS 代入实战算账，回顾 [Roofline 模型与算术强度入门：一张图算清你的算子是卡算力还是卡显存带宽](roofline-and-arithmetic-intensity-primer.md)。
- 理解为什么尽量把数据留在 256 KB Shared Memory / 寄存器里算完再写回，阅读 [什么是算子融合（Operator Fusion）与手写 Kernel？从 PyTorch Eager 到 torch.compile、Triton 与 Ascend C](operator-fusion-and-custom-kernel-primer.md)。
- 了解当小算子把 CPU 下发队列撑出空泡时怎么救场，阅读 [什么是 CUDA Graph / ACL Graph？为什么 Decode 开图能变快，图档又为什么要手算？](what-is-cuda-graph-and-acl-graph.md)。
- 顺着 NVLink / NVSwitch 与跨机 IB 带宽悬崖，进入多卡通信算法与拓扑实战：[大模型集合通信完全入门：AllReduce、AllGather、ReduceScatter、AllToAll 到底怎么搬数据，Ring 和 Tree 算法差在哪？](../distributed/collective-communication-primer.md)。
- 最后在真实时间线上验证这些硬件瓶颈长什么样：[怎么看懂一张 GPU / NPU Profiling Trace？从时间线里一眼揪出 5 类常见性能瓶颈](how-to-read-gpu-npu-profiling-trace.md)。

# 昇腾 Ascend NPU 推理架构入门：从 CUDA 视角看 AI Core、UB、FRACTAL_NZ、CANN 与 HCCL

如果你平时熟悉 NVIDIA GPU 和 CUDA，第一次打开华为昇腾（Ascend NPU）的大模型推理日志、算子代码或 Profiling 时间线，大概率会有一种“每个字都认识，连起来却不知道在说什么”的感觉。

原本熟悉的 SM、Tensor Core、SRAM、NCCL、NVLink、CUDA Graph 突然不见了，取而代之的是满屏的 **AI Core（AIC / AIV）、Cube / Vector / MTE、UB、AI CPU、FRACTAL_NZ、ACLNN、CANN、HCCL、HCCS、MC2**。

其实，这些概念绝大多数在 GPU 世界里都能找到清晰的物理对应；真正导致昇腾推理调优手法与 GPU 不同的，是几个非常具体的底层架构差异：比如 Cube 与 Vector 的分工协作、需要显式切块（Tiling）的片上缓存、偏爱 `FRACTAL_NZ` 分形布局的矩阵单元，以及容易拖垮时间线的 AI CPU 回退。

这篇文章不预设任何昇腾开发背景，用一张 CUDA/Ascend 全栈对照表和 7 张示意图，带你把昇腾 NPU 的硬件结构、片上存储、软件栈和通信体系一次打通。

## 一张总对照表：从 CUDA 生态映射到昇腾 Ascend 生态

先把最常碰到的两套术语放在同一张表里，建立直觉坐标：

| 层次 | NVIDIA GPU / CUDA 生态 | Huawei Ascend NPU / CANN 生态 | 核心职责 |
|---|---|---|---|
| **核心计算引擎** | SM（含 Tensor Core + CUDA Core） | **AI Core**（含 **Cube** + **Vector** + **Scalar**） | 执行矩阵乘法与向量运算的主力单元 |
| **片上高速缓存** | Shared Memory / SRAM / L1 | **L1 / L0A / L0B / L0C / UB（Unified Buffer）** | 紧贴计算核心的高速片上工作台 |
| **异构计算底座** | CUDA | **CANN**（Compute Architecture for Neural Networks） | 驱动、运行时、图引擎与算子库总称 |
| **PyTorch 适配层** | PyTorch CUDA | **`torch_npu`** | 让 PyTorch 代码通过 `.npu()` 跑到昇腾上 |
| **基础算子库** | cuBLAS / cuDNN | **ACLNN / CANN Ops** | 矩阵乘、Attention、量化等标准高性能算子 |
| **自定义算子语言** | CUDA C++ / Triton | **Ascend C / Triton-Ascend** | 编写自定义融合算子与 Tiling 逻辑 |
| **静态执行图** | CUDA Graph (`torch.cuda.CUDAGraph`) | **ACL Graph (`torch.npu.NPUGraph`)** | 录制并一键重放算子链，消除 CPU 发射空泡 |
| **集合通信库** | NCCL | **HCCL**（Huawei Collective Communication Library） | 多卡 AllReduce / AllGather / AllToAll 通信 |
| **卡间高速互联** | NVLink（机内）/ InfiniBand（跨机） | **HCCS**（机内）/ **RoCE**（跨机） | 多卡多机数据搬运的物理链路 |
| **性能分析工具** | Nsight Systems (`nsys`) | **msprof / Ascend PyTorch Profiler** | 采集并分析设备时间线、空泡与算子耗时 |
| **主流矩阵格式** | 行优先 ND（连续内存为主） | **ND + `FRACTAL_NZ`**（分形块布局） | 匹配矩阵计算单元的高效访存排布 |

把软件栈从上到下串起来，一条用户请求在 SGLang 或 vLLM-Ascend 里进入昇腾 NPU 的完整路径非常清晰：

```mermaid
flowchart TD
    APP["推理引擎层<br/>SGLang / vLLM-Ascend（调度、KV Cache、并行策略）"]
    APP --> TORCH["框架适配层<br/>PyTorch + torch_npu（Tensor 管理、NPUGraph 接口）"]
    TORCH --> LIB["算子与通信库层<br/>ACLNN 算子库 · Ascend C 自定义算子 · HCCL / MC2"]
    LIB --> RT["CANN 运行时与驱动层<br/>任务调度、Stream 管理、内存池与设备驱动"]
    RT --> HW["Ascend NPU 硬件层<br/>AI Core (AIC / AIV) · AI CPU · HBM · HCCS / RoCE"]
```

## 拆开一颗 AI Core：Cube、Vector、Scalar 与 MTE 如何协作

昇腾 NPU 采用自研的 **达芬奇架构（Da Vinci Architecture）**，它的核心计算引擎叫做 **AI Core**。与 GPU 里高度通用的 SIMT 线程束（Warp）不同，达芬奇架构把深度学习里最常见的几类活，拆给了四个各司其职的专用硬件单元：

1. **Cube 单元（矩阵计算主力）**：专门负责大规模矩阵乘加（例如单周期完成 `16 × 16 × 16` 规模的乘加运算），地位对应 GPU 的 Tensor Core。大模型里的 QKV 投影、Attention 里的 `QK^T` 与 `PV`、MLP / MoE 的 GEMM 全部靠它吃算力。
2. **Vector 单元（向量计算主力）**：专门负责非矩阵的向量与逐元素计算，比如 `RMSNorm`、`RoPE`、`Softmax`、`SwiGLU` 激活函数、量化缩放与类型转换。
3. **Scalar 单元（控制中枢）**：负责标量运算、循环控制、地址偏移计算和指令派发，像车间里的班组长一样指挥 Cube 和 Vector 干活。
4. **MTE（Memory Transfer Engine，专用搬运引擎）**：包含 MTE1、MTE2、MTE3 三个异步 DMA 引擎，专门负责在片外 HBM 和片上各级缓存之间来回搬运数据。因为搬运由独立硬件引擎负责，算子可以通过流水线把“搬数据”和“做计算”重叠起来。

在现代云端昇腾芯片（如 Ascend 910B / 910C）里，Cube 和 Vector 进一步演进为**分离式架构（Mix 架构）**：矩阵核心独立为 **AIC（AI Cube）**，向量核心独立为 **AIV（AI Vector）**，通常按 1 个 AIC 搭配 2 个 AIV 的比例协同工作。像 FlashAttention 这种既要做 `QK^T`（Cube 活）又要做 `Softmax`（Vector 活）的融合算子，就需要 AIC 和 AIV 紧密接力完成。

```mermaid
flowchart LR
    HBM["HBM 片外显存<br/>（权重 / KV Cache / 输入输出）"]
    HBM -- "MTE2 异步搬入" --> L1["L1 缓存"]
    L1 -- "MTE1 搬入" --> L0AB["L0A / L0B<br/>左/右矩阵料斗"]
    L0AB --> CUBE["Cube 单元<br/>矩阵乘加主力"]
    CUBE --> L0C["L0C 累加缓冲"]
    L0C -- "写回 / 经 UB 或 FixPipe" --> HBM

    HBM -- "MTE2 异步搬入" --> UB["UB（Unified Buffer）<br/>Vector 专用高速工作台"]
    UB <--> VEC["Vector 单元<br/>Norm / Softmax / 激活 / 量化"]
    UB -- "MTE3 异步搬出" --> HBM
```

## 片上存储层级（L1 / L0 / UB）与 Tiling：为什么算子性能看切块

理解了 AI Core 内部的缓冲结构，你马上就能看懂为什么昇腾的算子文章里高频出现 **UB** 和 **Tiling（切块）** 这两个词。

- **HBM（高带宽片外显存）**：容量大（几十 GB），用来装整个大模型权重和 KV Cache，但相比片上缓存，访存延迟高、带宽有限。
- **L1 / L0A / L0B / L0C**：专门服务于 Cube 矩阵单元的多级高速片上缓存。
- **UB（Unified Buffer）**：专门服务于 Vector 单元的片上高速工作台，容量只有几百 KB 级别，而且硬件通常要求 **32 字节对齐**。

一个隐藏维度 7,168、批量 128 的中间张量动辄几 MB，根本不可能一口气塞进几百 KB 的 UB 里。因此，编写或优化昇腾算子时，Host 侧代码必须提前算好 **Tiling 参数**：把大张量切成刚好能放进 UB 或 L1 的小块（Tile），循环执行“MTE2 搬入 → Cube/Vector 计算 → MTE3 搬出”。

更关键的是 **Double Buffer（双缓冲）**：把 UB 空间一分为二（Ping 缓冲和 Pong 缓冲）。当 Vector 单元正在算 Ping 里的数据时，MTE2 引擎同时往 Pong 里预加载下一块数据；下一拍两者互换，就能把大部分显存搬运时间藏进计算时间里。如果 Tiling 切得不好，要么 UB 装不下直接报错，要么切得太碎导致尾块对不齐、双缓冲藏不住搬运开销。

```mermaid
flowchart LR
    subgraph DB["Double Buffer 双缓冲流水线（隐藏 HBM 搬运耗时）"]
        direction TB
        P1["MTE2 搬运轨：[搬块 1 → Ping] → [搬块 2 → Pong] → [搬块 3 → Ping]"]
        P2["计算轨：       [等待]          → [算块 1 (Ping)] → [算块 2 (Pong)] → [算块 3 (Ping)]"]
        P3["MTE3 写回轨：                  [等待]           → [写回块 1]      → [写回块 2]"]
    end
```

## 什么是 `FRACTAL_NZ`？为什么昇腾权重老是要转格式

在博客的 W8A8 量化和 EPLB 权重迁移文章里，你会反复看到 **ND** 和 **`FRACTAL_NZ`** 这两个格式名。

- **ND（N-Dimensional）**：就是 PyTorch 里最普通的行优先（Row-major）连续内存布局。一个 `[M, K]` 矩阵，第一行紧挨着第二行存，人类和框架最容易理解。
- **`FRACTAL_NZ`（分形 NZ 布局）**：昇腾 Cube 单元天生按固定大小的小方阵分块吞吐数据（例如 FP16/BF16 为 `16 × 16`，INT8 为 `16 × 32`）。如果权重在 HBM 里按普通行优先 ND 存放，硬件想取一个 `16 × 16` 的小块就得跨 16 行跳着读，既费地址计算又容易浪费缓存行。

`FRACTAL_NZ` 的做法是在模型加载初始化时，提前把权重矩阵按 `16 × 16`（或 `16 × 32`）切成一片片小分形块：**小块内部按 Z 字形连续存放，大块之间按 N 字形顺序排列**。算子执行时，MTE 引擎一铲子就能把一整块连续字节直接倒进 L0A/L0B 喂给 Cube 单元，矩阵乘法的访存效率大幅提升。

```mermaid
flowchart LR
    ND["ND 普通行优先布局<br/>按行连续存放<br/>取 16×16 子块需跨 16 行跳读"] -- "模型加载时预转换" --> NZ["FRACTAL_NZ 分形布局<br/>16×16（或 16×32）块内连续存放<br/>MTE 一次连续搬进 Cube 料斗"]
```

正因为权重常驻为 `FRACTAL_NZ`，线上工程里会衍生出两个 GPU 上很少见到的细节：

1. **对齐填充（Padding）带来的物理体积变化**：当维度不是 16 或 32 的整数倍时，转换成 `FRACTAL_NZ` 会在末尾补齐，底层真实占用的字节数可能大于逻辑上的 `元素数 × 单元素字节数`。
2. **动态权重搬运不能轻易来回转格式**：在动态 EPLB 迁移专家权重时，如果先把 `FRACTAL_NZ` 转回 `ND` → 跨卡搬运 → 再转回 `FRACTAL_NZ`，不仅耗时大涨，还会暴增临时显存；直接保留底层物理字节按字节搬运，才能同时省掉显存和转换耗时（实测对比见 [保留物理字节搬运](../performance/ascend-eplb-physical-storage-migration.md)）。

## 什么是 AI CPU 回退？为什么一个小算子能拖垮整条时间线

除了干重活的 AI Core，昇腾芯片上还集成了一组通用 ARM 核心，叫做 **AI CPU**，专门负责处理不适合矩阵/向量单元的复杂控制逻辑和兜底计算。

听起来是个贴心的兜底机制，但在大模型 Decode 推理里，**AI CPU 回退（Fallback）是排障时的头号性能杀手之一**。

当你写了一行看似无害的 PyTorch 代码（比如某个 `int64` 位移、非标准 dtype 的 `gather`/`scatter` 或缺少 AI Core 实现的冷门算子），CANN 会静默把它交给 AI CPU 去算。AI Core 跑一个算子只要几微秒到几十微秒，而把任务切给 AI CPU、等它算完再同步回 AI Core，动辄耗时几百微秒甚至几毫秒，直接在时间线上撕开一道巨大的空白空泡，把整卡算力拖慢一大截（真实案例见 [为什么 Engram 在 Ascend 950 上用乘法替代左移？](../performance/engram-e8m0-int64-leftshift-ascend-950.md)）。

```mermaid
flowchart LR
    A1["AI Core：Attention (80us)"] --> A2["AI Core：MatMul (60us)"]
    A2 --> FALL["触发 AI CPU 回退！<br/>冷门算子耗时 1,500us<br/>整片 AI Core 全部停工干等"]
    FALL --> A3["AI Core：MoE (90us)"]
```

所以看昇腾 Profiling Trace 时，养成一个好习惯：**先筛选 Task Type 为 `AI_CPU` 的算子**。只要发现主推理路径里混进了耗时靠前的 AI CPU 算子，通常用等价的 AI Core 原生算子替换一下，就能立竿见影地消掉一大块空泡。

## 多卡互联：HCCL、HCCS、RoCE 与通算融合（MC2）

大模型动辄 8 卡、16 卡甚至跨机部署，在昇腾集群里，通信分为两层物理链路和两类执行方式：

- **机内卡间互联（HCCS）**：高带宽高速总线（类似 NVIDIA NVLink），承担单机 8 卡或超节点内的高频 TP、EP 和 CP 通信。
- **跨机节点互联（RoCE）**：基于以太网的 RDMA 网络，承担跨机 EP All-to-All、DP 同步以及 PD 分离时的跨机 KV Cache 传输。

在软件层，**HCCL**（对应 NCCL）负责在这两层网络上实现 `AllReduce`、`AllGather`、`ReduceScatter`、`AllToAll` 等集合通信原语。

而昇腾推理里还有一个高频出现的进阶名词叫做 **MC2（Matmul + Communication，通算融合）**。在传统的分布式前向里，矩阵乘法算子必须先把整块输出算完写回 HBM，再发一次 HCCL 集合通信，算力和网卡轮流干活、互相干等；**MC2** 把矩阵分块计算和通信搬运揉进同一个融合算子里，Cube 单元刚算完第一块输出，通信引擎立刻顺手发出去，同时 Cube 继续算第二块，大幅压缩多卡 TP 和 MoE EP 的端到端耗时。

```mermaid
flowchart LR
    subgraph SER["传统串行：先算完，再通信"]
        S1["MatMul 算完 100% 写回 HBM"] --> S2["HCCL 通信搬运 100%"]
    end

    subgraph MC2["MC2 通算融合：边分块算，边发数据"]
        M1["算块 1 → 立刻发块 1<br/>同时算块 2 → 立刻发块 2<br/>同时算块 3 → 立刻发块 3"]
    end
```

## 带着这张地图排查昇腾性能问题与新手 4 大误区

下次在昇腾上遇到推理慢、显存炸或图模式报错，可以按下面这张速查图把现象直接映射到对应模块：

```mermaid
flowchart TD
    P["昇腾 NPU 推理性能或稳定性异常"]
    P --> C1["单步算子慢 / 出现长空泡<br/>1. 查是否触发 AI CPU 回退<br/>2. 查权重是否命中 FRACTAL_NZ 与高优 ACLNN 分支"]
    P --> C2["Decode 碎空隙多、CPU 占满<br/>查是否开启 NPUGraph（ACL Graph）<br/>检查图档 Padding 与是否退化成 Piecewise 碎图"]
    P --> C3["多卡通信耗时高或超时<br/>1. 查走的是 HCCS 还是 RoCE，能否开 MC2 / DeepEP<br/>2. 查是否某张慢卡或分支不一致导致 HCCL 互等"]
    P --> C4["显存 OOM 或并发提不上去<br/>核对权重 NZ Padding、KV 池容量、<br/>Graph 静态池与 HCCL 通信缓冲"]
```

最后再避开四个从 GPU 转到昇腾时最容易踩的误区：

1. **以为“把 PyTorch CUDA 代码改成 `.npu()` 就能拿到同等性能”**：代码能跑通只是第一步。是否走上 ACLNN 融合分支、权重有没有转 `FRACTAL_NZ`、有没有藏着 AI CPU 回退、有没有开启 `NPUGraph`（详见 [什么是 CUDA Graph / ACL Graph？](../fundamentals/what-is-cuda-graph-and-acl-graph.md)），性能差距很容易达到几倍。
2. **以为“Cube 和 Vector 可以像普通 CUDA Core 一样随意混写零开销”**：两者在物理上各有专用缓冲（L0 vs UB），数据在 HBM、L1 和 UB 之间的往返与同步直接决定算子速度。
3. **以为“`FRACTAL_NZ` 只是换个视图，不增加显存”**：分形块对齐经常带来 Padding，真实底层存储字节数往往大于逻辑张量大小，算显存预算和做原位权重拷贝时必须按真实物理字节算。
4. **以为“HCCL 报通信超时就是网卡或线缆坏了”**：绝大多数 HCCL 超时其实是某张卡计算倾斜、前序算子报错退出，或者多卡控制流分叉跳过了一次集合通信导致的，先核对各 Rank 日志与调用序列再怀疑硬件（排障方法可参考 [Collective Contract Review Skill](../../skills/collective-contract-review/README.md)）。

## 下一步怎么接着读

建立起这张昇腾架构地图后，本站所有的 Ascend 实战与源码文章你都可以顺畅往下读了：

- **看真实量化算子怎么落地到 CANN 与 AI Core**：读 [DeepSeek-V4 W8A8 执行链：从量化权重到 Ascend INT8 算子](deepseek-v4-w8a8-ascend-910c.md) 和 [W8A8 性能与 CANN Tiling](../performance/deepseek-v4-w8a8-ascend-910c-performance.md)。
- **看真实 AI CPU / 算子替换案例**：读 [为什么 Engram 在 Ascend 950 上用乘法替代左移？](../performance/engram-e8m0-int64-leftshift-ascend-950.md)。
- **看怎么读懂昇腾 Profiling 时间线空隙**：读 [NPU 时间线里有 19% 空隙，为什么不能直接得到 19% 加速？](../performance/npu-timeline-gaps-and-recoverable-speedup.md)。
- **看 `FRACTAL_NZ` 物理字节搬运实战**：读 [保留物理字节搬运：Ascend EPLB 物理存储迁移](../performance/ascend-eplb-physical-storage-migration.md)。

## 参考资料

- Huawei Ascend Documentation, *Da Vinci Architecture & CANN Software Stack Overview*（说明 AI Core、Cube/Vector/Scalar/MTE 单元、片上缓冲层级与 `FRACTAL_NZ` 分形布局）。
- Huawei Ascend / `torch_npu` & `HCCL` Documentation（说明 `torch_npu` 适配、`NPUGraph` 捕获与重放，以及 HCCL / HCCS / RoCE 集合通信体系）。

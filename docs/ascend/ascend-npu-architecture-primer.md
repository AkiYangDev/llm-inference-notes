# 昇腾 NPU 架构完全入门：Cube / Vector / Scalar、UB / L1 片上内存、MTE 搬运与 HCCS 怎么协同工作

平时写惯了 NVIDIA GPU 和 CUDA 的人，第一次打开华为昇腾（Ascend NPU）的大模型推理日志、算子代码或 Profiling 时间线，往往会碰上一墙陌生名词：AIC、AIV、Cube、Vector、UB、L1、MTE2、FixPipe、`FRACTAL_NZ`、AI CPU、HCCS、MC2。熟悉的 SM、Warp、Tensor Core、Shared Memory、NVLink 和 NCCL 全不见了。

换套术语只是表象。真正让昇腾和 GPU 调优手法分道扬镳的，是几项底层的硅片架构选择：NVIDIA 走的是“通用 SIMT 车间”，所有线程共用一套 SM 寄存器和 Shared Memory，靠硬件 Warp 调度器自动藏延迟；昇腾的 **达芬奇架构（Da Vinci Architecture）** 走的是“专用流水线工厂”，把矩阵计算、向量计算、标量控制和数据搬运拆成物理独立的硬件引擎，再配上显式切块（Tiling）的片上工作台。

下面把一颗云端昇腾芯片（覆盖 `DAV_2201` 的 Ascend 910B / 910C（CANN 芯片代号 `910_93`）与 `DAV_3510` 的 Ascend 950DT / 950PR）从核内拆到集群互联，用具体字节数和手算例子讲清这些部件怎么严丝合缝地配合干活。

<details markdown="1">
<summary>架构规格依据说明</summary>

本文硬件缓冲容量与微架构代际参数核对自华为公开技术文档、《昇腾 950 NPU 架构白皮书》（表 3-1、表 4-2 及第 4 章）与 CANN 平台配置文件（`DAV_2201` 对应 Ascend 910B / 910_93，`DAV_3510` 对应 Ascend 950DT / 950PR）。实际编写算子时，核数与片上缓冲容量应通过 `PlatformAscendC`（如 `GetCoreNumAic`、`GetCoreNumAiv`、`GetCoreMemSize`）在运行时动态查询，避免硬编码。

</details>

## 拆开一组 1 比 2 分离式 AI Core，看 Cube、Vector、Scalar 与 MTE 怎么分工

在早期的昇腾 910 上，矩阵单元和向量单元塞在同一个 AI Core 里。到了现代云端主力芯片（Ascend 910B、910_93 以及最新的 Ascend 950 系列），昇腾演进成了**分离式架构（Mix 架构）**：负责大矩阵乘法的 **AIC（CubeCore）** 和负责逐元素向量运算的 **AIV（VectorCore）** 在物理上拆成两种独立核心，按 **1 个 AIC 配 2 个 AIV** 的比例编组协同。以典型型号为例，Ascend 910B2 是 `24` 颗 AIC 配 `48` 颗 AIV，Ascend 950DT 最高做到 `36` 颗 AIC 配 `72` 颗 AIV。

之所以这样拆，是因为大模型里“矩阵活”和“向量活”的节奏不一样。矩阵乘法算力密度极高，而 `RMSNorm`、`RoPE`、`Softmax`、`SwiGLU` 和量化缩放这类向量操作更偏重片上带宽和吞吐面积；拆成 1:2 后，矩阵和向量可以各自独立发射指令流，不用互相占着同一个核心的执行槽位。

看一组 1:2 AI Core 内部的四种硬件单元各自干什么：

1. **Cube 单元**是矩阵计算主力，位于 AIC 内部，单时钟周期能完成 `16 × 16 × 16`（共 4,096 次）FP16 / BF16 乘加运算（INT8 下为 `16 × 32 × 16`），角色对应 GPU 的 Tensor Core。大模型里的 QKV 投影、Attention 里的 `QK^T` 与 `PV`、MLP 和 MoE 专家的 GEMM 全靠它吃算力。
2. **Vector 单元**位于 AIV 内部，负责全部非矩阵的向量与逐元素计算，比如归一化、激活函数、位置编码、采样前处理、量化反量化以及类型转换。
3. **Scalar 单元**相当于核内自带的小型 RISC 控制核，AIC 和每个 AIV 里各有一份，负责循环计数、地址偏移计算、条件分支以及向计算和搬运引擎派发指令。
4. **MTE（Memory Transfer Engine）与 FixPipe** 是独立的数据搬运与随路处理硬件。`MTE2` 负责把数据从片外显存 GM（HBM）异步搬进片上缓存（`L1` 或 `UB`）；`MTE1` 负责在 AIC 内部把矩阵块从 `L1` 搬进紧贴 Cube 的 `L0A / L0B` 料斗；`MTE3` 负责把 Vector 算完的结果从 `UB` 写回片外 GM；而 `FixPipe` 接在 Cube 的累加缓冲 `L0C` 出口，写回结果的同时顺手做完反量化、类型转换（如 FP32 转 BF16/FP16）、加偏置或简单激活，省掉一次多余的内存往返。

![昇腾 NPU 1 比 2 分离式 AI Core 内部构造与片上存储层级图](../../assets/ascend-npu-architecture-primer/01-aic-aiv-mix-anatomy.svg)

看这张解剖图时，有一个新手在写 Ascend C 或 TileLang 算子时非常容易算错的容量口径：`DAV_3510`（Ascend 950）白皮书里标注每组 AI Core 的物理 UB 是 `512 KB`，但那是一组里 **2 颗 AIV 的物理总和（每颗 256 KB，扣掉 8 KB 系统预留后用户可用 `248 KB`）**。两颗 AIV 的 UB 在物理上完全独立、彼此不能直接共享；在 910B / 910_93（`DAV_2201`）上，单颗 AIV 用户可用 UB 是 `192 KB`。做内存切块预算时，永远按**单颗 AIV 的可用 UB** 来算，绝不能当成一块共享的 512 KB 大池子。

## 只有几百 KB 的 L1 和 UB 怎么装下大模型，Tiling 与双缓冲手算

弄清片上缓冲的精确容量，就立刻明白为什么昇腾算子开发里满屏都是 **Tiling（切块）** 和 **Double Buffer（双缓冲）**。

片外显存 GM（HBM，64 GB 到 144 GB）容量大但访问延迟高；片上高速工作台离计算单元极近、带宽极高，但容量极其金贵：AIC 的 `L1` 是 `512 KB`，`L0A` 和 `L0B` 各 `64 KB`，`L0C` 在 910B 上是 `128 KB`（Ascend 950 翻倍到 `256 KB`）；单颗 AIV 的 `UB` 只有 `192 KB`（910B / 910_93）或 `248 KB`（Ascend 950），且硬件强制要求 **32 字节对齐**。

拿一个真实推理场景手算一笔账。假设你在做一步 Decode 里的 `RMSNorm` 或残差相加，输入张量形状是 `[128, 5120]`、精度 BF16（每元素 2 字节），总大小是：

\[
128 \times 5,120 \times 2\text{ B} = 1,310,720\text{ B} = \mathbf{1.25\text{ MB}}
\]

这还只是一份输入张量，连一块 `192 KB` 的 UB 都塞不下。因此 Host 侧必须先算好 **Tiling 切块方案**：把 128 行按每 4 行切成一片 Tile（每行 `5,120 × 2 B = 10 KB`，天然是 32 字节整数倍，4 行就是 `40 KB`），分 32 轮轮流搬进 UB 算完再写回。算一笔 UB 总账：Ping 和 Pong 两块 BF16 槽位合占 `80 KB`（算完后原地写回同槽位交给 `MTE3` 排出），1 份 4 行 FP32 中间累加区占 `80 KB`，再留 `10 KB` 放 `gamma` 权重，总计 `170 KB`，正好稳稳装进 910B 的 `192 KB` UB 里。多颗 AIV 之间再按行均分任务，比如 48 颗 AIV 并行处理不同请求或不同行区间。

如果只是老老实实循环“MTE2 搬 1 块 → 等搬完 → Vector 算 1 块 → 等算完 → MTE3 写回 1 块”，三条硬件引擎大部分时间都在干等。因为 `MTE2`、`Vector` 和 `MTE3` 是物理独立的执行轨，把 UB 劈成 **Ping** 和 **Pong** 两半就能跑起 **双缓冲（Double Buffer）**：当 `Vector` 正在算 `Ping` 里的第 1 块数据时，`MTE2` 已经同时把第 2 块预取进了 `Pong`；下一拍角色互换，`Vector` 算 `Pong`，`MTE3` 把 `Ping` 的结果写回 GM，`MTE2` 继续把第 3 块塞进空出来的槽位。只要切块大小合理，稳态循环里 HBM 的搬运延迟就会被彻底藏在计算时间背后。

![昇腾 NPU Tiling 切块手算与 Ping Pong 双缓冲异步流水线图](../../assets/ascend-npu-architecture-primer/02-tiling-and-double-buffer-pipeline.svg)

Tiling 切得好不好，直接决定算子快不快。切得太大，Ping/Pong 加上 FP32 中间累加缓冲区直接把 UB 撑爆；切得太碎，每次 `MTE2` 只搬几 KB，既吃不满 HBM 突发带宽，又把双缓冲流水打得支离破碎。

## 为什么昇腾权重总要转成 FRACTAL_NZ 分形布局

在阅读昇腾量化、W8A8 或动态 EPLB 权重迁移文章时，几乎绕不开 **ND** 和 **`FRACTAL_NZ`** 这两个格式名。

PyTorch 默认的张量排布叫 **ND（N-Dimensional）**，也就是普通的行优先（Row-major）连续内存：第 0 行所有列紧挨着存完，再存第 1 行。这种排布写代码很直观，却不合 Cube 矩阵单元的胃口。前面说过，Cube 单周期按固定小方阵吞吐数据，FP16 / BF16 对应 `16 × 16`（刚好 `512` 字节），INT8 对应 `16 × 32`（同样是 `512` 字节）。如果权重在 HBM 里按普通行优先存放，MTE 引擎想抓取一个 `16 × 16` 的小方阵，就得跨 16 个不连续的行地址跳着读，既浪费总线突发传输效率，又在片上白费重排开销。

`FRACTAL_NZ` 的思路非常干脆：既然推理权重加载完之后几乎只读不改，干脆在模型初始化阶段就提前把权重矩阵按 `16 × 16`（或 `16 × 32`）切成一片片 512 字节的小分形块。每一片小块内部按 Z 字形连续存放，大块之间按 N 字形顺序排好。真正做矩阵乘法时，MTE 引擎一铲子就能把连续的 512 字节整数倍直接倒进 `L0A / L0B` 料斗，把 HBM 到 Cube 的喂料效率拉满。

![普通行优先 ND 与 FRACTAL_NZ 分形块内存布局对比图](../../assets/ascend-npu-architecture-primer/03-nd-vs-fractal-nz-layout.svg)

权重常驻成 `FRACTAL_NZ` 之后，线上工程会遇到两个在 GPU 上很少碰到的实际问题：

1. 非 16 或 32 整数倍的维度在转成 `FRACTAL_NZ` 时会在末尾自动补齐 Padding，底层真实占用的物理字节数会大于逻辑上的 `元素总数 × 单元素字节数`，算显存上限和做低层地址偏移时必须按物理对齐后的字节算。
2. 做 MoE 动态 EPLB 跨卡迁移专家权重时，不要把 `FRACTAL_NZ` 先转回 ND、发到对端卡再转回 `FRACTAL_NZ`，这样既耗时间又多占一倍临时显存；直接保留底层物理字节原样搬运，到对端直接按 NZ 视图复用，就能省掉整趟格式转换。

## 从 910B / 910_93 到 Ascend 950，达芬奇微架构改了哪五处关键设计

如果你同时在看 910B / 910C（`DAV_2201`）和 2026 年最新的 Ascend 950DT / 950PR（`DAV_3510`）文章，会发现两代芯片在算子写法和推理能力上拉开了一代差距。把两代主力云端架构的五处核心差异放在一起看，读站内 950 源码文章时就不会把两代规律混为一谈。

![昇腾 DAV_2201 与 DAV_3510 两代主力云端 NPU 微架构演进对比](../../assets/ascend-npu-architecture-primer/04-910b-vs-950-architecture-evolution.svg)

第一处是**片上缓冲与显存带宽扩容**。`DAV_3510` 保持 `AIC : AIV = 1 : 2` 与 `512 KB` L1 不变，把 Cube 累加缓冲 `L0C` 从 `128 KB` 翻倍到 `256 KB`，单颗 AIV 用户可用 `UB` 从 `192 KB` 扩到 `248 KB`，Bias Table（BT）从 `1 KB` 扩到 `4 KB`。整卡侧，面向训练与 Decode 全流程的 Ascend 950DT 做到最高 `36` 颗 AIC / `72` 颗 AIV、最高 `144 GB` 显存与 `4 TB/s` 带宽（950PR 侧重推荐、Prefill 与多模态，提供 `32 / 28` 核与 `128 / 112 GB` 两档）。

第二处是**打通了片上 Cube ↔ Vector 直连通路**。在 910B / 910_93 上，AIC 的 `L0C` 和 AIV 的 `UB` 没有片上直达通道，写 FlashAttention 或 `MatMul + Activation` 这类 CV 融合算子时，Cube 算完中间块必须先写回 GM / L2 的 Workspace，再由 AIV 经 `MTE2` 读进 UB，多绕一趟片外访存。Ascend 950 在硬件上新增了 `L0C → UB`（支持随路量化）以及 `L1 ↔ UB` 直连通路，大幅砍掉了融合算子的 GM 往返带宽。

第三处是 **Vector 单元升级为 `SIMD-Regbase + SIMT` 混合架构**。910B / 910_93 的 Vector 属于 `SIMD-Membase`，指令直接读写 UB 内存地址，遇到不规则下标查表、动态 Scatter 或稀疏采样时非常别扭。Ascend 950 一边把向量指令升级为支持双发的寄存器架构（`SIMD-Regbase`），一边新加了类 GPU 线程束调度的 **SIMT** 执行模式，用来干净处理不规则访存（比如 DeepInfer 950DT 的 TileLang 核里同时出现 `SimdVF` 和 `SimtVF` 两种原语，正是对应这套硬件）。

第四处是**原生低比特算力全面补齐**。910B / 910_93 的 Cube 主力格式是 FP16 / BF16 / INT8（带 4:2 稀疏）；Ascend 950 原生接入了 **FP8、MXFP8、MXFP4 和 HiF8** 矩阵乘加（950DT 高配档 MXFP4 峰值达 `1,946 TFLOPS`，不再保留 4:2 稀疏），让新一代大模型的原生 FP8 / FP4 低比特权重可以直接跑在硬件高速通道上。

第五处是**更轻松的同步与硬件通算引擎**。片内流水同步引入了 `BufferID` 替代传统繁琐的 `SetFlag / WaitFlag` 强配对；片间增加了硬件级 **CCU** 通信引擎配合 **UDMA** 单边搬运，把集合通信和动态权重迁移进一步从通用计算核里解放出来。

## AI CPU 回退为什么会拉断时间线，MC2 又怎么把通信藏进矩阵分块里

除了负责重计算的 AI Core，昇腾芯片上还集成了一组通用 ARM 核心，叫做 **AI CPU**，专门给不适合矩阵或向量单元的复杂控制逻辑做兜底。

在真实大模型 Decode 推理里，**AI CPU 回退（Fallback）是排障时的头号性能杀手**。只要前向代码里混进一行缺少 AI Core 实现的冷门算子（例如某个 `int64` 位移、冷门 dtype 的 `gather`/`scatter` 或标量索引切片），CANN 会静默把该算子交给 AI CPU 执行。AI Core 跑一个常规算子只要几十微秒，可把任务切给 AI CPU、等 ARM 核慢悠悠算完再同步回 AI Core，动辄花掉 1,000 到 1,500 微秒，直接在 Profiling 时间线上撕开一道巨大的空白沟壑，全片 AI Core 停工干等。看 `msprof` 时间线时，第一动作就是筛选 `Task Type == AI_CPU`，把主推理路径里耗时靠前的 AI CPU 算子用等价的 AI Core 原生算子替换掉，往往立刻能捡回可观的延迟。

再看分布式多卡时间线里的另一类经典波形：**MC2（Matmul + Communication，通算融合）**。在传统张量并行（TP）或专家并行（EP）里，矩阵乘算子必须把输出 100% 算完写回 GM，再发起一次 HCCL `AllReduce` 或 `ReduceScatter`，计算核和通信链路轮流干活、互相干等。MC2 把矩阵分块计算和通信搬运揉进同一个融合算子里：Cube 单元刚算完第 1 个分块输出，通信引擎立刻顺手把第 1 块发往对端卡，同时 Cube 马不停蹄继续算第 2 块，把大片串行通信时间重叠藏进计算时间里。

![昇腾 Profiling 时间线上的 AI CPU 回退空泡与 MC2 通算融合对比图](../../assets/ascend-npu-architecture-primer/05-aicpu-fallback-and-mc2-overlap.svg)

## 机内 HCCS 与跨机 RoCE 怎么配合，以及和 NVIDIA CUDA 的对照速查

放大到整台服务器和多机集群，昇腾的卡间互联同样遵循“机内高带宽 Scale-Up + 跨机以太网 Scale-Out”两层分工：

- **机内 / 超节点走 HCCS**（Huawei Cache Coherent System，对应 NVIDIA NVLink），提供高速低延迟的片间缓存一致性互联，承担单机 8 卡或超节点内部的高频 TP、EP 和上下文并行通信。
- **跨机走 RoCE**（RDMA over Converged Ethernet），在高速以太网上绕过主机 CPU 内核直接读写对端显存，承担跨机大 EP `AllToAll`、DP 同步以及 PD 分离时的跨机 KV Cache 传输。

在软件栈上，一条推理请求在 SGLang 或 vLLM-Ascend 里落到昇腾硬件的完整调用链如下：

```mermaid
flowchart TD
    APP["推理引擎层<br/>SGLang / vLLM-Ascend / DeepInfer（调度、KV Cache、并行策略）"]
    APP --> TORCH["框架适配层<br/>PyTorch + torch_npu（Tensor 管理、NPUGraph 接口）"]
    TORCH --> LIB["算子与通信库层<br/>ACLNN · Ascend C / TileLang-Ascend · HCCL / MC2 / UDMA"]
    LIB --> RT["CANN 运行时与驱动层<br/>任务调度、Stream 管理、静态图编排与设备驱动"]
    RT --> HW["Ascend NPU 硬件层<br/>AI Core (1 AIC + 2 AIV) · AI CPU · HBM / L2 · HCCS / RoCE"]
```

如果你带着 NVIDIA CUDA 背景来上手昇腾，把硬件互联拓扑和五项核心软硬件模块放在同一张图里对照，很快就能建立起对应直觉：

![昇腾集群 HCCS 与 RoCE 两层互联拓扑及 CUDA 对照速查图](../../assets/ascend-npu-architecture-primer/06-hccs-roce-topology-and-cuda-map.svg)

这里也补一张完整的核心术语对照表，方便日常读源码和看日志时随手查：

| 层次 | NVIDIA GPU / CUDA | Huawei Ascend NPU / CANN | 核心职责 |
| --- | --- | --- | --- |
| 核心计算引擎 | SM（Tensor Core + CUDA Core） | AI Core（1 AIC Cube + 2 AIV Vector + Scalar） | 矩阵乘法与向量运算主力 |
| 片上高速缓存 | Shared Memory / L1 | L1 / L0A-C（Cube）+ UB（Vector，单 AIV 独立） | 紧贴计算核心的高速工作台 |
| 异步数据搬运 | `cp.async` / 硬件 TMA | MTE1 / MTE2 / MTE3 + FixPipe | GM 与片上缓冲异步流水搬运 |
| 异构软件底座 | CUDA + PyTorch CUDA | CANN + `torch_npu` | 驱动、运行时与框架适配 |
| 标准与自研算子 | cuBLAS / CUDA C++ / Triton | ACLNN / Ascend C / TileLang-Ascend | 高性能矩阵与融合算子实现 |
| 静态执行图 | CUDA Graph（`CUDAGraph`） | ACL Graph（`NPUGraph`） | 录制并一键重放，消 CPU 发射空泡 |
| 集合通信与互联 | NCCL / NVLink + IB | HCCL + MC2 / HCCS + RoCE | 机内与跨机多卡通信 |
| 性能分析工具 | Nsight Systems（`nsys`） | `msprof` / Ascend PyTorch Profiler | 采集设备时间线、空泡与算子耗时 |

## 从 GPU 迁到昇腾时最常踩的四个坑

把纯 CUDA 代码改成 `.npu()` 跑通只是第一步，真正把吞吐和延迟调到和硬件理论算力匹配，有四个坑出现频率最高：

1. 跑通不代表走上了高速通道。先用 `msprof` 核对三件事：主链路里有没有混进 `AI_CPU` 回退算子、关键 GEMM 有没有命中 `FRACTAL_NZ` 和高优 ACLNN/MC2 融合分支，以及 Decode 有没有稳稳跑在 `NPUGraph`（ACL Graph）里而没有退化成碎图。
2. 规划 UB 切块时千万别把两组 AIV 的 UB 加在一起算。无论 910B（单 AIV `192 KB`）还是 Ascend 950（单 AIV `248 KB`），两颗 AIV 的 UB 物理独立，且开启双缓冲或 SIMT 后实际可用空间还要再扣减；代码里一律通过运行时接口查实际容量，不要写死魔数。
3. 记住 `FRACTAL_NZ` 会带来对齐 Padding，不能按逻辑张量体积估物理字节。当张量维度不是 16/32 整数倍时，底层真实占用更大；做显存上限估算或 EPLB 物理字节搬运时，都要拿底层真实存储大小核对。
4. 遇到 HCCL 通信超时，先别急着怀疑网卡或光模块。绝大多数 HCCL 超时其实是某张卡计算负载严重倾斜、前序算子报错提前退出，或者多卡控制流分叉少调了一次集合通信引起的，先核对各 Rank 日志与调用序列再排查物理链路。

## 延伸阅读

把这篇硬件底座吃透后，可以顺着下面几篇继续往下钻到真实算子、时间线分析与生产调优：

- 对照阅读另一条主流芯片架构：[NVIDIA GPU 架构完全入门：SM、Warp、Tensor Core、HBM/SRAM 与 NVLink 到底怎么协同工作？](../fundamentals/nvidia-gpu-architecture-primer.md)。
- 看一套 DSL 怎么同时映射到 NVIDIA SM 和昇腾 Cube/Vector：[TileLang 入门：为什么新一代算子 DSL 能在 NVIDIA GPU 和昇腾 NPU 上一套写法通吃？](../fundamentals/tilelang-gpu-npu-dsl-primer.md)。
- 看真实 AI CPU 回退与算子替换案例：[为什么 Engram 在 Ascend 950 上用乘法替代左移？](../performance/engram-e8m0-int64-leftshift-ascend-950.md)。
- 看真实 W8A8 量化执行链、`FRACTAL_NZ` 物理搬运与时间线分析：[DeepSeek-V4 W8A8 执行链：从量化权重到 Ascend INT8 算子](deepseek-v4-w8a8-ascend-910c.md)、[保留物理字节搬运：Ascend EPLB 物理存储迁移](../performance/ascend-eplb-physical-storage-migration.md) 和 [NPU 时间线里有 19% 空隙，为什么不能直接得到 19% 加速？](../performance/npu-timeline-gaps-and-recoverable-speedup.md)。
- 看 Ascend 950DT 生产级三图 ZOS 与 33 个 TileLang 算子源码剖析：[三图共享内存池与 ZOS 异步调度：DeepInfer 如何在 Ascend 950DT 压掉 23 ms Decode 里的主机气泡](../performance/deepinfer-ascend-950dt-three-graph-zos-source-analysis.md) 和 [DeepInfer 在 Ascend 950DT 上的 33 个 TileLang 算子模块：从免除法 LUT 量化到无状态批不变采样](../performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis.md)。

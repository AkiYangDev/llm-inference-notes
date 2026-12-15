# 昇腾 HCCL 集合通信与 MC2 通算融合入门：HCCS、RoCE、通信域拆分与 AllGather / ReduceScatter 融合原理

在多卡昇腾集群上拉起千亿参数的 MoE 或稠密模型，跑完 `msprof` 打开时间线，很多人的第一反应是惊讶：计算核（AIC Cube）明明算得很快，整步耗时却有将近三四成被一条条 `HCCL` 通信长条切得支离破碎；再翻一翻 SGLang 或 CANN 算子库源码，又会撞见一堆和通信紧绑在一起的名字：`HCCS`、`RoCE`、`HCCL_BUFFSIZE`、`hcom`、`MC2`、`npu_all_gather_base_mm`、`npu_mm_reduce_scatter_base`、`MegaMoE` 对称窗口、950 的 `SHMEM / UDMA`。

单卡优化做到头，多卡推理的胜负就全落在“怎么少搬数据”和“怎么把通信藏进计算里”这两件事上。下面从昇腾的物理互联与 HCCL 通信域讲起，对照 SGLang 昇腾后端的真实源码，把通信域显存账、`AllGatherMatmul` 与 `MatmulReduceScatter` 的分块重叠流水，以及从 910B/910C 到 Ascend 950 的三条 MC2 硬件路线彻底拆清楚。

<details markdown="1">
<summary>源码与文档基线说明</summary>

文中涉及的 SGLang 昇腾通信域初始化、`HCCL_BUFFSIZE`、MC2 融合算子与 MegaMoE 对称窗口核对自 `sgl-project/sglang@0386fe33ee504d095f35cb6c0debd0efd1eeef14`（核心文件包括 `layernorm_sp.py`、`mega_moe.py`、`parallel_state.py` 与 `ascend_ops.py`）；MC2 三条底层硬件路线依据 CANN Ascend C MC2 开发规范（覆盖 `DAV_2201` 与 `DAV_3510`）。

</details>

## 先分清物理链路和逻辑通信域，HCCS、RoCE 与 HCCL_BUFFSIZE 怎么配合

上手昇腾多卡通信，先把**物理怎么连**和**逻辑怎么分组**彻底分开。

物理上，昇腾集群按距离和带宽分成两层：

1. **机内或超节点内走 HCCS**（Huawei Cache Coherent System，角色对应 NVIDIA NVLink）。这是芯片间的专用高速一致性互联，带宽高、延迟低，单机 8 卡、双 Die 16 逻辑卡或者 CloudMatrix 超节点内部的高频 TP、机内 EP 通信全压在 HCCS 上。
2. **跨机器走 RoCEv2**（RDMA over Converged Ethernet）。基于无损以太网绕过主机 CPU 内核直接读写对端显存，扛跨机大 EP `All-to-All`、DP 同步以及 PD 分离时的跨机 KV Cache 搬运。

当一次集合通信（如跨 2 台 8 卡机的 16 卡 AllReduce）同时跨越 HCCS 和 RoCE 时，HCCL（Huawei Collective Communication Library，对应 NCCL）并不会傻乎乎地让所有卡都去挤慢速的跨机以太网，而是自动走**分层集合通信**：先在各节点内部经高速 HCCS 做一轮 ReduceScatter 把数据压缩成 `1/8`，只把压缩后的那 `1/8` 送过跨机 RoCE 做节点间 AllReduce，最后再经机内 HCCS 做 AllGather 广播回机内 8 卡。因此排布并行拓扑时有一条朴素铁律：**把最频繁的 TP 锁死在 HCCS 域内，把跨机 RoCE 留给单次包更大、频率相对低的 EP、DP 或 PD KV 传输**。

逻辑上，同一套 16 卡或 32 卡推理进程里往往并存四五套不同成员的通信域：`WORLD` 域、`TP` 域、`EP` 域、`DP / CP` 域，开了动态 EPLB 还有可能涉及权重迁移域。在 PyTorch 里调用 `torch.distributed.new_group(..., backend="hccl")` 建组后，底层昇腾算子（如 MC2 或 MegaMoE）并不能直接认 Python 的 `ProcessGroup` 对象，必须像 SGLang [`layernorm_sp.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/layers/layernorm_sp.py#L325-L329) 和 [`mega_moe.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L81-L84) 那样，先通过 `backend.get_hccl_comm_name(rank, init_comm=True)` 取出 CANN 底层唯一的 **`hcom` 通信域句柄**，再传进 ACLNN 或自定义核。

![昇腾 HCCS 与 RoCE 两层物理互联及 HCCL 通信域显存账图](../../assets/ascend-hccl-and-mc2-fusion-primer/01-hccs-roce-hierarchy-and-domains.svg)

这里藏着一个新手极容易踩的显存刺客：**`HCCL_BUFFSIZE`**。在 SGLang [`parallel_state.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/distributed/parallel_state.py#L133) 里可以看到它的默认值是 **`200 MB`**。每多创建一个独立的 HCCL 通信域，HCCL 都会在域内每张卡的 HBM 上单独切出一块固定通信缓冲区（收发缓冲区叠加，单个域常占 200 到 400 MB）。如果业务代码随手 `new_group` 建了六七个互不复用的通信域，模型还没开始接请求、KV Cache 还没分配，每张卡的显存就已经先蒸发掉 `1.5–2.5 GB`。这也是为什么 SGLang 昇腾动态 EPLB 在 `PP=1` 且 `TP=EP=WORLD` 时坚持复用已有的 TP 通信域，能不新建域就绝不新建。

## 为什么传统多卡推理总在轮流干等，MC2 通算融合到底在融什么

把通信域建好之后，看一眼传统张量并行（TP）和序列并行（SP）里是怎么干活的：

- 进入 `ColumnParallelLinear`（如 `QKV`、`GateUp`）前，各卡手里只有自己那一段序列分片，必须先等一趟完整的 `AllGather` 全部收齐并写进 HBM，AIC Cube 才能开始算矩阵乘。
- 跑完 `RowParallelLinear`（如 `O_proj`、`Down`）后，AIC Cube 必须把整张矩阵乘结果 100% 写回 HBM，HCCL 才能从 HBM 重新把它读出来发起 `ReduceScatter` 或 `AllReduce`。

这么干有两笔纯浪费：第一，计算引擎（AIC Cube）和通信引擎（HCCS / RoCE）是物理独立的硬件，串行执行等于让两边轮流干等；第二，中间结果先整张写回 HBM、紧接着又被通信引擎整张读出来，白白多吃了一趟片外显存带宽。

**MC2（Matrix Computation & Communication，通算融合）** 的思路直截了当：既然矩阵乘法天然可以沿着 **M 轴（Token / 序列行维）** 切成 `tileCnt` 片互相独立的小块（`M = tileCnt × headMSize`），那就把矩阵乘和集合通信揉进同一个融合算子里，**算完第 0 块立刻发第 0 块，通信引擎搬第 0 块的同时 Cube 已经在算第 1 块**。

![传统串行算完再传与 MC2 沿 M 轴切块通算重叠时间线对比图](../../assets/ascend-hccl-and-mc2-fusion-primer/02-serial-vs-mc2-overlap-timeline.svg)

从时间线一眼就能看出极限收益：只要矩阵计算总时间 `T_comp` 和通信总时间 `T_comm` 大体相当，原本需要 `T_comp + T_comm` 的串行两段，经 MC2 重叠后会被压向 `max(T_comp, T_comm)` 加上首尾 1 个小块的流水建立与排空时间，相当于凭空把整段通信藏进了计算背后。

## AllGatherMatmul 怎么做到第 0 拍零等待，一边拉分片一边算矩阵

先看 **Comm-First（通信先行）** 类的代表算子：**`AllGatherMatmul`**（在 `torch_npu` 中接口为 `torch_npu.npu_all_gather_base_mm`），对应序列并行（SP）进入 `ColumnParallelLinear`（`QKV` 或 `GateUp`）这一步。

以 4 卡 TP（`TP = 4`）下的 Rank 0 为例。进入这一层时，Rank 0 手里只握着全部序列的四分之一分片 `X₀`（形状 `[M/4, K]`），以及列切分后的本地权重 `W₀`（形状 `[K, N/4]`）。它的数学目标是算出完整序列的投影 `Y₀ = AllGather(X) @ W₀`。

如果按传统串行写法，Rank 0 得先傻等 Rank 1、2、3 把 `X₁`、`X₂`、`X₃` 全部传齐才能开机算矩阵。MC2 把拍子拆成了四拍：

1. **拍 0（零等待起步）**：Rank 0 手里本来就有 `X₀`，AIC Cube **一微秒都不用等**，直接开机算 `X₀ @ W₀` 写进输出第 0 段；与此同时，HCCS 通信轨异步拉取 Rank 1 的分片 `X₁` 放进接收缓冲槽 A。
2. **拍 1（稳态重叠）**：`X₁` 刚落地，Cube 无缝接手算 `X₁ @ W₀`；同时通信轨继续拉 Rank 2 的分片 `X₂` 写进另一块接收槽 B。
3. **拍 2（稳态重叠）**：Cube 算 `X₂ @ W₀`，通信轨复用腾出来的槽 A 拉最后一个分片 `X₃`。
4. **拍 3（收尾计算）**：所有远端分片已全部收齐，Cube 算完最后一片 `X₃ @ W₀`，拼出完整输出 `[M, N/4]`。

![AllGatherMatmul 在 4 卡 TP 下的四拍零等待通算重叠流程图](../../assets/ascend-hccl-and-mc2-fusion-primer/03-allgather-matmul-comm-first.svg)

在 SGLang [`layernorm_sp.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/layers/layernorm_sp.py#L370-L376) 里，这一步落地成了极其干净的一行调用：

```python
mm_out, _ = torch_npu.npu_all_gather_base_mm(
    input_parallel.contiguous(),
    linear.weight.t().contiguous(),
    _npu_hccl_comm_name(),
    linear.tp_group.world_size,
)
return mm_out[:num_tokens]
```

最后那句 `mm_out[:num_tokens]` 顺手去掉了前面为了能被 `tp_size` 整除而补在末尾的 Padding 行。

## MatmulReduceScatter 怎么算完一块就发一块，把跨卡归约藏进计算

再看方向完全相反的 **Compute-First（计算先行）** 代表算子：**`MatmulReduceScatter`**（接口 `torch_npu.npu_mm_reduce_scatter_base`），对应退出 `RowParallelLinear`（`O_proj` 或 `Down`）回到序列并行分片这一步。

同样看 4 卡 TP 下的 Rank 0。这一步输入是完整的隐藏状态 `X`（形状 `[M_pad, K/4]`，进入前 SGLang 会先用 `ceil_align(num_tokens, tp_size)` 把 `M` 补齐成 `tp_size` 的整数倍），权重是行切分后的 `W₀`（形状 `[K/4, H]`）。四张卡各自算出的局部矩阵乘结果必须相加，并且最终 Rank 0 只需要留第 0 段 `[M_pad/4, H]`，Rank 1 留第 1 段，以此类推。

MC2 依然按四拍排兵布阵，但故意**先算要发给别人卡的段，把留给自己的段放到最后**：

1. **拍 0**：Cube 先算发往 Rank 1 的那段局部乘积 `P₁ = X[段1] @ W₀`。
2. **拍 1**：Cube 紧接着算发往 Rank 2 的 `P₂`；同时 HCCS 通信轨立刻把刚出炉的 `P₁` 送进 ReduceScatter 发往 Rank 1 累加。
3. **拍 2**：Cube 算发往 Rank 3 的 `P₃`；通信轨同步发 `P₂`。
4. **拍 3**：Cube 算留给自己本地的 `P₀`；通信轨发完 `P₃` 并收齐其他三张卡发来的段 0 部分和，与本地 `P₀` 做归约累加，得到最终输出 `[M_pad/4, H]`。

![MatmulReduceScatter 在 4 卡 TP 下的四拍计算先行通算重叠流程图](../../assets/ascend-hccl-and-mc2-fusion-primer/04-matmul-reducescatter-compute-first.svg)

如果是没有开序列并行的常规 TP，**`MatmulAllReduce`** 遵循完全相同的原理：把矩阵乘输出沿 `M` 轴切成多块，Cube 每写完一块就立刻推进 `AllReduce`，同样能把大块通信藏进后续分块的矩阵乘时间里。

## 从 910B/910C 到 Ascend 950，昇腾 MC2 的三条底层硬件路线

平时在昇腾文档和 SGLang 源码里看到的“MC2”，其实背后藏着**三代完全不同的硬件驱动方式**。把这三条路线分清，读 910B、910C 和 950 源码时就不会把不同代的约束混在一起：

![从 910B/910C 到 Ascend 950 昇腾 MC2 三条底层硬件路线演进图](../../assets/ascend-hccl-and-mc2-fusion-primer/05-mc2-three-hardware-paths.svg)

第一条是 **HCCL 高阶注册式 MC2（910B / 910C 主力）**。前面提到的 `npu_all_gather_base_mm`、`npu_mm_reduce_scatter_base` 和 `MatmulAllReduce` 都属于这一代：算子通过 ACLNN 注册调用，框架注入 `hcom` 通信句柄，设备侧核函数内部一边用 `AscendC::Matmul` 算矩阵，一边调 `Hccl<HCCL_SERVER_TYPE_AICPU>` 让 AICPU 编排集合通信。它胜在开箱即用，但限制也很具体：SGLang [`layernorm_sp.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/layers/layernorm_sp.py#L310-L350) 明确写着，CANN 这套融合算子只接受 2D、无 bias 的 BF16/FP16 矩阵，而且在 Ascend 950（`arch35`）上因为旧版融合核累加精度偏低会拖累模型精度，SGLang 专门做了架构门禁关闭它。

第二条是 **MTE 通信对称窗口路线（910C 与 950 双代支持，MoE 专属主力）**。在专家并行（EP）里，Token 按路由分散到几十上百个专家，常规集合通信逐次发射的开销太高。这条路线的做法是：起服阶段只借 HCCL 分配一块所有 EP rank 对称映射的共享显存窗口（见 SGLang [`mega_moe.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L47-L109) 里的 `_get_symm_buffer`）；真正推理时，算子核内直接指挥片上 MTE 引擎用 `DataCopyPad` 按每个 Token 的目标 Rank 把数据直写进对端窗口并翻动状态槽，消费完再清槽复用。SGLang 的 **MegaMoE（`DispatchFFNCombine`）** 就是靠这套机制把 `Dispatch + GroupedMatmul + 激活 + Combine` 整个揉进一个超级算子里。

第三条是 **AIV + URMA / SHMEM / UDMA 直调路线（Ascend 950 / `DAV_3510` 新一代）**。到了 Ascend 950，芯片新增了硬件级 CCU 和 UDMA 单边搬运引擎。新一代 MC2 算子（通过 `SHMEM` 的 `aclshmemx_udma_*` 或 `APACE` 框架的 `CollectiveComm`）不再经过 AICPU 托管通信，直接由 AIV 向量核发硬件单边搬运指令，配合 `Blaze` 矩阵计算模板跑 4-buffer 极细粒度流水，把通信启动延迟压到微秒级，并原生对接 FP8 / MXFP4 低比特量化矩阵乘。

## 什么时候 MC2 会反拖性能，以及 HCCL / MC2 线上排障四步法

MC2 不是打开就必赚的免费午餐，要不要开、能不能赚，取决于一个最朴素的比值：**计算时间 `T_comp` 和通信时间 `T_comm` 能不能彼此遮住**。

![MC2 收益边界判断与 HCCL / MC2 线上排障四步清单图](../../assets/ascend-hccl-and-mc2-fusion-primer/06-mc2-eligibility-and-debug-checklist.svg)

在中大 Batch Prefill 或长序列并行（SP）里，`M` 维度有几百上千个 Token，Cube 算一遍矩阵的时间和 HCCS 传一遍数据的时间相当，沿 `M` 轴切出 4 块或 8 块后通算重叠率极高；在 MoE 场景里，MegaMoE 还能顺手砍掉中间 HBM 往返和一串小核发射开销，收益非常明显。

相反，如果跑的是 `bs = 1` 的极小 Batch 纯 TP Decode，矩阵只有 1 行，Cube 几微秒就算完，根本切不出足够多的块去盖住小包通信的固有协议延迟，硬切分反而多出切块和同步成本；同理，如果跨慢速 RoCE 链路导致通信时间远大于计算时间（`T_comm ≫ T_comp`），重叠之后总耗时依然被死死按在 `T_comm` 上，端到端提速很有限。

最后留一份昇腾集群跑多卡通信和 MC2 时最实用的四步排障清单：

1. **还没接流量就 OOM，先算 HCCL 通信域数量乘以 `HCCL_BUFFSIZE`**。逐个核对框架建了几个独立的 HCCL 进程组，能复用同成员组的（如 `TP = EP = WORLD` 时的 EPLB）绝不另建；确认小包推理场景下可以把 `HCCL_BUFFSIZE` 从默认 `200 MB` 适当调小腾出 KV 空间。
2. **开 ACL Graph 捕图时通信算子报未初始化，先在预热前显式建链**。像 `mega_moe.py:83` 那样，捕图前先调一次 `backend.get_hccl_comm_name(rank, init_comm=True)` 并把对称窗口提前申请完，避免第一次懒初始化撞进捕图窗口。
3. **看到 `HCCL_EXEC_TIMEOUT` 报错，先别急着怀疑交换机或光模块**。线上九成以上的 HCCL 超时，是因为某张卡前序算子已经报错提前退出、负载极度不均卡死在长尾计算里，或者各卡控制流分叉导致某张卡少调了一次集合通信。第一时间拉齐全部 Rank 的 `plog` 和 Python 报错日志比对调用序列。
4. **自研或启用 MC2 后模型精度出现偏差，按数据流方向二分定位**。先核对每张卡的 `M / N / K` 切分轴有没有取错片；随后 Comm-First 算子（如 `AllGatherMatmul`）先比对收齐的远端分片再比计算，Compute-First 算子（如 `MatmulReduceScatter`）先比对本地局部乘积再查跨卡归约。特别是多来源归约把 `BF16` 转 `FP32` 累加时，绝不能原地宽化覆盖尚未读完的源缓冲，否则误差会随来源序号一路累积。

## 延伸阅读

把昇腾多卡通信和 MC2 融合串通后，可以顺着下面几篇补齐通用集合通信算法、RDMA 底层和站内真实多卡源码剖析：

- 补齐 `AllReduce`、`AllGather`、`ReduceScatter`、`AllToAll` 及 Ring / Tree 算法的手算基础：[大模型集合通信完全入门：AllReduce、AllGather、ReduceScatter、AllToAll 到底怎么搬数据，Ring 和 Tree 算法差在哪？](../distributed/collective-communication-primer.md)。
- 往下钻透跨机 RoCEv2 与昇腾 UDMA 单边搬运原理：[大模型跨机高速网络入门：RDMA、RoCEv2、UDMA 与单边 GET 怎么让 KV 和专家权重绕过 CPU 直飞对端显存](../distributed/rdma-roce-udma-high-speed-network-primer.md)。
- 串联昇腾硬件底座、六层软件栈与静态图捕图机制：[昇腾 NPU 架构完全入门](ascend-npu-architecture-primer.md)、[CANN、torch_npu、op-plugin 与 ACLNN 入门](cann-torch-npu-op-plugin-aclnn-primer.md) 和 [昇腾 ACL Graph（NPUGraph）入门](ascend-acl-graph-npugraph-primer.md)。
- 看 SGLang 真实多卡通信组划分与 Ascend 950DT UDMA 权重迁移实战：[SGLang 的 Rank Group 与通信域划分](../distributed/sglang-rank-group-deepseek-v4.md) 和 [DeepInfer 在 Ascend 950DT 上如何用 UDMA 做动态 EPLB](../performance/deepinfer-ascend-950dt-udma-eplb-source-analysis.md)。

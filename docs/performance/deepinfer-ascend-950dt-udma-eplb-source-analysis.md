# 从 HCCL P2P 到 UDMA 单边搬运：DeepInfer 的 Ascend 950DT 动态 EPLB 全链路源码剖析

在 SGLang 的 Ascend 动态 EPLB 里，[物理字节视图重构](ascend-eplb-physical-storage-migration.md)已经去掉了整层 NZ→ND 格式转换，但跨卡搬运专家权重仍然依赖 HCCL 双边批量点对点通信（`dist.batch_isend_irecv`）。在早期 Ascend 950DT 的真实 trace 中（见[选择性迁移设计](ascend-pd-dynamic-eplb-selective-migration-design.md)），一次动态重排把 `VERIFY → DRAFT` 宿主间隔从正常的 20.74 ms 拉到 **1,687.56 ms**，其中 **480 次 HCCL 批量收发并集占了 1,557.84 ms**。EP 扩到 64 卡超节点后，双边收发对称配对、分批防队列积压以及经临时缓冲二次写回的代价会进一步放大。

`DeepInfer` 在 Ascend 950DT 上换了传输底座：把计数、按层分片规划尽量留在 NPU 设备端执行，权重搬运则改为 **单层 SHMEM Mirror + UDMA 单边拉取（One-Sided GET）**，最底层的 Ascend C 核函数只有 64 行。本文基于 `deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351`，对照 `sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047` 的 HCCL P2P 路径，按一次重排的完整执行顺序逐层拆解。EPLB 基础概念可先看 [EPLB 入门指南](../distributed/what-is-eplb-and-dynamic-eplb.md) 或 [EPLB 专题目录](../distributed/eplb-study-guide.md)。

## 一、全链路概览与双边 P2P 的瓶颈

动态 EPLB 插在在线推理步间运行，必须同时守住两条底线：额外显存开销受控，且搬运和切换映射表时不能改变静态图（ACL Graph）已捕获的权重与路由表显存地址。

### 1.1 五阶段执行路径

DeepInfer 的 EPLB 代码分布在主控 [deepinfer/model_executor/eplb/__init__.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py)、规划 [policy.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/policy.py)、搬运编排 [shuffle.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle.py) / [shuffle_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py) 以及 C++/Ascend C 核 [udma_copy.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp) / [udma_copy.asc](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc)，按执行顺序分成五个阶段：

[![DeepInfer Ascend 950DT 动态 EPLB 五阶段全链路总览](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/01-eplb-end-to-end-pipeline.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/01-eplb-end-to-end-pipeline.svg)

*图 1　DeepInfer 在 Ascend 950DT 上的动态 EPLB 五阶段流水：前段留在设备端，中段走单层 SHMEM Mirror + UDMA 单边拉取，尾段原位覆写映射表保静态图地址不变。*

总控层有两处默认策略（[eplb/__init__.py L124-L126](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py#L124-L126)、[parallel_state.py L191-L193](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/parallel_utils/parallel_state.py#L191-L193)）：首次重排的等待步数故意缩到正常周期的 1/4（`initial_rearrangement_delay = max(1, interval // 4)`），用来尽早纠正冷启动按序号平铺带来的初始偏斜；判断域内快速路径的开关 `PG.is_within_nvl_domain()` 在 Ascend NPU 上直接返回 `True`，无论单机 EP8 还是超节点 EP64，950DT 一律走 SHMEM UDMA，不回退 HCCL P2P。

### 1.2 HCCL 双边 P2P 与 UDMA 单边 GET 的差异

双边批量 P2P 要求发送方和接收方构造严格对称的 `isend` / `irecv` 序列，任意一对顺序或数量错位都会死锁；同时因为本卡旧权重可能正被其他卡读取，接收方不能把新权重直接写进原模型槽位，必须先收进整层大小的临时缓冲 `recv_buffers`，等整轮通信完成后再二次拷回主权重张量。

在 SGLang 的 [expert_location_updater.py L559-L592](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/eplb/expert_location_updater.py#L559-L592) 中，`_execute_p2p_ops` 按物理专家编号范围分块提交 `batch_isend_irecv`（靠 `SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE` 防止大重排时设备侧通信积压挂死），每块串行 `req.wait()`，最后跑 `_execute_buffer2weight_copies` 从 `temp_buffers` 写回 `routed_experts_weights`。DeepInfer 自身的跨机回退路径（[shuffle.py L218-L271](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle.py#L218-L271)）也是同样结构，按 `(src_rank - dst_rank) % groups` 分桶提交 P2P，连本卡内部的槽位移动也要先经 `recv_buffers` 中转。

[![HCCL 双边批量 P2P 与 Ascend 950DT UDMA 单边拉取核心对比](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/02-hccl-p2p-vs-udma-get.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/02-hccl-p2p-vs-udma-get.svg)

*图 2　常规 HCCL 双边批量 P2P（需收发对称、分批防挂死与临时缓冲二次写回）对比 Ascend 950DT 单层 SHMEM Mirror + UDMA 单边 GET（接收端直写目标权重槽 + 双流重叠）。*

UDMA 单边 GET 把数据源和写目标拆开。每层开搬前，各卡先把本卡该层的旧权重拷进一块通过 SHMEM 暴露给同组可见的只读镜像区 **Mirror**；全组在设备流上同步一次后，发送方不再参与任何收发编排。接收方根据缺口列表直接驱动 Ascend 950DT 硬件 **UDMA（Unified DMA）** 引擎，从对端 Mirror 把对应专家字节块**直接写入本卡目标权重槽位**。旧权重已被 Mirror 保护，主权重槽位可以安全原地覆盖，省掉了发送方 `isend` 编排和接收方临时缓冲二次写回。

## 二、计数采集与按层分片规划

### 2.1 图内单核计数与预热快照隔离

每层 MoE 路由核会把本卡各物理槽位收到的 token 数累加进 `expert_count[num_moe_layers, num_local_physical_experts]`。每步结束时需要把各层总 token 数写入负载均衡统计表 `_local_tokens_per_step`，把本步专家计数写入环形历史窗口 `_expert_count_window[window_index]`，清零 `expert_count`，再推进两个环形索引。

为了不在弱 aarch64 主机上每步多发三四个 PyTorch 小算子，DeepInfer 用 TileLang-Ascend 写了 63 行的单核融合算子 [update_eplb_step.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/update_eplb_step.py)，在一个核内用 `SimtVF` 线程块同时完成规约求和、写窗口、清零与索引取模更新。在 Decode 阶段，[v4_modules/mlp.py L565-L569](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L565-L569) 直接在最后一层 MoE 前向末尾调用 `expert_lb.update_step(False)`，把整步统计直接捕进 Decode 静态图，常规推理步零额外主机下发。

统计进图之后，启动预热、捕获各档静态图或跑 `profile_decode_perf` 时传入的假输入和 padding 也会顺带写进窗口（与 SGLang 早期[滚动窗口零记录问题](eplb-zero-record-rolling-window.md)同源）。DeepInfer 用上下文管理器 `@eplb.preserve_statistics()`（[eplb/__init__.py L491-L512](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py#L491-L512)）包裹 `cuda_graph_runner.capture`、`dflash_cuda_graph_runner.capture` 与 `profile_decode_perf`，进入前克隆 5 个统计张量、退出时原位 `copy_` 恢复，隔绝非真实流量对历史窗口的污染。

### 2.2 按层分片归约与逐 step 峰值规划

步数到达重排周期后进入 `_rearrange_experts()`（[eplb/__init__.py L217-L260](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py#L217-L260)）。以窗口 `H = 1,000` 步、`L = 60` 层 MoE、`E = 384` 逻辑专家计，如果在每张卡上构造完整 `[H, L, E]` 历史表再各自重复算 60 层布局，显存和计算都会放大几十倍。

[![按层分片并行规划与逐 Step 峰值和优化目标示意](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/03-layer-sharded-planning-and-peak-objective.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/03-layer-sharded-planning-and-peak-objective.svg)

*图 3　左：64 张卡按 `layer % ep_size` 分摊历史归约与 TileLang 规划，再一次 `all_gather` 拼回全局表；右：两步小算例展示为何优化逐 step 峰值和比只看窗口均值更贴近真实同步耗时。*

`_aggregate_local_history()` 只申请一块单层大小的 `scratch[H, E]`，逐层遍历 `0..num_layers-1`：每张卡通过 `scatter_add_` 将本卡物理槽位计数折回逻辑专家 ID，再调用 `dist.reduce(SUM)` 把第 `l` 层汇总结果只发给 `owner = l % ep_size` 这张卡。在 EP64 下，60 层摊下来每张卡最多只持有 1 层完整历史。

随后 [policy.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/policy.py) 的 `schedule_experts_distributed()` 让各卡只对自己负责的层调用设备端 TileLang-Ascend `SimdVF` 核（[tilelang_ops/asc/eplb_schedule.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/eplb_schedule.py)）。规划目标不是把窗口总负载拉平，而是最小化历史每一步最慢那张卡的负载之和：

\[
\min \sum_{\text{step } i=1}^{H} \max_{\text{rank } j} \sum_{e \in \text{rank } j} \text{load}(i, e)
\]

保留时间轴的原因见图 3 右侧算例：专家 A/C 同卡、B/D 同卡时，两张卡两步总负载都是 220，但第 1 步瓶颈在 Rank 0（200）、第 2 步瓶颈在 Rank 1（200），两步同步木桶总耗时为 400；改为 A/B 与 C/D 搭配后总负载仍为 220，两步最慢卡都是 110，木桶总耗时降到 220。实现分两步：先由 `eplb_replicate_gain_tl` 和 `eplb_replicate_apply_tl` 逐轮给能最大程度削减单步峰值的逻辑专家加副本，再由 `eplb_batch_greedy_score_tl` 和 `eplb_batch_greedy_place_tl` 按副本历史总负载降序遍历，把每个副本放进使上式增量最小的未满卡中。

算完新位置 `indices` 后需计算逆排列更新 `logical_to_physical_map`，[policy.py L82-L88](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/policy.py#L82-L88) 专门写成 `indices.to(torch.float32).argsort(-1)`，几百个整数转 `float32` 无精度损失，能避免 `int64` 的 `argsort` 在 Ascend NPU 上回退到慢速 AI CPU。各卡算完后将正向表、逆向表和副本计数拼成一条 `int32` 张量，经单次 `dist.all_gather_into_tensor` 再 `transpose(0, 1)` 恢复全局层序。

## 三、单层 SHMEM Mirror 与双流搬运编排

拿到全网新旧映射 `origin` 和 `current` 后，`ShuffleOps` 按平台分发后端（[shuffle_ops.py L224](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L224)）：GPU 走 PyTorch Symmetric Memory IPC（`IpcShuffleOps`），NPU 走 ACLSHMEM UDMA（`NpuUdmaShuffleOps`）。

### 3.1 2 MiB 对齐单层 Mirror 与 ACLSHMEM 初始化

Mirror 只按**单层专家权重**的体积申请，60 层逐层覆写复用（[shuffle.py L124](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle.py#L124)）；首次进入 `_initialize_shuffle()` 时先调用 `torch.cuda.empty_cache()` 清理缓存碎片。每层往往包含 `w13_weight`、`w2_weight` 及多个量化 `scale` 张量，`NpuUdmaShuffleOps._mirror_layout()` 按各自 `element_size()` 对齐后连续打包为 `packed_nbytes`，C++ 侧 `create_mirror()`（[udma_copy.cpp L81-L117](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L81-L117)）再按 `MIRROR_ALIGNMENT = 2 << 20`（2 MiB）向上对齐。

若模型存在多组不同形状的 MoE 层（多个 `ExpertLoadBalancer`），`ExpertLoadBalancerManager` 在构造期先调 `configure_mirrors()` 校核同属一个 EP 组，并提前把各组 2 MiB 对齐后的总容量加总为 `capacity_nbytes`，因为 ACLSHMEM 堆容量初始化后不可再扩。由于 ACLSHMEM 不感知 PyTorch rank，启动时由组内 `rank 0` 调用 `aclshmemx_get_uniqueid()` 生成 bootstrap token 并用 `dist.broadcast_object_list` 广播给全组；初始化前 `load_bootstrap_plugins()` 通过 `dladdr` 定位 `libshmem.so` 所在目录，主动 `dlopen(..., RTLD_NOW | RTLD_GLOBAL)` 加载同目录下的 `aclshmem_bootstrap_config_store.so` 与 `aclshmem_bootstrap_uid.so`。最后以 `ACLSHMEM_DATA_OP_UDMA` 模式调用 `aclshmemx_init_attr` 与 `aclshmem_malloc`，经 `at_npu::native::from_blob` 返回字节张量，Python 层再按 `offsets` 切回原 `dtype` 和 `shape` 视图。

### 3.2 单层双流重叠与两道流级栅栏

逐层搬运前，`_IntranodePlan.prepare()`（[shuffle.py L85-L112](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle.py#L85-L112)）把本卡第 `L` 层的变更分成三张表：`intra_copies` 记录本卡已有、仅换槽位的卡内拷贝；`routes` 记录必须跨卡拉取的远端专家（多张卡都持有同一专家时，由确定性函数 `_paired_sender()` 把接收方均摊到各发送方；若本卡新布局需要同一专家的多个槽位，只给首个目标槽建 1 条跨卡路由）；`local_fills` 记录上述重复槽位的本地复制。

[![单层 SHMEM Mirror 的四步接力、双流重叠与两道流级栅栏](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/04-single-layer-mirror-and-dual-stream.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/04-single-layer-mirror-and-dual-stream.svg)

*图 4　`_shuffle_layer_intranode` 单层双流执行时间线：两道 `aclshmemx_barrier_all_on_stream` 守住 Mirror 读写安全，`_remote_stream` 跑 UDMA GET 时主计算流并发跑 `intra_copies`。*

进入 `_shuffle_layer_intranode()` 后，主计算流 `current_stream` 与专用远端流 `_remote_stream` 按图 4 协同推进：

主计算流先把本层主权重全量拷入本卡 `mirror`（`m.copy_(weight)`），随后下发第一道同步 `SHUFFLE_OPS.sync(ep)`。在 NPU 上该接口调用的是**流级设备栅栏** `aclshmemx_barrier_all_on_stream(stream.npu_stream)`（[shuffle_ops.py L186-L188](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L186-L188)），不阻塞 CPU 线程。这道栅栏 B1 确保全组每张卡的第 `L` 层旧权重都已写入 Mirror，防止快卡读到慢卡第 `L-1` 层的残留数据。

过 B1 后，`NpuUdmaShuffleOps.remote_read()` 在 `_remote_stream` 上插入 `remote.wait_stream(current)`，释放 GIL 提交 `_eplb.submit_read(...)` 发起 UDMA 单边 GET，并返回一个 `wait` 闭包。主计算流不等待远端完成，立刻执行 `plan.intra_copies` 把本地旧专家从 `mirror[src]` 拷到 `weight[dst]`。跨卡 UDMA 走片外互联，卡内拷贝走本卡 HBM 带宽，两条流并行重叠。

卡内拷贝完成后，主计算流调用 `wait()` 执行 `current.wait_stream(remote)` 等待远端拉取落稳。这里 `wait()` 闭包里显式写了一句 `_ = table`（[shuffle_ops.py L215-L219](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L215-L219)），保住 `submit_read` 异步上传的描述符表 `table` 引用，避免 Python 垃圾回收在 UDMA 核读完前释放该显存块。随后主计算流跑完 `plan.local_fills` 补齐重复槽位，再压第二道流级栅栏 B2（`aclshmemx_barrier_all_on_stream`），防止不需要远端拉取的快卡提前进入第 `L+1` 层覆写自己的 Mirror，踩坏其他卡仍在读取的第 `L` 层数据。

## 四、C++ 建表与 Ascend C UDMA 核源码拆解

### 4.1 主机侧 SoA 描述符表与 LPT 分片

如果对每个缺失专家的每张权重/Scale 张量单独启动一次 UDMA 核，EP64 单层就要发上百个小核。`udma_copy.cpp` 的 `prepare_dynamic_table()`（[L128-L214](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L128-L214)）把整层所有对端、所有张量的拉取任务打成一张紧凑连续的 `int64` **SoA（Structure of Arrays）表**，整层只发射 **1 个核函数**。

[![UDMA 核内部机制：SoA 描述符表、按字节降序分片与跨卡 VA 重定位](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/05-soa-descriptor-and-va-translation.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/05-soa-descriptor-and-va-translation.svg)

*图 5　左：主机侧 `prepare_dynamic_table` 校验连续无 padding、按 peer 分组并按字节降序排，压成紧凑 SoA 表异步上传；右：设备侧 `udma_copy.asc` 逐 block 独占 `(peer, qp)`，完成跨卡堆基址 VA 翻译并步长交错提交 `aclshmemi_udma_read`。*

建表时对每一对 `dst` / `src` 张量做连续无 padding 校验（核验 `is_contiguous()` 与 `dst.stride(0) * dst.element_size() == slot_bytes`），保证槽位地址能按 `base + slot * slot_bytes` 直接算出。接着把所有 `routes` 关联张量展开为 `(dst, src, bytes)` 并按 `src_rank` 分组，同组内按 `bytes` **降序排列**（LPT 最长任务优先）。因为大权重张量动辄几十 MB、Scale 只有几十 KB，降序配步长交错认领能让各 QP 先均分大块、再用小块填齐尾差。

每个对端实际唤醒的 QP 数由 `slice_count = min(configured_qp_num, max(1, ceil(count / 14)))` 决定（`DESCRIPTORS_PER_SLICE = 14`），描述符少于 14 条的对端只开 1 个 QP，其余 block 进核直接返回。最终 `descriptor_count`、`dst_table / src_table / size_table` 和 `peer_table / offset_table / slice_table` 拼进上限 `8,192` 个 `int64`（最多 64 KB）的 **Pinned CPU Tensor**，以 `non_blocking=True` 异步传至 `_remote_stream`，保证与随后的 UDMA 核同流保序。

### 4.2 Ascend C 核：Block 映射、跨卡 VA 重定位与单次 Quiet

`submit_read()` 以 `block_dim = peer_count * configured_qp_num` 启动核函数，每个 AI Vector block 独占一条 `(peer_index = block / qp_count, qp_idx = block % qp_count)` 通道（[udma_copy.asc L39-L56](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc#L39-L56)）：

```cpp
// csrc/eplb/asc/udma_copy.asc L39-L56
const int32_t peer = peer_table[peer_index];
const uint32_t start = offset_table[peer_index];
const uint32_t end = offset_table[peer_index + 1U];
auto udma_info = aclshmemi_udma_qp_info_fetch();
auto remote_mem = aclshmemi_udma_get_mem_info(udma_info, peer, qp_idx);
// 各 rank 的 heap VA 可以不同；UDMA 需要对端注册地址，不能使用本进程的 peer 映射。
const uint64_t local_heap = reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base);
const uint64_t remote_heap = remote_mem->addr;

for (uint32_t copy_index = start + qp_idx; copy_index < end; copy_index += slice_count) {
    const uint64_t row_bytes = size_table[copy_index];
    const uint64_t offset = static_cast<uint64_t>(src_table[copy_index]) - local_heap;
    __gm__ uint8_t *dst = reinterpret_cast<__gm__ uint8_t *>(dst_table[copy_index]);
    __gm__ uint8_t *src = reinterpret_cast<__gm__ uint8_t *>(remote_heap + offset);
    aclshmemi_udma_read<uint8_t, ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>(dst, src, peer, qp_idx, row_bytes);
}
aclshmemx_udma_qp_quiet(peer, qp_idx);
```

第 45–52 行处理的是**跨卡虚拟地址（VA）重定位**。主机往 `src_table` 里填的是本卡 Mirror 的虚拟地址；虽然所有 rank 按相同顺序调用 `aclshmem_malloc`，同一张权重在各卡 SHMEM 堆里的相对偏移 `offset` 完全一致，但不同进程的显存分配历史和地址空间布局不同，各卡 `heap_base` 往往不同。硬件 UDMA 读对端必须使用对端注册的真实基址 `remote_mem->addr`，因此核内先算 `offset = src_table[i] - local_heap`，再加 `remote_heap` 拼出合法源地址。

循环以 `start + qp_idx` 起步、步长 `slice_count` 连续异步提交 `aclshmemi_udma_read`，直到本 QP 的全部描述符都压入硬件队列后，只在循环外调用一次 `aclshmemx_udma_qp_quiet(peer, qp_idx)` 统一等待落盘，让 DMA 引擎充分流水。

编译时有一个头文件顺序约束（L10-L16）：SHMEM 1.7.0 的 `shmem_device_udma.h` 不是自包含的，必须按 `shmem_device_mte.h` → `shmem_device_cc.h` → `shmem_device_team.h` → `shmem_device_udma.h` 顺序引入，并用 `// clang-format off` 防止格式化器重排。

### 4.3 单机 MESH 4 QP 与跨机 CLOS 1 QP 策略

`udma_copy.asc` 里没有任何区分单机 8 卡和超节点 64 卡的分支，拓扑差异全部由主机侧 `configure_udma(peer_count)` 在初始化时一次确定（[udma_copy.cpp L52-L71](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L52-L71)）。

[![单机 MESH 4 QP vs 跨机 CLOS 1 QP 策略与 SGLang 迁移前置条件](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/06-mesh-vs-clos-qp-and-sglang-porting.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/06-mesh-vs-clos-qp-and-sglang-porting.svg)

*图 6　上：按对端数量自动切换单机 4 Direct MESH QP 与跨机 1 CLOS QP；下：SGLang Ascend 现行物理字节视图迁往 UDMA 需先满足的三项工程前提。*

当 `peer_count <= 8`（单机 8 卡内），单轮重排涉及的对端少，单对端 1 条 QP 打不满机内高速全互联，代码配置 `configured_qp_num = 4`，并调用 `aclshmemx_set_qp_net_layer` 把 `qp 0` 落到 `ACLSHMEM_NET_LAYER_0`、`qp 1/2/3` 落到 `ACLSHMEM_NET_LAYER_1` 分流打满带宽。当 `peer_count > 8`（64 卡超节点跨机域），本卡同时向几十个对端拉取，并行度已经靠 `peer_count` 撑起来，每对端只开 `1` 个 CLOS QP，既省 QP 上下文资源又减少交换网络拥塞。

## 五、原位映射切换与 SGLang 迁移对照

### 5.1 原位提交映射表与设备端指标汇总

全部 MoE 层搬完后，布局切换用三行原位 `copy_` 完成（[eplb/__init__.py L276-L278](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py#L276-L278)）：

```python
self.physical_to_logical_map.copy_(next_physical_to_logical_map)
self.logical_to_physical_map.copy_(next_logical_to_physical_map)
self.logical_count.copy_(next_logical_count)
```

权重由 UDMA 直写原槽位、三张映射表原位覆写，ACL Graph 捕获的指针全程不变，下一轮直接回放即可生效（静态图地址约束详见[《图捕获以后，为什么还能改权重，却不能随便换张量？》](graph-capture-tensor-storage.md)）。日志统计方面，`_log_rearrangement_metrics()` 让各卡只算自己负责那几层的 6 项指标，打包一次 `dist.reduce` 到 `rank 0`，再通过 `torch.stack(...).cpu()` 一次性搬回 CPU 打印，避免循环内多次 D2H 同步。

### 5.2 与 SGLang 现行 Ascend EPLB 的对照及迁移前提

对照 `sglang@c92a64a1` 与 `DeepInfer@70081482` 的 Ascend 950DT 动态 EPLB 实现：

| 对比维度 | SGLang Ascend 主线（`c92a64a1`） | DeepInfer Ascend 950DT（`70081482`） | 关键差异 |
| :--- | :--- | :--- | :--- |
| 统计采集与窗口更新 | 独立 Recorder 记录，配合防零记录与异步导出 | `update_eplb_step_tl` 单核捕入 Decode 静态图 + `preserve_statistics` 快照隔离 | 950DT Decode 步内零额外主机下发，天然隔绝预热污染 |
| 策略规划位置与目标 | 公共 Planner（支持热切换与自适应间隔演进） | 按 `layer % ep` 分片归约 + TileLang SimdVF 并行优化逐 step 峰值和 | 64 卡分摊算力，目标对齐单步木桶，`fp32 argsort` 避 AI CPU |
| 权重存储表示 | 已完成物理字节视图原位迁移（PR `#49701` 移除 NZ→ND 中转） | 要求第 0 维连续且无跨槽 padding | 两边在零格式中转与保图地址上一致 |
| 跨卡传输机制 | HCCL `batch_isend_irecv` 双边分块 P2P + `temp_buffers` 写回 | 2 MiB 对齐单层 SHMEM Mirror + 64 行 UDMA 单边 GET 直写目标槽 | UDMA 免双边配对与二次写回，且 `_remote_stream` 与卡内拷贝并行 |
| 跨卡同步方式 | 分块 `req.wait()` + 常规集合通信同步 | 两次流级设备栅栏 `aclshmemx_barrier_all_on_stream` | 不阻塞弱 aarch64 主机线程 |
| 拓扑自适应 | 依赖 HCCL 底层与 P2P chunk 配置 | `<=8` 对端用 4 MESH QP，`>8` 对端切 1 CLOS QP | 同一 64 行核通吃单机 EP8 与超节点 EP64 |
| 容错与平台覆盖 | 覆盖 Ascend 910C/950、支持 Elastic EP 缺卡过滤与 Canary 校验 | 专注 950DT 超节点域内快速路径（配通用 P2P 回退） | SGLang 生产护栏与多机型兼容性更全 |

把 DeepInfer 这套 UDMA 后端迁入 SGLang 的 Ascend 950DT 路径，需要补齐图 6 下半部分标出的三项前提：将 PR `#49701` 已落地的物理字节视图与 `stride(0) * elem_size == slot_bytes` 及 FP4/NZ 布局校验对接，确保张量连续无跨槽 padding；在启动分配 KV Cache 池前预先扣出 2 MiB 对齐的单层 SHMEM Mirror 显存预算，避免首次重排 OOM；在 950DT 域内通过 rank 0 广播 `uniqueid` 启动 ACLSHMEM UDMA，同时保留现有 HCCL 物理字节视图 P2P（含 Canary 校验与 Elastic EP 过滤）作为 Ascend 910C 与跨超节点场景的回退路径。

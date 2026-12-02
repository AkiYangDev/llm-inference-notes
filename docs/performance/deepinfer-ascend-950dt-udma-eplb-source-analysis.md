# 从 HCCL P2P 到 UDMA 单边搬运：DeepInfer 的 Ascend 950DT 动态 EPLB 全链路源码剖析

在 SGLang 的 Ascend 动态 EPLB 演进里，[物理字节视图重构](ascend-eplb-physical-storage-migration.md)已经拿掉了最拖后腿的整层 NZ→ND 格式中转，但跨卡搬运专家权重这一步，依然走的是 HCCL 双边批量点对点通信（`dist.batch_isend_irecv`）。一旦 EP 规模放大到 64 卡超节点，双边配对、分批防挂死、接收缓冲二次拷贝以及同步等待的开销就会逐渐显露出来。

DeepSeek 开源的 `DeepInfer` 在 Ascend 950DT 上走了另一条路：把整条动态 EPLB 链路从计数、规划到搬运尽量压在 NPU 设备端完成，并把权重传输层从双边 P2P 直接换成了 **SHMEM UDMA 单边拉取（One-Sided GET）**，最底层的 Ascend C 设备核只有 64 行，设计非常干净。

这篇笔记基于固定提交 `deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351` 与对照基线 `sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047`，顺着一轮专家换防的真实执行顺序，结合 6 张机制图把整条链路拆明白。哪怕之前没写过 Ascend C 或 SHMEM，也能按图看懂 QP、单边 GET、跨卡虚拟地址重定位和双流重叠是怎么配合的。如果你还不熟悉 EPLB 的基本概念，可以先读 [EPLB 零基础入门指南](../distributed/what-is-eplb-and-dynamic-eplb.md) 或按 [EPLB 专题目录](../distributed/eplb-study-guide.md) 跳读。

## 一、先看全景：Ascend 950DT 动态 EPLB 五阶段与核心差异

动态 EPLB 的目标很简单：统计最近一段时间各个逻辑专家有多热，重新决定谁多放副本、摆在哪张卡，再把对应的专家权重安全搬过去，最后切到新映射表。难点在于，这一切必须插在低延迟推理服务中间完成，既不能撑爆显存，也不能破坏静态图（ACL Graph）捕获好的张量地址。

### 1.1 一轮动态 EPLB 要走完哪五步

把 `DeepInfer` 的 EPLB 模块（主控 [deepinfer/model_executor/eplb/__init__.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py)、规划 [policy.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/policy.py)、搬运 [shuffle.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle.py) / [shuffle_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py) 和 C++/Ascend C 核 [udma_copy.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp) / [udma_copy.asc](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc)）串起来，整条链路正好分成五个阶段。

[![DeepInfer Ascend 950DT 动态 EPLB 五阶段全链路总览](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/01-eplb-end-to-end-pipeline.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/01-eplb-end-to-end-pipeline.svg)

*图 1　DeepInfer 在 Ascend 950DT 上的动态 EPLB 五阶段流水：前段全留设备端，中段走单层 SHMEM Mirror + UDMA 单边拉取，尾段原位覆写映射表保静态图地址不变。*

在进入具体代码前，有两个总控层细节很能体现生产味道（见 [eplb/__init__.py L124-L126](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py#L124-L126) 与 [parallel_state.py L191-L193](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/parallel_utils/parallel_state.py#L191-L193)）。一是**首次重排故意提前到正常周期的 1/4**（`initial_rearrangement_delay = max(1, interval // 4)`），服务刚启动时初始专家摆放是按序号平铺的，提前触发一次重排能尽早把冷启动不均衡压下去；二是判断走“域内快速路径”还是回退通用 P2P 的开关 `PG.is_within_nvl_domain()` 在 Ascend NPU 上直接返回 `True`，无论单机 EP8 还是超节点 EP64，950DT 一律走 SHMEM UDMA 路径，不会退回 HCCL P2P。

### 1.2 为什么要把 HCCL 双边 P2P 换成 UDMA 单边拉取

如果把一次专家权重搬运比作“两个仓库调货”，**双边 P2P** 就像打电话约好时间一对一交接：发件方 A 必须写一份发货单（`isend`），收件方 B 必须写一份完全对称的收货单（`irecv`），任何一方顺序错一点、漏掉一条，整组通信就会死锁；而且因为 A 的货架上还有别的仓库 C 要来拿的旧货，B 收到新货后不敢直接盖在自己的主货架上，得先卸到一块临时中转区（`recv_buffers`），等全组通完话再从临时区二次搬上主货架。

对照源码看非常直观。在 SGLang 的 [expert_location_updater.py L559-L592](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/eplb/expert_location_updater.py#L559-L592) 里，`_execute_p2p_ops` 必须按物理专家号范围分块提交 `batch_isend_irecv`（通过 `SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE` 防止大重排时设备侧通信队列积压挂死），每块逐一 `req.wait()`，最后再跑 `_execute_buffer2weight_copies` 把 `temp_buffers` 拷回 `routed_experts_weights`。在 DeepInfer 自己的跨机回退路径（[shuffle.py L218-L271](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle.py#L218-L271)）里，同样要按 `(src_rank - dst_rank) % groups` 分桶串行发 P2P，连卡内自己搬自己的专家也得先绕一圈 `recv_buffers`。

[![HCCL 双边批量 P2P 与 Ascend 950DT UDMA 单边拉取核心对比](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/02-hccl-p2p-vs-udma-get.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/02-hccl-p2p-vs-udma-get.svg)

*图 2　常规 HCCL 双边批量 P2P（需收发严格对称、分批防挂死与临时缓冲二次写回）对比 Ascend 950DT 单层 SHMEM Mirror + UDMA 单边 GET（接收端自主直写目标权重槽 + 双流重叠）。*

**UDMA 单边拉取（One-Sided GET）** 换了另一种交接方式。每张卡在开搬第 `L` 层之前，先把本卡这一层的旧权重顺手复制进一块对外开放的公共只读货架，叫 **SHMEM Mirror（镜像缓冲）**；等全组在设备流上对齐一次（确认大家的旧货都已经摆上公共货架），接下来的事发送方完全不用操心。接收方自己看着缺哪些专家，直接启动 Ascend 950DT 的硬件 **UDMA（Unified DMA）** 引擎，穿过高速互联把对端 Mirror 里的字节块**直接写进本卡的目标权重槽位**。因为本卡的旧权重已经安全躺在 Mirror 里供别人读取，主权重槽位可以放心直接覆盖，既省掉接收方的中转写回，又把发送方从复杂的双边配对里彻底解放出来。

## 二、前置半程：图内采集计数、按层分片归约与设备端并行规划

搬运跑得再快，如果前面每步计数拖慢了 Decode、或者 64 张卡凑在一起重复算 60 层布局，整轮更新照样不划算。DeepInfer 在搬运之前的两步里做了几处非常细的 Ascend 优化。

### 2.1 把计数塞进静态图里：单核 TileLang 算子与预热快照隔离

每跑完一层 MoE，路由算子会把本卡每个本地物理槽位收到的 token 数累加进 `expert_count[num_moe_layers, num_local_physical_experts]`。接下来要干三件事：把本步每层总 token 数记进负载均衡统计表 `_local_tokens_per_step`、把各专家计数写进环形历史窗口 `_expert_count_window[window_index]`，再把 `expert_count` 清零留给下一步。

如果在 Python 层每步发三四个 PyTorch 小算子，弱 aarch64 主机下发延迟会很扎眼。DeepInfer 用 TileLang-Ascend 写了一个 63 行的单核融合算子 [update_eplb_step.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/update_eplb_step.py)，在一个核函数里用 `SimtVF` 线程块一次做完归约求和、写入环形窗口、清零原计数，并在核末尾原地把 `window_index` 和 `stat_index` 指针加一取模，全程不需要任何 CPU 介入。

更关键的是它的调用位置（见 [v4_modules/mlp.py L565-L569](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L565-L569)）：Decode 阶段直接在**最后一层 MoE 前向结束时**调用 `expert_lb.update_step(False)`，让整个计数与滚动窗口更新直接被捕进 Decode 静态图里，平时的每一步 Decode 零额外主机下发。

不过把统计捕进静态图马上会带来一个经典坑：服务启动做预热（warmup）、捕获不同 batch 档位静态图、或者跑 `profile_decode_perf` 时，模型会空跑一堆假输入和全零 padding，把真实历史窗口污染掉（这也是 SGLang 早期[滚动窗口零记录排查](eplb-zero-record-rolling-window.md)遇到过的同类问题）。DeepInfer 的解法很干脆：写了一个上下文管理器 `@eplb.preserve_statistics()`（[eplb/__init__.py L491-L512](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py#L491-L512)），直接套在 `cuda_graph_runner.capture`、`dflash_cuda_graph_runner.capture` 和 `profile_decode_perf` 外面；进入前克隆保存全部 5 个统计张量，退出时全部原位 `copy_` 还原，保证预热和捕图不往线上窗口里留下一粒沙子。

### 2.2 按层分片归约与 TileLang 并行规划：为什么优化“每步最慢卡之和”

等步数攒够重排间隔，系统进入 `_rearrange_experts()`（[eplb/__init__.py L217-L260](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py#L217-L260)）。假如窗口长 `H = 1,000` 步、共 `L = 60` 层 MoE、每层 `E = 384` 个逻辑专家，如果先把整张 `[H, L, E]` 历史表在 64 张卡上做全归约，光工作区就要占掉几十上百 MB 显存，而且 64 张卡拿着同一份数据重复算 60 层布局非常浪费。

DeepInfer 把这一步拆成了“逐层归约 + 按层分片并行规划”，并且在优化目标上藏着一个很容易被忽略的差别。

[![按层分片并行规划与逐 Step 峰值和优化目标示意](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/03-layer-sharded-planning-and-peak-objective.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/03-layer-sharded-planning-and-peak-objective.svg)

*图 3　左：64 张卡按 `layer % ep_size` 分摊历史归约与 TileLang 规划，再一次 `all_gather` 拼回全局表；右：两步小算例展示为何按逐 step 峰值和比按窗口总和均值更贴近真实木桶耗时。*

顺着左半图看通信与内存账。`_aggregate_local_history()` 只申请一块**单层大小**的临时区 `scratch[H, E]`；外层循环逐层走过 `0..num_layers-1`，每张卡把本卡负责的那几个物理槽位的历史计数通过 `scatter_add_` 折算回对应的逻辑专家编号，然后调用 `dist.reduce(SUM)`，**只把第 `l` 层的结果发给 `owner = l % ep_size` 这一张卡**。等循环结束，EP64 里每张卡手上最多只握着 1 层（60 层分给 64 卡，有 4 张卡甚至分到 0 层）的完整逻辑热度历史。

接着进入 [policy.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/policy.py) 的 `schedule_experts_distributed()`，每张卡只对自己分到的那一两层跑设备端 TileLang-Ascend `SimdVF` 规划核（[tilelang_ops/asc/eplb_schedule.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/eplb_schedule.py)）。这套规划分成两步，目标函数不是把窗口总负载平均一下，而是直接最小化**历史每一步最慢那张卡的负载之和**：

\[
\min \sum_{\text{step } i=1}^{H} \max_{\text{rank } j} \sum_{e \in \text{rank } j} \text{load}(i, e)
\]

为什么要费劲保留全部 `H` 步的时间轴，而不是先把 `H` 步加总成一个数再分？看图 3 右侧的两步算例就明白了：把 A/C 放一块、B/D 放一块，两步总负载都是 220，看起来完全均衡，但第一步全压在 Rank 0、第二步全压在 Rank 1，真实木桶总耗时是 `200 + 200 = 400`；换成 A/B 与 C/D 搭配，每步最慢卡都是 110，总耗时直接掉到 `220`。具体实现上，先由 `eplb_replicate_gain_tl` 和 `eplb_replicate_apply_tl` 逐轮给“多加一个副本后能把单步峰值削掉最多”的逻辑专家发冗余槽位，再由 `eplb_batch_greedy_score_tl` 和 `eplb_batch_greedy_place_tl` 按各副本历史总负载降序遍历，每次试算塞进哪张未满的卡能让上式的逐 step 峰值总和增量最小。

这里还埋着一行极其真实的 Ascend 950DT 踩坑注释（[policy.py L82-L88](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/policy.py#L82-L88)）：排完新位置 `indices` 后，需要算一次逆排列来更新 `logical_to_physical_map`，代码故意写成 `indices.to(torch.float32).argsort(-1)`，注释直白写着**“float32 排序避免 int64 argsort 落到 NPU AI CPU”**。因为逻辑专家数只有几百个，转 `float32` 绝对精确，却能稳稳留在 AI Vector 核上跑，避开落回慢速 AI CPU 拖垮规划耗时。各卡算完自己负责的层后，把正向表、逆向表和副本计数拼成一条紧凑 `int32` 缓冲，一次 `dist.all_gather_into_tensor` 再 `transpose(0, 1)` 还原全局层序，整套规划便大功告成。

## 三、中段编排：单层 SHMEM Mirror、双流重叠与两道流级栅栏

拿到全网新旧映射表 `origin` 与 `current` 之后，就进入最核心的权重搬运阶段。DeepInfer 用 `ShuffleOps` 抽象了两种域内高速后端（[shuffle_ops.py L224](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L224)）：NVIDIA GPU 走 PyTorch Symmetric Memory IPC（`IpcShuffleOps`），Ascend NPU 走 ACLSHMEM UDMA（`NpuUdmaShuffleOps`）。下面逐行看 NPU 侧是怎么把显存占用、跨流并发和数据安全同时卡准的。

### 3.1 2 MiB 对齐的 Packed Mirror 与 ACLSHMEM 初始化流程

如果给 60 层 MoE 全部建一份 SHMEM 镜像，显存瞬间就会翻倍。DeepInfer 的设计非常克制：**只建一层大小的 Mirror，60 层逐层覆写复用**（[shuffle.py L124](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle.py#L124)），并且在首次重排触发 `_initialize_shuffle()` 时先调用 `torch.cuda.empty_cache()` 清出缓存碎片防 OOM。

每层专家通常不止一个张量，而是包含 `w13_weight`、`w2_weight` 以及各自对应的量化 `scale` 等多个张量。`NpuUdmaShuffleOps._mirror_layout()` 会把这一层所有张量按各自 `element_size()` 对齐后，首尾相接打包成一块连续字节大小 `packed_nbytes`；接着 C++ 侧的 `create_mirror()`（[udma_copy.cpp L81-L117](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L81-L117)）把总容量和每次分配都按 **`MIRROR_ALIGNMENT = 2 << 20`（2 MiB）** 向上对齐。

ACLSHMEM 进程组初始化则藏着三个很讲究的工程细节：
1. 如果一个模型里有多种不同层布局（多个 `ExpertLoadBalancer` 分组），`ExpertLoadBalancerManager` 会在初始化时先调用 `configure_mirrors()`，校核它们属于同一个 EP 组，并**提前把各组 2 MiB 对齐后的总容量加起来算好 `capacity_nbytes`**，因为 ACLSHMEM 的堆容量一旦初始化就不能中途扩容。
2. ACLSHMEM 并不认识 PyTorch 的 rank 映射，启动时由 EP 组内的 `rank 0` 调用 `aclshmemx_get_uniqueid()` 生成一个 bootstrap token，经 `dist.broadcast_object_list` 广播给同组所有 rank；初始化前 `load_bootstrap_plugins()` 还会通过 `dladdr` 找到 `libshmem.so` 所在目录，主动 `dlopen(..., RTLD_NOW | RTLD_GLOBAL)` 加载同目录下的 `aclshmem_bootstrap_config_store.so` 和 `aclshmem_bootstrap_uid.so` 两个插件，避免运行时找不到符号。
3. 随后通过 `aclshmemx_init_attr` 指定引擎类型为 `ACLSHMEM_DATA_OP_UDMA`，调 `aclshmem_malloc` 划出这块共享内存，并用 `at_npu::native::from_blob` 包装成一个字节 `Tensor` 返给 Python 层；Python 层再按前面算好的 `offsets` 切片 `view(weight.dtype).view(weight.shape)` 恢复出原汁原味的张量列表。上层调用代码完全感觉不到底层是一块打包好的 SHMEM 裸内存。

### 3.2 一层权重换防的四步接力：怎么重叠搬运又不踩数据竞争

进入单层搬运前，`_IntranodePlan.prepare()`（[shuffle.py L85-L112](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle.py#L85-L112)）会先把本卡第 `L` 层要做的活拆成三张极简清单：
- `intra_copies`：新布局要的专家本卡原本就有（只是换了槽位号），直接卡内搬运，绝不走跨卡通信。
- `routes`：本卡原本没有、必须跨卡拉的专家。如果同一专家有多张卡都持有，用确定性函数 `_paired_sender()` 把多个接收方均匀摊到各个发送方，避免全组扎堆去拉同一张卡形成热点；更关键的是，**哪怕本卡新布局里要放 2 份同一个热点专家，也只给它的第一个目标槽位建 1 条跨卡路由**。
- `local_fills`：上述重复槽位在跨卡拉回第一份之后，在本卡 HBM 里就地复制补齐。

清单排好后，`_shuffle_layer_intranode()` 沿着两条 NPU 流（主计算流 `current_stream` 和专用的 `_remote_stream`）精准走完四步接力。

[![单层 SHMEM Mirror 的四步接力、双流重叠与两道流级栅栏](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/04-single-layer-mirror-and-dual-stream.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/04-single-layer-mirror-and-dual-stream.svg)

*图 4　`_shuffle_layer_intranode` 单层双流执行时间线：两道 `aclshmemx_barrier_all_on_stream` 守住 Mirror 读写安全，`_remote_stream` 跑 UDMA GET 时主流行并发跑 `intra_copies`。*

对照图 4 看一遍这四步，几乎每一行代码都有它的硬理由：

第一步，把本层主权重全量拷入本卡 `mirror`（`m.copy_(weight)`），然后触发第一道同步 `SHUFFLE_OPS.sync(ep)`。注意在 NPU 上它调用的不是阻塞 CPU 的 `dist.barrier`，而是**流级设备同步** `aclshmemx_barrier_all_on_stream(stream.npu_stream)`（[shuffle_ops.py L186-L188](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L186-L188)），主机线程零等待继续往后发射指令。这道栅栏 B1 保证全组每张卡的第 `L` 层数据都已经落进 Mirror，否则早启动的卡就会从慢卡 Mirror 里读到第 `L-1` 层的残余权重。

第二步是**双流重叠**的核心所在。`NpuUdmaShuffleOps.remote_read()` 先在专用远端流 `_remote_stream` 上插一道 `remote.wait_stream(current)`（确保等主流行过了栅栏 B1），然后在 `_remote_stream` 上释放 GIL 提交 `_eplb.submit_read(...)` 发起 UDMA 单边拉取，函数立刻返回一个 `wait` 闭包给调用方。紧接着，主流行不等远端拉完，立刻开始执行 `plan.intra_copies`，把本卡原本就有的专家从 `mirror[src]` 拷到 `weight[dst]`。因为跨卡 UDMA 走的是片外互联通道、卡内复制走的是本卡 HBM 带宽，两条流互不打架，卡内搬运的时间直接被藏进了远端拉取里。

第三步，主流行跑完卡内拷贝后调用 `wait()`，里面执行 `current.wait_stream(remote)` 等远端流上的 UDMA 拉取全部落稳。这里有一个极易漏看的内存安全细节（[shuffle_ops.py L215-L219](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L215-L219)）：`submit_read` 会在设备侧申请一张临时描述符表 `table`，异步传给 UDMA 核后就返回了；`wait()` 闭包里特意写了一句 `_ = table` 显式持有引用，防止 Python 垃圾回收在 UDMA 核还没读完 `table` 时就把这块显存还给分配器覆写掉。

第四步，主流行跑 `plan.local_fills` 在本卡内补齐同一专家的其余副本槽位，最后再压一道流级同步 `SHUFFLE_OPS.sync(ep)`（栅栏 B2）。这道 B2 同样绝对不能省：假如有张卡本层不需要拉任何远端专家、瞬间跑到第 `L+1` 层开始往 Mirror 里写新数据，而另一张卡的 UDMA 还在读它第 `L` 层的 Mirror，没有 B2 就会发生静默数据踩踏。两道流级栅栏一前一后，把单层 Mirror 复用的读写边界锁得严严实实。

## 四、最底层源码：钻进 `udma_copy.cpp` 与 `udma_copy.asc`

看清了 Python 层的双流编排，现在真正钻进 C++ 宿主建表和 64 行 Ascend C 设备核里，看看一次 `submit_read` 到底怎么驱动 Ascend 950DT 的硬件 UDMA 通道。

### 4.1 主机侧怎么把多张权重压成一张紧凑 SoA 描述符表

如果对每个缺失专家的每一张权重/Scale 张量都单独发射一次 UDMA 核函数，EP64 一层下来要发上百个小核，调度开销立刻反客为主。`udma_copy.cpp` 里的 `prepare_dynamic_table()`（[L128-L214](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L128-L214)）把整层所有对端、所有张量的拉取任务一次打包成一张扁平连续的 `int64` **SoA（Structure of Arrays）表**，整层只需发射 **1 个核函数**。

[![UDMA 核内部机制：SoA 描述符表、按字节降序分片与跨卡 VA 重定位](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/05-soa-descriptor-and-va-translation.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/05-soa-descriptor-and-va-translation.svg)

*图 5　左：主机侧 `prepare_dynamic_table` 校验连续无 padding、按 peer 分组并按字节降序排，压成紧凑 SoA 表异步上传；右：设备侧 `udma_copy.asc` 逐 block 独占 `(peer, qp)`，完成跨卡堆基址 VA 翻译并步长交错提交 `aclshmemi_udma_read`。*

建表过程做了四道很细致的打磨。首先是对每一对 `dst`/`src` 张量做严格的物理连续校验：不仅检查 `is_contiguous()`，还显式核验 `dst.stride(0) * dst.element_size() == slot_bytes`，确保每个专家槽位之间没有任何隐形 padding，可以直接按 `base + slot * slot_bytes` 算裸地址。

其次，把所有 `routes` 关联到的张量全部展开为 `(dst, src, bytes)` 三元组并按发送方 `src_rank` 分组；在同一个对端组内部，按 `bytes` **从大到小降序排序**（经典的 LPT 最长任务优先调度）。因为一个专家的权重张量动辄几十 MB、而它的缩放系数 `scale` 可能只有几十 KB，降序排列再配合核内的步长交错认领，就能保证几个 QP 先把大块头均匀啃掉、最后拿小块填齐尾差，不至于某一个 QP 倒霉揽下全部大权重变成慢腿。

再次，计算每个对端真正需要唤醒几个 QP：`slice_count = min(configured_qp_num, max(1, ceil(count / 14)))`（常量 `DESCRIPTORS_PER_SLICE = 14`）。假如某个对端只需要拉 1 个专家的 4 张张量，不足 14 条描述符，就只启用 1 个 QP，多余的 block 进核直接 `return`，省掉无意义的 QP 建链与 `quiet` 轮询。

最后，把 `descriptor_count`、三段连续数组 `dst_table / src_table / size_table` 以及按对端索引的 `peer_table / offset_table / slice_table` 全部拼进一个上限 `8,192` 个 `int64`（最多 64 KB）的 **Pinned CPU Tensor**，用 `non_blocking=True` 异步传到 `_remote_stream` 上，既保证了和后续 UDMA 核在同流上严格保序，又避免普通分页主机内存被提前释放。

### 4.2 64 行 Ascend C 核干了什么：Block 映射、跨卡 VA 重定位与单次 Quiet

主机把 SoA 表送进设备后，`submit_read()` 以 `block_dim = peer_count * configured_qp_num` 启动整个核函数（[udma_copy.asc L39-L56](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc#L39-L56)），核心循环只有十几行：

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

对于没写过 SHMEM 的读者，这十几行里最值得细品的是第 45–52 行的**跨卡虚拟地址（VA）重定位**。

为什么主机往 `src_table` 里填的是本卡 Mirror 的地址，到了设备核里却不能直接拿它去读对端？原因很实际：所有 rank 都用同样的顺序调用 `aclshmem_malloc` 划出了一模一样布局的 Mirror，所以**同一张权重在每张卡 SHMEM 堆里的相对偏移量 `offset` 是完全相同的**；但不同进程的操作系统地址空间随机化（ASLR）或显存分配历史不同，每张卡的 SHMEM 堆起始虚拟地址 `heap_base` 往往不一样。硬件 UDMA 引擎读对端时，认的是对端注册好的真实远端基址 `remote_mem->addr`。因此设备核先用 `src_table[i] - local_heap` 还原出相对偏移 `offset`，再加上 `remote_heap`，才拼出对端物理内存里真正合法的源地址。

地址换算清楚之后，循环按 `start + qp_idx` 起步、步长 `slice_count` 交错认领属于本 QP 的每一条描述符，连续异步下发 `aclshmemi_udma_read`，直到本 QP 的所有读请求全压进硬件队列后，**只在循环外面调一次 `aclshmemx_udma_qp_quiet(peer, qp_idx)`** 统一等这批读操作全部落进本卡 HBM。把多次小同步合并成一次 `qp_quiet`，让硬件 DMA 引擎充分流水，吞吐自然拉得起来。

另外，文件开头 L10-L16 还留了一条极实用的编译踩坑注释：SHMEM 1.7.0 的 `shmem_device_udma.h` 头文件不是自包含的，必须严格按顺序先引入 `shmem_device_mte.h`、`shmem_device_cc.h`、`shmem_device_team.h` 再引入 `shmem_device_udma.h`，且要用 `// clang-format off` 锁住防止代码格式化器把顺序打乱编译报错。

### 4.3 单机 4 QP（MESH）vs 跨机 1 QP（CLOS）：为什么核函数完全不感知拓扑

读者可能会问：同样是 Ascend 950DT，Prefill 跑在单机 8 卡（EP8），Decode 跑在超节点 64 卡（EP64），底层网络一个是机内直连 MESH，一个是跨机交换 CLOS，为什么 `udma_copy.asc` 里连一行判断单机还是跨机的代码都没有？

秘密就在主机侧的 `configure_udma(peer_count)`（[udma_copy.cpp L52-L71](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L52-L71)）：

[![单机 MESH 4 QP vs 跨机 CLOS 1 QP 策略与 SGLang 迁移前置条件](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/06-mesh-vs-clos-qp-and-sglang-porting.svg)](../../assets/deepinfer-ascend-950dt-udma-eplb-source-analysis/06-mesh-vs-clos-qp-and-sglang-porting.svg)

*图 6　上：按对端数量自动切换单机 4 Direct MESH QP 与跨机 1 CLOS QP；下：SGLang Ascend 现行物理字节视图迁往 UDMA 需先满足的三项工程前提。*

当 `peer_count <= 8`（单机 8 卡以内），因为一次重排涉及的对端总数很少，单对端之间只开 1 条 QP 很难把机内高速全互联打满，代码自动配置 `configured_qp_num = 4`，并调用 `aclshmemx_set_qp_net_layer` 把 `qp 0` 落到 `ACLSHMEM_NET_LAYER_0`、`qp 1/2/3` 落到 `ACLSHMEM_NET_LAYER_1`，靠多 QP 分流吃满直连带宽。而一旦 `peer_count > 8`（进入 64 卡超节点跨机域），本卡一次重排同时向几十个对端拉取专家，并发度已经靠 `peer_count` 撑起来了，此时每个对端只开 `1` 个 CLOS QP，既节省硬件 QP 上下文资源，又避免跨机交换网络里过多并发流互相撞包拥塞。拓扑差异在初始化时一次消化完，设备核只需要按 `(peer_count, qp_count)` 机械拆块，简洁又好维护。

## 五、收尾切换与 SGLang 迁移对照：静态图安全与三道落地门槛

### 5.1 原位提交映射表与设备端指标汇总

60 层权重全部搬完后，最后一步切换新布局只有三行代码（[eplb/__init__.py L276-L278](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py#L276-L278)）：

```python
self.physical_to_logical_map.copy_(next_physical_to_logical_map)
self.logical_to_physical_map.copy_(next_logical_to_physical_map)
self.logical_count.copy_(next_logical_count)
```

和前面 UDMA 直写原权重槽位一样，这三张映射表也全部走**原位 `copy_`**，绝不重新赋值替换 Tensor 对象。于是被捕获在 ACL Graph 里的 MoE 路由核和 MegaMoE 算子，下一次回放时沿着完全没变的显存指针读下去，自然就读到了新布局和新权重，全程零重捕图（关于静态图地址约束的底层原理，可对照阅读[《图捕获以后，为什么还能改权重，却不能随便换张量？》](graph-capture-tensor-storage.md)）。

连打日志也没有放过主机同步优化。`_log_rearrangement_metrics()` 让每张卡只计算自己负责那几层的 6 项均衡指标（如平均负载、每步最慢卡均值、历史峰值），打包一次 `dist.reduce` 汇总到 `rank 0`，再把 6 个标量 `torch.stack(...).cpu()` **一次性搬回主机打印**，避免循环里触发几十次零碎的 D2H 同步。

### 5.2 对照 SGLang 现行 Ascend EPLB：把 UDMA 迁过来要补齐哪三块拼图

把 SGLang `c92a64a1` 的现行 Ascend 动态 EPLB 与 DeepInfer `70081482` 的 950DT 路径并排摆在一起，各自的优势和差距非常清楚：

| 对比维度 | SGLang Ascend 现行主线（`c92a64a1`） | DeepInfer Ascend 950DT（`70081482`） | 工程差异点 |
| :--- | :--- | :--- | :--- |
| 统计采集与窗口更新 | 独立 Recorder 记录，逐步完善防零记录与异步导出 | `update_eplb_step_tl` 单核捕入 Decode 静态图 + `preserve_statistics` 快照隔离 | 950DT 路径在 Decode 步内零额外主机下发，天然隔绝预热污染 |
| 策略规划位置与目标 | 公共 Planner（含热切换与自适应间隔演进） | 按 `layer % ep` 分片归约 + TileLang SimdVF 并行优化逐 step 峰值和 | 64 卡分摊算力，目标直接对齐每步同步木桶，用 `fp32 argsort` 避 AI CPU |
| 权重存储表示 | 已完成物理字节视图原位迁移（PR `#49701` 移除 NZ→ND 中转） | 要求第 0 维连续且无跨槽 padding | 两边在“零格式中转、保静态图原位地址”上方向一致 |
| 跨卡传输机制 | HCCL `batch_isend_irecv` 双边分块 P2P + `temp_buffers` 写回 | 2 MiB 对齐单层 SHMEM Mirror + 64 行 UDMA 单边 GET 直写目标槽 | UDMA 免双边配对与接收端二次写回，且 `_remote_stream` 与卡内拷贝并行 |
| 跨卡同步方式 | 分块 `req.wait()` + 常规集合通信同步 | 两次流级设备同步 `aclshmemx_barrier_all_on_stream` | 不阻塞弱 aarch64 主机线程 |
| 拓扑自适应 | 依赖 HCCL 底层与 P2P chunk 大小配置 | `<=8` 对端用 4 MESH QP，`>8` 对端切 1 CLOS QP | 同一 64 行设备核通吃单机 EP8 与超节点 EP64 |
| 容错与平台覆盖 | 覆盖 Ascend 910C/950、支持 Elastic EP 缺卡过滤与 Canary 校验 | 专注 950DT 超节点域内快速路径（配通用 P2P 回退） | SGLang 生产护栏与多机型兼容性更完整 |

如果想把 DeepInfer 这套 SHMEM UDMA 传输后端移植进 SGLang 的 Ascend 950DT 路径，图 6 下半部已经把必须先对齐的三道门槛标了出来。第一道是**连续无 padding 的专家张量契约**，SGLang 通过 PR `#49701` 的物理字节视图与打包字节边界校验已经把地基铺平了大半，接入时只需把 `stride(0) * elem_size == slot_bytes` 和 FP4/NZ 布局校验对接好即可；第二道是**单层 2 MiB 对齐 SHMEM Mirror 的显存预算**，需要在启动分配 KV Cache 池之前就把单层 Mirror 容量提前扣掉，避免运行到首次重排时触发 OOM；第三道是**ACLSHMEM 生命周期与多平台回退**，在 Ascend 950DT 域内通过 rank 0 广播 `uniqueid` 拉起 UDMA 通道，同时把现有的 HCCL 物理字节视图 P2P（含 Canary 校验与 Elastic EP 过滤）完整保留，作为 Ascend 910C 和跨超节点场景的兜底实现。这样两边取长补短，既保留 SGLang 完整的生产验收与自适应间隔能力，又把 950DT 上最硬核的单边搬运红利吃下来。

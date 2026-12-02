# 三图共享内存池与 ZOS 异步调度：DeepInfer 如何在 Ascend 950DT 压掉 23 ms Decode 里的主机气泡

DeepSeek-V4.1-Flash 在 `950DT-PC16 UBL128` 线上 Decode 的单用户输出速度是 137.9 tps，换算成单 token 间隔只有 **7.25 ms**。开启投机解码（DSpark，每步平均接受约 3.2 个 token）后，留给一整轮 Decode 步骤的总时间预算只有 **23 ms 左右**。

在这 23 ms 里，系统要依次完成四件事：40 余层主模型验证前向、词表投影叠加 `top_p / top_k` 与 JSON 结构化输出（xgrammar）掩码及拒绝采样、DFlash 草稿模型前向生成下一轮候选、以及 CPU 侧的结果回传、序列状态更新和下一轮合批。Ascend 950DT 搭配的 aarch64 主机单核发射能力弱于高端 x86，如果只把主模型捕获进 ACLGraph，采样、结构化输出或草稿退回逐核下发的 Eager 模式，或者每步末尾等 NPU 算完再由 CPU 做后处理，单是主机发射和同步等待就会在这 23 ms 里切出几毫秒空泡。

翻完 DeepInfer 的调度与图捕获源码，能看到它不是靠单一技巧解决的，而是把三块机制咬合在了一起：用**三图共享内存池**把主模型、TargetSampling 和 DFlash 串成一条同流回放链，避免大词表 FP32 `logits` 重复占 HBM；用 **ZOS（Zero-Overhead Scheduling）** 把第 `N-1` 步的后处理整段藏进第 `N` 步的主模型前向，并用设备端小核修补滞后一步的输入 token 与长度；再用 **`MappedHostMemoryTensor` 与锁页同址映射**打通主机与 NPU 的双向零拷贝，省掉结构化输出掩码 H2D 和采样结果 D2H，配合图外事件与 `forbid_cuda_sync()` 守住竞态和零同步底线。

本文引用的源码固定在 `deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351` 与 `sgl-project/sglang@c92a64a1e0ae0b5ccdff58ca5a16f182794d3047`。

## 一、23 ms 预算里的两类主机气泡

先算一笔具体的账。按 950DT 线上稳态约 54 并发、DSpark `nextn=5`（每条请求送主模型验证 1 个基准位置加最多 5 个草稿位置）估算，主模型每步处理的 token 行数 `total_q` 大约在 200 到 324 之间。整步 23 ms 中，主模型 40 余层计算和通信本身就会占去大头，留给后半段采样、草稿和主机调度的余量本来就只有几毫秒。

如果沿用常见的“主模型入图 + 采样和结构化输出走 Eager + 步末同步后处理”结构，时间线上会出现两块明显的 NPU 空等：

1. 后半段几十个小算子逐个从 Python/C++ 发射到 NPU，还夹杂着把 xgrammar bitmask 从主机拷到显存、把采样结果和接受计数从显存拷回主机的同步点。在 aarch64 主机上，单次发射延迟被放大，设备队列常常被抽干，出现碎片化的算子间隔。
2. 第 `N` 步全部算完之后，CPU 才开始调用 `synchronize()` 拿回结果，更新每条请求的 token 历史、推进结构化输出状态机、把结果写回网络队列，然后再做第 `N+1` 步调度与元数据打包。整段 CPU 串行工作期间，64 卡超节点上的 NPU 都在原地空转。

[![传统同步局部入图与 DeepInfer 三图加 ZOS 流水线时间线对比](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/01-sync-vs-three-graph-zos-timeline.svg)](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/01-sync-vs-three-graph-zos-timeline.svg)

*图 1　常见局部入图加同步后处理会在后半段与步间留出 NPU 空泡；DeepInfer 用三套顺序回放的设备图消灭后半段发射碎片，并用 ZOS 把 `Post-Process(N-1)` 与 `Main(N)` 完全重叠。*

要同时消掉这两块气泡，后半段采样、掩码与草稿必须全部留在设备图里，同时 CPU 必须不等第 `N-1` 步结算完就先把第 `N` 步的主模型图发出去。这两条要求各自引出一个更具体的工程问题：三套设备图怎么避免把 HBM 撑爆？CPU 连第 `N-1` 步吐了什么字、接受了几个草稿都还不知道，第 `N` 步怎么能把输入拼对？下面按代码执行顺序逐层拆开。

## 二、三图共享内存池：Main、TargetSampling 与 DFlash 的边界设计

### 2.1 为什么拆成三张图，而不是录成一张整图

把主模型、采样和草稿全入图时，第一个直觉可能是“直接录成一张大 ACLGraph”。DeepInfer 刻意拆成三张独立但同流串行回放的图（[model_runner.py L534-L602](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L534-L602)），背后有两个现实约束。

第一个约束是**分档维度不同**。主模型图（`CudaGraphRunner`）和采样验证图（`TargetSamplingCudaGraphRunner`）处理的输入行数取决于本步所有请求待验证 token 的总和 `total_q`，两套图共用同一套 `build_graph_batch_sizes(max_batch_size, interval=8)`（先 1、2、4 幂次递增，随后按步长 8 到上限，见 [cuda_graph_runner.py L42-L52](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L42-L52)）。而 DFlash 草稿图（`DFlashCudaGraphRunner`）每条请求固定只产出下一轮草稿，它的计算维度是**活跃请求数 `req_cnt`**（上限 `max_num_seqs`，见 [dflash_cuda_graph_runner.py L33-L38](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/dflash_cuda_graph_runner.py#L33-L38)）。尤其开启变长投机验证后，同一个 `req_cnt` 可能对应十几种不同的 `total_q`，硬合成一张图会导致笛卡尔积级别的图档数量爆炸。

第二个约束来自 **ZOS 的重叠窗口**。在 ZOS 模式下，CPU 是在发出图 1（主模型）**之后**、发出图 2（TargetSampling）**之前**，才去执行第 `N-1` 步的后处理并推进第 `N` 步的 xgrammar 掩码状态机。如果图 1 和图 2 焊死在一张图里，CPU 就失去了在主模型前向期间准备第 `N` 步结构化输出 bitmask 和采样控制参数的窗口。

### 2.2 逆序捕获与 `graph_memory_pool` 显存分时复用

拆成三张图之后，最直接的风险是显存膨胀。以 324 行验证输入、129,280 词表计算，仅 TargetSampling 里的一份 FP32 `logits` 张量就占 `324 × 129,280 × 4 B ≈ 168 MB`（若词表扩到 248,320 则超过 320 MB）；如果三套图各自维护独立图内存池，每个档位又独立持有临时激活，HBM 会被迅速吃掉，直接压低 950DT 本就吃紧的单卡并发上限。

DeepInfer 的解法非常克制：三套图在启动捕获时**严格按顺序接力，共用同一个 `graph_memory_pool` 和同一条 `graph_stream`**（[model_runner.py L558-L593](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L558-L593)）：

```python
# deepinfer/worker/model_runner.py L558-L593 (节选)
main_graph_runner = self.cuda_graph_runner
assert main_graph_runner.graphs, "main model CUDA graphs must be captured before target sampling graphs"
self.target_sampling_cuda_graph_runner.capture(
    self.model.sampler.target_sampling,
    self.model.MTP_module.mtp_info_pool if self.nextn else None,
    embedding=self.model.lm_head.weight,
    hidden_states=self.model.allocate_output(self.target_sampling_cuda_graph_runner.max_batch_size).hidden_states,
    graph_memory_pool=main_graph_runner.graph_memory_pool,
    graph_stream=main_graph_runner.graph_stream,
)
...
self.dflash_cuda_graph_runner.capture(
    dflash_model,
    kv_caches,
    main_input_metadata=main_graph_runner.graphs[max(main_graph_runner.graphs)].input_metadata_device,
    graph_memory_pool=main_graph_runner.graph_memory_pool,
    graph_stream=main_graph_runner.graph_stream,
)
```

捕获循环还有两处关键细节。首先，三套 runner 全部采用 `for batch_size in reversed(self.batch_sizes)` **从最大档位往小档位逆序捕获**（[cuda_graph_runner.py L105-L142](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L105-L142)）。最大档位第一次录图时向分配器申请峰值临时显存并取出句柄 `self.graph_memory_pool = graph.pool()`，后面所有小档位主模型图、全部 TargetSampling 图以及全部 DFlash 图都复用这块池子。因为三套图回放时在同一条流上严格串行，图 1 执行完释放层间激活后，图 2 里的数百 MB FP32 `logits` 和图 3 的草稿激活直接覆写同一块物理显存，总额外显存开销被压到接近零。

[![三图共享内存池与池外持久 I/O 边界](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/02-three-graph-shared-memory-pool.svg)](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/02-three-graph-shared-memory-pool.svg)

*图 2　三套设备图分时复用同一个 `graph_memory_pool` 承载层间激活与 FP32 `logits`，而跨图交接和跨步留存的 I/O 缓冲全部放在池外。*

反过来，凡是需要**跨图交接**或**活到下一步后处理**的张量，都绝不能落在 `graph_memory_pool` 内部（[target_sampling_cuda_graph_runner.py L36-L41](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L36-L41) 的注释专门把这条边界写死了）：

| 存储位置 | 具体张量 | 为什么必须放在这里 |
| :--- | :--- | :--- |
| 池内（`graph_memory_pool`） | 主模型层间激活、TargetSampling FP32 `logits`、DFlash 层间激活 | 生命周期严格限于单张图内部，同流串行天然无冲突，复用省显存 |
| 池外（NPU 持久缓冲） | `input_metadata_device`、`TargetSamplingCudaGraphRunner.hidden_states`、`TargetSamplingInputs`、`sampled_token_ids_gpu`、`last_valid_offset`、`MTPDecodeInput` | 需要在图 1→图 2→图 3 之间交接，或留到下一步 ZOS 设备端拼接 |
| 池外（Pinned CPU 持久缓冲） | `SoMaskBuffer.bitmask / row_mask`、`TargetSamplingOutput` CPU 视图、`MTPInfoPool` CPU 视图 | 由 CPU 与 NPU 跨总线共享，且后处理要延迟到下一步才读取 |

图 1 和图 2 之间的交接也尽量避免多余拷贝。[target_sampling.py L400-L408](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L400-L408) 在进入图 2 前，直接把 `gather` 的输出目标指向图 2 固定绑定的 `graph_runner.hidden_states[:total_q]`，图 2 回放入口只做一行指针断言 `assert hidden.data_ptr() == self.hidden_states.data_ptr()`（[target_sampling_cuda_graph_runner.py L125](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L125)）。随后调用单个 TileLang 核 [asc/prepare_verification_input.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_verification_input.py#L58-L110)，在一次核启动里把每条请求的 `temperature`、`top_p`、`top_k`、`seq_seeds`、`stop_token_ids` 和 `so_mask` 展开到行级输入缓冲，同时把超出 `src_total_q` 的图填充行填成中性参数（`temperature=1.0`、`top_p=1.0`、`top_k=-1`、`row_to_req=-1`、`is_verify=False`、`dst_so_mask=False`），再直接 `data.graph.replay()`。

在 Ascend 950DT 上录图还有两处平台特化需要注意：一是 ACLGraph 当前不支持 `keep_graph=True`，所以 [cuda_graph_runner.py L126](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cuda_graph_runner.py#L126) 显式按 `PLATFORM.is_gpu` 分支，NPU 上直接构造 `torch.cuda.CUDAGraph()`（依赖底层兼容层映射到 `torch.npu.NPUGraph`），同时 [graph_timer_asc.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/graph_timer/graph_timer_asc.cpp#L7-L19) 的图内探针计时在 NPU 上为空实现；二是开启 ZOS 后，[model_runner.py L80](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L80) 把主模型图的 `input_on_device` 设为 `True`，图 1 内部跳过 `input_metadata_device.recursive_copy_(input_metadata_source)`，直接消费已在设备端修正好的元数据。

## 三、ZOS 零开销异步调度：把后处理藏进下一步前向

三图解决的是“设备端发射碎片”，ZOS 解决的是“步与步之间 CPU 串行卡住 NPU”。

### 3.1 `Worker.execute_model_step()` 的四阶段循环

DeepInfer 没有为同步模式和 ZOS 异步模式维护两套割裂的主循环，而是把所有步骤（Prefill/Decode、ZOS 开/关、空载 placeholder）都收敛进 [worker.py L89-L197](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L89-L197) 的同一个四阶段入口：

```python
# deepinfer/worker/worker.py L114-L197 (节选)
# 1. forward curr step
if self.is_driver_worker and not is_placeholder:
    total_q = sum(seq.seqlen_q for seq in seq_metadata_list) if is_prompt else scheduler_outputs.num_batched_tokens
    if not is_prompt:
        correction = self._correct_seqlens_qk(seq_metadata_list, total_q)
main_model_output = self.model_runner.execute_main_model(
    seq_metadata_list, self.gpu_cache, metadata_zos=metadata_zos, total_q=total_q
)

# 2. post process prev step（此时 NPU 正在跑第 N 步主模型 40+ 层）
request_outputs = self._post_process_step(self.prev_step_state)

# 3. sample curr step（先等变长 seqlens_q 写回 CPU，再发射图 2 与图 3）
if correction is not None:
    if correction.ready_evt is not None:
        correction.ready_evt.synchronize()
    scheduler_outputs.update_metadata_for_sampling_zos(
        seq_metadata_list, correction.seqlens_q_cpu, correction.metadata_zos.remap_cpu, self.nextn
    )
sampler_output = self.model_runner.execute_sample(...)

sample_end_evt = torch.cuda.Event(enable_timing=True)
sample_end_evt.record()
curr_step_state = WorkerStepState(..., sample_end_evt=sample_end_evt, ...)

# 4. ZOS 延迟结算：只存状态不 synchronize，直接返回调度第 N+1 步
if not envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING:
    sample_end_evt.synchronize()
    request_outputs = self._post_process_step(curr_step_state, skip_sync=True)
else:
    self.prev_step_state = curr_step_state
```

把这四步摊到时间轴上看，效果一目了然：

[![Worker.execute_model_step 四阶段异步执行环](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/03-zos-four-stage-ring.svg)](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/03-zos-four-stage-ring.svg)

*图 3　`execute_model_step()` 的四阶段循环：第 1 步把主模型图发射出去后，第 2 步立刻在 CPU 结算第 `N-1` 步，第 3 步紧接着补上采样与草稿图，第 4 步记录事件后立刻返回。*

只要第 2 步的 CPU 后处理耗时短于第 1 步主模型在 NPU 上跑 40 余层的时间（十余毫秒对一两毫秒，余量非常充裕），NPU 算完图 1 时，图 2 和图 3 已经排在流里等着了；等 NPU 算图 2 和图 3 时，CPU 已经退出 `execute_model_step()` 回到外层 `LLMEngine` 调度第 `N+1` 步并准备下轮 `remap` 索引。稳态下整个 NPU 执行流首尾相接，几乎看不到主机空泡。

这里还有一条容易踩坑的对象生命周期契约：[zos_status.py L10-L12](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/zos_status.py#L10-L12) 要求 `WorkerStepState` 必须一直持有上一步的 `seq_metadata_list`，直到下一步第 2 步的 `_post_process_step()` 真正做完后处理，才由引擎把序列元数据归还对象池；而第 4 步返回前会主动 `del input_metadata, model_output`（[worker.py L186](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L186)），在设备仍在执行时提前解除 Python 侧的引用，减少内存占用和 GC 抖动。

### 3.2 CPU 滞后一步时，设备端怎样把输入拼对

异步调度带来一个绕不过去的数据依赖问题：CPU 在准备第 `N` 步输入时，第 `N-1` 步的采样和 DFlash 草稿还跑在 NPU 上，结果尚未回到主机。也就是说，对那些“第 `N-1` 步就在跑、第 `N` 步继续跑”的请求而言，CPU 手里既没有它们刚采出来的最新基准 token，也没有刚猜出来的 5 个草稿 token，甚至不知道上一步到底接受了几个草稿（也就不知道准确的上下文总长度 `seqlens_k`）。

DeepInfer 没有为此停下来等 D2H，而是把这部分状态差值全权交给设备端两个极小的 TileLang 核现场修补，核心桥梁是一个长度为 `n_seq_with_padding` 的整型索引数组 `remap`（[zos.cpp L142-L196](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/zos.cpp#L142-L196)）：

- 如果当前批次的第 `i` 条请求正好出现在上一步批次的第 `j` 个槽位，则 `remap[i] = j`（老请求，输入 token 和接受长度留在 NPU 上，CPU 不操心）。
- 如果第 `i` 条请求是刚进来的新请求（或图填充位），则 `remap[i] = -1`（新请求，由 CPU 在主机端填好 `fresh_input_ids`）。

`prepare_zos_inputs()` 还做了一个贴合线上特征的小优化：稳态 Decode 连续两步的活跃请求集合顺序大多数时候完全一样，代码先做一次 `O(n)` 线性快检（`same_order`），只有当有请求结束或新请求插队时，才回退到构造 `unordered_map<seq_id, prev_idx>`。如果两步完全没有交集（`!has_overlap`），直接返回空，连设备修补核都省了。

[![ZOS 设备端状态修补：remap 索引与 input_ids / seqlens_k 现场拼接](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/04-zos-device-side-patching.svg)](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/04-zos-device-side-patching.svg)

*图 4　通过 `remap[i]` 分流老请求与新请求，NPU 侧由 `compute_seqlens_k_zos_tl` 修正上下文长度，由 `gather_input_ids_zos_tl` 现场拼出完整输入序列。*

沿着图 4 看清三个关键衔接点：

1. CPU 侧按基线减法并仅填充新请求。[zos.cpp L188](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/zos.cpp#L188) 在写 `seqlens_k` 时先减去当前的 `seqlen_q` 作为基线；[prepare_token_inputs() L84-L114](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/zos.cpp#L84-L114) 遇到 `remap[i] >= 0` 的老请求直接跳过，只给 `remap[i] < 0` 的新请求填 `fresh_input_ids`。如果启用了变长投机验证，[prepare_decode_zos_inputs() L220-L225](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/zos.cpp#L220-L225) 会按最坏情况 `max_k = seqlen_k - seqlen_q + max_seqlen_q` 提前备齐 KV 块表，防止 NPU 现场调大某条请求的验证长度时块表越界。
2. NPU 现场修正 `seqlens_k`。在 `Worker._correct_seqlens_qk()` 把 `remap / seqlens_q / seqlens_k` 异步拷上设备后，[asc/compute_seqlens_k_zos.py L50-L55](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/compute_seqlens_k_zos.py#L50-L55) 只需 5 行标量算术就能算出准确的总长度：

```python
# deepinfer/model_executor/layers/tilelang_ops/asc/compute_seqlens_k_zos.py L50-L55
if i < blk_len:
    sk = T.alloc_var("int32", sk_ub[i] + sq_ub[i])
    prev = T.alloc_var("int32", remap_ub[i])
    if prev != -1:
        sk = sk - nextn + prev_num_accepted_tokens[prev]
    sk_ub[i] = sk
```

因为 CPU 调度器乐观按上一步接受了满额 `nextn` 个草稿推进了假定长度，所以设备端加上本步真实 `sq` 后，扣掉 `nextn` 再加回上一步真实接受数 `prev_num_accepted_tokens[prev]`，一步就能还原真实 KV 长度。

3. NPU 现场拼接 `input_ids`（以及 Engram n-gram）。[asc/gather_input_ids_zos.py L69-L75](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/gather_input_ids_zos.py#L69-L75) 按 `pidx = remap_ub[i]` 分支：老请求的第 0 个位置取 `prev_sampled_token_ids[pidx]`，第 `1..nextn` 个位置取 `prev_predict_token_ids[pidx, jj - 1]`；新请求直接取 `fresh_tokens[seq_idx, jj]`。如果开启了变长验证，前面还会先跑 `compute_seqlens_q_by_confidence_rates` 读取显存里上一步的草稿置信度现场分配每条请求的 `seqlens_q`，并直接把结果写回主机 pinned 缓冲 `seqlens_q_cpu`（供第 3 步采样前修正 CPU 元数据，见 [worker.py L241-L253](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L241-L253)）。

这套机制也顺手处理了 **Prefill 末块到 Decode 首步的无缝切换**：[worker.py L216-L223](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L216-L223) 专门注释到，当上一步是 Prefill（`prev.is_prompt == True`）时虽然没有草稿长度修正（`need_gpu_qk_correction = False`），但首字采样结果同样留在显存里，通过 `remap` 直接由设备端 `gather_input_ids_zos` 接走，不用为首字吐回主机再多等一轮同步。

## 四、双向零拷贝粘合层：`MappedHostMemoryTensor` 与图外同步状态机

把主模型、采样和草稿全收进设备图后，还有一个躲不开的问题：结构化输出（xgrammar）的状态机跑在 CPU 上，每步都会产出词表级的 bitmask；而采样之后的 token ID、logprob、top-k 信息、草稿置信度又必须回到 CPU 上给后处理用。如果每步都在图外插显式 `H2D` 和 `D2H` 拷贝，不仅多出同步与发射开销，还会破坏图内流水。

DeepInfer 用一套贯穿分配器、Python 别名层和 TileLang 核的**双向零拷贝机制**把这两端彻底接平了。

### 4.1 底层基石：`pinned_mem_register:True` 与 50 行 `MappedHostMemoryTensor`

一切的前提落在 [platform.py L107-L116](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/platform.py#L107-L116)。在导入 `torch_npu` 之前，`PlatformNPU.__init__` 会向环境变量 `PYTORCH_NPU_ALLOC_CONF` 强行注入 `pinned_mem_register:True`，同时用断言拦截互斥项 `pin_memory_expandable_segments:True`：

```python
# deepinfer/platform.py L109-L115
npu_alloc_conf = os.environ["PYTORCH_NPU_ALLOC_CONF"]
assert "pinned_mem_register:False" not in npu_alloc_conf, "DeepInfer requires pinned_mem_register:True in PYTORCH_NPU_ALLOC_CONF"
assert "pin_memory_expandable_segments:True" not in npu_alloc_conf, (
    "pin_memory_expandable_segments:True conflicts with the pinned_mem_register:True required by DeepInfer"
)
if "pinned_mem_register:True" not in npu_alloc_conf:
    os.environ["PYTORCH_NPU_ALLOC_CONF"] = f"{npu_alloc_conf},pinned_mem_register:True".lstrip(",")
```

打开这项配置后，PyTorch 分配的所有 `pin_memory=True` 锁页主机张量都会自动注册到 NPU 地址空间，具备与 CUDA UVA 相同的“主机/设备同地址映射”属性，NPU 算子拿着它的 `data_ptr()` 就能跨总线直接读写。

但在 Python 侧调用 TileLang 核时还有一个小障碍：TileLang 的 Cython launcher 启动前会检查每个入参的 `tensor.device`，如果看到 `cpu` 就会直接报错拒绝启动。DeepInfer 用了不到 50 行代码写了一个非常干净的临时别名类 [MappedHostMemoryTensor](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py#L12-L50)：通过 `tensor.as_subclass(cls)` 共享原 CPU 存储、保留全部 dtype/shape/stride 校验，**只覆写 `@property def device`** 返回当前 `npu` 设备，把底层的 `data_ptr()` 原样透传给核函数。它不做任何数据搬移，也只在核调用边界瞬时构造，不注册为模块 buffer，不参与通用 PyTorch 算子。

### 4.2 一读一写：图内直读 xgrammar bitmask 与核内双写采样结果

有了同地址映射和 `MappedHostMemoryTensor`，图 2（TargetSampling）和图 3（DFlash）里同时跑通了两个方向的零拷贝通路：

[![MappedHostMemoryTensor 双向零拷贝 I/O 与图外同步状态机](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/05-mapped-host-zero-copy-io.svg)](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/05-mapped-host-zero-copy-io.svg)

*图 5　`MappedHostMemoryTensor` 在不触发任何显式 H2D/D2H 拷贝的前提下，支持图内 7 级流水核跨总线直读主机 bitmask，以及采样和草稿核一核双写 CPU 与 NPU。*

**Host → NPU（结构化输出掩码直读）**：[SoMaskBuffer](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/structure_output/mask.py#L46-L52) 启动时在锁页主机内存一次性分配 `bitmask`（形状 `[capacity, ceil(vocab_size / 32)]`，`int32`）和 `row_mask`（`[capacity]`，`bool`）。每步 CPU 在第 2 步更新完序列状态后，由 xgrammar matcher 把允许的词表掩码直接填进这块主机内存；到了图 2 内部，[asc/structure_output.py L28-L76](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L28-L76) 的 `apply_token_bitmask_tl` 跳过 `row_mask[row] == False` 的无约束行，对受约束行按 `block_cols=8192` 切块、开 `num_stages=7` 级软件流水线，把主机上的 `bitmask` 分块拷入片上 UB，再用 64 路 SIMD 指令（`vld` 广播两个 32 位词表字、`vsel` 拼出 64 位、`vand + vcmps` 判定、`vsel` 把禁用 token 置为 `-inf`）原地改写 `logits`。因为掩码读取完全藏在 7 级流水线里，即便跨越主机总线也不会拖慢主干。

**NPU → Host（采样与草稿结果核内直写）**：翻开 [target_sampling.py L67-L131](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L67-L131) 可以看到一套精细的布局拆分：`TargetSamplingOutput` 把所有只给 CPU 后处理消费的结果（`sampled/verified.token_ids`、`token_logprobs`、`topk_tokens`、`num_generated_tokens`、`num_verified_tokens`、`predicted_accept_rates`、`first_token_positions`、`accepted_token_last_logprobs`）全部分配为 `device="cpu", pin_memory=True` 的主机张量，而把下一步 DFlash 和 ZOS 设备核要继续用的字段（`sampled_token_ids_gpu`、`last_valid_offset`、`emitted_stop_token`）留在 NPU HBM 上。图 2 里的 `finalize_sampling`（以及图 3 里的 `store_mtp_info`）通过 `MappedHostMemoryTensor` 在**同一次核执行里把结果一份直写主机、一份留在显存**，后半段全程零显式 D2H 拷贝。

### 4.3 图外 `replay_done` 与 `forbid_cuda_sync()`：两道工程护栏

跨总线共享同一块可复写的主机缓冲（`SoMaskBuffer.bitmask`），最怕的 Bug 就是“NPU 图 2 还没把第 `N` 步的 bitmask 读完，CPU 已经开始覆写第 `N+1` 步的 bitmask”。

DeepInfer 在 [target_sampling_cuda_graph_runner.py L102-L105, L129-L131](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L129-L131) 给了一处值得抄进笔记的写法：

```python
# deepinfer/worker/target_sampling_cuda_graph_runner.py L128-L132
prepare_verification_input(data.inputs, source, so_mask=self.so_mask_buffer.row_mask)
data.graph.replay()
self.replay_done.record(torch.cuda.current_stream())
self.so_mask_buffer.pending_read = self.replay_done
return data.output
```

为什么 `self.replay_done.record(...)` 一定要放在 `with torch.cuda.graph(...)` **外面**，每次回放之后在当前执行流上单独打点？代码注释说得很透：录进图里的内部事件节点不能可靠地代表外部 CPU 复用缓冲所需的整图完成点，把事件打在图外流上，才能让下一轮 `SoMaskBuffer.prepare_so_masks()` 开头的 `wait_for_read()`（[mask.py L65-L71](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/structure_output/mask.py#L65-L71)）准确等到上一次真实回放结束。

更妙的是，这把锁在 ZOS 稳态下几乎**零开销**：因为 `prepare_so_masks()` 是在第 3 步采样前调用的，而就在紧挨着它的第 2 步 `_post_process_step()` 里，CPU 已经同步过上一步的 `sample_end_evt`（它位于图 3 之后，必然晚于图 2 结束）。所以 `wait_for_read()` 先调用非阻塞的 `if not self.pending_read.query():`，在 ZOS 稳态下 `query()` 直接返回 `True` 放行；只有在关闭 ZOS 或刚完成录图的首步才会真正触发 `synchronize()` 兜底。

另一道护栏是 [utils.py L131-L152](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/utils.py#L131-L152) 的 `forbid_cuda_sync()`。`ModelRunner.execute_main_model()`（L334）和 `execute_sample()`（L370）都用这个上下文管理器包住了整段模型发射。底层启用 PyTorch 的同步调试模式，任何不小心混进来的阻塞拷贝（如漏写 `non_blocking=True`、对设备张量调用 `.item()` 或隐式同步）都会在第一时间抛异常；同时利用 PyTorch 调试模式不拦截显式 `Event.synchronize()` 的特性，不误伤 ZOS 里刻意安排的事件同步点。对多人协作的推理框架来说，这种硬守卫比事后翻 trace 查谁引入了隐式同步省心得多。

## 五、对照 SGLang 主线：为什么带 `top_p` 或 JSON 就退回 Eager

把这套实现摊开，对照 `sgl-project/sglang@c92a64a1` 的 NPU Decode 链路，能非常清楚地看到两端已经齐平了什么、还卡在哪里。

[![DeepInfer 950DT 与 SGLang c92a64a1 Decode 后半段对照](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/06-deepinfer-vs-sglang-decode-gap.svg)](../../assets/deepinfer-ascend-950dt-three-graph-zos-source-analysis/06-deepinfer-vs-sglang-decode-gap.svg)

*图 6　按 Decode 执行的五个环节对照 DeepInfer 950DT 与 SGLang `c92a64a1`，标出在途 PR 覆盖范围与剩余缺口。*

在主模型图和异步调度地基上，SGLang 并不落后：Overlap Scheduler 和 `NPUCudaGraphBackend` 已在主线，[`#53401`](https://github.com/sgl-project/sglang/pull/53401) 正在给图后端补 2-slot 乒乓异步输入更新，[`#53709`](https://github.com/sgl-project/sglang/pull/53709) 在去掉 950 静态 verify replay 多余的 CPU 长度拷贝，[`#53778`](https://github.com/sgl-project/sglang/pull/53778) 在补 950 MXFP8 草稿主干与融合，主机侧也已有 [`npu_host_memory.py`](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/mem_cache/pool_host/npu_host_memory.py#L14-L62) 的 `aclrtHostRegister(ACL_HOST_REGISTER_MAPPED)`。

真正拉开差距的是**采样与结构化输出这一段**。在 `sglang@c92a64a1` 的 [`dspark_worker_v2.py` L550-L555](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L550-L555) 中，虽然 NPU 可以开启贪心接收的 `DsparkVerifyEpilogue`，但非贪心采样图 `DsparkSamplingAcceptGraph` 的构造条件写死了 `and is_cuda()`，NPU 直接跳过；更关键的是，[`dspark_sampling_accept_graph.py` L24-L25](https://github.com/sgl-project/sglang/blob/c92a64a1e0ae0b5ccdff58ca5a16f182794d3047/python/sglang/srt/speculative/dspark_components/dspark_sampling_accept_graph.py#L24-L25) 本身就不接带 `top_k`、`top_p`、logit 修正和 grammar 结构化输出的批次，哪怕在 CUDA 上，只要线上请求带了 JSON schema 或采样参数，后半段也会退回 Eager。

当前在途的 [`#53224`](https://github.com/sgl-project/sglang/pull/53224)（DSpark accept 折进 NPU graph）、[`#53002`](https://github.com/sgl-project/sglang/pull/53002)（融合 `top_p / top_k` renorm）和 [`sgl-kernel-npu #1122`](https://github.com/sgl-kernel-npu/pull/1122)（去采样核按 batch 重复编译）合入之后，若要把 DeepInfer 这套零气泡方案在 SGLang 950DT 上完整落地，还剩四块具体工作：

1. 在 `torch_npu` 初始化前校验并注入 `pinned_mem_register:True`（拦截 `pin_memory_expandable_segments:True`），把现有 `npu_host_memory.py` 的锁页映射能力复用到结构化输出 bitmask 和采样输出缓冲。
2. 统一主模型、采样验证与 DFlash 草稿三套 ACLGraph 的 `graph_memory_pool`，按最大档位逆序捕获，避免大词表 FP32 `logits` 额外占用宝贵的 HBM。
3. 引入单核行级元数据打包（对齐 `prepare_verification_input`）与图内直读主机 bitmask 核（对齐 `apply_token_bitmask_tl`），把 `top_p / top_k / grammar` 全部收进图内，并确保掩码完成事件放在图外流上记录。
4. 在 `ModelRunner` 的前向与采样发射区间引入类似 `forbid_cuda_sync()` 的回归守卫，防止后续 PR 悄悄塞回隐式主机同步。

## 六、小结与延伸阅读

把 DeepInfer 在 950DT Decode 后半段的代码读完，最深的体会是它把每一微秒的主机往返都当成硬约束来算账：拆成三张图换来灵活分档和 ZOS 窗口，共享 `graph_memory_pool` 拿回显存，用 `remap` 加两个设备小核切断步间 D2H 依赖，再用 `pinned_mem_register:True` 和 `MappedHostMemoryTensor` 把结构化输出与采样结果彻底做成零拷贝双向通路，最后靠图外 `replay_done` 和 `forbid_cuda_sync()` 把正确性锁死。

如果正在通读 DeepInfer 950DT 系列，可以按下面几篇串联上下文：

- 线上 137.9 tps、23 ms 预算与 950DT / SM100 架构选型背景见 [DeepSeek 线上推理部署 Q&A 拆解](deepseek-production-inference-deployment-qa-explained.md)。
- 结合 SGLang 主线与在途 PR 的 10 项 950DT 移植优先级全貌见 [DeepInfer Ascend 950DT 源码拆解与 SGLang 移植优先级](deepinfer-ascend-950dt-to-sglang-porting-analysis.md)。
- 同样利用 950DT 底层硬件特性压掉 1.56 秒卡顿的传输层剖析见 [从 HCCL P2P 到 UDMA 单边搬运：DeepInfer Ascend 950DT 动态 EPLB 全链路源码剖析](deepinfer-ascend-950dt-udma-eplb-source-analysis.md)。

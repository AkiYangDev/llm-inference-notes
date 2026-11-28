# 在 Ascend 910C 上分析 DSpark：从阶段计时到 NPU 时间线

在 Ascend 910C 上看 DSpark 的性能日志，很容易被 `target_verify_gpu_ms` 骗到。这个数字看起来不算慢，端到端 TPOT 却依然居高不下。翻开源码就会发现，在本文固定版本里，Accept、Finalize、TP Sync 和 Commit 全都落在 Verify 计时段之外。Verify 跑完了，下一轮输出其实还在等这截未计入的尾部工作。

更麻烦的是，阶段 Event、主机墙钟计时和设备算子累计时长，三者量的是完全不同的口径。只有把它们钉回同一轮稳定 Decode 的时间线上，才能看清究竟哪一段挡住了下一次输出。下文沿源码理清这些计时边界，并给出一套在 Ascend 上可落地的采集与对照方法。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

> 源码固定到 sgl-project/sglang @ ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e，核对日期为 2026-09-21。主线为 SGLang SRT 文本推理、V4 DSpark、Ascend 910C。以下解释均针对该版本，设备截图与毫秒数需目标环境实测，本文只提供源码分析及采集方法。

</details>

## 一、把一轮 DSpark 对应到计时字段

### 一轮执行的起止

DSpark 的 Decode 主循环由 [DSparkWorkerV2](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) 编排，每轮从已提交历史起步，依次走过窗口分配、候选提议、验证布局、Target Verify、接受与提交，再拼出下一轮输入：

~~~mermaid
flowchart TD
    A[Committed history] --> B[Allocate verify window]
    B --> C[Draft proposal]
    C --> D[Confidence / verify budget]
    D --> E[Verify layout]
    E --> F[Target Verify]
    F --> G[Accept / Finalize]
    G --> H[Publish new_seq_lens]
    H --> I[Commit target hidden / state]
    I --> J[Build next draft input]
    J --> A
~~~

源码只在 Draft 和 Target Verify 的入口与出口套上了阶段观测器：

~~~python
with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):
    proposal = self._proposer.propose(...)

with self._observers.segment(InfoSegment.TARGET_VERIFY):
    target_verify = ...
~~~

从计时覆盖面看，一整步被切成了三块：Draft segment、Target Verify segment，以及落在两者之外的 Accept、Commit 和其他规划工作。我们做心智拆解时常写 `T_step = T_draft + T_verify + T_accept + T_commit`，但真实执行未必严格串行。异步多流可以重叠，Event 量的是起止区间，Kernel duration 累加的是算子工作量，三者彼此不等，不能直接互相换算：

~~~text
Kernel Duration Sum
        ≠
Stage Elapsed Time
        ≠
End-to-End Step Wall Time
~~~

### Event 时间覆盖什么

`STEP`、`DRAFT` 和 `TARGET_VERIFY` 三个阶段在 [dspark_observability.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/speculative/dspark_components/dspark_observability.py) 里都是用设备 Event 记录起止，等到读取统计时再同步 End Event 并求差：

~~~python
start = torch.cuda.Event(enable_timing=True)
start.record()

...

end = torch.cuda.Event(enable_timing=True)
end.record()
~~~

~~~python
end.synchronize()
elapsed_ms = start.elapsed_time(end)
~~~

<a id="npu-transfer_to_npu"></a>

看到代码里写着 `torch.cuda.Event` 不必意外。在标准 SRT NPU 初始化流程里，[npu/utils.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/hardware_backend/npu/utils.py) 先导入 `from torch_npu.contrib import transfer_to_npu`，再把 `torch.cuda.is_available` 覆写回 `lambda: False`，防止兼容层导致上层误判成 CUDA 环境。借助 Ascend PyTorch 的 [transfer_to_npu.py](https://github.com/Ascend/pytorch/blob/77037e26c8b39b4d5e1856bb23d601b67f7ee5a9/torch_npu/contrib/transfer_to_npu.py)，这里的 `torch.cuda.Event` 实际会落到 NPU Event。

<a id="event-elapsed-kernel-duration"></a>

`record()` 把起止 Event 打在当前执行流上，因此 `draft_gpu_ms` 量的是当前流从 Draft 入口到出口的设备 elapsed，`target_verify_gpu_ms` 同理。如果某条 side stream 在 End 之前通过依赖汇合回主链，它的耗时或等待会被自然包进这段区间；反过来，如果某个异步任务跨过了 End 才结束，它的完整 Kernel duration 就会超出这个 segment：

~~~text
Current Stream:

Draft Start Event
      │
      ├──────── Draft 主链工作 ─────────┐
      │                                 │
      │     Side / Comm Stream          │
      │     ───────────────             │
      │             │                   │
      │             └─ 若 End 前 join   │
      │                                 │
Draft End Event ◄───────────────────────┘
~~~

所以 Event 给出的是“源码阶段对应的当前流设备跨度”，它既不是 Python 侧的墙钟时间，也不是所有流的 Busy Time 之和，更不等于 Draft 或 Verify 全部算子时长的简单累加。把阶段表和算子汇总放到一起看之前，必须先对齐各自覆盖的时间窗。

<a id="endsynchronize-draft-verify"></a>

另外，退出 segment 时只负责打下 End Event，`end.synchronize()` 会延迟到后续 `_drain_pending()` 才真正执行，因此计时本身不会在 Draft → Verify 边界硬插一次设备同步。不过详细观测仍有额外开销，做基准压测和抓 Profile 建议分开保留数据。

<a id="gpu"></a>

即便同时记录 `step_gpu_ms`、`draft_gpu_ms` 和 `target_verify_gpu_ms`，后两项相加也并不等于整步耗时。在固定版本的 Ascend 路径上，Accept、Finalize、TP Sync 和 Commit 都在这两个 segment 之外，必须到设备时间线上逐个找出来。

## 二、采集稳定的 Decode 窗口

### DSpark Observability 的记录

高效排查的顺序是先粗后细：先用框架内置的阶段记录框住稳定的慢窗口，再拉设备 trace 去放大看里面究竟卡在哪。DSpark Observability 支持 `core`、`step_cpu_time`、`step_gpu_time`、`draft_gpu_time`、`target_verify_gpu_time` 和 `reqs` 等记录项，可在 Profile 环境中按需开启：

~~~bash
export SGLANG_DSPARK_DEBUG_DUMP=core,step_cpu_time,step_gpu_time,draft_gpu_time,target_verify_gpu_time,reqs
~~~

[DecodeStepRecord](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/speculative/dspark_components/dspark_observability.py) 会在每一步吐出 batch 级形状（`forward_ct`、`bs`、`mode`、`num_verify_tokens`、`verify_tokens_local`、`verify_tokens_dp_synced`、`verify_tokens_graph_key`）、四项步级耗时（`step_cpu_ms`、`step_gpu_ms`、`draft_gpu_ms`、`target_verify_gpu_ms`），以及请求级的 `prefix_len`、`verify_len`、`acc_len`、`correct_drafts`、`commit_lens` 等明细。

在同一个稳定窗口里，建议把每一步的形状、阶段耗时、未归属差值与平均提交长度并排整理成表：

| Step | BS | Verify Tokens | Step GPU | Draft GPU | Verify GPU | Unattributed Step Time | Avg Commit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N | ... | ... | ... | ... | ... | ... | ... |
| N+1 | ... | ... | ... | ... | ... | ... | ... |

其中未归属差值定义为：

~~~text
Unattributed Step Time
=
Step GPU
-
Draft GPU
-
Target Verify GPU
~~~

这个差值是一个很好的警报器：一旦它显著膨胀，就说明两个主计时段之外的工作变重了。由于 Ascend 上的 Accept 和 Commit 正好落在 Verify 之外，它们往往是首要排查目标，具体耗时仍要回设备时间线逐段核实。

#### step_cpu_ms 不是 NPU Event 时间

看记录时常碰到一个困惑：`step_cpu_ms` 算出来比 `step_gpu_ms` 还大，是不是 Event 记错了？并不是。`step_cpu_ms` 走的是主机 monotonic clock，记录的是整步间隔，中间自然会夹杂 Host preparation、Scheduler 调度、CPU 侧等待、D2H 同步以及 Observability 自身开销。单凭两者不相等，不能反推 Event 或 Profiler 有误。

### 采集 SGLang Ascend Trace

具体的 trace 采集方式可参考 [Ascend Performance Profiling Guide](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/docs/docs/hardware-platforms/ascend-npus/optimization/profiling.mdx)。先指定输出目录，等权重加载、通信初始化、Graph Capture、Warmup、Prefill 和头几步波动期都走完后，再触发一段短而稳的 Decode 采集：

~~~bash
export SGLANG_TORCH_PROFILER_DIR=/tmp/dsv4_dspark_profile
~~~

~~~bash
curl -X POST http://127.0.0.1:30000/start_profile \
  -H "Content-Type: application/json" \
  -d '{
    "output_dir": "/tmp/dsv4_dspark_profile",
    "start_step": 3,
    "num_steps": 10,
    "activities": ["CPU", "GPU"],
    "detailed_annotations": true
  }'
~~~

请求里写的 `CPU` 和 `GPU` activity 名称同样会经 `torch_npu` 兼容层映射到对应的 NPU activity。

#### detailed_annotations 还记录了什么

打开 `detailed_annotations` 非常必要。光看 `BS` 只能知道有几条请求，却看不出 Verify 真正的计算负载。随着 `verify width` / `verify_lens`、`prefix length`、`ragged layout`、`graph padding` 以及 `N_Q`、`N_KV` 的变化，两个 `BS` 完全相同的 step，在设备上跑出来的计算量可能相差甚远。

### 进入设备时间线

拿到内部阶段记录和设备 trace 后，按四个落点依次对齐，通常很快就能把瓶颈钉住：

<a id="step-wall-window"></a>
<a id="forward_ct-bs-verify-tokens-dspark-record"></a>

首先，挑出连续稳定的 `Step N`、`N+1`、`N+2`，划出各自的墙钟区间，用 `forward_ct`、`BS` 和 Verify Token 数把 trace 里的步号与 DSpark record 严丝合缝地对上，同时核对验证宽度和历史长度，避免把负载不同的两步混在一起比。

<a id="target-verify-eager-tail"></a>

其次，紧盯 Target Verify 结束后的区域。固定版本的 NPU 路径没有把 Accept 和 Commit 折叠进 Verify Graph，一旦未归属差值变大，就需要在这段 eager 尾部里逐项核对 Accept、TP Sync 与 Commit 的实际起止。

<a id="replay-host-gap-graphupdate"></a>

第三，检查 Replay 之前的 Host gap。它关联 batch 组装、输入 buffer、metadata、graph bucket 与 launch 开销；尤其要注意，DSV4 绕过了 generic `graph.update`，它的准备路径和通用分支并不相同。

<a id="deepep"></a>

最后，再看通信事件。一次通信横跨发起、in-flight 和 hook / wait 多个时刻：数据如果在消费点前已经到齐，暴露在关键路径上的等待可能微乎其微；只有到了消费点还没回来，才会真正把下游卡住。因此通信算子的总时长，绝不能直接画等号当作这一轮被通信阻塞的时间。

## 三、区分 Verify Graph 与图外工作

### Accept 与 Commit 的位置

在共享源码 [dspark_verify.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/speculative/dspark_components/dspark_verify.py) 中确实存在 `DsparkVerifyEpilogue`，可以把 Accept、Finalize、输出构造乃至部分 Commit 折叠进 Verify 捕获图里。但 Ascend 上到底启不启用，取决于 [dspark_worker_v2.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) 的创建守卫：

<a id="guard-is_cuda"></a>

~~~python
if (
    (self._verify_planner.is_compact_mode or static_epilogue_supported)
    and self._decode_graph_allowed
    and is_cuda()
):
    self._verify_epilogue = DsparkVerifyEpilogue(...)
~~~

这里明确要求真实的 `is_cuda()`。前面提过，NPU 初始化已经把 `torch.cuda.is_available` 设回了 `False`，所以固定版本的 Ascend 910C 压根不会创建 `DsparkVerifyEpilogue`。由于 `fold_eligible` 的第一条前提就是 `verify_epilogue is not None`，最终 `fold_eligible`、`folded_accept` 与 `folded_commit` 全都是 `False`。

<a id="folded_accept-folded_commit-npu-false"></a>

因此，Ascend 910C 在 Target Verify 结束之后，必定会走出下面这一整串图外 eager tail：

~~~text
Target Verify
      ↓
accept_and_finalize() eager path
      ↓
accept_draft_tokens
      ↓
SpecTpSync
      ↓
FinalizeAcceptLens
      ↓
BuildOutTokens
      ↓
commit_hidden()
~~~

这串工作全都没算进 `target_verify_gpu_ms`。但反过来也要谨慎：`step_gpu_ms - draft_gpu_ms - target_verify_gpu_ms` 里除了这段尾部，还可能混着规划耗时、阶段间空泡，多流并行也会破坏简单加减关系。因此先把差值记作“未归属时间”，再到 trace 里把 Accept kernels、`SpecTpSync`、`FinalizeAcceptLens`、`BuildOutTokens`、KV/hidden commit 以及其他 segment 外设备工作逐个标出来，才能准确划分边界，不要一上来就把全部差值都扣在 Commit 头上。

<a id="cuda-folded-path"></a>

顺带提一句，CUDA 的 folded path 也有一整串附加前提（proposal folded、Greedy、无额外 logits adjustment、无模拟接受、无 Grammar、Graph 可运行及模式匹配，折叠 Commit 还额外要求 `epilogue.folds_commit`）。读源码时可以拿它做对照，但千万别把那套条件套到这里的 Ascend 910C 时间线上。

### Replay 前的准备工作

查 Replay 前的 Host gap 时，另一个容易走偏的地方是把账算到 generic `graph.update` 上。虽然 NPU Runner 确实给 `TARGET_VERIFY` 定义了 `actual_seq_kvlen`，通用后端也实现了 update，但实际走哪条路，由 [npu_graph_runner.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py) 的模型分派说了算。

<a id="generic-npu-graph-update"></a>

在 [npu_cudagraph_backend.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py) 的通用分支里，框架会把 `graph.update` 丢进线程池，紧接着用 `update_future.result()` 同步等它做完再 replay，走这条分支时 update 确实可能制造 pre-replay gap：

~~~python
update_future = self._update_executor.submit(
    graph.update,
    cpu_update_input=cpu_update_input,
)
update_future.result()
graph.replay()
~~~

<a id="deepseek-v4"></a>

然而 DSA 和 DeepSeek-V4 被显式排在了这个通用分支之外：

~~~python
if not (
    is_deepseek_dsa(...)
    or is_deepseek_v4(...)
):
    output = self.backend.replay_with_input_update(...)
else:
    output = self.backend.replay(graph_key, forward_batch)
~~~

V4 直接调用 `backend.replay(...)`，不走 `replay_with_input_update(...)`，所以它的 Host 间隙不能先入为主地怪到 generic `graph.update` 头上。

<a id="dsv4-kv-query-metadata-backend"></a>

不走 generic update，并不代表实时输入不用刷新。在 [ascend_dsv4_backend.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py) 中，DSV4 backend 会根据当前模式和 live batch 刷新 `actual_seq_lengths_q`、`actual_seq_lengths_q_pa`、`actual_seq_lengths_kv`、block tables 和 kernel metadata，在 Verify 模式下还会用 `draft_token_num` 构造 Query 几何。先刷新 graph-bound buffers 和 DSV4 metadata、再调 `backend.replay(graph_key, forward_batch)`，与 `NPUGraph.update(actual_seq_kvlen)` 后 replay 是两条完全不同的流程。

<a id="dsv4-replay-host-gap"></a>

回到时间线排查，DSV4 在 Replay launch 前依然需要完成 batch 组织、Graph bucket / shape key 匹配，以及 `ScheduleBatch` / `ForwardBatch`、`input_ids`、`positions`、`seq_lens`、`out_cache_loc` 和 DP、speculative、DSV4 Attention metadata 的准备。内存分配器、Python 逻辑甚至隐含同步都可能在这里撕出 Host 间隙，具体堵在哪个函数上，还是要以实际 trace 为准。

## 四、在时间线上寻找暴露的通信

### Launch、独立计算与 Wait

看到代码里挂着 `async_finish` 或 `recv_hook`，很容易默认通信已经被隐藏了。其实异步接口只负责“把等待推迟”，发起和等待之间必须塞得进足够多的独立计算，通信才真能被盖住。

<a id="ascend-zbal-dispatcher"></a>

在 [deepep.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py) 中，如果 NPU 启用了 ZBAL local memory，Dispatcher 会把底层 `Buffer` 和 `Config` 替换成 ZBAL 的 adaptor，上层调用形态依然保持 `dispatch_a/b` 与 `combine_a/b`：

~~~python
if _use_zbal:
    from zbal.zbal.deepep_adaptor import Config
    from zbal.zbal_buffer import Buffer
else:
    from deep_ep import Buffer, Config
~~~

<a id="deepep-mode-auto-decode-target_verify-low_latency"></a>

模式选择则由 [DeepEPMode.resolve()](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/layers/moe/utils.py) 决定：配置 `--deepep-mode auto` 时，Prefill / Extend 落到 `NORMAL`，Decode 和 `TARGET_VERIFY` 都会落到 `LOW_LATENCY`：

~~~python
if is_extend_in_batch:
    return DeepEPMode.NORMAL
else:
    return DeepEPMode.LOW_LATENCY
~~~

<a id="normal-modeasync_finish-stream-dependency"></a>

在 Normal 模式下，`dispatch_a` 捕获 `previous_event`，`dispatch_b` 取布局并执行 dispatch，`async_finish` 通过 `event.current_stream_wait()` 排布流依赖（Combine 类似）：通信流可以先跑起来，当前流等到要消费数据时再同步，同批专家计算自然仍须等输入收齐。

<a id="low-latency-moderecv_hook"></a>

DSpark Verify 实际走的是 Low-latency 路径，它固定设置 `async_finish=False`、`return_recv_hook=True`。`dispatch_a` 发出通信请求后立刻返回一个 `hook`，`dispatch_b` 拖到真正消费数据之前再调用 `hook()` 确认接收完成（Combine 同理）：

~~~text
dispatch_a
   ↓
issue RDMA / communication
   ↓
return hook
   ↓
【理论上的 overlap window】
   ↓
dispatch_b
   ↓
hook()
   ↓
recv data 可消费
~~~

注意看中间那个窗口：传输本身的物理耗时未必变短，真正决定端到端收益的，是这段窗口里到底有没有放得进的独立计算。

<a id="deepseek-v4-decode-target_verify-tbo"></a>

讲到通信隐藏，常有人会联想到 TBO（Two-Batch Overlap）在 A/B 两个微批之间交替让路：

~~~text
Batch A dispatch_a
        ↓
Yield
        ↓
Batch B compute
        ↓
Batch A dispatch_b
~~~

但翻看固定版本的 [operations_strategy.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/batch_overlap/operations_strategy.py)，源码注释已经写死 `DeepseekV4 TBO only supports prefill (EXTEND)`，同时记明了 Decode TBO 尚未实现以及相关的回归和 Graph capture 问题（此处援引上游注释，本文未另行复测）。

<a id="side-stream-work"></a>
<a id="shared-expert-routed-expert-overlap"></a>
<a id="low-latency-combine-overlap_args"></a>

当然，Decode / Verify 阶段依然存在其他形态的重叠，比如不依赖当前 recv 的 side-stream 计算、shared expert 与 routed expert 并行，或者上层配置的 low-latency Combine `overlap_args`。它们各自有独立的触发和汇合条件，分析时间线时不要跟 TBO 或 `recv_hook` 揉成一团。最终落到耗时核算上，要把通信总时长 `T_comm_total` 和暴露在关键路径上的等待 `T_comm_exposed` 严格分开，真正拖慢本轮的是后者。

### 把各阶段放回同一轮

把前面拆出的 Host 准备、两个 Event segment、Graph Replay、DeepEP 通信和图外 eager 尾部合到同一张执行视图里，就可以直接拿去给 msprof 或 MindStudio 做阶段标注了：

~~~text
Host / Scheduler
│
├─ prepare batch / verify window
│
├──────────────── Device current stream ────────────────────
│
│   [Draft Start Event]
│          │
│          ├── Draft Model / Proposal
│          │      └─ 可能存在 side / comm stream
│          │
│   [Draft End Event]
│
│   planner / layout / metadata preparation
│
│   [Target Verify Start Event]
│          │
│          ├── NPU Graph Replay or eager Target Forward
│          │      ├── DSV4 Attention
│          │      ├── MoE / DeepEP
│          │      └── Logits / Hidden
│          │
│   [Target Verify End Event]
│
│   Accept / Finalize          ← 当前 NPU 不 folded
│      ├── accept kernels
│      ├── SpecTpSync
│      ├── finalize accept lens
│      └── build output tokens
│
│   Commit                     ← 当前 NPU 不 folded
│      └── target hidden / KV injection
│
└─ publish / next draft metadata
~~~

记住图里 Replay 前的 DSV4 路径是“刷新 live metadata / bound buffers → replay”，而 Target Verify End Event 下方的 Accept 与 Commit 在当前 NPU 版本里全都是图外 eager 执行。

## 五、把耗时与有效输出放在一起

单看某一轮的墙钟时间还不够，投机解码的收益取决于“单位时间真正推进了多少有效输出”。一整轮的墙钟耗时由整条关键路径决定：

~~~text
T_step_wall
=
CriticalPath(
    Draft main/side streams,
    Target Verify main/side streams,
    Communication,
    Eager Accept,
    TP Sync,
    Eager Commit,
    Host gaps
)
~~~

再把这笔时间摊到本轮正式提交的 Token 数上，就得到有效推进速率与单请求的近似有效 TPOT：

~~~text
Effective Progress Rate
=
Committed Tokens
/
Step Wall Time
~~~

~~~text
Effective TPOT
≈
Step Wall Time
/
Average Commit Length
~~~

这正是调大 DSpark Block 时常出现“AL 涨了、TPOT 反而变慢”的根源。扩大 Block 在拉高平均提交长度的同时，也会一并抬高 Draft 成本、Verify Query Token 数、MoE 计算量、DeepEP 暴露通信以及 Commit 开销。只要单步墙钟时间的增幅跑赢了有效提交长度的增幅，单位输出成本就会往上走。

## 六、设计对照实验并核对结果

### 控制实验变量

想在 Ascend 910C 上做出站得住脚的结论，每次对照只动一个自变量：

| 实验 | 控制变量 | 主要观察 |
| --- | --- | --- |
| Spec OFF vs DSpark ON | workload 完全相同 | DSpark 是否降低 TPOT / 提高 output throughput |
| NPU Graph ON vs OFF | 仅改 Graph | Device bubble、Host launch gap、Step Wall Time |
| DSpark Block Size 3 / 6 / 9 | 仅改 block | Draft GPU、Verify GPU、Avg Commit、Effective TPOT |
| DeepEP low_latency 对照 | 通信配置 | Total Comm、Exposed Comm、hook / wait 位置 |
| Low vs High Concurrency | 模型参数不变 | 瓶颈是否从 Host/Graph 转向 MoE/Communication |

每组实验都固定记录同一套元数据（`SGLang commit`、`model checkpoint`、`server args`、`TP / DP / EP layout`、`concurrency`、`input / output length`、`DSpark config`、`Graph config`、`DeepEP mode` 与 `Profiler config`），只有运行条件完全对齐，跨组比较阶段耗时和执行依赖才有意义。

### 按现象选择检查点

拿到 trace 后，可以按观察到的时间线现象直接跳到对应的检查点：

| Timeline 现象 | 先检查什么 | 一起对齐的量 |
| --- | --- | --- |
| `draft_gpu_ms` 变长 | Draft workload、模型与 side stream | Event 范围内的设备工作与等待 |
| Verify 时间变长 | Verify Token 数、Prefix 与 Graph Bucket | 实际 Forward 行数与历史长度 |
| Verify 后尾部变长 | Eager Accept、TP Sync、Commit | 各段开始和结束位置 |
| Replay 前 Host gap | metadata、buffer、Scheduler | DSV4 实际调用路径 |
| DeepEP 通信长 | recv hook 与 Wait | 总通信时长、等待时剩余工作 |
| 多流出现重叠 | 汇合点在等待谁 | 关键路径与整轮耗时 |
| Kernel 累计时长增加 | 并发工作是否增加 | 累计工作量与墙钟时间 |

把整条从宏观指标到微观算子的排查链路串起来，每次调优最终都要回到同一个终点：究竟哪一段挡住了下一次输出，改完之后关键路径缩了多少毫秒，有效提交长度有没有跟着变化。

~~~mermaid
flowchart TD
    A[TTFT / TPOT / Throughput] --> B[DSpark step record]
    B --> C{哪段变慢}
    C --> D[Draft]
    C --> E[Target Verify]
    C --> F[阶段外时间差]

    D --> G[SGLang torch_npu trace]
    E --> G
    F --> G

    G --> H[NPU Graph / Eager boundary]
    H --> I[CANN / NPU streams]
    I --> J[DeepEP / ZBAL / HCCL]
    I --> K[Attention / MoE / KV kernels]

    J --> L[Critical Path]
    K --> L
    L --> M[Step Wall Time]
    M --> N[Committed Tokens]
    N --> O[Effective TPOT]
~~~

无论是图外 eager 尾部、暴露通信还是 Replay 前的 Host 准备，只有同时落到同轮耗时与有效产出上，优化收益才算站得住脚。

### 固定源码入口

| 问题 | 固定源码入口 |
| --- | --- |
| DSpark Decode 总状态机 | [dspark_worker_v2.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) |
| Draft Proposal | [dspark_draft.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/speculative/dspark_components/dspark_draft.py) |
| Verify / Accept / Commit | [dspark_verify.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/speculative/dspark_components/dspark_verify.py) |
| Draft / Verify Event Timing | [dspark_observability.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/speculative/dspark_components/dspark_observability.py) |
| DSpark SPS Record | [dspark_sps_profiler.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/benchmark/dspark_sps_profiler.py) |
| NPU Compatibility Init | [npu/utils.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/hardware_backend/npu/utils.py) |
| torch.cuda → torch_npu compatibility | [Ascend PyTorch transfer_to_npu.py](https://github.com/Ascend/pytorch/blob/77037e26c8b39b4d5e1856bb23d601b67f7ee5a9/torch_npu/contrib/transfer_to_npu.py) |
| NPU Graph Runner | [npu_graph_runner.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py) |
| NPUGraph Replay / Update | [npu_cudagraph_backend.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py) |
| DSV4 Ascend Attention Metadata | [ascend_dsv4_backend.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py) |
| DeepEP / ZBAL Dispatcher | [deepep.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py) |
| DeepEP Mode AUTO | [moe/utils.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/layers/moe/utils.py) |
| DeepSeek-V4 TBO 能力边界 | [operations_strategy.py](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/python/sglang/srt/batch_overlap/operations_strategy.py) |
| SGLang Ascend Profiling | [profiling.mdx](https://github.com/sgl-project/sglang/blob/ab03a8e7eb82d35907bfbeb645bf0af8b4ce290e/docs/docs/hardware-platforms/ascend-npus/optimization/profiling.mdx) |

### 延伸阅读

相关专题可连着阅读：

1. [DeepSeek-V4 Speculative Decoding 源码解析：Draft → Verify → Accept/Reject](../speculative-decoding/deepseek-v4-speculative-decoding-source-analysis.md)
2. [DeepSeek-V4 Speculative Decoding 性能解析：为什么 Speculative Decoding 不一定更快？](deepseek-v4-speculative-performance-analysis.md)
3. [Ascend 910C 投机解码：Graph、多流与通信的执行依赖](deepseek-v4-speculative-ascend-performance-critical-path-analysis.md)

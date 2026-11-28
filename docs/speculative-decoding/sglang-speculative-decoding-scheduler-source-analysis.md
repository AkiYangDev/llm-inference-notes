# SGLang 投机解码调度：请求进度、设备状态与跨轮交接

追 SGLang 的投机解码日志时，新手常会被一个看似矛盾的现象卡住：这一轮 Verify 明明已经接受了 4 枚 Token，设备端也开始准备下一轮前向，回头看 CPU 上的 `Req.seqlen` 和已提交 KV 长度却纹丝不动。在 Overlap 模式下，这并不是漏更新，而是有意设计的三套时钟在错峰运转：设备端的前向边界、Host 端的结果结算，以及交给下一轮的异步中继，各自走在不同的时间点上。

在 SGLang 里，Scheduler 负责把一整轮投机周期打包交给 Spec Worker，由后者在内部走完 Draft、Verify、Accept 与设备状态提交，最后再把结果交回 Host 结算。想把这段跨轮交接看透，不能只盯着两个长度字段相不相等，而要沿着同一条请求把三套进度、KV 预留区间、临时字段隔离和 `FutureMap` 的交接边界串成一条线。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

源码固定为 `sgl-project/sglang @ 5f017ffabb6ab8d214f6a4616ee8bd98a376034a`，核对日期为 2026-09-20。范围包括 Spec V2 Scheduler、EAGLE/EAGLE3、DSpark、DFLASH、UNO、NGRAM 与 overlap relay，重点跟踪各对象由谁修改、何时交接。

</details>

## 一、Scheduler 与 Spec Worker 的分工

理解整套调度，第一步是把宏观调度和微观执行拆开：Scheduler 管请求何时入批、KV 容量够不够；Spec Worker 负责把一次 `DECODE` 调度展开成具体算法的多步前向。两者观察同一轮执行的粒度完全不同。

<a id="scheduler-macro-state"></a>

### Scheduler 管理请求与 batch

`Req` 与 `ScheduleBatch` 维护的是外层生命周期：一条请求处于 Prefill 还是 Decode，和谁拼成一个 batch，该预留多少 KV，以及结束后是完成、被 retract 还是留在 `running_batch` 里继续跑：

```text
WAITING
   │
   ▼
PREFILL / EXTEND
   │
   ▼
RUNNING / DECODE
   │
   ├───────────────┐
   │               │
   ▼               ▼
FINISHED         RETRACT
```

<a id="spec-worker-micro-state"></a>

### Spec Worker 展开本轮候选周期

等到 Scheduler 敲定一轮 `DECODE` 并下发后，Spec Worker 才在内部展开完整的候选周期，涵盖 Draft / Proposal、Target Verify、Accept、设备状态提交，以及 Draft Extend 或下一轮输入准备。这些动作全都落在同一次 Scheduler iteration 里，不同算法只是内部编排顺序不同：

- EAGLE 在 [`EAGLEWorkerV2.forward_batch_generation()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/eagle_worker_v2.py) 里依次执行 `draft()`、`verify()`、`eagle_sample()`、accepted-path commit，再跑 `_draft_extend_for_decode()`。
- DSpark 在 [`DSparkWorkerV2._forward_decode()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) 里从 `proposer.propose()` 起步，经过 `resolve_verify_token_budget()`、`schedule_layout()`、Target Verify 和 `accept_and_finalize()`，最后提交 hidden 与 Mamba 状态。

无论内部拆成多少步，外层 `ScheduleBatch.forward_mode` 都可以统一记作 `DECODE`，真正触发设备模型执行时，再按需构造 `TARGET_VERIFY`、`DRAFT_EXTEND_V2` 等子阶段的 `ForwardBatch`。

### model_worker 连接两层调用

Scheduler 在 [`Scheduler.init_model_worker()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler.py) 中通过一个极简的绑定把两层接在一起：

```python
if self.spec_algorithm.is_none() or self.draft_worker is None:
    self.model_worker = self.tp_worker
else:
    self.model_worker = self.draft_worker
```

普通解码直接把 `model_worker` 指向 `TpModelWorker`；开启投机后，它被替换成 Spec Worker，由后者去编排 Draft 侧和 Target Worker。对外层主循环而言，调用入口依然统一是 `self.model_worker.forward_batch_generation(batch)`。

### ForwardMode 描述不同层次的工作

看日志里的 `ForwardMode` 时也要分清层次：外层调度用 `EXTEND`、`DECODE`、`MIXED`、`IDLE` 刻画本轮任务，而内部执行再用 `TARGET_VERIFY`、`DRAFT_EXTEND_V2` 标明单次设备前向的输入形态。因此统计上记作“一次 Scheduler DECODE”，底层很可能已经包含多次模型前向调用。

## 二、CPU、设备与下一轮状态怎样错开

一条请求的数据流会依次流过几类对象：[`schedule_batch.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/schedule_batch.py) 将 `ScheduleBatch` 明确定义为高层调度数据，由 `Req` 和 `ReqKvInfo` 汇总而来；真正执行时整理成面向模型张量与元数据的 `ForwardBatch`；跑完通过 `GenerationBatchResult` 返回，而 Overlap 模式还会借道 `FutureMap` 把下一轮输入与长度提前接力出去。

正因为 CPU 结算、设备执行和下一轮接力发生在不同的时间点，三处记录的序列长度天然会错开。下面逐个拆解它们的含义。

### `Req.seqlen`：用户逻辑序列时钟

`Req.seqlen` 反映的是 CPU 侧已经记账的逻辑输入与输出总长：

```python
@property
def seqlen(self) -> int:
    return len(self.origin_input_ids) + len(self.output_ids)
```

由于 `output_ids` 要等 Result Processor 处理完返回结果才追加，只要 Host 还没结算上一批，`Req.seqlen` 就不会往前走。

### `kv_committed_len`：Host KV Ledger 的 committed boundary

[`ReqKvInfo`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/schedule_batch.py) 把 `kv_committed_len` 和 `kv_allocated_len` 都初始化为 `0`。前者记 Host 已正式确认的 KV 边界，后者记已经分配出来的槽位容量，正常情况下始终满足 `kv_committed_len <= kv_allocated_len`。

在 Spec V2 里，Host committed 边界统一由 `SchedulerBatchResultProcessor._resolve_spec_v2_tokens()` 推进；Draft Worker 只负责执行和产出接受结果，不直接碰这笔 Host 账本。仓库里甚至专门用 [`test_decode_bookkeeping_ownership.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/test/registered/unit/spec/test_decode_bookkeeping_ownership.py) 的静态 AST 回归测试锁死了修改权限，防止多处乱改把账本写花。

### `ScheduleBatch.seq_lens`：本轮 Device Forward Frontier

相比前两个 Host 字段，设备端本轮前向看到的 `ScheduleBatch.seq_lens` 含义更加直接：

```text
batch.seq_lens
=
当前这一轮 forward 能安全认为已经 KV-ready 的 prefix boundary
```

EAGLE 和 DSpark 在 Verify 结束后立刻算出新边界 `new_seq_lens = old_seq_lens + accept_lens`，并通过 `FutureMap.publish()` 提前交给下一轮。于是就出现了开头那幕：设备端已经站在 Verify N 的新 frontier 上准备开跑，CPU 上的 `Req.seqlen` 和 `Req.kv.kv_committed_len` 仍停在旧位置，要等上轮结果结算完成后才会追上来。

<a id="verify-iteration-token"></a>

### Overlap 允许领先一轮 Verify

设备最多能领先 Host 多少？[`mamba_lazy_spec_in_window()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/schedule_batch.py) 处的注释把上限写得很准确：

```text
kv_committed_len lags device seq_lens
by up to one verify under overlap;
the 2x window absorbs it.
```

注意这里的单位是“一轮 Verify”，而不是“一枚 Token”，因为一轮投机验证可以一次推进多枚 Token。假设某轮 `accept_lens = 4`，设备端 frontier 已经推进到 `ScheduleBatch.seq_lens = C + 4`，而 Host 账本 `Req.kv.kv_committed_len` 还在 `C`。虽然两边差了 4 个 Token，逻辑上依然只落后一轮尚未结算的 Verify。普通 overlap 主循环也是同样的双拍结构，先发射当前 batch、把结果入队，再回头结算上一批结果，天然最多领先一轮前向。

<a id="reserve-2x"></a>

### KV reserve 怎样覆盖这段领先

明白了“最多落后一轮 Verify”，[`get_alloc_reserve_per_decode()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/mem_cache/allocation_sizing.py) 里那个看似保守的 `2x` 系数就完全合理了：

```python
def get_alloc_reserve_per_decode() -> int:
    """
    The 2x is a double-buffer that absorbs
    the kv_committed_len lag in overlap mode.
    """
    return 2 * get_alloc_len_per_decode()
```

第 `N+1` 轮开始规划 KV 时，Host 看到的 `kv_committed_len` 可能还停在 `C`，但设备其实已经把第 `N` 轮接受的 `accepted_N` 个位置用掉了，推进到了 `C + accepted_N`。为了不踩穿尚未结算的那段区间，预留容量必须同时兜住“上一轮尚未结算的领先量（one-verify host lag）”和“本轮即将使用的投机工作集（current speculative working set）”。只按单轮最大足迹预留一定会撞车，所以这里采用 `2 × alloc_len` 做双缓冲。

### `Req.seqlen` 与 `kv_committed_len` 为什么经常差 1？

哪怕关掉 Overlap、Host 已经完成结算，活跃解码请求上 `Req.seqlen` 和 `kv_committed_len` 也经常相差 1。根源在于那枚还没上卡算过 KV 的 pending bonus。

假设当前 `kv_committed_len = P`，说明区间 `[0, P)` 已经落好 KV，而上一轮新采出的 pending bonus 位于位置 `P`。它已经追加进 `output_ids`，所以 `Req.seqlen = P + 1`，但要等到下一轮被当作输入送进模型，才真正拥有自己的 KV。下一轮以这枚 `old_bonus` 为 root，如果最终接受了 3 个 Draft 并产出一枚新 bonus，即输出 `D1 D2 D3 B2`，那么本轮实际算过 KV 的输入恰好是 `old_bonus`、`D1`、`D2`、`D3` 共 4 个位置。CPU 结算时执行：

```python
req.kv.kv_committed_len += 4
req.output_ids.extend([D1, D2, D3, B2])
```

两边同时加 4，差值依然保持为 1，只是悬在边界外的 pending Token 换成了新的 `B2`。这套心智模型适用于活跃的稳态解码请求；遇到状态切换、Mixed Chunk 或请求结束时，仍需结合具体执行阶段来读长度。

## 三、预留 KV 空间并保留提交边界

每轮解码启动前，[`ScheduleBatch.prepare_for_decode()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/schedule_batch.py) 负责为下一轮腾出 KV 空间。普通解码只需给每条请求配 1 个槽位、写入 `req_to_token` 并把长度加 1；投机解码则转入 `spec_prepare_for_decode(batch)`，先替未知接受结果的候选们把空间预留出来。

### EAGLE 做的是 speculative reserve

以 EAGLE 为例，[`eagle_prepare_for_decode()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/eagle_utils.py) 先取到预留量，经 `page_aligned_decode_alloc_lens()` 算出 `cur_kv_lens`、`nxt_kv_lens` 和 `num_needed_tokens`，再调用 [`alloc_for_spec_decode()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/mem_cache/allocation.py) 分配槽位。这一步只把分配水位往上推：`req.kv.kv_allocated_len = max(req.kv.kv_allocated_len, nxt_kv_len)`，而 `kv_committed_len` 保持不动。

<a id="watermark"></a>

把分配水位和提交水位拆开，是投机 KV 管理的核心原则：`allocated` 划定可写草稿区，`committed` 守住已确认历史。候选 Token 必须先拿到物理槽位才能进 Verify，但它们能不能转正，只能由后续的 Accept 结果说了算。

### 预留区间中的候选

```text
0
│
├──────── committed ────────┤──────── reserve ────────┤
│                           │                          │
                            C                          A
                            ▲                          ▲
                    kv_committed_len          kv_allocated_len
```

Draft 与 Verify 可以安全地在 `[C, A)` 这段预留区里写临时 KV，等 Accept 落槌，再把其中真正被接受的前缀收编进正式历史。

## 四、on_publish 发布哪一部分进度

从外层调度循环看，每一轮都是标准的四步：`get_next_batch_to_run()` → `prepare_for_decode()` → `run_batch()` → `process_batch_result()`。在 Spec V2 里，`run_batch()` 调到 `self.model_worker.forward_batch_generation()` 时，控制权就交给了投机编排者。

### EAGLE：一次 Scheduler DECODE 包含 Draft → Verify → Accept → Draft Extend

EAGLE 在单次 `DECODE` 调用里把整套微状态机走完：

```text
ScheduleBatch(DECODE)
        ↓
draft()
        ↓
EagleVerifyInput
        ↓
verify()
        ↓
eagle_sample()
        ↓
accept_lens / accept_index / new_seq_lens
        ↓
_draft_extend_for_decode()
        ↓
GenerationBatchResult
```

执行 Verify 时，Worker 会临时把内部模式切到 `TARGET_VERIFY` 并构建 Target 侧的 `ForwardBatch`。从外层看这只是一个 `DECODE` 宏观状态，内部却依次切过 `DRAFT → TARGET_VERIFY → ACCEPT → DRAFT_EXTEND` 四个微观阶段，全部完成后再把结果包成 `GenerationBatchResult` 交回 Scheduler。

<a id="dspark-scheduler-contract"></a>

### DSpark 的 GenerationBatchResult

DSpark 内部的候选生成方式和 EAGLE 完全不同，要经过 Proposal、Confidence 评估、Verify Budget 计算、`schedule_layout()`、Target Verify、`accept_and_finalize()` 以及 `commit_hidden` / Mamba state，但出口契约长得一样：

```python
GenerationBatchResult(
    next_token_ids=...,
    accept_lens=...,
    next_draft_input=...,
    new_seq_lens=...,
)
```

这正是解耦的好处：外层 Scheduler 根本不需要操心里面展开的是候选树还是动态预算，它只关心三个交接答案，即本轮接受了什么、下一轮 frontier 在哪、下一轮的 draft state 是什么。

<a id="on_publishnew_seq_lens"></a>

### on_publish 发布确定的 frontier

既然 Overlap 允许下一轮提前准备，Worker 就不必等到整个函数返回才把新长度交给下一轮，而是在新边界一旦尘埃落定，就主动调用 `on_publish(new_seq_lens)`。不同算法因为尾部收尾动作各异，触发 `on_publish` 的切入点也略有差别：

<a id="eagle-multi-layer-eagle-frozen-kv-mtp"></a>
<a id="dspark"></a>
<a id="dflash"></a>
<a id="ngram-uno"></a>

| 路径 | `on_publish(new_seq_lens)` 与其他工作的顺序 |
| --- | --- |
| EAGLE / Multi-layer EAGLE / Frozen-KV MTP | Target Verify、Accept 确定新长度后发布，再由 Draft Extend 追平 Draft 状态 |
| DSpark | `accept_and_finalize()` 后发布，部分 post-verify state commit 继续执行 |
| DFLASH | Verify / Accept 后，必要时先更新 Target Mamba state，再发布；之后将接受的 Target hidden 物化到 Draft KV |
| NGRAM | accepted KV 搬运后发布，之后更新 Host corpus |
| UNO | 接受得到新长度后直接发布 |

对比 EAGLE 把 fence 放在 verify-end、以及 [`DSparkWorkerV2._forward_decode()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) 在 publish 之后继续做部分提交就能发现：“长度已发布”“设备尾部收尾完成”“Worker 函数返回”其实是三个不同的时间点。

### 发布之后怎样保证依赖

`on_publish` 一落定，`schedule_stream` 就可以先去跑下一轮的 Host 调度与 KV 预留，不用干等。至于本轮还没做完的设备端尾部工作（如 Draft Extend、Mamba commit 和 hidden materialization），它们都排在同一个 `forward_stream` 上，下一轮真正依赖这些状态的模型前向会靠流内程序顺序自然排在它们后面：

```text
Forward Stream:
Verify N
   ↓
Accept N
   ↓
publish(frontier N)
   ↓
Draft/State Commit N
   ↓
Forward N+1


Schedule Stream:
             publish fence
                   ↓
          Prepare Schedule N+1
```

这样既让下一轮的调度准备和本轮的设备尾部重叠起来，又不会破坏设备端状态依赖。

<a id="prefill-publish"></a>

### Prefill 发布已物化的 Prefix

Prefill 阶段的发布逻辑和 Decode 是一脉相承的：Target Prefill 跑完后，直接把 `new_seq_lens = batch.seq_lens` 发布出去，再接着做 Draft prefill 或 hidden injection。之所以不加 1，是因为 `batch.seq_lens` 代表当前已经 KV-ready 的 prompt 边界，而 Prefill 末尾新采出的第一枚输出 Token 会留作下一轮的 pending root，本轮并没有替它算过 KV，这和 Decode 末尾保留 pending bonus 的约定完全一致。

## 五、隔离临时字段与保护共享对象

Spec Worker 在单轮内部会反复复用同一个 `ScheduleBatch` 对象，频繁改写 `forward_mode`、`input_ids`、`seq_lens`、`seq_lens_cpu`、`seq_lens_sum`、`spec_info`、`out_cache_loc` 和 `sampling_info`。比如把 `forward_mode` 临时从 `DECODE` 切成 `TARGET_VERIFY`，或者把 `batch.spec_info` 替换成 `EagleVerifyInput`。

如果这些临时改写漏回了外层 Scheduler，下一轮调度可能会误以为 batch 还停留在 `EXTEND` 或 `TARGET_VERIFY` 阶段，轻则按错形态分配缓存，重则触发重复合并。但这里有一个非常容易忽略的坑：**临时替换字段引用，与原地修改字段指向的共享对象，隔离效果完全不同。**

### `_forward_isolation()` 恢复字段绑定，不深拷贝整个 Batch

[`Scheduler._forward_isolation()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler.py) 采用的是轻量级浅快照：进入隔离区前，把 `ScheduleBatch` 所有字段的当前引用记进字典；退出时逐个 `setattr` 恢复回去：

```python
snapshot_v2_full = not batch.spec_algorithm.is_none()

sched_snapshot = {
    f.name: getattr(batch, f.name)
    for f in dataclasses.fields(batch)
}
```

```python
for name, value in sched_snapshot.items():
    setattr(batch, name, value)
```

因为它并没有深拷贝整个 batch，Worker 里不同的写法在退出隔离区后表现截然不同：

| Worker 内的操作 | 退出 isolation 后 |
| --- | --- |
| `batch.seq_lens = new_tensor` | 字段重新指向原 Tensor |
| `batch.seq_lens.add_(1)` | 原 Tensor 的内容已改变，恢复引用不能撤销它 |
| 修改字段所引用的列表或嵌套对象 | 不会因 `setattr` 自动恢复内部内容 |

因此 `_forward_isolation()` 解决的是“撤销临时重绑”，凡是可能被原地修改的共享对象，都必须靠单独的副本或显式同步来保护。

### `sampling_info` 为什么还要额外换成 forward-only copy？

`sampling_info` 就是最典型的共享对象。进入隔离前，Scheduler 会特意把它换成一个前向专用副本：

```python
batch.sampling_info =
    sched_sampling_info.copy_for_forward()
```

因为单次投机解码内部可能多次调用 `ForwardBatch.init_new()`，如果所有子阶段共用 Scheduler 的那份 sampling state，重复调用会把 penalty 累加多次。换上 forward-only copy 后，内部前向各自用自己的视图，Scheduler 原有的采样状态得以原样保留。

### Overlap 下还要保活两轮 tensor reference

在 Overlap 模式下，光恢复字段引用还不够安全。`record_batch_in_overlap` 还会用一个两槽 ring buffer 把每轮的 `batch` 和 `attr_snapshot` 一并存下来，强行保活旧的张量引用。

设想 Worker 在内部重绑了 `batch.input_ids`、`batch.out_cache_loc` 或 `batch.spec_info`，而设备端 `forward_stream` 上排队的算子其实还在读取重绑前的旧张量。要是 Python 侧因为失去引用提前释放了它们，显存分配器就可能把那块空间分给新张量，直接踩坏还在跑的 kernel 输入。恢复字段保证外层语义不乱，ring buffer 保活引用保证设备不读野指针，两手缺一不可。

<a id="re-commit"></a>

### isolation 之后怎样接回跨轮状态

退出 `_forward_isolation()` 把字段全部拨回了进入前的旧绑定，那么本轮真正算出来、要传给下一轮的新状态该怎么接回去？答案是通过明确的返回字段显式接回，而且 Overlap 和 Non-overlap 走的是两条路。

#### Overlap 路径

Overlap 路径不直接用 `new_seq_lens` 覆盖 `batch.seq_lens`，只把下一轮的 draft 输入和接力索引挂回 `batch`：

```python
batch.input_ids = None

batch.spec_info =
    batch_result.next_draft_input

batch.spec_info.future_indices =
    future_indices
```

真正的新长度通过 `FutureMap.publish` 经由中继传给下一轮，等到下一轮调用 `future_map.resolve_seq_lens_cpu(batch)` 时才取出最新的 frontier。这样就把“跨轮对象句柄”（`next_draft_input` / `future_indices` 挂在 `ScheduleBatch` 上）和“异步数值状态”（`new_seq_lens`、bonus、topk、hidden 留在 `FutureMap` 里）彻底拆开了。

#### Non-overlap 路径

没有异步中继的 Non-overlap 路径就简单得多，退出隔离区后直接把本轮结果原地写回 `batch`，送入下一轮同步执行：

```python
batch.spec_info = batch_result.next_draft_input

batch.seq_lens = batch_result.new_seq_lens

batch.seq_lens_cpu =
    batch_result.new_seq_lens.to("cpu")

batch.seq_lens_sum =
    int(batch.seq_lens_cpu.sum())

batch.input_ids = None
```

<a id="rollback"></a>

### ForwardMode 临时绑定的恢复

归功于这层快照恢复，像 `TARGET_VERIFY`、`DRAFT_EXTEND_V2` 这些内部 `forward_mode`，以及 verify 阶段的临时 `input_ids`、`out_cache_loc`、`EagleVerifyInput` 和临时 `seq_lens`，在退出隔离区时都会自动滚回外层的 `DECODE` 状态，而需要跨轮延续的成果则通过上面的显式接回路径进入下一轮。

### 字段隔离与显式提交的边界

把隔离区退出时的规则收成一张对照表，排障时能少走很多弯路：

| 对象变化 | 隔离区退出后的处理 |
| --- | --- |
| `ScheduleBatch` 字段被重新绑定 | 恢复进入时保存的字段值或对象引用 |
| 原 Tensor 或嵌套对象被原地修改 | 浅快照不会自动撤销，需要调用方单独保护 |
| 下一轮 Draft 输入、长度与 bonus | 通过对应结果和交接路径显式发布或提交 |

如果日志里发现字段引用明明恢复了、数值却不对劲，十有八九是有代码在共享对象内部做了原地修改，必须顺着实际写入点排查。

前面讨论的都是标准投机 Decode。一旦混入 Mixed Chunk，pending bonus 会被改造成单 Token `EXTEND`，长度语义也会随之发生一次微妙的 `+1` 转换。

## 六、进阶：Mixed Tail 的 FutureMap 重建

<details markdown="1">
<summary>展开 Mixed Tail 的字段变化与 +1 来源</summary>

在 Overlap 搭配 Mixed Chunked Prefill 时，`FutureMap` 解析 Mixed Tail 会做一次局部的 `+1` 长度转换，同时重绑输出缓存槽位：

```python
fresh = self.new_seq_lens_buf[idx]

seq_lens = batch.seq_lens.clone()
seq_lens[-n:] = fresh + 1
batch.seq_lens = seq_lens
```

```python
out_cache_loc[-n:] =
    req_to_token[idx, fresh]
```

乍看之下，这和普通投机解码里 `new_seq_lens = next KV-ready frontier` 的定义差了一位。其实只要拆开 Mixed Tail 到底算了什么，这个 `+1` 就完全顺理成章。

<a id="mixed-chunk"></a>

### Mixed Chunk 合并 Prefill 与单 Token tail

mixed chunked prefill 会把新进来的 prefill 请求和正在跑的 decode 请求拼进同一个 `ForwardMode.MIXED` batch。原本在跑投机解码的请求，在这一轮并不会走常规的投机 Verify，而是退化成一个 1-token `EXTEND` tail 跟着 prefill 一起算。`mix_with_running` 里的注释点明了布局约定：`a tail's prefix is its row length - 1`，而投机行在这之前还停留在 committed base 上。

<a id="speculative-request-1-token-tail"></a>

### tail 物化的是 pending bonus

这个 1-token tail 喂进去的输入，恰好就是那枚悬在边界外的 pending bonus。假设 `FutureMap` 里最新的 `fresh` frontier 是 `C`，说明 `[0, C)` 已经 KV-ready，pending bonus 正位于位置 `C` 等待计算。现在 Mixed Extend 要以 `[0, C)` 为 prefix、把位置 `C` 的 bonus 算掉，那么这次 EXTEND 跑完后的完整长度（full length）就是 `C + 1`：

```python
seq_lens = fresh + 1
```

同时，它的 KV 写入槽必须指向位置 `C`：

```python
out_cache_loc =
    req_to_token[idx, fresh]
```

画成坐标轴一目了然：

```text
FutureMap new_seq_lens = C

KV-ready:
|====================|
0                    C

                     B
                     ▲
               pending bonus


Mixed 1-token EXTEND:

prefix_len = C

input = B

write position = C

full seq_len = C + 1
```

所以 `+1` 并不是语义漂移，而是从“KV-ready 的基线长度”换算成“单 Token Extend 执行后的完整长度”。

<a id="result-processor-kv_committed_len-1"></a>

### Result Processor 提交已执行的 bonus

既然这一轮确实把 pending bonus 算成了正式 KV，Host 账本也必须对应记上一笔。在 [`SchedulerBatchResultProcessor.process_batch_result_prefill()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py) 中可以看到这段专门的提交逻辑：

```python
if (
    not req.finished()
    and batch.decoding_reqs
    and req in batch.decoding_reqs
    and not batch.spec_algorithm.is_none()
):
    req.kv.kv_committed_len += 1
```

源码注释把来龙去脉讲得很透彻：

```text
A mixed spec tail committed its pending bonus token;
advance so the next spec prepare_for_decode
reserves from the right base.
```

有了这句 `kv_committed_len += 1`，下一轮投机解码再做 KV 预留时，起点才不会少算这一位。

<a id="futuremap-resolve-1"></a>

### 普通 FutureMap resolve 保留原 frontier

对照来看，普通投机解码的下一轮仍然要把 bonus 当作 Verify root 送进模型，起始 frontier 必须保持为 `C`。如果提前写成 `C + 1`，就会把尚无 KV 的 Token 错当成已有历史。因此普通解析始终保持 `seq_lens = new_seq_lens`，只有 Mixed Tail 改走单 Token EXTEND 时才会变成 `new_seq_lens + 1`。

<a id="1-dp-attention"></a>

### DP Attention 有另一条模式转换路径

在 Spec + DP Attention 下，组批走的是另一套约束。[`Scheduler.get_next_batch_to_run()` 附近](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler.py)明确要求 `make sure prefill and decode batches will not be mixed`，会在 merge 前先跨 DP 协调 Prefill/Decode 模式，不会直接走普通 mixed chunk。

当其他 DP rank 在跑 Extend、本地 DP rank 只有 Decode 时，为了保持同构模式并复用 Extend Graph，[`SchedulerDPAttnAdapter.maybe_convert_decode_to_extend()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler_components/dp_attn.py) 会调用 `batch.convert_decode_to_extend()`，把整批 Decode 临时转成 1-token EXTEND 视图，并直接按已经准备好的完整序列长度解释为 `prefix = seq_len - 1`、`extend_len = 1`。这条路径压根不经过 `FutureMap.resolve_mixed_spec_tails`；`new_seq_lens + 1` 属于 overlap mixed-tail 的晚绑定逻辑，分析 DPA 模式转换时不能混为一谈。

<a id="late-bind"></a>

### FutureMap 执行前再绑定长度

之所以必须拖到执行入口再做这次重绑，还是因为 Overlap 下 Host 落后一轮：调度时刻 `mix_with_running` 只能先拿旧进度拼出一个临时（provisional）tail；等真正走到执行入口 `resolve_forward_inputs()`，代码先等待 `publish_ready` 信号，再从 `FutureMap.new_seq_lens_buf` 读出最新值，把 `prefix`、`out_cache_loc` 和 `seq_lens` 一次性换成新鲜的设备 frontier，确保 tail 接在最新历史上起跑。

</details>

## 七、对齐 Scheduler 跨轮日志

把前面散落在各处的 Host 账本、本轮执行与下一轮发布合到一张完整的流程图里，整条数据与控制链路就清晰了：

```mermaid
flowchart TD
    A[Req / ReqKvInfo] --> B[ScheduleBatch.prepare_for_decode]

    B --> C{Speculative?}

    C -->|No| D[alloc_for_decode: one token]
    C -->|Yes| E[spec_prepare_for_decode]

    E --> F[Reserve speculative KV capacity]
    F --> G[ScheduleBatch DECODE]

    G --> H[Spec Worker]

    H --> I[Draft / Proposal]
    I --> J[Target Verify]
    J --> K[Accept]

    K --> L[new_seq_lens]
    K --> M[accept_lens / accepted output]
    K --> N[next bonus / next draft state]

    L --> O[FutureMap.publish]
    N --> P[Draft / post-verify state commit]
    P --> Q[GenerationBatchResult]

    Q --> R[FutureMap.stash]
    Q --> S[BatchResultProcessor]

    S --> T[req.output_ids += retained accepted run]
    S --> U[req.kv.kv_committed_len += retained length]
    S --> V[finish / grammar / metrics]

    O --> W[Next scheduling iteration]
    R --> W

    W --> X[resolve_seq_lens]
    W --> Y[resolve_forward_inputs]

    X --> B
    Y --> B
```

图里并存的三种进度分别由不同组件推进，排查问题时先把手里看到的字段归到对应档位：

<a id="pastcpu-settle"></a>
<a id="present-scheduler-transaction"></a>
<a id="futurecpu-settle-gpu"></a>

| 进度 | 对应对象 | 此时表示什么 |
| --- | --- | --- |
| Host 已结算 | `Req.output_ids`、`Req.kv.kv_committed_len` | 已处理请求结果及正式 KV 边界 |
| 本轮执行 | `ScheduleBatch`、`ForwardBatch` | 当前调度事务及临时 TARGET_VERIFY / DRAFT_EXTEND 状态 |
| 下一轮已发布 | `FutureMap.new_seq_lens`、`FutureMap.output_tokens_buf`、`next_draft_input`，以及 topk / hidden / confidence | 下一轮可以依赖的输入和进度 |

<a id="debug-scheduler"></a>

### 按请求、轮次记录交接字段

实际排查投机调度错位时，建议按单条请求、逐轮打印下面这组交接字段：

```text
rid

len(origin_input_ids)
len(output_ids)
Req.seqlen

req.kv.cache_protected_len
req.kv.kv_committed_len
req.kv.kv_allocated_len

batch.forward_iter
batch.forward_mode
batch.seq_lens
batch.seq_lens_cpu

type(batch.spec_info)
future_indices

result.accept_lens
result.new_seq_lens

FutureMap.new_seq_lens_buf[req_pool_idx]
FutureMap.output_tokens_buf[req_pool_idx]
```

打日志时最好一并标明写入方、所处阶段，以及这个数字代表的是 `committed`、`allocated` 还是包含 pending bonus 的逻辑长度。同样一个整数，在普通 Decode、`TARGET_VERIFY`、Mixed 单 Token Extend 和 DPA decode→extend 视图里可能指向完全不同的输入边界。把这些上下文一起钉进时间线，就能顺着 publish、resolve 和结果结算的先后顺序，迅速抓出漏提交、重复处理或共享对象被原地改写的位置。

## 源码阅读入口

以下入口采用本文固定版本 `sgl-project/sglang @ 5f017ffabb6ab8d214f6a4616ee8bd98a376034a`，可按调用顺序顺藤摸瓜：

| 目标 | 固定版本源码 |
| --- | --- |
| `Req / ReqKvInfo / ScheduleBatch` | [`schedule_batch.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/schedule_batch.py) |
| `ForwardMode / ForwardBatch.init_new()` | [`forward_batch_info.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/model_executor/forward_batch_info.py) |
| Scheduler Event Loop / `run_batch()` | [`scheduler.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler.py) |
| Spec Worker dispatch | [`Scheduler.init_model_worker()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler.py) |
| `_forward_isolation()` | [`scheduler.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler.py) |
| Spec Decode Preparation | [`spec_utils.py::spec_prepare_for_decode()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/spec_utils.py) |
| EAGLE reserve | [`eagle_utils.py::eagle_prepare_for_decode()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/eagle_utils.py) |
| Spec KV sizing / double reserve | [`allocation_sizing.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/mem_cache/allocation_sizing.py) |
| Spec KV allocation | [`allocation.py::alloc_for_spec_decode()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/mem_cache/allocation.py) |
| EAGLE V2 micro-state machine | [`eagle_worker_v2.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/eagle_worker_v2.py) |
| Shared EAGLE Verify | [`eagle_worker_common.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/eagle_worker_common.py) |
| DSpark decode state machine | [`dspark_worker_v2.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) |
| DFLASH publish / draft-KV materialization | [`dflash_worker_v2.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/dflash_worker_v2.py) |
| UNO publish contract | [`uno_worker_v2.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/uno_worker_v2.py) |
| NGRAM publish contract | [`ngram_worker.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/speculative/ngram_worker.py) |
| `GenerationBatchResult` | [`managers/utils.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/utils.py) |
| Spec host commit | [`batch_result_processor.py::_resolve_spec_v2_tokens()`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py) |
| Mixed spec tail commit | [`batch_result_processor.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler_components/batch_result_processor.py) |
| `FutureMap.publish / stash / resolve` | [`overlap_utils.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/overlap_utils.py) |
| DP decode→extend conversion | [`dp_attn.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/python/sglang/srt/managers/scheduler_components/dp_attn.py) |
| Bookkeeping ownership regression test | [`test_decode_bookkeeping_ownership.py`](https://github.com/sgl-project/sglang/blob/5f017ffabb6ab8d214f6a4616ee8bd98a376034a/test/registered/unit/spec/test_decode_bookkeeping_ownership.py) |

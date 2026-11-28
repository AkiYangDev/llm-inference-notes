# 多卡投机解码：Draft、Verify 与 Accept 怎样保持一致

多卡投机解码里最容易把人带偏的故障，往往是日志末尾那一声 collective 超时。假设同一条请求在 Rank0 接受了 3 枚 Draft Token，在 Rank1 只接受了 2 枚，两边各自的局部 GEMM 照样能算完，并不会当场报错。真正的分叉要到下一轮才会爆发：两个 Rank 带着不同的序列长度、不同的 KV 槽位边界和不同的起始 Token 再次走进集合通信，最后看到的长尾等待或死锁，往往只是几步之前一次控制面分歧一路传下来的终点。

分布式模型天然允许权重与激活分片，协作处理同一请求的 Rank 却必须对“这一轮接受了什么、下一轮从哪继续”保持一致。下文先厘清哪些 Rank 真正共同服务同一条请求，再顺着 DSpark 的同步位点（Site）与 EAGLE 的不同执行分支，拆解候选 Token、验证长度和接受结果是如何在多卡间对齐的，最后把控制面广播放回 HCCL、ZBAL 与 DeepEP 的通信层次里对照。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

源码固定为 `sgl-project/sglang @ 5c69e32abe013fa1b913022682a3104c79105f37`，核对日期为 2026-09-20。主线为 PP1 的 V4、DSpark V2、EAGLE/NextN、DPA、Ascend NPU。PP relay 的跨 stage 状态不在本篇展开；TP16/DP8 用于组划分示意，模型可运行条件另行核对。

</details>

## 一、先区分计算分片与执行决策

谈多卡一致，最先要分清哪些东西“本来就不该一样”，哪些东西“差一个数就会出事”。列并行里 Rank0 算 `X @ W0`、Rank1 算 `X @ W1`，权重分片不同，本地算出的局部张量自然不同；MoE 里 EP0–EP3 分别持有 Expert0–Expert3，把 activation 分发到各自专家，这也是架构预期的分工。

真正要求跨卡对齐的，是决定下一步执行形状和历史边界的控制状态。把这两类对象拆成数据面（Data Plane）和控制面（Control Plane），界线会清楚很多：

| 层次 | 可以不同吗 | 例子 |
| --- | --- | --- |
| Model Data Plane | 可以，甚至设计上就应该分片 | Q/K/V shard、expert activation、A2A buffer、TP partial output |
| Speculative Control Plane | 同一逻辑请求的协作 Rank 必须达成一致 | Draft token、verify length、accept path、bonus、new seq_len |

用一个小例子就能看出控制面分叉的破坏力。假设两个 Attention-TP Rank 共同验证一条尚未触及长度上限的请求，接受若干 Draft 后再补一枚 Target bonus。如果 Rank0 判定 `correct_len=3`，Rank1 判定为 `2`，记本轮之前的确认长度为 P，两边的状态立刻错开一位：

| 状态 | Rank0 | Rank1 |
| --- | --- | --- |
| 已接受 Draft 数 | 3 | 2 |
| `commit_lens` | 4 | 3 |
| 新 `seq_len` | P+4 | P+3 |

别小看这一枚之差。下一轮的 position 编码、KV 缓存映射位置以及 Draft 的起始输入都会跟着偏移，两个 Rank 从此沿着不同的历史轨迹各自往前跑。ROCm Greedy 分支在 [`eagle_sample()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L800-L1029) 里留下的注释说的正是同一种风险：Accept 后把 `predict`、`accept_index` 与 `num_correct_drafts` 广播给同组 Rank，就是为了避免 `committed seq_lens` 失步，进而把下一轮 TP collective 拖进死锁。

简言之，模型张量继续按分片算，而接受数量、推进长度和新的 bonus 必须在协作者之间严丝合缝地对应起来。

## 二、哪些 Rank 共同处理同一条请求

明确了“要同步什么”，下一个问题是“跟谁同步”。开启 DP Attention（DPA）后，不同副本会各自承接不同的请求，所以整个 TP world 并不共享同一组投机决定。

Attention 层会把一个 TP block 进一步拆解为 `DP × CP × TP`。在 [`derive_attention_widths()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/runtime_context.py#L249-L281) 中，宽度派生逻辑非常直接：

~~~python
attn_dp_size = (
    dp_size
    if enable_dp_attention
    else 1
)

attn_tp_size = (
    tp_size
    // attn_dp_size
    // attn_cp_size
)
~~~

拿一组典型的教学拓扑来算：设 `TP=16`、`DP=8`、`CP=1`、`PP=1` 并开启 DP Attention，可以得到 `attn_dp_size=8`、`attn_tp_size=16/8/1=2`。此时 `tp_rank` 按下式展开，其中 Attention TP 维度变化最快：

~~~text
tp_rank
=
(attn_dp_rank * attn_cp_size + attn_cp_rank)
* attn_tp_size
+
attn_tp_rank
~~~

因此从 0 开始的 16 个 Rank 会被切分成 8 个独立的 Attention-DP 副本，每组两个连续 Rank：

| 副本 | Attention-TP Rank 组 |
| ---: | --- |
| 0 | [0, 1] |
| 1 | [2, 3] |
| 2 | [4, 5] |
| 3 | [6, 7] |
| 4 | [8, 9] |
| 5 | [10, 11] |
| 6 | [12, 13] |
| 7 | [14, 15] |

在 [Attention-TP group construction](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/distributed/parallel_state.py#L2742-L2774) 里，`initialize_model_parallel()` 正是按这样的连续区间切出每个通信组：

~~~python
st = (
    tp_group_idx * tensor_model_parallel_size
    + cp_dp_combined_idx * attn_tp_size
)

en = st + attn_tp_size

ranks = list(range(st, en))
~~~

分组一落定，一致性边界也就清楚了。Rank0 和 Rank1 共同服务副本 0 的请求，候选和接受结果必须一致；Rank2 和 Rank3 属于副本 1，跑的是另一批请求，Rank0 与 Rank2 的 bonus 完全可以不同。

### DSpark 与 EAGLE 的 attn_tp_group

DSpark 和 EAGLE 在选同步组时都遵循这套边界。[`DSparkWorkerV2.__init__()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L120-L230) 在开启 DP Attention 时绑定 `attn_tp_group`，否则退回 `tp_group`：

~~~python
self._tp_sync = SpecTpSync(
    parallel.attn_tp_group
    if parallel.enable_dp_attention
    else parallel.tp_group
)
~~~

EAGLE Sampling 路径采用完全相同的选择逻辑：

~~~python
tp_group = (
    get_parallel().attn_tp_group
    if is_dp_attention_enabled()
    else get_parallel().tp_group
)
~~~

需要补一句部署约束：上面的 `TP16/DP8` 只是为了把组划分讲清楚，固定版本的 V4 MoE Draft Worker 实际要求 `attn_tp_size=1`，真实上线时还要同时满足这条限制。

## 三、DSpark 怎样同步决策和布局参数

DSpark 把所有需要跨卡对齐的控制边界收拢进 [`SpecTpSync`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_tp_sync.py)，并用显式的 Site 标识每一处同步点，允许通过环境变量按位点开关：

~~~python
class SpecTpSync:
    """Broadcasts a speculative decision from rank 0 to its TP group."""
~~~

核心方法 `sync()` 的逻辑很克制，只在当前位点处于启用集合时向组内广播：

~~~python
def sync(self, site, values):
    if site in self._sites:
        self._tp_group.broadcast(
            values,
            src=0,
        )
    return values
~~~

在 [`SGLANG_SPEC_TP_SYNC`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/environ.py#L1362-L1375) 中，默认配置为 `all`。这里的 `src=0` 指的是组内编号，例如在组 `[2,3]` 里广播源就是全局 Rank2；并且只有当 Site 开启且组宽大于 1 时才会真正触发通信，单 Rank 场景直接沿用本地结果。顺着一次完整的 DSpark 周期，可以看到四个关键同步点各自卡在什么位置。

### Draft Token 是显式同步点

候选提议阶段是第一道关口。在 [`sample_draft_block()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L130-L200) 里，Greedy 和 Sampling 两条路径各自经过对应的 Site，Multinomial 路径另有 `DSPARK_DRAFT_MULTINOMIAL`：

~~~python
tp_sync.sync(
    DSPARK_DRAFT_GREEDY,
    argmax_token,
)
~~~

~~~python
tp_sync.sync(
    DSPARK_DRAFT_SAMPLE,
    sampled_token,
)
~~~

为什么不能等到 Verify 结束再统一？假设同一条请求在 Rank0 提议了 A、在 Rank1 提议了 B，后续 Target Verify 喂进去的输入序列本身就已经分叉。事后再去对齐接受长度，也无法把已经算偏的上下文补回来，所以候选 Token 必须在离开 Draft 阶段前就锁死。

<a id="verify_lens-control-decision-layout"></a>

### Planner 用 verify_lens 决定布局

确定了候选，接下来要决定本轮为每条请求分配多少验证预算。[`DSparkVerifyPlanner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_planner.py#L575-L603) 算出逐请求的 `verify_lens` 后，立刻通过 `DSPARK_PLAN` 同步：

~~~python
verify_lens = ScheduleVerifyLensTopk.execute(...)

self._tp_sync.sync(
    DSPARK_PLAN,
    verify_lens,
)
~~~

注意这里广播的只有 `verify_lens` 本身，`positions`、KV 缓存位置和临时 buffer 依然由各 Rank 本地构造。每个 Rank 拿到一致的 `verify_lens` 后，结合已经对齐的请求顺序与 Prefix 长度，各自推导出相同的 Verify 行数和逻辑布局。同步长度张量能够派生出一致布局的前提，正是上游请求列表与历史边界本身没有先错位。

### Accept 同步的是最小决定量

Target Verify 跑完进入 [`TargetVerifyExecutor.accept_and_finalize()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_verify.py#L138-L206)，DSpark 同样只广播最小决定量：

~~~python
self._tp_sync.sync(site, correct_len)
self._tp_sync.sync(site, bonus)
self._tp_sync.sync(site, cap_trim_lens)
~~~

拿到这三个量以后，各 Rank 再在本地运行 `FinalizeAcceptLens` 和 `BuildOutTokens`，算出 `commit_lens`、`new_seq_lens` 与 `out_tokens`。把广播压缩到最小决定量、让派生状态在本地算，既省掉了搬运整批中间 buffer 的开销，也同样依赖各 Rank 在进入 Accept 前已经对齐了请求与输入。

<a id="spectpsync-decision-broadcast"></a>

### SpecTpSync 还协调初始化资源

除了运行期的投机决策，[`DSparkWorkerV2.init_cuda_graphs()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) 还会借助 `available_memory_gb(...)` 协调启动时的资源边界。当 `DSPARK_MEM` 开启时，它在指定通信组内取最小可用显存，统一决定 Draft Graph 与 folded sampling 等初始化配置：

~~~python
available_mem = self._tp_sync.available_memory_gb(
    DSPARK_MEM,
    ...,
    group=self._draft_graph_group,
)
~~~

取最小值是为了防止某个 Rank 余量略小而选出与其他 Rank 不兼容的图容量。到这里可以把 DSpark 的分工收个口：`DSPARK_MEM` / `DFLASH_MEM` 对齐资源上限，`SpecTpSync` 对齐每轮决策，而 hidden states、Q/K/V shard、MoE router activation、EP dispatch buffer、KV page 内容以及 `positions`、`out_cache_loc` 则继续交由各自子系统管理，分别满足逻辑对应或物理分片的要求。

## 四、EAGLE NPU Greedy 的调用与一致性条件

切到 EAGLE/NextN，同步机制画风明显不同。它没有沿用 DSpark 那套按 Site 开关的统一封装，而是在 `eagle_sample()` 内部按 Greedy 与 Sampling 分支分别处理。

### Greedy 分支如何进入

是否走 Greedy 路径，由 [`_verify_uses_greedy()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L695-L710) 判定：

~~~python
return (
    is_all_greedy
    or is_cpu
    or is_xpu
    or (is_hip and not use_rejection_sampling)
)
~~~

当 NPU 上满足 `is_all_greedy` 并进入 [`eagle_sample()` Greedy branch](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L810-L844) 时，各 Rank 先在本地取 argmax 并跑完树验证：

~~~python
target_predict = argmax(target_logits)

predict, accept_index, num_correct_drafts = (
    verify_tree_greedy_func(...)
)
~~~

紧接着的广播却加了平台判断：

~~~python
if _is_hip:
    broadcast(...)
~~~

也就是说，在这个固定版本里，CUDA 和 NPU 的 Greedy 分支在 `eagle_sample()` 这一层**没有**额外的 rank0 Accept broadcast。这一层之外的候选生成和模型前向，仍受各自路径的同步约束。

<a id="npu"></a>

### NPU Greedy 继续依赖上游输入与执行一致

ROCm 分支把为什么要加那次广播写得很直白：

~~~text
per-rank draft tokens can differ
→ accepted drafts differ
→ committed seq_lens desync
→ next TP collective can deadlock
~~~

HIP 路径选择在 Accept 出口显式广播来兜底。固定版本的 NPU Greedy 没有这层兜底，就要求上游输入的候选 Token、Target `argmax` 的结果以及树遍历过程在各协作 Rank 上天然一致。如果要在真实多卡 NPU 配置上验证 Greedy 稳定性，最稳妥的做法就是沿着这三道边界逐 Rank 比对输出。

<a id="sampling-path"></a>

### Sampling 显式同步结果

非 Greedy 的 [`eagle_sample()` Sampling branch](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L881-L1007) 就不赌本地一致性了。Kernel 跑完后，代码直接从组内 rank0 广播三份结果：

~~~python
tp_group.broadcast(predict, src=0)
tp_group.broadcast(accept_index, src=0)
tp_group.broadcast(num_correct_drafts, src=0)
~~~

源码注释指出了原因：浮点非确定性足以让不同卡算出的 `target_probs` 出现微小漂移，一旦跨过采样阈值，各卡就会采到不同的 Token。广播的三类张量各管一摊，缺一不可：

| 广播结果 | 决定什么 |
| --- | --- |
| `predict` | 本轮真正输出的 Token |
| `accept_index` | 树中接受哪条节点路径 |
| `num_correct_drafts` | 序列推进长度 |

为什么要同时广播 `accept_index`，不能只传长度？因为候选树里可能有两条等长分支，比如 `A→B→C` 和 `A→D→E`，它们的接受长度一样，真正要提交的节点与对应的 KV 槽位却完全不同。只统一数量不统一路径，后面照样会写错历史。

## 五、决策同步与模型通信怎样配合

投机决定对齐了，模型前向里的多卡数据搬运依然由数据面通信各自推进。在 DPA 搭配 MoE 的场景下，Attention 到 MoE 的行布局转换走的是另一条独立路径。

当 `attn_tp_size > 1` 且启用 MoE A2A backend 时，[`_run_moe_ffn_dp_sync()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py#L3748-L3915) 会在 post-attention 阶段按 Attention-TP rank 切分 token 行：

~~~python
hidden_states.tensor_split(
    attn_tp_size
)[attn_tp_rank]
~~~

每个 Attention-TP Rank 只把属于自己的那段 Token slice 送入 MoE，等专家计算完毕，再通过 `attn_tp_all_gather` 把行布局拼回下一层需要的完整视图。

把两条线摆在一起看，分工非常清晰：模型通信管的是 Token 行归属、权重张量分片、专家分发与局部结果归并，负责把正确的数据送到该算它的卡上；`SpecTpSync` 管的是 Draft、`verify_lens`、接受结果与 bonus，负责让所有协作卡在下一步执行同一份决定。

### `verify_lens` 怎样影响实际布局

不过，两个协作 Rank 都收到了 `verify_lens=4`，并不自动等价于两边布局没问题。这 4 行要具备相同的逻辑身份，前提是两个 Rank 处理的是同一条请求、同一个投机轮次，并且站在同一个 Prefix 边界上。

反过来，逻辑身份一致，物理地址也完全不必相同。Rank0 把这批 Token 放进 `slot120`，Rank1 放进 `slot500`，只要各自映射到相同的逻辑位置，就是完全正确的；相反，哪怕两张卡凑巧都写了 `slot120`，如果各自挂的不是同一条请求，也是错的。所以排障时，`positions` 要看逻辑对应关系，`out_cache_loc` 要按本地地址理解，日志必须把投机决定、逻辑归属和本地布局一起打出来，才能在物理槽位不同时把两边状态对上号。

## 六、一次分歧怎样影响后续执行

回到开头那个场景，把分歧往后多推几步，就能看清一次微小的控制面失步怎样滚成集体卡死。假设 Rank0 得到 `correct_len=3`、`bonus=X`，Rank1 得到 `correct_len=2`、`bonus=Y`，后续状态会一环扣一环地错开：

<a id="commit-length"></a>
<a id="sequence-length"></a>
<a id="position"></a>
<a id="kv-ownership"></a>
<a id="draft"></a>
<a id="collective"></a>

| 后续状态 | Rank0 | Rank1 | 影响 |
| --- | --- | --- | --- |
| Commit Length | 4 | 3 | 接受结果先产生长度差 |
| Sequence Length | P+4 | P+3 | 正式历史边界不同 |
| 下轮 Position | 从 P+4 开始 | 从 P+3 开始 | 位置与历史访问分叉 |
| KV ownership | 按自身边界分配或复用 | 按另一边界分配或复用 | 本地地址可合法，逻辑历史却不同 |
| Draft 输入 | X | Y | 后续候选从不同 bonus 起步 |

带着这组已经分叉的状态再次走进 Attention TP、MoE EP、DeepEP dispatch/combine 或 AllGather/ReduceScatter 时，两边的 Token 数、行身份乃至通信次序都可能对不上，于是出现 shape mismatch、静默算错、超时或者 collective hang。

排障时最容易踩的坑，就是把超时报错的那行通信代码当成第一现场。很多时候，那里只是某个 Rank 第一次等不到对端、被迫停下来的地方。真正定位要按请求和轮次一路往前倒查，找到首个分歧点；Accept 失步是一个高频怀疑对象，但资源耗尽、链路异常或配置不匹配同样可能引发超时，依然要靠现场证据逐项排除。

如果分歧出现得更早，比如在 Verify 之前 Rank0 算出 `verify_len=4`、Rank1 算出 `5`，那么当轮前向的张量形状就会直接分叉。这正是 `DSPARK_PLAN` 必须在执行前对齐预算的原因，等到 Accept 阶段再去补救已经来不及了。把整条执行链串起来，它始终按以下节奏往前滚：

~~~text
Decision
   ↓
Converge
   ↓
Materialize Layout
   ↓
Distributed Compute
   ↓
Decision
   ↓
Converge
   ↓
Commit
~~~

## 七、HCCL、ZBAL 与 DeepEP 的职责

在 Ascend NPU 上追同步日志，常会同时碰到 HCCL、ZBAL 和 DeepEP 三个名字，容易把“谁承载决策广播”和“谁搬运 MoE 专家激活”混作一谈。其实它们分处不同层次。

### HCCL：默认 NPU distributed backend

在 [`_DEVICE_TO_DISTRIBUTED_BACKEND`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/platforms/device_mixin.py#L86-L93) 里，NPU 默认分布式后端的切换条件写得很清楚：

~~~python
"npu":
    "hccl"
    if not SGLANG_ZBAL_LOCAL_MEM_SIZE > 0
    else "zbal"
~~~

没有启用 ZBAL 时，`tp_group`、`attn_tp_group`、`pp_group` 和 `moe_*` 这些 device process group 默认都走 HCCL，上层的控制面广播自然也由当前 group 对应的 backend 承载。

<a id="zbal-npu-distributed-backend-deepep-adaptor"></a>

### ZBAL backend 与内存、DeepEP adaptor

当 `SGLANG_ZBAL_LOCAL_MEM_SIZE > 0` 时，NPU 后端会切换到 `zbal`，并在初始化阶段调用 `zbal_init`，相关入口分别位于 [`device_mixin.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/platforms/device_mixin.py#L86-L93) 和 [`init_zbal()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/utils.py#L328-L415)。具体部署实际走哪个 backend，取决于启动配置。上层代码看到的仍然是 `GroupCoordinator.broadcast()`，底层承载已经悄然切换，因此排查 `SpecTpSync` 行为时，务必把 group 成员和实际 backend 一起记下来。

<a id="deepep-hcclzbal"></a>

### DeepEP 承接专家 Dispatch 与 Combine

DeepEP 干的是另一件事。[`DeepEPDispatcher`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L972-L1126) 负责跨 EP Rank 把 Token activation 发送给 Router 选中的专家，再把专家输出汇总回来，暴露的是 `dispatch` 与 `combine` 两个语义接口：

~~~text
dispatch(hidden_states, topk_output)

combine(expert_outputs)
~~~

它和投机解码里的 Accept 广播无论交换内容、参与通信组还是触发时机都完全不同。

### ZBAL 与 DeepEP 的组合路径

容易引起混淆的地方在于，ZBAL 还会为 DeepEP 提供底层适配器。在 [`deepep.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L1-L60) 顶部可以看到这段条件导入：

~~~python
_use_zbal = (
    is_npu
    and SGLANG_ZBAL_LOCAL_MEM_SIZE > 0
)

if _use_zbal:
    from zbal.zbal.deepep_adaptor import Config
    from zbal.zbal_buffer import Buffer
else:
    from deep_ep import Buffer, Config
~~~

这条组合路径保留了上层 Dispatcher 的 Dispatch/Combine 语义，只是把底层的 `Buffer` 和 `Config` 换成了 ZBAL 的 adaptor。把四层职责并排对照，边界就非常直观：

| 层 | 角色 | 典型对象 |
| --- | --- | --- |
| Speculative Control | 决定“下一步算什么” | Draft token、verify_len、accept_index、bonus |
| General Distributed Backend | 承载普通 process-group collective | HCCL，或启用后的 ZBAL backend path |
| MoE A2A Semantics | Router 后的 expert dispatch / combine | DeepEP |
| Model Layout Logic | 决定 Tensor 在哪些 group 间 split/gather | TP / DP Attention / EP runtime |

用调用图把它们连起来，注意虚线只代表 `Buffer` 与 adaptor 的供应关系，投机决策广播并不会因为启用了 ZBAL 而绕道经过 DeepEP：

~~~mermaid
flowchart TD
    S[Speculative Control]
    S --> G[attn_tp_group / tp_group broadcast]

    G --> B{NPU distributed backend}
    B --> H[HCCL default]
    B --> Z[ZBAL when enabled]

    M[MoE Router] --> D[DeepEP dispatch/combine]
    Z -. can provide adaptor / Buffer .-> D
~~~

## 八、按执行边界检查一致性

回到一线排障，最有效的方法是把投机决策、逻辑状态和通信调用三层字段放在同一条时间线上逐边界核对：

| 检查层 | 需要对应的内容 | 典型观察字段 |
| --- | --- | --- |
| 投机决策 | 候选、验证范围、接受路径与新 bonus | Draft token、`verify_lens`、`correct_len`、`accept_index`、`bonus` |
| 逻辑状态 | 请求身份、投机轮次、位置与序列进度 | `req_pool_idx`、round、positions、前后 `seq_len` |
| 通信调用 | 参与者、Group、调用顺序与张量形状 | global/TP/Attention/EP rank、group、shape |

不同算法的显式同步点决定了我们该在哪一步抓数：DSpark 看各个 `SpecTpSync` Site；EAGLE 则要区分分支，Sampling/UNO 和 HIP Greedy 在出口自带广播，而固定版本的 CUDA/NPU Greedy 在 `eagle_sample()` 内没有额外广播，要重点核对上游 Draft 与 Target `argmax`。只要沿着同一条请求的 `Draft → Verify → Accept → Commit` 找到协作 Rank 之间第一个出现差异的值，再顺着它接上后面的 KV 错位或 collective 报错，就能把问题牢牢钉在源头上。

### 源码阅读入口

| 目标 | 固定版本入口 |
| --- | --- |
| Speculative TP Sync | [`spec_tp_sync.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_tp_sync.py) |
| 默认 Sync Site 配置 | [`SGLANG_SPEC_TP_SYNC`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/environ.py#L1362-L1375) |
| Attention DP/TP width | [`derive_attention_widths()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/runtime_context.py#L249-L281) |
| Attention rank layout | [`derive_attention_ranks()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/runtime_context.py#L262-L281) |
| Attention-TP group construction | [`parallel_state.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/distributed/parallel_state.py#L2742-L2774) |
| DSpark sync group selection | [`DSparkWorkerV2`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py#L120-L230) |
| DSpark memory coordination | [`DSparkWorkerV2.init_cuda_graphs()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py) |
| DSpark Draft decision sync | [`dspark_draft.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L130-L200) |
| DSpark Planner sync | [`DSparkVerifyPlanner`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_planner.py#L575-L603) |
| DSpark Accept sync | [`accept_and_finalize()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/dspark_components/dspark_verify.py#L138-L206) |
| EAGLE Greedy/Sampling split | [`eagle_sample()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_utils.py#L731-L1029) |
| EAGLE Verify → seq state | [`run_eagle_verify()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L462-L675) |
| EAGLE Tree compaction | [`_finalize_accept_tree_path()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/eagle_worker_common.py#L407-L459) |
| DeepSeek-V4 Attention→MoE bridge | [`_run_moe_ffn_dp_sync()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/models/deepseek_v4.py#L3748-L3915) |
| Draft TP context | [`draft_tp_context()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/speculative/spec_utils.py#L706-L718) |
| Ascend backend selection | [`device_mixin.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/platforms/device_mixin.py#L86-L93) |
| ZBAL initialization | [`init_zbal()`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/hardware_backend/npu/utils.py#L328-L415) |
| DeepEP / ZBAL adaptor | [`deepep.py`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L1-L60) |
| DeepEP dispatch/combine | [`DeepEPDispatcher`](https://github.com/sgl-project/sglang/blob/5c69e32abe013fa1b913022682a3104c79105f37/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L972-L1126) |

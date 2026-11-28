# 投机解码 KV 管理：接受路径怎样提交、整理与回收

Verify 阶段把 `[R, A, B, C]` 四个输入写进了四个连续的 KV 槽位，可最后通过验证的路径却是 `R → A → C`。为了不把拒绝掉的 `B` 留在正式历史里，`C` 必须从后面的槽位搬过来盖住 `B`；与此同时，返回给用户的输出则是从同一组 Verify 行里读出来的 `[A, C, X]`。更有意思的是，这一轮明明拒绝了候选，请求持有的物理 KV 容量却未必当场缩小。

投机解码里的状态管理其实可以拆成三件事：Commit 用来确认正式历史边界，Compact 负责把选中的 KV 和隐藏状态重新排成下一轮消费的连续布局，Rollback 则保证未接受的候选彻底退出后续读取。SGLang 靠“推进边界、定点搬移、预留区复用、原地无效化与整页回收”协同完成这三件事，不需要每次都按字节恢复快照。下面沿着行索引、物理地址和释放边界，把这套生命周期彻底拆清楚。

<details markdown="1">
<summary>源码版本与阅读范围</summary>

源码固定为 `sgl-project/sglang @ 6880a4795533640f41ebb3db9e4ae0af5a371a1f`，核对日期为 2026-09-20。范围包括 Spec V2 EAGLE compaction、classic rejection、Target-only sampling、Ascend V4 C4/C128 生命周期。树索引整理属于通用 EAGLE；固定 V4 DSpark 使用 topk=1 链，提交方式单独说明。

</details>

## 一、Token、Verify 行、逻辑位置与物理槽位

读 KV 搬移源码之前，先把最容易混淆的三套坐标分开。序列里的第 4096 个位置，并不等于 KV Cache 池里的第 4096 行；Token ID、逻辑位置和物理 slot 分别由不同结构表达（以下地址取教学数字，代码省略上下文仅演示调用关系）。

### Logical Sequence Position

假设某条请求当前有效 Prefix 的 `seq_len = 4096`（覆盖逻辑位置 `0...4095`），那么这一轮新送进来的输入就从逻辑位置 `4096` 起排，接着是 `4097`、`4098`。`seq_len` 标定的是逻辑输入边界。

### `req_to_token`：Logical Position → Physical KV Slot

逻辑位置和物理缓存槽之间的桥梁是二维映射表 `req_to_token[req_pool_idx, logical_position]`。以 request #7 为例：

| 逻辑位置 | 物理 KV slot |
| ---: | ---: |
| 4094 | 18320 |
| 4095 | 18321 |
| 4096 | 42080 |
| 4097 | 42081 |
| 4098 | 42082 |

逻辑位置 `4096` 落在物理槽 `42080`，而紧挨着它的前一个位置 `4095` 却在 `18321`。这张表让上层看到的逻辑历史永远连续，底层物理内存却可以分散分页分配。

<a id="out_cache_loc-forward-kv"></a>

### out_cache_loc 指定本次 KV 写入目标

Verify 阶段每条请求要一次前向多行，[`eagle_prepare_for_verify()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/speculative/eagle_utils.py) 负责把本轮候选输入和对应的物理写入目标 `batch.out_cache_loc` 绑在一起。

~~~python
batch.input_ids = verify_input.draft_token

batch.out_cache_loc = assign_extend_cache_locs_uniform_func(
    req_pool_indices=batch.req_pool_indices,
    req_to_token=req_to_token_pool.req_to_token,
    start_offset=batch.seq_lens,
    batch_size=bs,
    draft_token_num=verify_input.draft_token_num,
    device=device,
)
~~~

Target 前向算出 logits 和 hidden states 的同时，也会把这些候选行的 KV 全部写进 `out_cache_loc`。因为必须先算完候选才能做接受判定，物理显存里写进去的内容必然多于下一轮正式允许读取的历史。

<a id="accept_index-kv-slot-accepted-verify-row-path"></a>

### accept_index 选择 Verify 行

当 `topk > 1` 时，草稿候选展开成一棵树。

~~~text
                 root
              /        \
             A          B
           /   \      /   \
          C     D    E     F
~~~

如果最终接受的是 `root → B → E`，选中的行在展平数组里并不连续，必须由 `accept_index` 把它们挑出来，再经由 [`move_accept_tokens_to_target_kvcache()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/speculative/spec_utils.py) 转成搬移所需的源地址与目标地址。

| 搬移位置 | 怎样确定 |
| --- | --- |
| 源 slot | 由 `accept_index` 选出 Verify 行，再查 `out_cache_loc[row]` |
| 目标 slot | 由正式提交的逻辑位置查 `req_to_token` |

记住三者各自的坐标空间：`accept_index` 指向 Verify 行号，`out_cache_loc` 给出本轮临时写入的源 slot，`req_to_token` 给出正式提交的目标 slot。

## 二、接受结果怎样索引输出

新产出的 bonus 来自最后一行有效输入的预测，它自己还没有作为输入跑过模型。因此要读出 `[draft1, draft2, draft3, bonus]` 这四个输出，行索引必须从旧 `root` 开始数。

<a id="greedy-tree-verify"></a>

### Greedy 从 root 行开始记录

在 [`verify_tree_greedy_kernel_triton()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/kernels/ops/speculative/spec_tree.py) 里，遍历一开始就把 `root` 的行号放进 `accept_index[0]`。每匹配上一个 child，就依次做三件事：把该候选 ID 记作上一有效行的预测、把 child 行号追加进 `accept_index`，再刷新 `last_accepted_global_idx`；最后跳出循环时，把末尾 Target 预测的 `bonus` 写进最后有效行。

~~~python
accept_index[0] = root_row
last_row = root_row

for accepted_draft in path:
    predicts[last_row] = accepted_draft
    accept_index[next] = child_row
    last_row = child_row

predicts[last_row] = bonus
~~~

假设 `d1、d2、d3` 全部接受，四条选中行与对应预测如下。

| 有效索引顺序 | 被选中的输入行 | 该行预测 |
| ---: | --- | --- |
| 0 | root | d1 |
| 1 | d1 | d2 |
| 2 | d2 | d3 |
| 3 | d3 | bonus |

有效行是 `[root_row, row_after_d1, row_after_d2, row_after_d3]`，直接读 `predict[accept_index[:4]]` 就能拿到 `[d1, d2, d3, bonus]`。末行的 KV 属于最后有效输入 `d3`，末行的 `predict` 则对应下一个位置的 `bonus`，`accept_index` 选中的正是承载预测的那一组输入行。

<a id="accept_lens-correct-drafts-1"></a>

### accept_lens 包括末尾 Target 输出

`eagle_sample()` 内部只统计匹配成功的 Draft 数量，返回时统一补上末尾 Target / bonus 输出：

~~~python
return predict, num_correct_drafts + 1, accept_index
~~~

随后 [`fill_bonus_tokens`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/kernels/ops/speculative/eagle.py) 按每请求的 block stride，从 `accept_stride * pid + accept_len - 1` 位置抽出末尾输出作为下一轮 bonus（超过 `accept_lens` 的尾部仍可能残留 buffer 填充值，不可读取）。

### Rejection Sampling 也保持相同契约

在 [`chain_speculative_sampling_triton()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/kernels/ops/speculative/reject_sampling.py) 实现的 classic rejection 里，索引契约完全一致：先设 `accept_index[0] = root_row`，每接受一枚就追加当前行并更新 `last_accepted_global_idx`，最后把 residual 或 Target 采样出的 terminal ID 写入 `Predicts[last_accepted_global_idx]`，下游同样靠 `predict[accept_index[:accept_lens]]` 读取全部输出。

### Simulated accept 也遵循同一个布局

用于测试和排障的 [`generate_simulated_accept_index()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/speculative/spec_utils.py) 同样照这套布局填值（`real-draft-token` 模式会在 `simulate_acc_len - 1` 处补入 `target_predict`）。

~~~python
sim_accept_index[:, :simulate_acc_len] = ...
num_correct_drafts.fill_(simulate_acc_len - 1)

bonus_node_indices = sim_accept_index[:, simulate_acc_len - 1]
predict[bonus_node_indices] = target_predict[...]
~~~

模拟接受只适合验证下游搬移和整理逻辑有没有写错，绝不代表模型真的接受了这些候选，性能和质量报告必须以真实采样结果为准。

### NPU Sampling 的输入与结果消费

NPU 非 Greedy 路径从外部包 `sgl_kernel_npu.sample` 导入 Tree / Chain Sampling Ops。SGLang 上层负责传入 `predict / accept_index / accept_token_num`，算完后经 TP broadcast 全组对齐，后续 bonus 提取和 KV compaction 一律按 `accept_lens` 读取有效前缀（设备核本体位于外部包，本文核对的是上层交接与消费）。

## 三、把接受路径映射到正式 KV

Target 返回 `predict, accept_lens, accept_index` 之后，树路径收尾立刻调用 [`move_accept_tokens_to_target_kvcache()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/speculative/spec_utils.py) 把接受分支的 KV 搬到正式位置。

~~~python
move_accept_tokens_to_target_kvcache(
    batch,
    accept_index,
    accept_lens - 1,
    token_to_kv_pool_allocator,
)
~~~

<a id="token-token-kv"></a>

### mover 接收的是已执行输入

这里有个微妙的加减抵消：调用方把第三个参数 `num_correct_drafts` 传成 `accept_lens - 1`（先扣掉尚未执行的新 bonus），mover 内部又把旧 root 补回来（加 1）。把 `R、A、C` 和新输出 `X` 代进去看，搬移的份数虽然还是 `accept_lens = 3`，但搬的对象精准对上了本轮真正算过 KV 的三个输入。

| 本轮 Verify 行 | 该行已计算的 KV 属于 | 该行选中的输出 |
| --- | --- | --- |
| root 行 | R | A |
| A 行 | A | C |
| C 行 | C | X（新 bonus） |

### move_kv_cache 的目标参数在前

搬移时，`tgt_cache_loc` 从正式逻辑区间 `[seq_len, seq_len + accept_lens)` 的 `req_to_token` 查出，`accept_out_cache_loc` 则经 `accept_index` 从 `batch.out_cache_loc` 查出，再交给 [`KVCache.move_kv_cache()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/mem_cache/memory_pool.py)。注意参数顺序是**目标在前、源在后**，执行的是 `KV[tgt] = KV[src]`（paged KV 写 `kb[pages_t, ..., offs_t, :] = kb[pages_s, ..., offs_s, :]` 与 `vb[...]`，Unified MLA 写 `env[tgt_pages] = env[src_pages]`）。

~~~python
move_kv_cache(
    tgt_cache_loc,
    accept_out_cache_loc,
)
~~~

回到开头的教学算例，`[R, A, B, C]` 刚才写进了物理槽 `[42080, 42081, 42082, 42083]`，最后接受了行 `[0, 1, 3]`。

| 接受的输入 | Verify 行 | 源 slot | 正式逻辑位置 | 目标 slot |
| --- | ---: | ---: | ---: | ---: |
| R | 0 | 42080 | 4096 | 42080 |
| A | 1 | 42081 | 4097 | 42081 |
| C | 3 | 42083 | 4098 | 42082 |

前两行留在原地不动，`C` 从 `42083` 复制到 `42082`，直接盖掉未被接受的 `B`。

<a id="tree-path-compact-predict-hidden_states"></a>

### predict 与 hidden 随接受路径整理

搬完池里的 KV 还没完，树输出数组里此时还排着 `[root, A, B, C, D, E, F]`。如果选中路径是 `[root, B, E]`，为了让下一轮 Draft Extend 把它当成一条连续链消费，代码还会调用 `_compact_accept_to_front()` 按 `accept_index` 把 `predict` 和 `logits_output.hidden_states` 压紧到每请求 block 的前部。

~~~python
predict = _compact_accept_to_front(...)

logits_output.hidden_states =
    _compact_accept_to_front(...)
~~~

这三步各改一层东西：先用索引选树行，再搬物理池地址，最后压紧输出和隐藏状态张量。KV relocation 和 Tensor compaction 必须走同一条分支，只要有一边漏搬，下一轮 Draft Extend 就会把 Token 和隐藏特征配错对。

<a id="deepseek-v4-dspark-tree-compact"></a>

### DSpark 通过链前缀确定提交范围

固定版本的 V4 DSpark 锁定 `speculative_num_steps = 1`、`speculative_eagle_topk = 1`，候选宽度由 `gamma` 给出（`verify_window = gamma + 1`）。因为是纯线性链，不需要树路径索引，Worker 注释直接写明 `Chain layout only: step index = commit_lens - 1; A tree (topk > 1) layout would need the accept-index mapping`。所以哪怕 EAGLE 树和 DSpark 链报出一样的接受长度，背后的状态整理路径也不同。

## 四、被拒绝候选与预留空间的生命周期

接受判定先把无效历史挡在读取范围之外，但底层物理槽位往往不会立刻退回分配器。哪些尾部空间能真正释放，取决于容量所有权、分页边界和下一轮复用意图。

<a id="kv_committed_len-kv_allocated_len"></a>

### committed 与 allocated 分别记录历史和容量

每条请求身上同时挂着两条长度边界：`kv_committed_len` 标定正式生效的历史长度，`kv_allocated_len` 标定当前已经分配给这条请求的物理容量。两者之间的 `overshoot` 区间里完全可以残留上一轮被拒候选的物理数据，但因为下一轮 Attention 严格受 `kv_committed_len` 约束，不会读到它们。

~~~text
0                                              kv_allocated_len
|----------------------------------------------------|
|             committed              |   overshoot   |
|====================================|...............|
                                     ▲
                              kv_committed_len
~~~

<a id="decode-reject-allocated-tail"></a>

### Decode 优先复用已分配尾部

在 [`allocation_sizing.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/mem_cache/allocation_sizing.py) 里，正常迭代的容量更新特意取了一个 `max`：

~~~python
cur = r.kv.kv_allocated_len

nxt = max(
    cur,
    page_align(r.kv.kv_committed_len + reserve),
)
~~~

`nxt >= cur` 保证了只要手头已分配的槽位还够下一轮用，就直接留着复用、绝不频繁释放再重申请；同时 `get_alloc_reserve_per_decode() = 2 * get_alloc_len_per_decode()` 用双倍预留覆盖 overlap 调度中 Host committed 进度的滞后。举个例子：`allocated = 4352`、`committed = 4099`、`reserve = 16`、`page_size = 128` 时，`4099 + 16 = 4115` 向上对齐到 `4224`，再和 `4352` 取最大值，持有容量仍维持 `4352`。看到拒绝后显存没降，这是正常的预留策略，真要排查显存泄漏必须盯着请求结束或所有权转移之后的回收。

### Overshoot 的实际释放时机

不同生命周期事件对 `overshoot` 的处理各不相同（源码分布于 [`release_kv_cache()` / `_release_overallocated_kv_indices()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/mem_cache/common.py)、[`release_req()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/managers/schedule_batch.py) 与 [`StreamingSession._trim_overshoot()` / `_free_tail()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/session/streaming_session.py)）。

| 生命周期点 | 实际动作 |
| --- | --- |
| 正常 speculative reject | 通常**不立即 free**；只是不推进 committed ownership，tail 留作 reserve |
| Request finish / abort / normal release | `release_kv_cache()` 在 cache-owned/owned range 处理后，释放 `owned_kv_len → kv_allocated_len` 的 overallocated tail |
| Decode retract / preempt | `release_req()` 最终调用 `release_kv_cache(..., is_insert=False)`，设备侧 request KV（包括 overshoot）被释放；需要恢复的路径先做 backup/offload |
| StreamingSession finish overshoot | `_trim_overshoot()` 按 authoritative `finished_len` 释放超出下一轮真实输入的 tail |
| StreamingSession match/rewind | `_free_tail()` 在重新 extend 前释放旧 session row 中 `[prefix_len, kv_allocated_len)` 的 orphaned tail |
| 整个 session 释放 | session-owned row 最终整体回收 |

要注意的是，请求正常结束时，已提交前缀可能转交给 Prefix Cache 或由 session 继续持有，所以某条请求放弃所有权并不一定意味着整段空间都被归还。

### 页分配下的回收边界

在分页分配器下，释放起点不能直接踩在第一个无效 slot 上，否则会把同一页里还存着有效数据的行一并释放掉。因此回收前会把起点向上对齐到 `ceil_align(boundary, page_size)`（这里的 `page_size` 是 allocator 的真实页大小，DCP 下可能大于 Attention kernel 页）。沿用前面的数，`committed = 4099` 按 `128` 向上对齐得到安全起点 `4224`，若 `allocated = 4352`，真正可安全归还的整页只有 `[4224, 4352)`，而 `[4099, 4224)` 里的 125 个槽位因为和有效状态共处同一物理页，不能单独归还。逻辑排除、所有权结束和整页物理归还，本来就是三个可以错开的时刻。

## 五、Ascend 的 KV 页与压缩状态清理

放到 DeepSeek-V4 上，除了 Full、SWA、C4 和 C128 的 KV 缓存，还额外维护着供后续压缩使用的 C4 / C128 compressor state。KV 和 compressor state 的寻址方式与所有权不同，清理了其中一种，绝不会自动替另一种善后（以下源码入口见 [`deepseek_v4_memory_pool.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py)、[`c128_cleanup.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/kernels/ops/attention/dsv4/c128_cleanup.py)、[`dsv4_memory_pool.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py)、[`dsv4_allocator.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_allocator.py) 和 [`dsv4_req_to_token_pool.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_req_to_token_pool.py)）。

<a id="c4-state-ownership-npu"></a>

### C4 state 的架构分流

首先得看清 C4 compressor state 挂在谁名下，固定 NPU pool 按硬件架构分成两套归属：

| 路径 | C4 compressor state 的寻址与注册 |
| --- | --- |
| pre-A5 / EXPLICIT | 跟随 SWA physical page/state index，纳入 SWA state buffers |
| A5 / CYCLE | 使用 `req_pool_idx` 对应的独立环形状态，通过 `get_c4_state_buf_infos()` 单独注册 |

C128 state 则按请求和绝对位置维护环形缓冲（ring）。清理前先分清状态归页管还是归请求 ring 管，方向才不会错。

<a id="clear_unaccepted_c128_draft_states-state-c128-kv-pages"></a>

### clear_unaccepted_c128_draft_states 无效化压缩状态

共享 V4 pool 里的 `clear_unaccepted_c128_draft_states()` 专门处理被拒绝的 C128 压缩状态，源码注释直接交代了为什么只清 C128 不清 C4：`C128 compression can read rejected draft slots at a boundary; C4 overwrites its draft slots before reading them.`

具体清理按 `draft_offset` 判断，凡是 `draft_offset >= accept_len`（计数含 root，例如线性窗口 `accept_len = 3` 保留 offset `0、1、2`，从 `3` 开始清理），就计算 `slot = (seq_len + draft_offset) % ring_size`，原地把该 C128 state 行的前半写 `0`、后半写 `-inf`。这一步做的是原地无效化，目的是防止后续跨块压缩误读脏候选，既不会缩小 state 容量，也不会释放任何 C128 KV page。

<a id="c4-rejected-state-clear"></a>

### C4 在读取前覆盖 draft slots

因为 C4 在读取之前会先覆写自己的 draft slots，所以没有走这套 rejected-offset 清理，stale-state 风险靠覆写顺序化解；至于页绑定（pre-A5）或请求 ring（A5 / CYCLE）的其他生命周期，仍由各自模块独立管理。

### C128 KV 页的引用计数与释放

真正决定 C128 KV 物理页什么时候归还的，是独立分配器 `c128_attn_allocator` 与 `req_to_c128_sidecar` 上的引用计数。只有 `release_c128_pages()` 把某页引用计数扣到 0，这页才会退回分配器（两个持有者时计数为 2，释放一个剩 1，最后一个退出才还页；`replace_req_c128_prefix()` 替换前缀 sidecar 时同样严格执行释放旧引用、retain 新引用）。单条请求销毁行时的完整释放链如下：

~~~text
DSV4NPUReqToTokenPool.free(req)
        ↓
_dsv4_free(req)
        ↓
DSV4NPUTokenToKVPoolAllocator.free(
    req=req,
    req_to_token_pool=...
)
        ↓
release C128 sidecar pages
zero sidecar row
clear request-scoped C128 state
~~~

因此 C128 页回收紧跟着 sidecar 引用生命周期走，单凭单条请求的 `accept_lens` 根本判断不出哪些物理页已经无人使用。

### SWA 释放与 C128 引用计数的关系

对应到释放 API，参数决定能力边界：`free(free_index)` 只带通用 full slot，没有请求身份，只能处理 `full + SWA`；只有带请求上下文的 `free(req=..., req_to_token_pool=...)` 才能进一步释放 C128 sidecar 和 request-scoped state。读到 `tree_cache.free_kv_row(...)` 时，不要想当然以为它一口气清完了 Full / SWA / C4 / C128，必须沿着参数和请求 row 继续核对。

<a id="ascend-online_c128-npu"></a>

### ONLINE_C128 被固定 NPU pool 拒绝

固定 NPU pool 初始化会直接拒绝 `ONLINE_C128` 与 `ratio == 128` 的组合，源码注释写得很明确：`ONLINE_C128 is CUDA-only; NPU fused compressor has no online mode.`。因此基类里那段 `if ONLINE_C128: return` 跳过清理的分支只属于 CUDA 路径，不适用于本篇的 Ascend NPU 路径。

### EAGLE Cleanup 与 DSpark 提交路径

`clear_unaccepted_c128_draft_states()` 在 EAGLE 的 `run_eagle_verify()` 中被显式调用；同版本的 DSpark Worker / Verify 里没有找到同名直接调用，它依赖 `commit_lens` 和 hidden 注入框定提交范围。DSpark 路径是否仍可能读到未接受的压缩状态，需要沿着它自身的写入、覆盖和提交代码继续验证，单凭“没有同名调用”不能直接断定对错。

## 六、串起 Commit、Compact 与 Rollback

把地址整理、容量预留和压缩状态清理合进同一张流转图，一轮投机解码结束后各层状态怎么各归其位就非常清晰了。

~~~mermaid
flowchart TD
    A[Committed Prefix] --> B[Reserve / Allocate Spec KV Capacity]
    B --> C[Draft Candidates]
    C --> D[Target Verify]
    D --> E[Candidate KV written]
    D --> F[Target logits]

    F --> G[Accept]
    G --> H[accept_index]
    G --> I[accept_lens / commit_lens]

    H --> J[Select accepted verify rows]
    J --> K[Resolve source KV slots]
    I --> L[Resolve committed logical positions]
    L --> M[Resolve target KV slots]

    K --> N["move_kv_cache(tgt, src)"]
    M --> N
    N --> O[Committed KV]

    H --> P[Compact predict / hidden]
    P --> Q[Next-round linear state]

    G --> R[Rejected candidates]
    R --> S[Do not advance committed ownership]
    S --> T[Keep as reusable overshoot]
    T --> U[Finish / retract / trim / rewind]
    U --> V[Page-safe physical reclaim]

    R --> W[DSV4 special state hygiene]
~~~

可以看到，所谓的 Rollback 并不是一个单独的回滚按钮，而是逻辑不提交、接受路径搬移、Tensor compaction、预留区复用、生命周期回收与后端压缩状态清理共同协作的结果。只要下一轮保证只读到正确的 Token、KV、hidden 和 compressor state，物理容量暂时大于有效历史完全合法。

<a id="debug"></a>

### KV 的索引、地址与所有权排查

如果线上出现投机解码精度错乱或显存异常，按下面六条不变量逐轮落盘核对（并用有效长度过滤填充项）能最快切开问题面：

| 要核对的量 | 关系或方向 |
| --- | --- |
| 输出长度 | `accept_lens = num_correct_drafts + 1` |
| 有效索引数 | `valid_accept_index_count = accept_lens` |
| 有效输出 | `predict[accept_index[:accept_lens]]` 为已接受 Draft 与 terminal bonus |
| 搬移方向 | `move_kv_cache(tgt, src)` 执行 `KV[tgt] = KV[src]` |
| 新序列边界 | `new_seq_lens = old_seq_lens + accept_lens` |
| 容量约束 | `kv_committed_len <= kv_allocated_len` |

排查压缩状态时，还要标清对象是 KV page 还是 compressor state、归 SWA 页还是请求持有、当前动作管的是防 stale read 还是物理回收。接受路径错了查行索引，搬移错位查源目标方向，容量没降查所有权与页边界，压缩读到脏值查覆写顺序与清理入口，四类故障落在生命周期的四个不同截面上。

## 七、源码入口与计数对照

以下入口按“输入绑定 → 接受判定 → KV 搬移与压紧 → 预留与回收 → DSV4 清理”依次排列。

| 目标 | 固定版本源码 |
| --- | --- |
| Verify 输入与 candidate `out_cache_loc` | [`eagle_prepare_for_verify()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/speculative/eagle_utils.py) |
| Greedy accepted path / bonus placement | [`spec_tree.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/kernels/ops/speculative/spec_tree.py) |
| Rejection sampling accepted path / terminal token | [`reject_sampling.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/kernels/ops/speculative/reject_sampling.py) |
| Bonus extraction contract | [`eagle.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/kernels/ops/speculative/eagle.py) |
| Accepted KV relocation | [`move_accept_tokens_to_target_kvcache()`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/speculative/spec_utils.py) |
| `move_kv_cache(tgt, src)` 实现 | [`memory_pool.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/mem_cache/memory_pool.py) |
| Tree path tensor compaction | [`eagle_worker_common.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/speculative/eagle_worker_common.py) |
| Spec V2 reserve sizing | [`allocation_sizing.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/mem_cache/allocation_sizing.py) |
| Finish/abort overshoot reclaim | [`mem_cache/common.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/mem_cache/common.py) |
| Retract reclaim | [`schedule_batch.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/managers/schedule_batch.py) |
| Streaming overshoot trim | [`streaming_session.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/session/streaming_session.py) |
| Ascend C128 sidecar/refcount | [`dsv4_allocator.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_allocator.py) |
| Ascend C4/C128 state ownership | [`dsv4_memory_pool.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py) |
| Rejected C128 state sanitation | [`c128_cleanup.py`](https://github.com/sgl-project/sglang/blob/6880a4795533640f41ebb3db9e4ae0af5a371a1f/python/sglang/kernels/ops/attention/dsv4/c128_cleanup.py) |

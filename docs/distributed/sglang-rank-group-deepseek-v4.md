# SGLang Rank 与 Group：读懂 TP、DP Attention 和 EP 坐标

翻多卡推理日志时，看到一行 `rank=2` 千万别急着去翻 2 号卡的日志。它可能是整个 WORLD 里的全局 2 号，也可能只是某个子通信组里的第 3 个成员，背后站着的其实是全局 6 号进程。在 SGLang 里，同一个 Worker 进程还会同时挂着 `tp_rank`、`attn_tp_rank`、`attn_dp_rank`、`moe_ep_rank`、`moe_dp_rank` 等一串编号，数字相同未必代表同一种身份，同一个进程在不同阶段的两个 DP 编号也完全可能不一样。

根源在于 Attention 和 MoE 的切分逻辑不同：Attention 按请求和 head 分工，MoE 按专家和激活分片，同一批进程因此会在两个阶段套上两套不同的坐标网格。下面从 4 进程的小例子起步，一路展开到 `TP16 / DP8` 的完整坐标映射。正文按 `PP=1`、普通设备 Worker 一进程一卡讨论，弹性扩缩容带来的坐标偏移另行说明。

<details markdown="1">
<summary>版本与源码入口</summary>

以下源码都固定在同一版本。

```text
sgl-project/sglang
commit: 176dbcb85d3b7737564e4911947035cc0af65f0a
核对日期：2026-09-21
```

涉及的入口如下：

- [`runtime_context.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/runtime_context.py)
- [`distributed/parallel_state.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/distributed/parallel_state.py)
- [`managers/data_parallel_controller.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/data_parallel_controller.py)
- [`layers/dp_attention.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/dp_attention.py)
- [`entrypoints/engine.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/entrypoints/engine.py)
- [`managers/scheduler.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/scheduler.py)

这里解释这个提交的启动与坐标语义，后续版本的类名和参数组合可能变化。

</details>

## 一、同一个进程的多套编号

先从最简单的场景建立直觉。假设 A、B、C、D 四个执行进程组成 WORLD，`world_size = 4`，它们在全局通信集合里的位置分别是 `world_rank = 0, 1, 2, 3`：

```text
A → world_rank = 0
B → world_rank = 1
C → world_rank = 2
D → world_rank = 3
```

Rank 本质上是进程在**某个有序通信组**里的下标，和设备 ID、PCIe 槽位号、操作系统 PID 属于完全独立的编号体系。比如一个进程同时拥有 `PID=40580`、`device_id=3`、`world_rank=6`，分别标记操作系统进程、本机加速卡和分布式参与者；即便这几个数字凑巧撞在一起，也绝不代表同一件事。

把规模扩到 8 个进程，按全局编号一分为二组成两个通信组：

```text
WORLD
0 1 2 3 4 5 6 7

Group A = [0, 1, 2, 3]
Group B = [4, 5, 6, 7]
```

此时全局的 WORLD Rank 6 在 `Group B` 里排第 3 位，组内位置（local rank）是 `2`，而它的全局编号依然是 `6`：

```text
Group B

WORLD rank:  4   5   6   7
local rank:  0   1   2   3
                     ↑
```

源码里的各类 rank getter 读的就是各自通信组的组内位置。在 [`parallel_state.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/distributed/parallel_state.py#L3088-L3168) 中，`get_tensor_model_parallel_rank()` 取的是 TP Group 的 `rank_in_group`，`get_moe_expert_parallel_rank()` 取的是 MoE EP Group 的组内位置。因此单看日志里一个孤零零的 `rank=2` 没有任何排查价值，必须连同所属 Group 和有序成员一起看——`Group B` 的 `2` 对应 WORLD Rank 6，按全局 Rank 2 去找就彻底查错了进程。

到了 DeepSeek-V4 这类同时使用 DP Attention 和 MoE EP 的模型里，同一批进程在 Attention 与 MoE 阶段各有一套并行视图：

```mermaid
flowchart TD
    P[同一个执行进程]
    P --> W[WORLD]
    P --> TP[TP Group]
    P --> A[Attention topology]
    P --> M[MoE topology]

    W --> WR[world_rank]
    TP --> TR[tp_rank]
    A --> ADP[attn_dp_rank]
    A --> ACP[attn_cp_rank]
    A --> ATP[attn_tp_rank]
    M --> MDP[moe_dp_rank]
    M --> MEP[moe_ep_rank]
    M --> MTP[moe_tp_rank]
```

两套拓扑覆盖的仍是原来的物理进程，改变的只是这一层里谁和谁分数据、在哪个通信组里做 collective。

## 二、Native DP 与 DP Attention 的区别

`tp_rank` 的语义始终很稳定，代表进程在当前 TP Group 里的位置；真正容易把人绕晕的是 `dp_rank`，因为固定版本的 `--dp-size` 同时对应 Native DP 和 DP Attention（DPA）两种截然不同的启动模式。

Native DP 是传统的数据并行：起多份完整模型副本，各 replica 独立接请求；DP Attention 则是在**同一个 TP world 内部**把 Attention 的请求与 KV 按 DP 切开，进了 MoE 阶段再切回专家并行布局。`enable_dp_attention` 开关直接决定了 `dp_rank` 究竟是启动时分配的副本号，还是从 TP 坐标派生出来的 Attention 位置。

### Native DP：`dp_rank` 是第几个完整 replica

关闭 DPA 时，`DataParallelController` 在 [`data_parallel_controller.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/data_parallel_controller.py#L366-L428) 里走 `launch_dp_schedulers()`，外层循环按 `dp_rank` 逐个拉起完整的 TP 组：

```python
for dp_rank in range(get_parallel().dp_size):
    ...
    launch_tensor_parallel_group(..., dp_rank)
```

拿 `tp_size = 4`、`dp_size = 2`、`enable_dp_attention = False`、`PP = 1` 来举例，这会起出两套完全独立的 4 卡 TP replica：

```text
Native DP replica 0
TP ranks: 0 1 2 3

Native DP replica 1
TP ranks: 0 1 2 3
```

两份副本的 TP Rank 都从 `0` 数到 `3`，整机里同时存在两个 `tp_rank=0`，靠 `dp_rank=0/1` 区分它们各自隶属哪份副本。[`runtime_context.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/runtime_context.py#L197-L211) 明确把这里的 `dp_rank` 定义为 Controller spawn 时分配的 replica identity，而不是某个全局 DP 通信组里的 `rank_in_group`。

### DPA：`dp_rank` 会由 `tp_rank` 派生

打开 `--enable-dp-attention` 后，启动逻辑彻底翻转。Controller 在 [`data_parallel_controller.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/data_parallel_controller.py#L548-L600) 和 [`launch_dp_attention_schedulers()`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/data_parallel_controller.py#L641-L672) 里**只调用一次** `launch_tensor_parallel_group(...)`，然后在 TP Rank 循环内部把 Attention DP shard 派生出来，再传给 Scheduler：

```python
_, _, dp_rank, _ = compute_dp_attention_world_info(
    enable_dp_attention,
    tp_rank,
    tp_size,
    dp_size,
    attn_cp_size,
)
```

随后 Scheduler 在 [`scheduler.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/scheduler.py#L519-L548) 初始化时，还会另算并存下一份 `attn_dp_rank`。在普通非弹性启动下，两处用同一套映射，算出来的数字通常相等，但分工不同：`dp_rank` 是 Controller / Scheduler 路由请求用的 DP worker slot，`attn_dp_rank` 是当前 Attention 拓扑里的逻辑 DP 坐标。正因为职责有别，[`runtime_context.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/runtime_context.py#L184-L205) 允许在 elastic scale-up 时动态平移 `attn_dp_rank`，它直接从 TP 拓扑派生，并没有建模成普通 process-group getter。

把几个容易混用的名称放进同一张表里对照，界线会干净很多：

| 名称 | 当前 SGLang 中更准确的理解 |
| --- | --- |
| `tp_rank` | 当前 TP Group 中的位置 |
| `dp_rank` | Controller / spawn 层的 DP worker / replica identity；DPA 路径下由 Attention shard 映射得到 |
| `attn_dp_rank` | Attention 拓扑中的 DP 维坐标 |
| `moe_dp_rank` | MoE 拓扑中的 DP 维坐标 / 对应 MoE DP Group 的位置语义 |
| `moe_ep_rank` | MoE EP Group 中的位置 |

Controller 按 DP 身份派发请求，Attention 坐标则管请求归属与 KV 布局；一旦发生弹性扩缩容改变映射，原本数值相等的两个字段就必须重新核对各自对应的当前 Group。

## 三、展开 TP16 / DP8 的坐标

下面用一组常见配置把公式落到具体数字：`tp_size = 16`、`dp_size = 8`、`enable_dp_attention = True`、`attn_cp_size = 1`、`PP = 1`。

如果这是 Native DP，`TP16 / DP8` 需要 `16 × 8 = 128` 个设备 Worker；开启 DPA 之后，`dp_size = 8` 只是在已有的 16 个 TP Rank 内部切分 Attention 请求，设备总数不再乘一次。按照 [`runtime_context.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/runtime_context.py#L249-L281) 的固定派生规则：

```python
attn_dp_size = dp_size if enable_dp_attention else 1
attn_tp_size = tp_size // attn_dp_size // attn_cp_size
```

代入可得 `attn_dp_size = 8`、`attn_tp_size = 16 / 8 / 1 = 2`。于是这 16 个 TP Rank 在 Attention 阶段被排成 `8 个 Attention-DP shard × 每个 shard 2 个 Attention-TP rank` 的二维网格：

```text
                         attn_tp_rank

                         0      1
                       ┌──────┬──────┐
attn_dp_rank = 0       │ TP0  │ TP1  │
attn_dp_rank = 1       │ TP2  │ TP3  │
attn_dp_rank = 2       │ TP4  │ TP5  │
attn_dp_rank = 3       │ TP6  │ TP7  │
attn_dp_rank = 4       │ TP8  │ TP9  │
attn_dp_rank = 5       │ TP10 │ TP11 │
attn_dp_rank = 6       │ TP12 │ TP13 │
attn_dp_rank = 7       │ TP14 │ TP15 │
                       └──────┴──────┘
```

完整 16 个 Rank 的坐标展开如下：

| `tp_rank` | `attn_dp_rank` | `attn_tp_rank` |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 1 | 0 | 1 |
| 2 | 1 | 0 |
| 3 | 1 | 1 |
| 4 | 2 | 0 |
| 5 | 2 | 1 |
| 6 | 3 | 0 |
| 7 | 3 | 1 |
| 8 | 4 | 0 |
| 9 | 4 | 1 |
| 10 | 5 | 0 |
| 11 | 5 | 1 |
| 12 | 6 | 0 |
| 13 | 6 | 1 |
| 14 | 7 | 0 |
| 15 | 7 | 1 |

这对应 [`derive_attention_ranks()`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/runtime_context.py#L262-L281) 里的一维展开公式，`attn_tp_rank` 变化最快：

```text
tp_rank
=
(attn_dp_rank × attn_cp_size + attn_cp_rank)
× attn_tp_size
+
attn_tp_rank
```

当 `attn_cp_size = 1` 时，公式简化为 `tp_rank = attn_dp_rank × attn_tp_size + attn_tp_rank`。拿 `tp_rank = 10` 验算一下，立刻得到 `attn_dp_rank = 5`、`attn_tp_rank = 0`：TP10 和 TP11 共同构成 Attention-DP 组 5（组内 Attention-TP 编号为 0 和 1），协作处理同一批请求；相邻的 TP12、TP13 已经属于下一组，但所有 16 张卡依然落在同一个全局 TP 模型并行域里。

### 相同 TP / DP 数字对应的两种设备规模

回到刚才提到的易错点：同样写着 `tp_size = 16`、`dp_size = 8`、`PP = 1`，只要把 `enable_dp_attention` 关掉，`launch_dp_schedulers()` 就会按 8 个 `dp_rank` 各拉起一套完整的 16-way TP，总规模一下变成 `8 replicas × 16 TP workers = 128 device workers`。沟通部署参数时，绝不能只报“TP16 DP8”，必须把 DPA 开关一并说清：

| 配置 | 拓扑含义（PP=1） | device worker 直觉 |
| --- | --- | ---: |
| `TP16 + DP8`，DPA 关闭 | 8 套完整的 16-way TP replica | 128 |
| `TP16 + DP8 + --enable-dp-attention` | 1 个 16-way TP world，被 Attention 解释为 `DP8 × ATTN_TP2` | 16 |

后续所有 Attention 与 MoE 通信组，也都是沿着各自对应的启动坐标建出来的。

## 四、MoE 怎样划分专家与张量分片

走出 Attention 层，进了 MoE 阶段，坐标体系会立刻换一套算法。Attention DP 按请求和 KV 划分、组内由 Attention TP 协作；MoE 则要根据 Router 结果把激活送到不同专家权重所在卡上，因此会从同一组 `tp_rank` 独立派生出 `(moe_dp_rank, moe_ep_rank, moe_tp_rank)`，千万不能把 `attn_dp_rank` 直接当成 MoE 的 DP 编号来用。

在 [`engine.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/entrypoints/engine.py#L1906-L1928) 和 [`data_parallel_controller.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/data_parallel_controller.py#L682-L704) 里，launcher 把两阶段的层次并列写得很清楚：

```text
Attention:
Global(TP) → DP → ATTN_CP → ATTN_TP

MoE:
Global(TP) → MOE_DP → EP → MOE_TP
```

MoE 侧的展开次序是 `MOE_DP → EP → MOE_TP`，最内层的 `MOE_TP` 变化最快：随着 `tp_rank` 递增，先走完 `moe_tp_rank`，再进位 `moe_ep_rank`，最后才进位 `moe_dp_rank`。各维宽度满足 `moe_tp_size = tp_size / moe_dp_size / moe_ep_size`，常规布局的正反换算公式非常对称，[`runtime_context.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/runtime_context.py#L299-L330) 中的 `derive_spawn_ranks()` 也沿用同一套次序：

```python
moe_tp_rank = tp_rank % moe_tp_size
moe_ep_rank = (tp_rank // moe_tp_size) % moe_ep_size
moe_dp_rank = tp_rank // (moe_ep_size * moe_tp_size)
```

```text
tp_rank
=
(moe_dp_rank × moe_ep_size + moe_ep_rank)
× moe_tp_size
+
moe_tp_rank
```

### 用 8 个 Rank 看最清楚

先用一组纯粹做坐标演示的小参数看清分组（具体 backend 是否接受该组合需另行确认）：设 `tp_size = 8`、`moe_dp_size = 2`、`ep_size = 4`，算出 `moe_tp_size = 8 / 2 / 4 = 1`。第三维只有一个取值，8 个 Rank 排成 2×4 的网格：

```text
                           moe_ep_rank

                         0    1    2    3
                      ┌────┬────┬────┬────┐
moe_dp_rank = 0       │ 0  │ 1  │ 2  │ 3  │
                      ├────┼────┼────┼────┤
moe_dp_rank = 1       │ 4  │ 5  │ 6  │ 7  │
                      └────┴────┴────┴────┘
```

按行切是 EP 组，按列切是 MoE DP 组：

```text
MOE_EP Group 0 = [0, 1, 2, 3]
MOE_EP Group 1 = [4, 5, 6, 7]

MOE_DP Group 0 = [0, 4]
MOE_DP Group 1 = [1, 5]
MOE_DP Group 2 = [2, 6]
MOE_DP Group 3 = [3, 7]
```

代入 `tp_rank = 6`，一维编号 `6` 就精确对应三维坐标 `(moe_dp=1, moe_ep=2, moe_tp=0)`。

再把总宽度放大一倍，看 `moe_tp_size > 1` 时三维怎么滚动。设 `tp_size = 16`、`moe_dp_size = 2`、`ep_size = 4`，此时 `moe_tp_size = 2`，前 12 个 Rank 的坐标如下：

| `tp_rank` | `moe_dp_rank` | `moe_ep_rank` | `moe_tp_rank` |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 1 |
| 2 | 0 | 1 | 0 |
| 3 | 0 | 1 | 1 |
| 4 | 0 | 2 | 0 |
| 5 | 0 | 2 | 1 |
| 6 | 0 | 3 | 0 |
| 7 | 0 | 3 | 1 |
| 8 | 1 | 0 | 0 |
| 9 | 1 | 0 | 1 |
| 10 | 1 | 1 | 0 |
| 11 | 1 | 1 | 1 |

可以看到，TP0 和 TP1 拥有相同的 MoE-DP 与 EP 坐标，各自拿 MoE-TP 分片 0 和 1；直到 TP2 才跳进下一个 EP。现在把目光定在 **TP10** 上：如果 Attention 侧仍是前面的 `DP8 / CP1`，那么同一个 TP10 进程在 Attention 阶段的坐标是 `(attn_dp=5, attn_tp=0)`，到了 MoE 阶段却变成 `(moe_dp=1, moe_ep=1, moe_tp=0)`。同一张卡上冒出两个不一样的 DP 数字，并不是配置打架，而是两个阶段各划各的网格。

### 用 Group 成员核对坐标展开顺序

[`parallel_state.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/distributed/parallel_state.py#L2809-L2895) 建组时完全遵守同样的步长规则：`_MOE_TP` 固定 `(moe_dp, moe_ep)` 取连续的 `moe_tp_size` 个 Rank；`_MOE_EP` 固定 `(moe_dp, moe_tp)` 按步长 `moe_tp_size` 跨 EP；`_MOE_DP` 固定 `(moe_ep, moe_tp)` 按步长 `moe_tp_size × moe_ep_size` 跨 DP。

不过源码里还藏着一条复用分支：当 `attn_cp_size > moe_dp_size` 时，`_MOE_DP` 会直接 alias 到 `_ATTN_CP`，借助 CP partners 共享 MoE 所需的 Token。因此用公式手算出常规坐标后，最终成员还是得结合是否触发复用条件来核对。

## 五、EP 与 TP 宽度相同，Group 仍可能不同

还有一个在 Ascend NPU 上很容易踩到的直觉陷阱：**两个通信组的有序成员一模一样，并不等于它们是同一个 Group Handle。**

假设配置 `tp_size = 8`、`ep_size = 8`、`moe_dp_size = 1`，此时 `moe_tp_size = 1`，TP Group 和 MoE EP Group 的成员列表可能都是 `[0, 1, 2, 3, 4, 5, 6, 7]`。但在 [`parallel_state.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/distributed/parallel_state.py#L2837-L2865) 中，是否复用 `_TP` 专门加了设备判断：

```python
if moe_ep_size == tensor_model_parallel_size and not _is_npu:
    _MOE_EP = _TP
else:
    _MOE_EP = init_model_parallel_group(...)
```

源码旁的注释写得很明确：`NPU requires a standalone group for MOE expert parallelism`。在 Ascend 910C / NPU 路径下，即便成员列表完全重合，`_MOE_EP` 依然会单独创建一个独立通信组和独立 communicator。分析多卡 trace 或排查死锁时，绝对不能因为成员都是 0 到 7 就把 TP 和 MoE EP 两条通信上下文的 collective 混排在一起。至于 `_MOE_EP` 之上，DeepEP、FuseEP 会再按对应拓扑组织各自的 dispatch / combine 数据路径，具体实现就需要顺着 dispatcher 入口往下追了。

## 六、沿源码确认 Rank 的含义

回到日常读代码和看日志，最直接的切入点是 Scheduler 里的 `ParallelState`。[`scheduler.py`](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/managers/scheduler.py#L519-L548) 构造出的这套结构，把当前进程在各个维度的身份收拢在了一起：

```text
tp_rank / tp_size
pp_rank / pp_size

dp_rank / dp_size

attn_tp_rank / attn_tp_size
attn_cp_rank / attn_cp_size
attn_dp_rank / attn_dp_size

moe_ep_rank / moe_ep_size
moe_dp_rank / moe_dp_size
```

把这组字段和物理进程、通信组连成一张全景图，下次看日志就能一眼对号入座：

```mermaid
flowchart TD
    P[一个执行进程]
    P --> W[WORLD / TP identity]

    W --> A[Attention layout]
    W --> M[MoE layout]

    A --> ADP[attn_dp_rank]
    A --> ACP[attn_cp_rank]
    A --> ATP[attn_tp_rank]

    M --> MDP[moe_dp_rank]
    M --> MEP[moe_ep_rank]
    M --> MTP[moe_tp_rank]

    ADP --> AG[Attention groups / request-KV ownership]
    ATP --> AG
    ACP --> AG

    MDP --> MG[MoE groups / token-expert ownership]
    MEP --> MG
    MTP --> MG

    AG --> C[Collective / backend communication]
    MG --> C
```

总结成一句话排查口诀：`tp_rank` 看 TP 组内位置，`attn_dp_rank` 看 Attention 坐标，`dp_rank` 先确认是 Native DP 还是 DPA 模式；同一个进程背着这一整套编号，而每一次通信到底和谁握了手，永远由当次调用传入的那个 Group 说了算。

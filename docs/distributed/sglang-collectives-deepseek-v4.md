# SGLang Collective：从张量分片到 Attention 与 MoE 通信

分布式推理日志里，经常看到两个 Rank 手里拿着形状完全一样的 `[M, H]` 张量，可单凭这个形状根本判断不出下一步该做求和还是拼接。它们可能是同一份输出在不同切分维上的局部贡献，也可能是两条完全不同请求的完整特征行；等到进入 MoE 层，这些行又要跨卡路由给持有目标专家的 Rank。

Collective 通信正是为了衔接这些截然不同的数据关系。下面先用最简算例把四种集合通信的输入输出语义立住，再放回 DeepSeek-V4 的 Attention、DP Attention 与 MoE 源码里，把通信组范围、去重手法和输出归属逐一对齐到具体调用。

<details markdown="1">
<summary>版本与源码入口</summary>

下文使用固定版本源码。

~~~text
sgl-project/sglang
commit: 176dbcb85d3b7737564e4911947035cc0af65f0a
核对日期：2026-09-21
~~~

相关模块入口如下。

- [distributed/communication_op.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/distributed/communication_op.py)
- [layers/linear.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/linear.py)
- [layers/dp_attention.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/dp_attention.py)
- [models/deepseek_v4.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/models/deepseek_v4.py)
- [layers/moe/utils.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/moe/utils.py)
- [layers/moe/token_dispatcher/deepep.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/layers/moe/token_dispatcher/deepep.py)
- [hardware_backend/npu/moe/fuseep.py](https://github.com/sgl-project/sglang/blob/176dbcb85d3b7737564e4911947035cc0af65f0a/python/sglang/srt/hardware_backend/npu/moe/fuseep.py)

同一种交换关系，可以由通用 API、专用库或融合算子实现。高层语义和底层调用因而分别解释。

</details>

## 一、四种 Collective 的输入与输出

设通信组 `Group = [R0, R1, R2, R3]`，四个参与者按协议共同发起调用。下面归约操作统一拿 SUM 演示（实际 AllReduce 也支持其他归约运算）。

### AllReduce：同一个逻辑结果的局部贡献需要求和

假设四个 Rank 手里分别算出了同一结果的局部贡献 `[1]`、`[2]`、`[3]`、`[4]`。

~~~text
R0: [1]
R1: [2]
R2: [3]
R3: [4]
~~~

做完 SUM AllReduce 后，四个 Rank 全部拿到总和 `[10]`，原先各自的局部值不再单独保留。放到矩阵计算里，每个 Rank 输入都是 `[M, H]`，输出通常仍是 `[M, H]`，只是数值变成了全组局部贡献之和。

~~~text
R0: [10]
R1: [10]
R2: [10]
R3: [10]
~~~

### AllGather：不同 Rank 手里是不同 shard，只需要拼完整

如果四个 Rank 各自拿着完整张量的不同切片 `A`、`B`、`C`、`D`。

~~~text
R0: [A]
R1: [B]
R2: [C]
R3: [D]
~~~

AllGather 按组内顺序把四个切片拼到一起发给所有人，全程不做任何数值相加，比如把按特征维切开的几段输出重新拼回完整向量。

~~~text
R0: [A B C D]
R1: [A B C D]
R2: [A B C D]
R3: [A B C D]
~~~

### ReduceScatter：既要求和，但最终每个 Rank 只需要一块

如果每个 Rank 手里都有一整条带 4 段局部贡献的向量，需要把对应段加起来，但下游每个 Rank 各自只管其中 1 段。

~~~text
R0: [A0 B0 C0 D0]
R1: [A1 B1 C1 D1]
R2: [A2 B2 C2 D2]
R3: [A3 B3 C3 D3]
~~~

逻辑上各段分别求和为 `A = A0+A1+A2+A3`、`B = B0+B1+B2+B3`、`C = C0+C1+C2+C3`、`D = D0+D1+D2+D3`，ReduceScatter 在一次通信里同时完成求和与切片分发，省去了让每张卡都囤一份完整结果的搬运。

~~~text
R0: [A]
R1: [B]
R2: [C]
R3: [D]
~~~

### All-to-All：将数据发送到各自的目标 Rank

最后看定向路由场景。同样每个 Rank 拿着 4 块数据，但约定 A 发给 R0、B 发给 R1、C 发给 R2、D 发给 R3。

~~~text
R0: [A0 B0 C0 D0]
R1: [A1 B1 C1 D1]
R2: [A2 B2 C2 D2]
R3: [A3 B3 C3 D3]
~~~

All-to-All 把各块直接投递给对应目标，不做数值相加。MoE 把 Token 发往持有对应专家的 Rank，用的正是这种交换关系（算例里每块等长，真实路由中各专家收到的 Token 数并不均匀，还需要附带计数与重排元数据）。

~~~text
R0: [A0 A1 A2 A3]
R1: [B0 B1 B2 B3]
R2: [C0 C1 C2 C3]
R3: [D0 D1 D2 D3]
~~~

把四种原语收进同一张对照表，区别非常明确。

| Collective | 输入关系 | 输出关系 | 是否 Reduce | 所有 Rank 都拿完整结果 |
| --- | --- | --- | --- | --- |
| AllReduce | 同一逻辑 Tensor 的 partial contribution | 所有人拿 reduced 结果 | 是 | 是 |
| AllGather | 完整 Tensor 的不同 shard | 所有人拿全部 shard | 否 | 是 |
| ReduceScatter | 同一逻辑 Tensor 的 partial contribution | 每人拿 reduced 结果的一块 | 是 | 否 |
| All-to-All | 每人持有发往不同目标的数据 | 每人只收发给自己的数据 | 否 | 否 |

## 二、TP Linear 需要什么通信

拿最基础的矩阵乘 `Y = XW`（设 `X.shape = [M, 8]`、`W.shape = [8, 8]`、`TP = 2`）来对照两种经典切法，马上就能分清拼接和求和的边界。

Column Parallel 沿权重输出维竖切，得到 `W0 [8, 4]` 和 `W1 [8, 4]`。两个 Rank 各自算出的输出分别是 `R0: Y0 = XW0 → [M, 4]` 和 `R1: Y1 = XW1 → [M, 4]`，完整结果是 `concat(Y0, Y1)`。在固定版本的 `ColumnParallelLinear` 里，只有当下游要求每张卡拿到完整 `[M, 8]`（即 `gather_output=True`）时，才会调用 `tensor_model_parallel_all_gather`；如果下游紧跟着一个 Row Parallel 能直接吃分片输入，就可以省掉这次 gather。

Row Parallel 则沿输入维横切，把输入拆成 `X = [X0 | X1]`，数学上是 `Y = X0W0 + X1W1`。此时两个 Rank 算出来的 `R0: P0 = X0W0 → [M, H]` 和 `R1: P1 = X1W1 → [M, H]` 虽然形状都是完整的 `[M, H]`，但各自只算了一半输入特征的贡献，必须做 `P0 + P1` 才能还原。`RowParallelLinear` 默认会在内部调用 `tensor_model_parallel_all_reduce`；当设为 `reduce_results=False` 时，则把局部贡献保留下来，留给后面的融合算子或指定子组再合并。

记住这个基本盘，`[Y0 | Y1]` 是拼不同特征列，`P0 + P1` 是加同一输出的局部贡献，至于什么时候收齐，取决于下游要完整张量还是分片张量。

## 三、Attention 输出在哪个 Group 内归约

落到 DeepSeek-V4 上，Attention 末端的 `wo_b` 是一个 `RowParallelLinear`，产出的是局部贡献，归约不仅要做，还必须落在**正确的通信组**里（以下按普通非弹性路径讨论，且 DPA→MoE 不走 Prefill CP 专用分支）。

`wo_b` 的权重按 `attn_tp_rank` 和 `attn_tp_size` 切分，默认开启 `reduce_results=True` 的条件非常严格，要求同时满足 `attn_tp_size == global tp_size` 且 `attn_tp_size > 1`。按 Attention TP 宽度的不同，会分出三种情况。

### 情况一：ATTN_TP 等于整个 TP Group

当 `attn_tp_size == tp_size > 1` 时，全局所有 TP Rank 都在协作算同一批请求的 Attention，直接由 `RowParallelLinear` 在完整 TP Group 内做 AllReduce 即可。

~~~text
wo_b rank 0 partial ─┐
wo_b rank 1 partial ─┤
...                   ├─ TP AllReduce → 完整 Attention output
wo_b rank N partial ─┘
~~~

### 情况二：DPA 把 TP world 切成多个 Attention shard

开启 DP Attention 之后，例如 `TP = 16`、`DP = 8`、`ATTN_TP = 2`，宽度落入 `1 < attn_tp_size < global tp_size`。此时 8 个 Attention-DP 组各自处理不同请求，每组内部只有 2 个 Rank 协作。如果这时候粗暴跑一次全局 TP AllReduce，8 组不同请求的结果会被直接加串。因此固定代码强制把 `wo_b.reduce_results` 设为 `False`，先保留局部贡献 `[M_local, H]`，走出 `wo_b` 后再显式调用 `attn_tp_all_reduce(o)`，只在各自的 `attn_tp_group` 子组内求和。

~~~text
Attention kernel
    ↓
wo_a
    ↓
wo_b local RowParallel GEMM
    ↓
partial [M_local,H]
    ↓
ATTN_TP Group AllReduce
    ↓
完整 local Attention output
~~~

### 情况三：ATTN_TP=1

当 `TP = DP`（比如 TP8 / DP8）时，`attn_tp_size = 1`，每个 Attention-DP 组只有孤零零 1 个 Rank，已经没有任何跨卡局部贡献需要合并，直接省掉 TP reduce。

| Attention layout | wo_b 后怎样归约 |
| --- | --- |
| ATTN_TP=1 | 不需要 TP reduce |
| ATTN_TP=global TP>1 | RowParallelLinear 内部 global TP AllReduce |
| `1 < ATTN_TP < global TP` | wo_b 不归约，随后显式 ATTN_TP Group AllReduce |

顺便提一下 mHC 的 AllReduce 融合条件。它要求 `global TP == ATTN_TP`、宽度为 4 且 `wo_b.reduce_results=True`，融合的是完整的 full-TP 归约，而不是在 DPA 子组归约之后再叠加一次求和。

## 四、DP Attention 怎样恢复完整 Token 行

走出 Attention 准备进入 no-A2A MoE 时，DeepSeek-V4 会调用 `dp_gather_replicate` 把各 DP 组分散的本地请求行收拢成全局视图。名字里的 `replicate` 点出了一个关键隐患，当 `ATTN_TP > 1` 时，同一个 Attention-DP 组内的多张卡都握着同一份完整输出；如果两张卡都把数值 7 送进求和，结果就错成了 14。因此在收集之前，必须确保组内每个逻辑 Token 只贡献一次。

底层 `_dp_gather` 会根据 `ATTN_TP` 宽度与 padding 模式（`SUM_LEN` 按各 DP 真实行数之和拼接，`MAX_LEN` 先补到统一长度）在 `AllGatherV`、`AllGather` 和 `zero-fill + AllReduce` 三条实现里择一执行。

### AllGatherV：ATTN_TP=1 时最直接

在固定版本中，`is_dp_gatherv_active` 要求同时满足开启 `SGLANG_DP_USE_GATHERV`、`ATTN_TP=1`、`tp_size == attn_dp_size`、`SUM_LEN` 且非 elastic WORLD gather。因为每个 DP shard 只有 1 张卡、天然没有组内副本，直接按真实行数变长收集即可，把 `[M0, H]`、`[M1, H]` 等直接拼成 `[M_global, H]`。

### SUM_LEN + AllReduce：互不重叠的非零区间

在不走 AllGatherV 的 `SUM_LEN` 分支里，代码用了一个很巧妙的写法，借用 SUM AllReduce 来干“收集行”的活。每个 Rank 先把全局 buffer 清零，只在属于自己 DP 组的那段行区间里填入本地数据；如果 `ATTN_TP > 1`，`dp_gather_replicate` 规定只有 `attn_tp_rank=0` 填写真实值，同组其他副本全保持为 0。

~~~text
DP0/ATP0: [A B 0 0 0 0]
DP0/ATP1: [0 0 0 0 0 0]

DP1/ATP0: [0 0 C D 0 0]
DP1/ATP1: [0 0 0 0 0 0]

DP2/ATP0: [0 0 0 0 E F]
DP2/ATP1: [0 0 0 0 0 0]
~~~

接着在完整 TP Group 上跑一次 SUM AllReduce，直接拿到 `[A B C D E F]`。由于 A 的位置只有 `DP0/ATP0` 非零，求和完还是 A，不同 Token 彼此没有叠加，各自借唯一贡献者落进了对应槽位。

### MAX_LEN + AllGather：先在 ATTN_TP 内消重，再 full TP Gather

在 `MAX_LEN` 模式下，如果 `ATTN_TP=1` 可以直接 AllGather；可一旦 `ATTN_TP > 1`，把相同副本原样送进全 TP AllGather 会收集出成倍重复的行。固定 `dp_gather_replicate` 的做法是先把非 `attn_tp_rank=0` 的本地张量清零，再把 Token 维切为 `ATTN_TP` 份，在组内跑一次 ReduceScatter。

~~~text
ATP0: [A B C D]
ATP1: [A B C D]

先消重：
ATP0: [A B C D]
ATP1: [0 0 0 0]

ATTN_TP ReduceScatter 后：
ATP0: [A B]
ATP1: [C D]
~~~

另一份输入已经清零，所以求和不改变原值，同时顺理成章把 4 行拆成了 `[A B]` 和 `[C D]` 两份互不重叠的切片。随后再做全 TP AllGather，每个 Token 恰好只出现一次。

| 路径 | 怎样保证每个 Token 只贡献一次 |
| --- | --- |
| AllGatherV | ATTN_TP=1，天然唯一 contributor |
| AllReduce | 只有 ATP0 写真实值，其余副本为 0 |
| AllGather | 先去掉 replicated duplicate，再用 ATTN_TP ReduceScatter 形成唯一 row shards |

上述常规非 elastic 路径主要在 TP Group 内完成，如果启用了 Elastic EP，部分 gather 会切换到扩展后的 WORLD Group。

## 五、ReduceScatter 怎样合并归约与分发

在 no-A2A MoE 算完专家前馈之后，结果还要经历两步，先把跨卡局部专家贡献归约求和，再把结果切回各 DP 组自己的本地请求行。

### Baseline：post-expert AllReduce + dp_scatter

最朴素的 Baseline 把两步拆开做，先用 `post_experts_all_reduce` 把完整全局输出发给所有人，再由 `dp_scatter` 各自切出自己要的那一段。

~~~text
DP gather
    ↓
MoE
    ↓
post_experts_all_reduce
    ↓
reduced global output
    ↓
dp_scatter
    ↓
local token rows
~~~

既然下游每个 Rank 只要自己本地的那几行，把求和和分发并成一次 ReduceScatter 就能少搬不少数据，对应两条按 padding 模式划分的优化路径。

### SUM_LEN 优化：ReduceScatterV 吸收 post-expert Reduce

ReduceScatterV 支持按各 DP 的真实 Token 数返回变长切片。当满足 DPA local→global MoE gather、`A2A backend = none`、`is_dp_gatherv_active() = true`（即要求 `ATTN_TP=1`、`tp_size=attn_dp_size` 且开启对应环境开关）以及 `dp_padding_mode = SUM_LEN` 时，DeepSeek-V4 会置位 `_use_reduce_scatterv`。Decoder 随即发布 `mlp_reduce_scatter=True`，通知 MoE 跳过内部的 `post_experts_all_reduce`，把局部贡献求和与按真实 per-DP token 数返回本地行合并进后面的一次 `tp_group.reduce_scatterv(...)`。

### MAX_LEN 优化：等长 ReduceScatter

在等长的 `MAX_LEN` 分支里，开关换成 `SGLANG_DP_USE_REDUCE_SCATTER`，条件是 no-A2A DPA→MoE gather、未走 `reduce_scatterv`、`dp_padding_mode = MAX_LEN` 且 `tp_size == attn_dp_size`。满足后同样发布 `mlp_reduce_scatter=True` 跳过旧归约，改由 `dp_reduce_scatter_tensor` 完成 SUM 并返回等长 shard。

### should_use_dp_reduce_scatterv 是另一条独立 skip 条件

看 `moe/utils.py` 时还会碰到另一个长相接近的函数 `should_use_dp_reduce_scatterv`，它检查 `A2A backend = none`、DPA 开启、`attn_dp_size > 1`、`tp_size == attn_dp_size`、`moe_ep_size == attn_dp_size` 并排除特定 FP4 allgather 路径。这是标准 Dispatcher EP combine 自己的独立判断，参与 `should_skip_post_experts_all_reduce`。虽然它和 Decoder 侧的 `mlp_reduce_scatter` 都能触发跳过旧 AllReduce，但判定位置和后续接管的组件不同。

归结起来，MoE 出口的归约策略分三条路。

~~~text
MoE output
    ↓
当前条件判断

A. post-expert AllReduce + dp_scatter
B. skip post-expert reduce → ReduceScatterV
C. skip post-expert reduce → ReduceScatter
~~~

B 和 C 把求和交给了后面的 ReduceScatter，所以旧位置的 post-expert AllReduce 必须成对跳过，否则同一份贡献会被加两遍。

## 六、Ascend DeepEP 与 FuseEP 的执行路径

切到真正的 MoE All-to-All 路径，数据归属会沿着 `Request/DP owner → Router → Expert owner → Expert Compute → Request/DP owner` 走一个来回。在 Ascend 上，DeepEP 和 `ascend_fuseep` 虽然共用同一个通信组，但在 Python 层的组织方式完全不同。

### Ascend DeepEP：MOE_EP Group + Dispatcher 的 Dispatch/Combine

固定版本的 NPU DeepEP dispatcher 从 `get_parallel().moe_ep_group.device_group` 取出 `MOE_EP` device process group 交给 Buffer 创建通信资源（组名本身只框定成员，不硬性绑定某种底层原语）。进入 `DeepEPDispatcher` / `DeepEPBuffer` 后，按 `SGLANG_ZBAL_LOCAL_MEM_SIZE > 0` 与否分成 ZBAL DeepEP adaptor 和原生 `deep_ep.Buffer` 两种底层来源。

Normal Dispatch 在 Python 侧暴露出清晰的规划、分发、计算、回收四段调用。

~~~text
Router TopK
    ↓
buffer.get_dispatch_layout(...)
    ↓
num_tokens_per_rank
num_tokens_per_rdma_rank
num_tokens_per_expert
is_token_in_rank
    ↓
buffer.dispatch(...)
    ↓
recv_x / recv_topk_ids / recv_topk_weights
    ↓
Local Expert Compute
    ↓
buffer.combine(...)
    ↓
恢复 source Token owner
~~~

### Ascend FuseEP：同一个 MOE_EP Group，但绕过普通 Dispatcher

`ascend_fuseep` 则在模型层直接切走融合路径。如代码注释所写，`create_moe_dispatcher` 返回的 `StandardDispatcher` 实际上不会执行，`FusedMoE.forward` 直接转进 `hardware_backend/npu/moe/fuseep.py` 的 `forward_fuseep(...)`，同样拿到 `get_parallel().moe_ep_group.device_group` 后创建低时延 `DeepEPBuffer`，把路由结果、隐藏状态和专家权重一次性塞进 `fused_deep_moe`。

~~~python
buf.fused_deep_moe(
    hidden_states,
    topk_idx=...,
    topk_weights=...,
    gmm1_permuted_weight=...,
    gmm2_weight=...,
    # 其余参数省略
)
~~~

从 Python 层看，调用主线收成了短短四步 `Router / TopK → forward_fuseep → fused_deep_moe(...) → final hidden`，Dispatch、Expert GEMM 和 Combine 不再分开暴露。做 Profiling 时要格外留意，这个区间同时混着计算与跨卡交换，绝不能一整块都记成纯通信，而且一次上层调用底下也可能起出多个设备 Kernel，具体耗时分解必须对照 DeepEP、ZBAL、Ascend Runtime 和 Profiler 事件。

| 项目 | Ascend DeepEP | Ascend FuseEP |
| --- | --- | --- |
| Process Group | MOE_EP device group | MOE_EP device group |
| Dispatcher abstraction | DeepEPDispatcher | 绕过普通 dispatcher |
| Python 可见 Dispatch | get_dispatch_layout → buffer.dispatch | 不单独暴露 |
| Python 可见 Expert Compute | 独立 runner 阶段 | Expert weights 传给 fused backend |
| Python 可见 Combine | buffer.combine | 不单独暴露 |
| 核心 backend | DeepEP/ZBAL Buffer | fused_deep_moe |
| 高层语义 | Token owner ↔ Expert owner | Token owner ↔ Expert owner |

## 七、沿一层模型追踪数据归属

把前面拆完的 Attention 归约与三种 MoE 通信路径合到同一张数据流图里，就能从头到尾看清一层 DeepSeek-V4 内部的数据归属流转。

~~~mermaid
flowchart TD
    A["DPA local hidden [M_local,H]"]

    A --> B["Attention output projection wo_b"]
    B --> C{"ATTN_TP size"}

    C -->|"=1"| D["无需 TP Reduce"]
    C -->|"=global TP"| E["RowParallel 内部 TP AllReduce"]
    C -->|"1 < ATTN_TP < global TP"| F["显式 ATTN_TP Group AllReduce"]

    D --> G["完整 local Attention output"]
    E --> G
    F --> G

    G --> H{"MoE backend"}

    H -->|"no A2A"| I["DP Gather / GatherV / zero-fill AllReduce"]
    I --> J["global MoE view"]
    J --> K["Expert Compute"]
    K --> L{"Combine strategy"}
    L --> M["post-expert AllReduce + dp_scatter"]
    L --> N["ReduceScatter / ReduceScatterV"]

    H -->|"DeepEP"| O["按 Attention TP 拆分 Token 行"]
    O --> O2["DeepEP Dispatch"]
    O2 --> P["Local Expert Compute"]
    P --> Q["DeepEP Combine"]
    Q --> Q2["按需 AllGather 恢复 Attention 行"]

    H -->|"Ascend FuseEP"| R["fused_deep_moe"]
~~~

图里 DeepEP 前后的拆行与 AllGather 恢复只在 `attn_tp_size > 1` 时作为布局桥接出现，宽度为 1 时直接省去；no-A2A 和 FuseEP 则是不同配置选中的另外两条后端通路。回头看开篇的问题，同样是形状为 `[M, H]` 的张量，它究竟是局部贡献、特征分片还是完整请求行，全由下游期望形状、当前通信组和所选 backend 共同决定，时间线上看到的通信函数名只是拼图里的其中一块。

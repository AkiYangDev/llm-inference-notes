# 从一次 Decode 读懂 SGLang：Tensor、缓存与下一枚 Token

刚读推理引擎源码时，最容易迷路的地方并不是某一行算子实现，而是搞不清“上一轮刚采出来的那枚 Token，到底是怎么接进这一轮的”。上一轮采样结束，模型其实只是敲定了一个整数 ID，这个 Token 本身还没有作为输入穿过网络；直到这一轮 Decode 启动，系统才给它分好 KV 槽位、算完各层状态，并借此预测下一枚输出。

下面我们就拎出三条正在生成的请求（已有历史长度分别是 `10`、`7`、`20`），完整跟踪一次普通 Decode。从输入的整数 ID 开始，一路看它怎样对应到逻辑位置与缓存目标，穿过 Embedding、mHC、Attention、MoE、LM Head 和 Sampler，最后再精准写回原请求。平时在源码里容易看晕的长度加一、行重排和分组通信，放进这三条请求的具体数据里，全都能对上号。

<details markdown="1">
<summary>源码基线与阅读范围说明</summary>

本文主线为 DeepSeek-V4 的普通非投机 Target Decode，源码固定在 `sgl-project/sglang @ 0f6761b54facebb47f2068f87ecccd8f14da3a0e`，核对日期为 2026-09-21。像 mHC、DSV4 Attention、MoE 和 Vocab Parallel LM Head 这几个大模块，只展开跑通这条主链路必须用到的部分。

</details>

## 一、上一轮的输出怎样成为本轮输入

先盯住单条请求的时间线。假设本轮开始之前，这条请求已经缓存了 `L` 个历史位置，逻辑编号从 `0, 1, 2` 一直排到 `L-1`。上一轮采样得到的 `y_L` 成了这一轮的 `input_ids`，但此时位置 `L` 还没有任何 K/V 状态，必须先由本轮替它分配缓存槽位，再等模型前向执行时把新算出来的状态写进去。

一次普通 Decode 从“调度预留”到“模型产出”分成两个清晰阶段：

```mermaid
flowchart TD
    subgraph PREP["阶段 A：调度与 KV 预留（进入模型前）"]
        A["已有 KV：positions 0 ... L-1"] --> C["alloc_for_decode：给 position L 分配新 KV 槽"]
        B["上一轮采样 y_L（本轮 input_id）"] --> C
        C --> D["req_to_token[req, L] 写入新 slot 映射"]
        D --> E["seq_lens 从 L 推进到 L+1"]
        E --> F["组装 ForwardBatch（seq_lens=L+1, position=L）"]
    end

    subgraph RUN["阶段 B：模型前向与采样（Device 执行）"]
        G["模型计算 y_L 的 Q/K/V"] --> H["新 KV 写入 out_cache_loc"]
        H --> I["Attention 读取全部可见历史（0 ... L）"]
        I --> J["LM Head Logits -> Sampler"]
        J --> K["产生下一轮输入 y_(L+1)"]
    end

    F --> G
```

### 为什么必须先分配槽位，再把 `seq_lens` 加一

新手第一次看 `ScheduleBatch.prepare_for_decode()` 时，常会疑惑这两行代码为什么不能调换顺序。代码会先为每个请求申请一个新槽位：

```python
self.out_cache_loc = alloc_for_decode(
    self,
    token_per_req=1,
)
```

随后才把序列长度加一：

```python
self.seq_lens = self.seq_lens + 1
self.seq_lens_cpu = self.seq_lens_cpu + 1
```

原因很直接：`alloc_for_decode()` 正是拿着加一之前的旧长度 `L`，把刚分到的槽位写进映射表 `req_to_token[request_slot, logical_position=L] = new_slot`。如果先加了一，写进去的位置就错位成了 `L+1`。

注意，这一步只完成了“占坑”和“登记地址”，真正把 K/V 数值填进各层缓存，要等到后面 Attention 算到当前 Token 时才发生。再往后走到 `ForwardBatch.init_new()`，`seq_lens` 已经推进到了 `L+1`，普通 Decode 默认按 `positions = clamp(seq_lens - 1, min=0)` 推导当前位置，算出来正好就是 `L`。

拿具体数字 `L = 10` 代进去看一遍，彻底告别 off-by-one 困扰：

```mermaid
flowchart LR
    OLD["本轮前已有 10 个位置（pos 0..9）"] --> ALLOC["拿旧长度 10 给 pos 10 分配新槽"]
    ALLOC --> LEN["seq_lens 推进为 11（含当前输入）"]
    LEN --> POS["positions = 11 - 1 = 10"]
    POS --> NEXT["本轮采样产出 y_11（下轮输入）"]
```

把这几个高频字段按时间顺序排成一张速查表，读源码时随时回看：

| 字段 | 普通 Decode 当前语义 | `L=10` 时的具体值 |
| --- | --- | --- |
| 当前 Forward 前已有 KV | positions `0 ... L-1` | `0 ... 9` |
| `input_ids[i]` | 上一轮采样、这一轮送入模型的 `y_L` | `y_10` |
| allocation 使用的旧长度 | `L` | `10` |
| 新映射的 logical position | `L` | `10` |
| `ForwardBatch.seq_lens[i]` | `L+1`（包含当前输入在内的总长度） | `11` |
| `ForwardBatch.positions[i]` | `L`（从 0 开始数的当前位置） | `10` |
| `out_cache_loc[i]` | 当前 input token 的新 KV 写入目标 | 新分配的 slot ID |
| 本轮 Sampler 输出 | 下一轮使用的 `y_(L+1)` | `y_11` |

至于投机解码的 Draft / Verify 路径，对长度另有约定，这里先沿着普通 Decode 往下走。

## 二、把三条请求组织为 ForwardBatch

在 SGLang 里，`ScheduleBatch` 管的是调度层选出来的请求集合，等到真正要进模型执行，它会整理成一份面向 `ModelRunner` 的 `ForwardBatch`，里面打包了 `forward_mode`、`batch_size`、`input_ids`、`req_pool_indices`、`seq_lens`、`out_cache_loc`、`seq_lens_sum`、`positions` 和 `sampling_info`。

现在把三条正在生成的请求放进同一个 batch。每条请求各贡献一枚新 Token，先不计 Graph padding，`input_ids` 和 `positions` 都是一维的 `[3]` 张量。假设这三条请求原有的 KV 长度分别是 `10`、`7` 和 `20`，配对出来的字段如下：

| 本轮 Batch 行 | 原有 KV 长度 | 本轮 position | `ForwardBatch.seq_lens` |
| ---: | ---: | ---: | ---: |
| 0 | 10 | 10 | 11 |
| 1 | 7 | 7 | 8 |
| 2 | 20 | 20 | 21 |

新手这里最容易卡壳的地方在于：`input_ids` 只有 3 行，而且请求在本轮 batch 里的行号每轮组批都可能变，模型怎么知道第 0 行要读 11 个历史、第 2 行要读 21 个历史，还不把不同请求的显存读串？

答案就在两级索引里。`ForwardBatch` 先用 `req_pool_indices[i]` 找到 `ReqToTokenPool` 中属于这条请求的固定记录行（注意，它指向的是请求记录行，还不是物理 KV 地址），再用 `seq_lens[i]` 告诉 Attention 这一轮能看到多长，而新算出来的 KV 则照着 `out_cache_loc` 写入。

```mermaid
flowchart LR
    subgraph FB["ForwardBatch（本轮 3 行快照）"]
        B0["Batch 行 0：pos=10, seq_len=11"]
        B1["Batch 行 1：pos=7, seq_len=8"]
        B2["Batch 行 2：pos=20, seq_len=21"]
    end

    subgraph POOL["ReqToTokenPool（按固定请求行索引历史）"]
        P0["req_pool_indices[0] -> 指向该请求的 11 个历史槽"]
        P1["req_pool_indices[1] -> 指向该请求的 8 个历史槽"]
        P2["req_pool_indices[2] -> 指向该请求的 21 个历史槽"]
    end

    B0 --> P0
    B1 --> P1
    B2 --> P2
```

走到执行边界时，写入位置编号还可能经历一次空间转换。`ForwardBatch.init_new()` 里有一行容易被忽略的调用：

```python
model_runner.kv_index_translator.rebind_write_loc(ret)
```

固定版本的 `KVIndexTranslator` 明确区分了 virtual、physical 和 kernel-facing 三种 ID。在普通的非 unified pool 里它们可以重合；但在 unified 或 DCP 等布局下，这步会把 `ForwardBatch.out_cache_loc` 重绑为面向 Kernel 的 FULL-side ID，同时把原值保存在 `out_cache_loc_virtual` 里。虽然字段名都叫 `out_cache_loc`，在 `ScheduleBatch` 里看到的是 canonical allocation，进到 `ForwardBatch` 之后可能已经换成了 Kernel 接口编号，读代码时要先分清它处在哪个 ID 空间。

从请求对象一路交接到模型，经过的层级非常干净：

```mermaid
flowchart LR
    R["Req（单请求跨轮状态）"] --> SB["ScheduleBatch（调度组批计划）"]
    SB --> FB["ForwardBatch（单次 Forward 快照）"]
    FB --> MR["ModelRunner（执行边界）"]
    MR --> M["DeepSeek-V4 模型"]
```

进到 `ForwardBatch` 之后，本轮要算谁已经定死，接下来看这三行数据怎样一层层流过 DeepSeek-V4。

## 三、Embedding 与 mHC 的形状变化

这一轮只有 3 条请求、每条 1 个新 Token，因此 `T = B = 3`，`input_ids` 的形状是 `[3]`。穿过 Embedding 层后，每个整数 ID 映射成一条隐藏向量：

```python
hidden_states = self.embed_tokens(input_ids)
```

DeepSeek-V4-Flash 的 `hidden_size = 4096`，所以这里产出 `[3, 4096]` 的 hidden states。

到了 DeepSeek-V4 特有的 mHC（Multi-Hyper-Connection）结构，形状会突然多出一维，变成 `[T, 4, H]`（本例中 `hc_mult = 4`、`T = 3`、`H = 4096`）。新手可以把这个维度理解成“从单车道拓宽成了 4 条并行车道”：模型在层间为每个 Token 持久维护 4 路状态；但 Attention 和 MoE 这类标准子层只认二维的 `[T, H]` 输入，所以进子层之前，`hc_pre()` 先把 4 路状态混成二维的 Working Hidden `[T, H]`，等子层算完，再由 `hc_post()` 把 `[T, H]` 输出混回 4 路持久状态 `[T, 4, H]`。

```mermaid
flowchart LR
    P["持久 mHC 状态 [3, 4, 4096]"] --> PRE["hc_pre 汇成 2D"]
    PRE --> W1["Working Hidden [3, 4096]"]
    W1 --> ATT["Attention"]
    ATT --> MID["hc_post + hc_pre 切换"]
    MID --> W3["Working Hidden [3, 4096]"]
    W3 --> MOE["MoE"]
    MOE --> POST["hc_post 写回 4 路"]
    POST --> P2["持久 mHC 状态 [3, 4, 4096]"]
```

代码里对应的正是 `hc_pre()` 和 `hc_post()`，前者混合 4 路状态生成 Working Hidden 并维护 mixing coefficient，后者把子层输出混回 `[T, 4, H]`。以后在源码里看到 Sinkhorn、post、comb 这些命名时，先拿这组 `[T, 4, H]` 与 `[T, H]` 之间的来回切换对照，就不容易被具体数学细节绕晕。

## 四、当前 Token 写入缓存并读取历史

经过 `hc_pre()` 后，Attention 拿到 `[T, 4096]` 的 Working Hidden，在单轮 Decode 里同时做三件事：把当前 Token 投影出 Query 和新 KV、把新 KV 按 `out_cache_loc` 写进缓存、再沿着请求页表把可见历史读出来做注意力聚合。

```mermaid
flowchart LR
    X["Working Hidden [T, 4096]"] -->|"wq_a"| QL["q_lora [T, 1024]"]
    QL -->|"norm / wq_b"| Q["Query [T, local_heads, 512]"]
    X -->|"投影新 KV"| W["写入 out_cache_loc"]
    HIST["req_pool_indices -> 页表 -> 物理 KV Pool"] --> ATT["Attention 聚合可见历史"]
    Q --> ATT
    W -.->|"新状态落盘后一并可见"| ATT
```

如果你第一次读主线，先抓住上面这张读写总图就够了，可以直接跳到第五节看 MoE；想核对 Ascend 910C 上 DSV4 多级缓存（SWA / C4 / C128）的具体地址映射时，再展开下方深入说明。

<details markdown="1">
<summary>深入：Ascend DSV4 的写入、页表和压缩状态</summary>

### 写路径：当前 Token 的新状态写到哪？

位置 `L` 的 canonical full-side slot 在前面的 allocation 阶段已经分好了。到了 Ascend DSV4 写滑动窗口（SWA）缓存之前，需要先把它转成 SWA 自己的位置编号：

```python
swa_loc = token_to_kv_pool.translate_loc_from_full_to_swa(
    forward_batch.out_cache_loc
    # Full-side 到 SWA 的位置映射
)
```

拿到目标位置后再更新对应层：

```python
pool.set_swa_buffer(
    layer_id=layer_id,
    loc=swa_loc,
    cache=swa_k,
)
```

此外，DSV4 专用分配还能通过 `out_cache_loc_dsv4` 给出 `out_c4_loc` 和 `out_c128_loc`。只有当前位置刚好凑齐对应压缩比（compression ratio）的一个完整 block 时，才会形成新的压缩写入目标。因此一次分配衍生出的写入目标可能同时指向几处不同缓存：

```mermaid
flowchart LR
    F["canonical full-side allocation"] --> S["SWA write destination"]
    F --> C4["可选 C4 compressed destination（满 block 时触发）"]
    F --> C128["可选 C128 compressed destination（满 block 时触发）"]
```

### 读路径：`req_pool_indices` 首先只是 Request row

读历史时，系统先拿 `req_pool_indices` 从 `ReqToTokenPool.req_to_token` 里挑出本条请求的记录行（`req_to_token[request_slot, logical_position] = canonical token-slot id`）。Base Ascend Backend 从这条记录行取出历史 slots，按 page size 换算成 page ID，再组装成 Block Table。整次寻址依次穿过请求编号、逻辑 Token 位置和物理缓存页三层。

### SWA、C4、C128 的 ownership 不是同一种映射

在 Ascend 910C 的 DSV4 实现里，三套缓存的映射路径并不完全一样：

```mermaid
flowchart TD
    R["req_pool_indices（选择 Request row）"]
    RT["req_to_token[req, logical_pos]"]
    FULL["Canonical Full-side token slots"]

    SM["Full -> SWA mapping"]
    SPT["swa_page_table"]
    SP["SWA physical pool"]

    C4M["按 C4 ratio / page 派生"]
    C4T["c4_page_table"]
    C4P["C4 physical pool"]

    SIDE["req_to_c128_sidecar（Request-scoped sidecar）"]
    C128T["c128_page_table"]
    C128P["独立 C128 physical pool"]

    R --> RT --> FULL
    FULL --> SM --> SPT --> SP
    FULL --> C4M --> C4T --> C4P

    R --> SIDE --> C128T --> C128P
```

SWA 页表是通过 Full→SWA 映射从 full slot 转换过来的；C4 同样从本请求的 `req_to_token` 出发，在 ratio-4 的逻辑边界上派生页表；而 C128 走的是独立的请求级记录：

```python
req_to_c128_sidecar[
    req_pool_indices,
    :n_groups
]
```

C128 的物理页由这套 request-scoped sidecar 单独管理，不能直接拿 full Token slot 除以 128 去猜。最终 Attention Kernel 会一起吃进 Query、sequence lengths、page table 和物理 pool。排查读错历史的问题时，必须顺着这几层映射反查回当前行再核对实参，才能确认读到的历史和长度确实属于这条请求。

</details>

## 五、MoE 怎样分发并合并 Token

Attention 算完后，输出再经由 mHC 和 Norm，来到 MoE 入口时又是熟悉的 `[T, 4096]` Working Hidden。此时三行依然一一对应本轮这三条请求的新 Token，接下来由 Router 决定把它们交给哪些专家。

公开配置里共有 256 个 routed experts，每个 Token 激活 6 个。代码先通过门控线性层把 `[T, 4096]` 投影成 `[T, 256]` 的 `router_logits`，再由 `topk` 为每一行挑出 6 份专家和对应权重：

```python
router_logits = self.gate(hidden_states)

topk_output = self.topk(
    hidden_states=hidden_states,
    router_logits=router_logits,
    # 其余参数省略
)
```

因为目标专家可能驻留在其他 Rank 上，系统需要通过 Dispatch / All-to-All 把 Token 向量送到对应的专家持有者那里，算完后再通过 Combine 聚合回原来的顺序。

```mermaid
flowchart LR
    T["Token 顺序 [Req 0, Req 1, Req 2]（[3, 4096]）"] --> R["Router / Top-6"]
    R --> D["Dispatch / All-to-All（跨卡按专家重排）"]
    D --> E["专家局部顺序（同一专家可同时收到多条请求的行，M_e × H）"]
    E --> G["Local Expert GEMM"]
    G --> C["Combine（按路由记录加权归位）"]
    C --> O["恢复 Token 顺序 [Req 0, Req 1, Req 2]（[3, 4096]）"]
```

进出 MoE 最需要盯紧的是**行顺序的变化**。在专家计算期间，张量不再按请求或 Token 排列，而是改按专家分组，一个专家可能同时收到来自这三条请求的行（虽然前馈仍按行独立计算）。算完后由 Combine 依据路由记录把每份贡献归位，恢复成原来的 `[T, H]` Token 顺序，DeepEP / A2A 负责跨 Rank 的收发。读代码时要记住，重排之后的本地行号已经不能单独代表原请求，而 ownership 描述的是当前这一步究竟由哪个 Rank 持有并处理这份数据。

## 六、从 hidden states 到下一枚 Token

穿过全部 Transformer 层之后，手里拿到的依然是 `[B, H]` 维的 hidden states，下一步要经由 LM Head 投影到整个词表维度 `[B, V]`，再交给 Sampler 选出下一枚 Token。

在词表并行（Vocab Parallel）下，单个 Rank 上的本地 LM Head 矩阵乘只负责词表的一个切片：`[rows, H] × [H, V_shard] → [rows, V_shard]`。

在固定版本的 DeepSeek-V4 实现里，PP 最后阶段会创建 `ParallelLMHead`。如果开启了 `enable_dp_lm_head`，词表切分沿 Attention TP Group 进行；否则默认沿全局 TP Group 切分。新手读 `LogitsProcessor` 时最容易晕，其实只要抓住一条线：**DP 切的是行（请求），TP 切的是列（词表）**。把两条路径并排画出来，区别一眼就透：

```mermaid
flowchart TD
    subgraph P1["路径 A：DP Attention，但 LM Head 沿全局 TP 分片"]
        A1["本 DP rank hidden [B_local, H]"] --> A2["_gather_dp_attn_hidden_states（按行拼齐 B_global）"]
        A2 --> A3["_compute_lm_head（各全局 TP rank 算 [B_global, V_shard]）"]
        A3 --> A4["TP vocab-shard gather（按列拼齐完整词表 V）"]
        A4 --> A5["_scatter_dp_attn_logits（按行拆回本地 B_local）"]
        A5 --> A6["Sampler 输入 [B_local, V]"]
    end

    subgraph P2["路径 B：开启 DP LM Head（沿 attn_tp_group 分片）"]
        B1["本 DP rank hidden [B_local, H]"] --> B2["本地 LM Head（不跨 DP 聚行，直接算 [B_local, V_shard]）"]
        B2 --> B3["attn-TP vocab gather（仅组内拼齐 V；attn_tp_size=1 时可省）"]
        B3 --> B4["Sampler 输入 [B_local, V]"]
    end
```

### 两条 LM Head 路径的对照

| 维度 | 路径 A：DP Attention + 全局 TP LM Head | 路径 B：开启 DP LM Head |
| --- | --- | --- |
| 词表切分通信组 | 全局 `tp_group` | 组内 `attn_tp_group` |
| 请求行是否跨 DP 聚合 | 需要先聚成 `B_global`，算完再 scatter 回 `B_local` | 留在本地 `B_local`，不跨 DP 聚行 |
| 词表列在哪拼齐 | 全局 TP 内做 vocab gather | 仅在 `attn_tp_group` 内做 vocab gather |
| 特殊优化 | 满足 `_can_use_tp_lm_head_all_to_all()` 时可用 All-to-All 合并“词表 gather + 行 scatter” | 当 `attn_tp_size = 1` 时本地已握完整词表，vocab gather 直接省掉 |

两条路径的终点完全一样，都是为本地请求备好形状为 `[#local_sequences, vocab_size]` 的完整 `next_token_logits`，差别只在于词表权重分给哪个通信组，以及中间是否需要把请求行先聚再散。

### Sampler 默认不再同步最终 Token ID

拿到本地完整 logits 后，Greedy 采样直接沿最后一维取最大值：

```python
batch_next_token_ids = torch.argmax(
    logits,
    -1,
)
```

非贪心采样则会读取 `SamplingBatchInfo` 里的 temperature、top-k、top-p、min-p 和 grammar 约束。Sampler 的同步组在普通模式下是 `tp_group`，开启 DP Attention 后切换为 `attn_tp_group`。

这里有一个很值得注意的默认设计：固定版本默认不会每轮都去同步最终采样出的 Token ID，而是依赖各相关 Rank 末端的 collective、LM Head MatMul 和 Sampling Kernel 保持确定性，从而省掉一轮通信。只有当显式设置了 `SYNC_TOKEN_IDS_ACROSS_TP=1`，或者当前 Batch 启用了 Grammar 约束时，才会在 `tp_sync_group` 内执行一次 `MIN all_reduce(next_token_ids)` 来对齐同批请求的 ID；DPA 模式下这个组是 `attn_tp_group`，不同 DP 组的请求仍然彼此独立处理。

采样结果产出后立刻交回调度器，新吐出来的 `next_token_ids` 变成下一轮的 `input_ids`，三条请求继续从 `L` 向 `L+1` 推进：

```mermaid
flowchart LR
    H["hidden [B_local, H]"] --> LM["Vocab-sharded LM Head"]
    LM --> G["Logits gather / row restore"]
    G --> L["full logits [B_local, V]"]
    L --> S["Sampler"]
    S --> N["next_token_ids [B_local]"]
    N --> R["Scheduler relay"]
    R -->|"成为下一轮输入"| I["下一轮 input_ids"]
```

## 七、按这个例子读源码

如果你准备打开仓库跟着代码走一遍，建议按下面四步顺序点开文件，而不是一上来就扎进几千行的模型定义：

```mermaid
flowchart LR
    S1["1. 状态与槽位分配（schedule_batch.py / allocation.py）"] --> S2["2. 执行快照与入口（forward_batch_info.py / model_runner.py）"]
    S2 --> S3["3. 模型层与缓存（deepseek_v4.py / ascend_dsv4_backend.py / moe）"]
    S3 --> S4["4. 词表与采样（logits_processor.py / sampler.py）"]
    S4 -->|"next_token_ids 回到下一轮"| S1
```

第一步先把旧长度 `L` 代进 `input_ids`、`seq_lens`、`positions`、`req_pool_indices` 和 `out_cache_loc`，在 `python/sglang/srt/managers/schedule_batch.py`、`python/sglang/srt/mem_cache/allocation.py` 和 `python/sglang/srt/model_executor/forward_batch_info.py` 里亲眼核对完“给位置 `L` 分配槽位 → 长度推到 `L+1` → 当前 `position=L`”这条链，再从 `ForwardBatch` 钻进 Graph / Eager、Model Forward、Logits 和 Sampler，就能顺畅接回下一轮。

看 `deepseek_v4.py` 时，可以按下面这张对照表盯着每一处的张量形状和行归属：

| 执行位置 | 追踪重点 |
| --- | --- |
| Embedding 与 mHC | Embedding 为 `[T, H]`，持久 mHC 为 `[T, 4, H]`，Attention/MoE Working Hidden 回到 `[T, H]` |
| Attention | 同一请求的逻辑位置怎样查到物理 / cache page；C128 另查独立 sidecar |
| MoE | gate、topk、dispatch、experts、combine 前后，一行属于哪个 Token，专家贡献怎样返回 |
| LM Head 与 Sampler | `[T, H]` 怎样变为本地 `[rows, V_shard]`，何时取得 `[B_local, V]`，再生成 `next_token_ids` |

每跨过一道模块边界，把 Token 数、shape、请求身份、位置编号、历史从哪读以及新状态往哪写逐项记清；遇到 gather 或 scatter 时，多确认一句它眼下是在重分布 Token 行，还是在拼接词表或特征分片。把这三条请求从采样 ID 出发、先分配再写 KV、进 MoE 按专家重排、过词表投影再恢复本地归属并写回原请求的全过程串通，整个 SGLang Decode 的数据关系就清楚了。

## 源码阅读入口

### Decode 状态与 KV Allocation

- [ScheduleBatch](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/managers/schedule_batch.py)
- [KV allocation](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/mem_cache/allocation.py)
- [ForwardBatch](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/model_executor/forward_batch_info.py)

### ModelRunner / DeepSeek-V4

- [ModelRunner](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/model_executor/model_runner.py)
- [DeepSeek-V4 model](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/models/deepseek_v4.py)
- [DeepSeek MoE](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/models/deepseek_v2.py)

### Ascend 910C KV / Attention

- [Ascend DSV4 Attention Backend](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py)
- [Ascend DSV4 memory pool](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py)
- [KVIndexTranslator](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/mem_cache/kv_index_translator.py)

### Logits / Sampling

- [Vocab Parallel LM Head](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/layers/vocab_parallel_embedding.py)
- [LogitsProcessor](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/layers/logits_processor.py)
- [SamplingBatchInfo](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/sampling/sampling_batch_info.py)
- [Sampler](https://github.com/sgl-project/sglang/blob/0f6761b54facebb47f2068f87ecccd8f14da3a0e/python/sglang/srt/layers/sampler.py)

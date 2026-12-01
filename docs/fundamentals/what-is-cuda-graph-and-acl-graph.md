# 什么是 CUDA Graph / ACL Graph？为什么 Decode 开图能变快，图档又为什么要手算？

刚接触大模型推理优化的人，第一次打开 GPU 或昇腾 NPU 的性能时间线（Profiling Trace），往往会看到一个让人意外的画面。

在 Decode 阶段，原本以为昂贵的算力卡应该塞满密密麻麻的算子，结果放大时间线一看，上面全是梳子一样的白色缝隙。每一个小算子只跑了十几微秒就结束了，然后硬件就在那儿干等几十微秒，等下一个算子姗姗来迟。

于是你听从建议，在启动参数里打开了 **CUDA Graph**（在昇腾 Ascend NPU 上对应 **ACL Graph / `NPUGraph`**）。再次压测，白色缝隙几乎消失，小批量下的 Decode 延迟直接降了两三成。可紧接着新问题也来了：服务启动突然慢了一两分钟，可用 KV Cache 显存少了一截，甚至有经验的工程师还会告诉你，必须按线上并发分布去“手算图档（Graph Buckets）”，少配一个 92 档都可能白白丢掉一大块吞吐。

这篇文章不预设任何底层驱动基础，用 7 张示意图和具体数字，把 CUDA Graph 与 ACL Graph 的底层逻辑、静态地址铁律、图档手算方法，以及它和 Prefill、投机解码、EPLB 的关系一次讲透。

## Decode 到底慢在哪？为什么 GPU / NPU 会“等 CPU 发指令”

要理解图模式（Graph Mode），得先看清默认模式（**Eager Mode，即时执行模式**）是怎么干活的。

在普通的 PyTorch 代码里，每跑到一个算子（比如一次 `RMSNorm`、一次 `RoPE` 或一次矩阵乘法），都要完整走一遍这条链路：

1. Python 解释器执行代码，检查参数和张量形状；
2. PyTorch C++ 分发器（Dispatcher）找到对应的设备算子实现；
3. CPU 调用底层驱动接口（GPU 上是 `cudaLaunchKernel`，昇腾上是 ACL 算子下发接口），把任务塞进硬件的命令队列；
4. GPU 或 NPU 从队列里取出任务开始真正计算。

单次下发看起来很快，通常只要 **5 到 10 微秒（\(\mu\text{s}\)）**。但在大模型推理里，这个开销在 Prefill 和 Decode 两个阶段的表现截然不同：

- **在 Prefill 阶段**：输入动辄几千上万个 Token，一个矩阵乘法在卡上要算好几百微秒甚至几毫秒。CPU 花 10 微秒把下一个算子丢进队列时，硬件连上一个算子都还没算完，命令队列里永远堆着活，硬件根本不会空等。
- **在 Decode 阶段**：每步只为每条请求算 1 个新 Token，小批量下很多算子（Norm、激活、残差加、轻量投影、路由）在卡上只要 **5 到 15 微秒**就跑完了。而一个 60 到 80 层的 Transformer 或 MoE 模型，单步前向往往要发射 **600 到 1,000 多个小算子**。

算一笔简单的账：800 个算子 × 平均 7 微秒的 CPU 发射开销 = **5.6 毫秒**的纯主机侧调度耗时。如果一次 Decode 本身在硬件上只需要 12 毫秒，那么将近一半的时间里，几万块一片的加速卡其实是在**干等 CPU 念下一句指令**。这种现象在性能分析里叫做 **Host-bound（主机下发受限）** 或 **Kernel Launch Overhead（算子发射开销）**。

```mermaid
flowchart LR
    subgraph Eager["Eager Mode（逐算子现场指挥：Decode 阶段硬件频繁空等）"]
        direction TB
        C1["CPU：Python 解析 + 驱动逐个发射<br/>Op1 (8us) → Op2 (8us) → Op3 (8us) → Op4 (8us) ... 共 800 次"]
        G1["GPU / NPU：算 Op1 (5us) → [空等气泡] → 算 Op2 (6us) → [空等气泡] → 算 Op3 (4us)"]
    end
```

## CUDA Graph / ACL Graph：把“现场指挥”变成“录好宏一键回放”

既然 Decode 每一轮跑的都是完全相同的 800 个算子、同样的先后依赖关系，只是每次喂进去的 Token 数值不一样，那为什么每一步都要让 Python 重新念一遍剧本呢？

**CUDA Graph**（NVIDIA）和 **ACL Graph / `NPUGraph`**（Huawei Ascend）解决的正是这个问题。它们把“定义计算流程”和“触发执行”拆成了两个阶段：

1. **捕图阶段（Capture，服务启动时只做一次）**：把设备的执行流（Stream）切换到录制状态，假跑一遍模型前向。底层驱动不会只算完就扔，而是把这 800 个算子的调用顺序、Kernel 参数、内存地址和流间依赖完整录制成一张静态执行图（Executable Graph），常驻在运行时里。
2. **重放阶段（Replay，线上服务每步执行）**：真正处理用户请求时，CPU 不再跑 Python 逐层遍历，也不再发 800 次驱动调用。它只需要把本轮最新的输入数据拷进预设好的固定位置，然后发 **1 条指令（`replay()`）**，硬件就会沿着录好的图把 800 个算子一口气连着跑完，算子之间的发射气泡几乎被压平到零。

```mermaid
flowchart LR
    subgraph CAP["1. 启动期：Capture 捕图（每个图档只录一次）"]
        S1["开启流录制模式"] --> S2["假跑一次 Decode 前向<br/>记录 800 个算子与静态地址"] --> S3["生成可执行静态图<br/>存入图缓存池"]
    end

    subgraph REP["2. 运行期：Replay 重放（每个 Decode Step）"]
        R1["原位拷入本轮 Token 与元数据"] --> R2["CPU 仅发 1 次 replay()"] --> R3["GPU / NPU 无缝连跑 800 算子<br/>消除发射空泡"]
    end

    CAP --> REP
```

这也顺带解释了为什么开图对**小批量 Decode** 效果最明显，对大批量或 Prefill 效果变弱：开图并不会让单个矩阵乘法算得更快，它省掉的是算子与算子之间的 CPU 发射缝隙。原本缝隙占 40% 时，开图能省出近 40% 的时间；如果原本算子计算已经把缝隙全盖住了，开图自然就看不出多少提速。

## 开图的铁律：为什么必须“固定 Shape”和“静态显存地址”？

很多人在代码里自己尝试捕图，或者读到 EPLB 权重热迁移和 SGLang 显存池源码时，都会卡在一个核心概念上：**为什么图模式对内存地址和张量形状这么苛刻？**

原因其实很直白。因为图在 Capture 阶段已经把所有算子的底层参数写死了，硬件重放时**不会再回头问 Python 变量现在指向哪里**，它只认捕图那一刻记下来的**显存虚拟地址**和**张量维度**。

这条铁律直接引出了三个不能碰的红线：

1. **更新输入或权重必须“原位覆盖（`copy_`）”，绝不能“重新赋值换指针”**：假设捕图时输入缓冲 `static_input` 在地址 `0x1000`。运行期如果写成 `static_input = new_tensor`，Python 变量虽然换到了新地址 `0x2000`，但已经录好的图根本不知道，重放时依然傻傻去读 `0x1000` 里的旧垃圾数据，导致输出静默算错。正确做法永远是 `static_input.copy_(new_tensor)`，把新数据搬进旧地址。这也是为什么动态 EPLB 在开启图模式后，迁移专家权重时必须原位覆写底层物理存储，而不能直接替换权重对象（详细机制与代码反例见 [图怎样读取原位权重](../performance/graph-capture-tensor-storage.md)）。
2. **捕图区间内禁止 Host-Device 同步和动态控制流**：像 `.item()`、`print(tensor)` 或 `if loss > 0:` 这类需要等设备把数值拷回 CPU 再决定走哪条分支的代码，全部会打断捕图。静态图要求路径在录制时就是唯一确定的。
3. **张量 Shape 必须固定**：按 `batch_size = 4` 录好的图，每个算子的线程网格（Grid/Block）和 Tiling 参数都是按 4 行写死的，运行期既不能直接喂 3 行，也不能直接喂 5 行。

```mermaid
flowchart TD
    BUF["捕图时绑定的静态输入地址：0x1000"]
    BUF --> GOOD["正确做法：static_input.copy_(new_data)<br/>把新数据写进 0x1000"]
    BUF --> BAD["错误做法：static_input = new_tensor<br/>Python 变量指向新地址 0x2000"]
    GOOD --> R_OK["Graph Replay 读取 0x1000<br/>拿到最新输入，结果正确"]
    BAD --> R_ERR["Graph Replay 依然读取 0x1000<br/>静默读到旧数据，结果错乱"]
```

为了守住第一条红线，vLLM 和 SGLang 都会在启动时预先申请一块专用的**静态显存池（Graph Memory Pool）**，让所有中间激活、输入输出缓冲都固定在稳定地址上，不再交给普通的动态分配器随用随拆。

## 图档（Graph Buckets）为什么要手算？Padding 浪费与显存成本的拉锯战

既然图要求 Shape 固定，而线上同时在 Decode 的请求数每一步都在动态变化（这一步 17 条，下一步 19 条，再下一步 92 条），推理引擎怎么处理？

如果从 1 到 256 每个整数都录一张图，光启动捕图就要花掉十几分钟，而且每张图的元数据和运行状态还会吃掉大量显存。工程上的通用做法是**分桶捕图（Graph Bucketing）**：只在启动时录制一组离散的档位，比如 `[1, 2, 4, 8, 16, 24, 32, 48, 64, 128]`。

运行期每当实际 Decode 批量为 \(B_{\text{actual}}\) 时，调度器会挑一个**大于等于 \(B_{\text{actual}}\) 的最小图档**，多出来的空行用无意义的占位数据补齐（**Padding**），跑完图之后再把空行的输出裁掉。

听起来很省事，那为什么到了线上高并发调优时，工程师经常还要**手算图档**？来看一个在真实 128K 压测里非常典型的算例：

- 假设你默认只配了 `64` 档和 `128` 档，中间没有别的档位；
- 线上稳态运行时，受限于 KV Cache 显存容量，每张卡实际稳定在 **88 到 92 条**请求同时解码；
- 因为 92 比 64 大，调度器只能每一步都把 92 行向上 Padding 到 **128 档**去跑，整整 **36 行全是无效填充**，占比高达 `36 / 128 = 28%`！相当于每一步前向都有近三成算力和通信带宽在做无用功；
- 如果你根据真实稳态分布手动补一个 **92 档**（或 **96 档**），这 28% 的无效填充瞬间归零，整机吞吐能直接往上跳一截；
- 反过来，如果你的最大图档只配到 64，而实际并发冲到了 92，因为找不到可用图档，引擎只能**退回 Eager Mode 逐算子发射**，不仅没吃到图加速，延迟还会突然翻车。

```mermaid
flowchart LR
    B1["实际批量 3 条"] -- "向上对齐" --> G4["命中 4 档<br/>Padding 1 行 (25%)"]
    B2["实际批量 92 条<br/>（无 92 档时）"] -- "被迫跨档" --> G128["命中 128 档<br/>浪费 36 行 (28%)"]
    B3["实际批量 92 条<br/>（手动补 92 档）"] -- "精准命中" --> G92["命中 92 档<br/>Padding 0 行 (0%)"]
    B4["实际批量 130 条<br/>（超过最大档 128）"] -- "无档可用" --> EAGER["退回 Eager Mode<br/>CPU 发射气泡重现"]
```

如果开启了**投机解码（如 MTP、EAGLE 或 DSpark）**，手算图档就更关键了。因为草稿模型每轮会猜出 \(\gamma\) 个候选 Token，验证步（Verify）里每条请求实际要送进图里的是 \(1 + \gamma\) 个位置。比如 \(\gamma = 4\) 时，每卡 92 条请求对应的验证行数就是 `92 × 5 = 460` 行。如果图档和 DeepEP 派发容量没有按这个真实行数去对齐，要么直接报错，要么被迫退回非图模式（手算方法与八卡实测见 [SGLang 解码图档怎么配：从算最大档到补 92 档](../performance/deepseek-v41-flash-decode-graph-buckets.md) 和 [投机解码配档指南：以 DSpark 为例](../performance/dspark-speculative-decoding-tuning.md)）。

既然补档这么香，为什么不把档位配得密密麻麻？因为每多加一个图档，都要付三笔实实在在的成本：

1. **启动与预热时间拉长**：每个档位在服务拉起时都要真跑一遍捕图流程，多卡模型档位一多，冷启动时间会明显变长。
2. **显存占用挤压 KV Cache**：虽然现代引擎会让多个图档尽量复用同一个 `graph_pool` 共享临时缓冲，但每个图档本身的图结构句柄、静态参数表和设备任务描述符仍会吃掉一部分常驻显存，档位过多会直接减少留给 KV Cache 的显存余量，反而拉低最大并发。
3. **硬件流（Stream）与任务资源上限**：在 Ascend NPU 等硬件上，单卡可用的 Stream 和图资源有硬上限，档位太密或拆图太碎会直接触顶报错。

所以图档配置的黄金原则不是“越多越好”，而是**先算清显存能撑住的最大并发上限，再观察线上稳态批量集中在哪个区间，在高频落点附近精准加密档位**。

## CUDA Graph 与 Ascend ACL Graph（`NPUGraph`）有哪些异同？

在 NVIDIA GPU 上我们常说 CUDA Graph（PyTorch 接口为 `torch.cuda.CUDAGraph`），在华为昇腾 NPU 上对应的就是 ACL Graph（PyTorch 适配层 `torch_npu` 接口为 `torch.npu.NPUGraph`，在 vLLM-Ascend 里叫 `ACLGraphWrapper`，在 SGLang 里由 `NPUGraphRunner` 管理）。

两者在核心思想上完全同源，都是“捕图 + 重放 + 静态地址池 + 图档 Padding”，但在真实工程落地时，昇腾 ACL Graph 有三个值得新手提前知道的细节差异：

| 对比维度 | NVIDIA CUDA Graph | Huawei Ascend ACL Graph (`NPUGraph`) |
|---|---|---|
| **核心 API** | `torch.cuda.CUDAGraph` / `cudaStreamBeginCapture` | `torch.npu.NPUGraph` / ACL 图捕获与重放接口 |
| **动态元数据刷新** | 多数算子直接从静态设备 Tensor 地址读取元数据，靠 `copy_` 更新即可 | 部分融合算子（如 `npu_fused_infer_attention_score` 的实际序列长度参数）需要通过 **`NPUGraph.update`** 在重放前显式刷新图节点参数 |
| **整图 vs 分段图** | 算子生态成熟，Decode 阶段通常可以整模型 Full Graph 捕获 | 当某些自定义算子或特殊路径暂不支持捕图时，常退化为 **Piecewise（分段捕图）**，在多段子图间穿插 Eager 算子 |
| **资源约束重点** | 主要关注显存池复用与 NCCL 通信捕图兼容性 | 除显存池与 HCCL 通信外，还需重点留意分段图数量过多导致的 **Stream 数量超限**问题 |

这里顺便解释一下 **Full Graph（整图）** 和 **Piecewise Graph（分段图）** 的差别。如果模型里 800 个算子全部支持捕图，CPU 只需要发 1 次 `replay()`，效率最高；如果中间夹着一个暂不支持捕图的 Attention 或通信算子，引擎就只能在它前后切开，把每一层拆成“子图 A → Eager 算子 → 子图 B”。60 层拆下来，1 次重放就变成了 120 次重放加 60 次 Eager 发射，CPU 发射开销会明显回弹，同时占用的硬件 Stream 资源也会成倍增加。

```mermaid
flowchart TD
    subgraph FULL["Full Graph（整图模式：最优）"]
        F1["CPU 发 1 次 replay()"] --> F2["Layer 1 ~ Layer 60 全部在单张图内连跑"]
    end

    subgraph PIECE["Piecewise Graph（分段模式：兼容折中）"]
        P1["Subgraph 1a"] --> P2["Eager 算子（不支持捕图）"] --> P3["Subgraph 1b"] --> P4["... 每层切开，发射次数与 Stream 占用成倍上升 ..."]
    end
```

## 为什么 Prefill 一般不开图？它和 Continuous Batching 怎么打配合？

读到这里，你可能会顺手问一句：既然图模式这么好，为什么 Prefill 阶段通常不开图？原因有三条：

1. **收益极低**：Prefill 是典型的算力密集型（Compute-bound）阶段，每个大矩阵乘法算好几毫秒，CPU 那几微秒的发射开销占比连 1% 都不到，消掉了也几乎看不出加速。
2. **Shape 变化太大**：Decode 的批量基本落在 1 到几百之间，十几个图档就能覆盖得很好；而 Prefill 的输入 Token 数从 16 到 128,000 跨度极大，根本没法靠分桶覆盖。
3. **显存代价太高**：Prefill 的中间激活张量体积巨大，如果为了捕图把这么大的临时工作区长期锁在静态图池里，会严重挤占 KV Cache 空间。

在现代推理引擎的运行期，其实一直存在一条**双轨执行路径**：

```mermaid
flowchart LR
    SCH["Scheduler 选出本轮 ForwardBatch"]
    SCH -- "Prefill 或 Chunked Prefill 混批" --> EAGER["走 Eager Mode<br/>算力密集，无需捕图，不锁大激活显存"]
    SCH -- "纯 Decode 且批量 ≤ 最大图档" --> GRAPH["走 Graph Replay<br/>向上 Padding 到最近图档，一键重放消空泡"]
    SCH -- "纯 Decode 但批量 > 最大图档" --> FALLBACK["退回 Eager Mode<br/>出现性能回落，需检查最大档配置"]
```

把这张图和上一篇 [什么是 Continuous Batching 与 Chunked Prefill](what-is-continuous-batching-and-chunked-prefill.md) 连起来看，很多线上现象就豁然开朗了。比如为什么 SGLang 在高并发 Decode 时，空出一个槽位并不总是立刻插一条小 Prefill 进来？因为只要插进来一条 Prefill，本轮就得从极速的 **Graph Replay** 切回 **Eager Mode**；适当攒几轮再集中补批，能让系统把更多时间留在纯 Decode 的满血图重放轨道上。

## 开图后没变快？一张排障决策树和 4 个新手误区

如果线上开了 CUDA Graph / ACL Graph，却发现吞吐没涨甚至报错，可以按下面这四步快速定位：

```mermaid
flowchart TD
    S["开了 Graph 但收益不明显或变慢"] --> Q1{"1. 线上实际 Decode 批量<br/>是否超过最大图档？"}
    Q1 -- "是" --> A1["实际已静默退回 Eager Mode<br/>调大最大图档或限制单卡并发"]
    Q1 -- "否" --> Q2{"2. 实际批量是否长期卡在<br/>两个大档位中间？"}
    Q2 -- "是" --> A2["Padding 浪费过高<br/>按真实批量分布精准补档"]
    Q2 -- "否" --> Q3{"3. 是否落入了 Piecewise 碎图<br/>或频繁被小 Prefill 打断？"}
    Q3 -- "是" --> A3["排查不支持捕图的算子/后端<br/>并调优补批间隔"]
    Q3 -- "否" --> A4["查看 Trace：当前瓶颈已是显存带宽或慢卡通信<br/>而非 CPU 发射开销，需转向并行/EPLB/量化优化"]
```

最后收拢一下新手最容易踩的 4 个理解误区：

1. **以为“开图能让单个算子变快”**：开图不会改变矩阵乘法或 Attention 本身的硬件执行时间，它消掉的只是算子之间的 CPU 发射间隙和 Python 调度开销。
2. **以为“Prefill 或超大 Batch 开图也能大幅提速”**：Batch 越小、单步越短、层数和碎片算子越多，开图收益越大；算力吃满的 Prefill 开图几乎没有收益。
3. **以为“图档配得越密越好”**：图档太多会拉长启动时间、挤压 KV Cache 显存，还可能撞上硬件 Stream 资源上限，必须按稳态批量分布有针对性地配。
4. **以为“换掉张量变量指向就更新了图输入”**：静态图只认捕获时的显存地址，运行期输入更新和动态权重热更新都必须原位写入（`copy_`），在昇腾上遇到动态元数据还要配合显式 `update`。

## 下一步怎么接着读

如果你已经建立了 CUDA Graph / ACL Graph 的完整直觉，接下来可以直接顺着这几篇实战与源码文章往下挖：

- **看真实图档怎么手算**：读 [SGLang 解码图档怎么配？从算最大档到补 92 档](../performance/deepseek-v41-flash-decode-graph-buckets.md)，跟着真实八卡日志一步步算出 92 档怎么带来吞吐跃升。
- **看投机解码怎么和图档配合**：读 [投机解码配档指南：以 DSpark 为例，算清验证宽度与 Graph 档位](../performance/dspark-speculative-decoding-tuning.md)。
- **看图地址与原位权重迁移的底层证据**：读 [图怎样读取原位权重](../performance/graph-capture-tensor-storage.md)，用三个可运行小例子亲眼看清 `copy_`、重新赋值和 `set_` 在图重放下的区别。
- **看真实 NPU 时间线里的图与多流重叠**：读 [Ascend 关键路径拆解：Graph、Multi-Stream 与通信重叠](../performance/deepseek-v4-speculative-ascend-performance-critical-path-analysis.md)。

## 参考资料

- PyTorch Documentation, *CUDA Semantics: CUDA Graphs*（说明捕获、重放、静态内存地址与 `graph_pool` 复用约束）。
- NVIDIA Developer Blog, *Accelerating PyTorch with CUDA Graphs*（分析小算子发射开销与捕图收益来源）。
- Huawei Ascend / `torch_npu` & `vllm-ascend` Documentation, *ACL Graph (`NPUGraph`) Capture, Replay and Parameter Update*（说明昇腾图捕获、显式参数更新与分段图资源边界）。

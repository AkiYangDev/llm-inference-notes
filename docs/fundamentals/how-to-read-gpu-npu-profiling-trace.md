# GPU / NPU Profiling Trace 怎么看：从时间线定位 5 类常见性能瓶颈

用 PyTorch Profiler、NVIDIA `nsys` 或昇腾 `msprof` 抓出一份 `trace_view.json`，放进 Perfetto 或 MindStudio Insight 打开时，满屏都是几十条轨道、几万个五颜六色的小方块。鼠标滚轮放大缩小半天，经常还是不知道该盯哪里。

看懂大模型推理的 Profiling Trace 并不需要逐个认识几千个算子名。先认清 4 条核心轨道，记住 5 种反复出现的瓶颈波形，再避开汇总表里常见的统计口径陷阱，绝大多数真实瓶颈几分钟就能定位。

## 打开一张 Trace，先盯住这 4 条核心轨道

不管跑在 GPU 还是昇腾 NPU 上，推理 Trace 纵向都按“主机（Host）→ 设备（Device）”排布。把杂项轨道收起，决定性能的只有四条主轨：

1. **Host Python / Runtime 轨（CPU 侧）**记录 Python 调度循环、PyTorch 算子调用、`cudaLaunchKernel` / ACL 下发指令，以及 `cudaStreamSynchronize` / `aclrtSynchronizeStream` 等同步等待。
2. **Device Compute Stream 轨（计算主流）**承载真正跑在 GPU Tensor Core / CUDA Core 或昇腾 AI Core（AIC / AIV）上的矩阵乘、Attention、Norm 等算子块。
3. **Device Comm Stream 轨（通信流）**展示多卡并行的 NCCL / HCCL 集合通信块（如 `AllReduce`、`AllGather`、`AllToAll`）。
4. **辅助与回退轨（MemCopy / AI CPU / Sync）**包含主机与设备间拷贝（H2D / D2H）、跨流事件同步，以及昇腾芯片上兜底执行的 `AI_CPU` 轨。

```mermaid
flowchart TD
    T1["轨道 1：Host Python / Runtime 轨（CPU 下发侧）<br/>正常应跑在设备前面，提前把任务塞进命令队列"]
    T2["轨道 2：Device Compute Stream（计算主流）<br/>GPU Tensor Core / 昇腾 AI Core 实际执行算子"]
    T3["轨道 3：Device Comm Stream（通信流）<br/>NCCL / HCCL 集合通信，理想情况应与计算流上下重叠"]
    T4["轨道 4：辅助 / 回退轨（H2D·D2H / AI CPU）<br/>数据拷贝与回退算子，一旦拉长往往直接拖垮主流"]

    T1 -- "异步下发任务" --> T2
    T1 -- "异步下发通信" --> T3
    T4 -. "同步依赖或回退阻塞" .-> T2
```

看 Trace 最重要的一条心法是：**上下对齐看因果，不要孤立看单条轨**。健康状态下，Host 轨应该稳稳跑在 Device 轨前面半拍，设备命令队列里随时有活干；一旦 Device 轨上出现空白，第一时间往正上方看 Host 轨或往旁边看 Comm / AI CPU 轨，真相几乎都在那里。

## 五类最常见的性能瓶颈波形

### CPU 发射空泡（梳子状密密麻麻的白缝）

放大 Decode 阶段的一个 Step，Compute 轨上每个小算子只有 5–15 微秒，块与块之间全是均匀白缝；往上看 Host 轨，CPU 排得满满当当，每发完一个算子设备才动一下。这是 **Host-bound（主机下发受限）**，设备算得比 Python 和驱动发指令还快。解法是开启 CUDA Graph 或昇腾 ACL Graph（`NPUGraph`），把几百次发射压成 1 次 `replay()`，并确认实际批量没有超过最大图档退回 Eager Mode（原理见 [什么是 CUDA Graph / ACL Graph？](what-is-cuda-graph-and-acl-graph.md)）。

### 隐式同步断崖（中间裂开一道整齐大空白）

Compute 轨前面排得密密麻麻，突然全线停工几百微秒甚至几毫秒；往正上方 Host 轨一看，正好卡在一个 `StreamSynchronize`、`D2H` 拷贝，或者 Python 里调用了 `.item()` / `.cpu()`。这类操作强迫 CPU 等设备算完并把结果拷回内存，打断了异步下发流水线。排查时把 `.item()`、日志打印或停止条件检查移出热路径，改用设备侧张量操作，或者利用 Overlap Scheduler 错开一拍异步回传。

```mermaid
flowchart LR
    subgraph W1["波形 1：CPU 发射空泡（梳子状白缝）"]
        A1["Op1"] --- G1["白缝"] --- A2["Op2"] --- G2["白缝"] --- A3["Op3"]
    end

    subgraph W2["波形 2：隐式同步断崖（.item() / D2H 阻断）"]
        B1["密集算子"] --> B2["整齐大空白（等 CPU 同步）"] --> B3["恢复执行"]
    end
```

### 通信与计算未重叠（串行楼梯波形）

Compute 轨跑完一块停下来留白，Comm 轨才开始跑 `AllReduce` 或 `AllToAll`；等 Comm 轨跑完，Compute 轨才接着跑下一层。上下两条轨像走楼梯一样一格一格错开，垂直方向几乎没有重叠，说明计算和通信串行依赖、两套硬件单元轮流发呆。对应解法是把大任务拆成双微批交替重叠，或在昇腾和 GPU 上启用 MC2 通算融合、DeepEP 异步通信，让通信尽量藏进计算块下面。

```mermaid
flowchart LR
    subgraph BAD["波形 3：串行楼梯（未重叠，总耗时 = 计算 + 通信）"]
        direction TB
        S1["Compute 轨：[算 Layer1]  [空等通信]  [算 Layer2]  [空等通信]"]
        S2["Comm 轨：   [空闲]       [AllReduce] [空闲]       [AllReduce]"]
    end

    subgraph GOOD["理想状态：计算与通信上下重叠"]
        direction TB
        O1["Compute 轨：[算块 A] [算块 B] [算块 C]"]
        O2["Comm 轨：   [空闲]   [传块 A] [传块 B]"]
    end
```

### AI CPU 回退与多卡慢卡拖尾（单点巨型空泡）

这一类在昇腾 NPU 和多卡 MoE 集群里极为常见，表现为两条症状：

- 昇腾上的 **AI CPU 回退**会在 AI Core 轨上切出大片断档，切到 `AI_CPU` 轨一看，有个冷门算子（比如 `int64` 左移或特殊索引）慢吞吞跑了上毫秒。用等价的 AI Core 原生算子替换即可消除（真实案例见 [为什么 Engram 在 Ascend 950 上用乘法替代左移？](../performance/engram-e8m0-int64-leftshift-ascend-950.md)）。
- **多卡慢卡拖尾（Straggler）**在单卡 Trace 里看起来像 `AllReduce` 或 `AllToAll` 特别慢，但把多张卡的 Trace 上下对齐一看，其实是 Rank 0 上挤了热门专家多算了 1.5 毫秒，另外 7 张卡的通信算子绝大多数时间只是在栅栏前干等 Rank 0 到达。这类问题要靠 EPLB 负载均衡解（见 [什么是 EPLB 和动态 EPLB？](../distributed/what-is-eplb-and-dynamic-eplb.md)）。

```mermaid
flowchart LR
    subgraph AICPU["症状 4A：AI CPU 回退撕裂时间线"]
        C1["AI Core 正常跑"] --> C2["AI CPU 冷门算子耗时 1.5 ms（AI Core 全停）"] --> C3["AI Core 恢复"]
    end

    subgraph STRAG["症状 4B：多卡慢卡拖尾（快卡通信块虚胖）"]
        direction TB
        R0["Rank 0（慢卡）：[热门专家计算 1.5 ms] → [Combine 0.2 ms]"]
        R1["Rank 1（快卡）：[计算 0.3 ms] → [Combine 干等 1.2 ms + 传输 0.2 ms]"]
    end
```

### Wait-Anchor 假热点（把“等别人”当成“自己慢”）

这是最容易坑到新手的一个陷阱。很多人懒得看图形时间线，直接打开导出的 `kernel_details.csv` 或 `op_summary`，按 `Total Cost (Duration + Wait)` 倒序排 Top 10，看到一个不起眼的小算子排第一，就一头扎进去准备重写它。

可一旦点开时间线放大一看，这个算子真正的计算时间（`Duration`）只有 **5 微秒**，前面那 **995 微秒** 全是 `Wait Time`（它在等上游某个大矩阵乘或者跨卡通信完成）！

```mermaid
flowchart LR
    UP["上游真正慢点：慢通信或慢大算子（995 us）"] -- "未完成前阻塞下游" --> WA["下游小算子（Wait-Anchor 假热点）<br/>Wait = 995 us (99.5%) + 真实 Duration = 5 us<br/>优化这个小算子收益为 0！"]
```

因此，看表格排行榜时一定要把 `Duration` 和 `Wait` 分开看：**凡是 `Wait` 占比超过 95%、自身 `Duration` 极小的算子，它只是个“受害者”，必须顺着依赖往上找真正的上游慢点。**

## 三个关键时间口径，为什么 19% 空隙不等于 19% 加速

看懂波形之后，做定量估算还要分清三个常算错的时间口径：

1. **`wall_ms`（墙钟总耗时）**是从这个 Step 第一个算子启动到最后一个算子结束的真实时间跨度。
2. **`busy_union_ms`（设备忙碌区间并集）**把计算流、通信流等所有设备轨道上的算子时间段求数学**并集**。只有并集覆盖不到的空白，才是整张卡彻底闲置的空隙（Idle Bubble）。
3. **`kernel_sum_ms`（算子耗时算术和）**只是把所有算子的 `Duration` 简单相加。多流并行度高时，`kernel_sum` 远大于 `wall_ms`，不能拿它直接除以总时间算占比。

```mermaid
flowchart TD
    M["同一个 Step 的三种时间视角"]
    M --> V1["wall_ms（墙钟跨度）<br/>真实端到端步长，衡量最终速度"]
    M --> V2["busy_union_ms（多流忙碌并集）<br/>真正用于识别整卡彻底发呆的空隙"]
    M --> V3["kernel_sum_ms（算子纯相加）<br/>忽略多流重叠，只能看总工作量不能直接算占比"]
```

另外，即便通过区间并集算出 Trace 里有 19% 的空白空隙，**也不能直接得出“把空隙填满就能提速 19%”的结论**。因为其中一部分空隙可能受限于跨卡同步依赖、Host 调度极限或采集窗口边界，并不能在单卡上独立删掉（完整数学拆解与实测见 [NPU 时间线里有 19% 空隙，为什么不能直接得到 19% 加速？](../performance/npu-timeline-gaps-and-recoverable-speedup.md)）。

## 拿到 Trace 后的四步定位流程与四个常见错误

拿到一份新抓的 Trace，按下面四步走完效率最高：

```mermaid
flowchart TD
    S1["第 1 步：跳过预热步，只选稳态里的 1~2 个典型 Step"] --> S2["第 2 步：算 wall_ms 与 busy_union_ms<br/>先确认设备真正在发呆多久，还是早已跑满"]
    S2 --> S3["第 3 步：对照 5 类经典波形定位主因<br/>发射空泡 / 同步断崖 / 串行楼梯 / AI CPU·慢卡 / 假热点"]
    S3 --> S4["第 4 步：结合源码与配置验证归因<br/>先解决占比最大的主矛盾，不抠 0.5% 的边角算子"]
```

实际看图时，避开下面四个最容易算错或看歪的坑：

1. **拿第 1 个冷启动 Step 的 Trace 下结论**。首步混着首次算子编译、冷缓存加载和显存池分配，波形和稳态天差地别，必须跳过前几步再采稳态。
2. **直接按 `Total Cost` 排行榜优化第一名**。不区分 `Duration` 和 `Wait`，会把时间全浪费在 Wait-Anchor 假热点上。
3. **只看单张卡的通信块长短就怪网络慢**。多卡同步原语的耗时包含等慢卡到达的时间，不把多张卡对齐对比，分不清是网络慢还是某张卡算慢了。
4. **把多流并发的算子时长直接相加算比例**。两条流同时在跑时，各自占比相加会超过 100%，分析关键路径必须以墙钟和区间并集为准。

## 站内延伸阅读

- 看真实 NPU 空隙如何区分可回收与不可回收，读 [NPU 时间线里有 19% 空隙，为什么不能直接得到 19% 加速？](../performance/npu-timeline-gaps-and-recoverable-speedup.md)。
- 看投机解码在真实 Ascend 910C 时间线上的逐段映射，读 [Ascend 910C Profiling 对照](../performance/deepseek-v4-speculative-decoding-ascend-profiling.md) 和 [Ascend 关键路径拆解](../performance/deepseek-v4-speculative-ascend-performance-critical-path-analysis.md)。
- 想让 Agent 自动算设备并集、标出空泡和 Wait-Anchor，可以直接使用本站开源的 [Ascend Profiling Anomaly Skill](../../skills/ascend-profiling-anomaly/README.md)。

## 参考资料

- PyTorch Profiler & Perfetto UI Documentation（说明 Host/Device 异步轨道关联与时间线查看方法）。
- Huawei Ascend `msprof` & MindStudio Insight Documentation（说明 AI Core / AI CPU / HCCL 轨道及 `kernel_details.csv` 字段含义）。

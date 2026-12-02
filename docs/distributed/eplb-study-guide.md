# EPLB 专题：从专家热度、权重迁移到服务收益

MoE 大模型推理里有一个绕不开的木桶效应：同一层的专家计算很少均匀摊开，几张分到热点专家的卡跑得冒烟，其余卡却只能在集合通信的栅栏前干等。EPLB（Expert Parallelism Load Balancer，专家负载均衡）的思路很直接，通过给热点专家增配物理副本、动态调整各卡上的专家摆放位置来拉平负载；但收益背后也跟着一整串真实代价，包括热度统计偏差、规划决策滞后、跨卡搬运权重、静态图地址约束以及显存与 KV Cache 的拉锯。

这套专题一共收录 **36 篇文章**，基于 SGLang、DeepInfer 与 Ascend 的固定代码提交和实测数据，把动态 EPLB 从零基础直觉一路拆到物理存储字节、UDMA 单边搬运、通信显存、端到端服务收益与生产自适应设计。每篇文章都标明了对应的源码提交与实验边界，教学算例、源码事实和上板实测严格分开。

```mermaid
flowchart LR
    S0["零基础入门<br/>概念 / 搬家 / 副本"] --> S1["一、统计与窗口<br/>采得准不准"]
    S1 --> S2["二、热度到布局<br/>分得匀不匀"]
    S2 --> S3["三、迁移与硬件边界<br/>搬得安不安全"]
    S3 --> S4["四、时间与显存成本<br/>花得值不值"]
    S4 --> S5["五、服务验收与排障<br/>线上有没有赚"]
    S5 --> S6["六、生产进阶演进<br/>自适应间隔与 PD"]
```

## 先按你的目标选一条路线

34 篇文章不需要从头到尾硬啃。先看你此刻处于哪一种场景，挑一条最短路径切入即可：

```mermaid
flowchart TD
    Q{"你现在带着什么目标来看 EPLB？"}
    Q -->|"第一次接触，想先建立直觉"| A["路线 A：零基础 4 篇速通<br/>概念全景 -> 一次搬家 -> 16 冗余分配 -> NPZ 热度表"]
    Q -->|"要读源码、改代码或做 GPU/NPU 适配"| B["路线 B：源码与架构主链<br/>GPU/NPU 对照 -> 物理字节搬运 -> 图地址约束 -> PR #49701 收敛"]
    Q -->|"压测没提速、显存涨了或精度出异常"| C["路线 C：直接跳到第五节症状决策树<br/>按现象一键定位对应排障篇"]
```

### 路线 A：零基础快速建立全景（推荐先读这 4 篇）

1. [什么是 EPLB 和动态 EPLB？MoE 专家负载均衡入门指南](what-is-eplb-and-dynamic-eplb.md)，用 7 张图讲清热点木桶效应、逻辑专家与物理槽位分离、静态与动态差异以及运行期五步流程。
2. [SGLang 动态 EPLB 实战使用与参数配置指南](dynamic-eplb-practical-config-guide.md)，结合主线已合入 PR（`#47574`、`#49701`）与演进中特性 PR，讲清什么时候该开、四组参数怎么配、四大场景配置模板与 5 个高频配置坑。
3. [EPLB 到底改了什么？从一次路由到一次专家搬家](eplb-routing-to-migration-primer.md)，用四位逻辑专家和六个物理槽位的小算例，串起路由、副本、统计、规划、权重迁移与映射提交。
4. [16 个冗余专家怎么分](eplb-redundant-expert-allocation.md)，先手算“4 专家、2 冗余”的副本分配与固定槽装箱，再核对真实线上层的 16 步分配。
5. [热度表到底记录了什么？把 NPZ 里的专家计数读明白](eplb-count-npz-reading.md)，实际拆开两份 200 条记录的原始 NPZ 文件，看懂三个轴、归约方式、角色区分与布局映射。

### 路线 B：源码开发与跨平台适配总览

如果你更习惯先抓代码骨架再抠细节，推荐先读两篇总览入口。想看 GPU 与 NPU 代码到底共用了哪些主链、差异收口在哪一层，直接读 [SGLang 的 GPU / NPU 动态 EPLB 实现对照](sglang-eplb-gpu-npu-implementation.md)（四张源码图串起计数入口、公共 planner、权重表示与共享 updater）；想沿着真实工程演进看一次大改造如何落地、哪些尝试最后被撤回，可以从 [一个 EPLB PR 怎样收敛](../performance/eplb-pr49701-commit-evolution.md) 进入，对照 PR #49701 的提交线复盘。

### 阅读前先守住三条边界

1. 两代迁移实现不要混成同一套当前代码。当前 Ascend 主线采用的是“物理字节视图原位迁移”，已经移除了整层 NZ→ND 转换中转；专题里保留的两篇旧 ND 路径与临时张量堆积文章用于交代演进背景和显存排队成因，阅读时注意区分版本。
2. 两组实验口径不能跨组拼接成同一条收益链。新物理路径对比旧 ND 路径测的是“单次搬运实现本身的开销”，而动态 EPLB OFF/ON 完整服务对照测的是“开启运行时更新的整机净得失”，不能直接拿前者数字去推后者。
3. 历史缺陷类文章重在方法论。例如 [零记录与滚动窗口](../performance/eplb-zero-record-rolling-window.md) 基于固定历史提交，用来演示如何校验窗口组成和生命周期，并不代表当前主线仍有该问题；排障时以自己部署版本的 recorder 与 runner 源码为准。

## 一、统计与窗口：喂给规划器的数据对不对

统计的最小单位是单次 forward，而不是客户端请求。一次 forward 可能混着多条请求或多个投机草稿，一条请求也会横跨很多次 forward；物理槽位上采到的路由计数，还必须按当时生效的布局准确折回逻辑专家负载。

| 你在查什么问题 | 对应文章 |
| :--- | :--- |
| NPZ 导出文件的三个轴和每个字段分别代表什么 | [把专家计数读明白](eplb-count-npz-reading.md) |
| DeepEP 接收计数为什么不等同于模型真实执行的有效路由 | [DeepEP 收到多少，与模型真正执行多少](../performance/deepep-received-vs-valid-routes.md) |
| 窗口里多了一条零记录，求和没变，布局为什么变了 | [零记录与滚动窗口](../performance/eplb-zero-record-rolling-window.md) |
| 1000 条热度记录都要跨卡传吗，能不能先归约再通信 | [1000 条统计都要跨卡传吗](../performance/eplb-count-reduction-before-communication.md) |
| 计数明明已经采到，为什么导出时还是报错或卡住 | [专家计数导出与 HCCL / Gloo](../performance/expert-count-export-hccl-gloo.md) |
| P 端和 D 端的更新间隔 I、统计窗口 W 为什么不能照抄一套 | [两端为什么不能照抄同一套参数](../performance/eplb-prefill-decode-parameter-design.md) |
| 新布局为什么总是慢半拍、追着旧热点跑 | [统计历史与热点延迟](../performance/dynamic-eplb-stale-hotspots.md) |

## 二、热度到布局：副本怎么分，位置怎么摆

Planner 需要在保底副本、冗余预算和每卡槽位上限之间同时找平衡。即使热度表看起来已经完全拉平，也不代表设备上的实际计算与通信耗时一定会跟着降下来。

| 你在查什么问题 | 对应文章 |
| :--- | :--- |
| 热度为什么要除以副本数，单个热点为什么会连拿多个副本 | [冗余副本分配与 packing](eplb-redundant-expert-allocation.md) |
| 到了更新间隔，哪些门槛会决定跳过本轮迁移 | [到了更新间隔，为什么不一定要搬专家](eplb-skip-unnecessary-migration.md) |
| 同样的新布局，怎样尽量复用旧槽位、少搬一点权重 | [同样的新布局，怎样少搬一点权重](eplb-minimize-weight-movement.md) |
| 每张卡收到的 token 数已经一样多，为什么有的卡还是更慢 | [相同 token 数，为什么有的卡还是更慢](../performance/moe-equal-token-counts-unequal-latency.md) |
| 业务负载相对稳定时，只做场景静态布局够不够用 | [场景静态 EPLB](../performance/ascend-910c-prefill-scenario-static-eplb.md) |

对比静态布局与动态更新时，务必对齐实际 KV 容量、冗余槽位数和前缀缓存条件，避免把 static dispatch 的叠加收益全部归因给布局本身。

## 三、权重迁移与硬件边界：数据、地址和通信怎么安全切换

路由映射表很小，但表指向的权重数据必须安全、完整地落进目标物理槽位。这一段最容易踩坑的地方集中在四道硬件边界：设备内部存储格式（NZ / 打包 ND / FP4）、覆盖前的源数据保护、写回原模型存储时对捕获图地址的约束，以及通信组初始化带来的隐形显存开销。

```mermaid
flowchart LR
    PLAN["规划出新物理布局"] --> G1["护栏 1：格式与字节边界<br/>NZ / int32 打包 ND / FP4"]
    G1 --> G2["护栏 2：物理视图原位搬运<br/>免整层 NZ->ND 中转，保图地址不变"]
    G2 --> G3["护栏 3：通信与异步交接<br/>复用 TP 组省显存 + 前后台同步事件"]
    G3 --> G4["护栏 4：迁移后正确性验收<br/>权重/Scale/映射/图回放/GSM8K"]
```

| 你在查什么问题（当前主线实现） | 对应文章 |
| :--- | :--- |
| GPU 和 NPU 到底共用了哪些搬运逻辑，差异收口在哪一层 | [SGLang 的 GPU / NPU 动态 EPLB 实现对照](sglang-eplb-gpu-npu-implementation.md) |
| 当前 Ascend 物理字节视图迁移怎么去掉 NZ→ND 整层中转 | [搬专家权重，还需要 NZ→ND 吗](../performance/ascend-eplb-physical-storage-migration.md) |
| 在 Ascend 950DT 上如何把 HCCL 双边 P2P 换成 SHMEM UDMA 单边拉取 | [从 HCCL P2P 到 UDMA 单边搬运：DeepInfer 950DT 动态 EPLB 源码剖析](../performance/deepinfer-ascend-950dt-udma-eplb-source-analysis.md) |
| 合法的 int32 打包权重为什么曾被拒绝（1088 字节专家块排查） | [合法 int32 view 为什么曾被拒绝](../performance/eplb-packed-nd-byte-boundaries.md) |
| FP4 packed NZ 格式为什么应补全格式检查而非放宽 stride | [FP4 格式补全为何不用放宽 stride](../performance/eplb-fp4-nz-format-validation.md) |
| 图捕获以后，为什么能原位改内容却不能随便换张量对象 | [图捕获以后，为什么不能随便换张量](../performance/graph-capture-tensor-storage.md) |
| 复用 TP 通信组避免激活默认 WORLD，到底省了哪笔显存 | [复用 TP 通信组，到底省在哪里](../performance/ascend-eplb-tp-world-memory.md) |
| 把搬权重放到后台异步执行，前台推理就真的不用等了吗 | [后台搬权重，前台就不用等了吗](../performance/async-eplb-foreground-wait.md) |
| 权重搬完没报错，怎么系统性证明模型还在算对的东西 | [搬完没报错，怎样证明模型仍在算对](../performance/eplb-weight-migration-correctness.md) |

另外两篇属于**历史演进记录**，用于理解早期方案的设计与显存堆积成因：[动态迁移的旧 ND 路径](ascend-dynamic-eplb-weight-migration.md) 与 [逐层转换为何仍堆出多层临时张量](../performance/ascend-eplb-memory-bounded-staging.md)。

## 四、成本核算：到底花了多少时间和显存

评估迁移开销要先数清真实工作量再看耗时：变化槽位数、远端新增专家数、传输字节数、通信 API 耗时与完整 update 墙钟，量的是五个完全不同的东西。

| 你在查什么问题 | 对应文章 |
| :--- | :--- |
| 一次更新到底搬了多少字节，P2P 耗时的理论下限在哪 | [一次更新到底搬了多少数据](../performance/eplb-migration-byte-budget.md) |
| 一轮更新的墙钟时间分别花在提交、通信、等待还是写回 | [一轮更新的时间究竟花在哪里](../performance/eplb-update-time-breakdown.md) |
| MoE 只占前向一部分时，EPLB 的理论提速上限有多大 | [EPLB 的收益上限在哪](../performance/eplb-speedup-upper-bound.md) |
| 同样的显存预算，该多放一份专家副本还是多留 KV Cache | [多放一份专家，还是多留一点 KV](../performance/eplb-expert-kv-memory-budget.md) |

## 五、收益验收与排障：从固定单步到完整服务

把前面几段串起来，最终还是要拿真实服务结果拍板。先锁死状态确认布局本身有没有收益，再放回完整流量看吞吐、延迟和正确性。如果上线或压测结果和预期不符，可以按下面这张症状树直接跳转：

```mermaid
flowchart TD
    S["EPLB 开启后结果异常或不如预期"]
    S -->|"压测完全没提速"| T1["先算 MoE 占比上限 -> 查相同 token 仍有慢端<br/>-> 再查是否一直在追旧热点"]
    S -->|"整机吞吐涨了，平均 TPOT 却变差"| T2["读吞吐与 TPOT 拆解篇<br/>核对并发排队与原生接受率"]
    S -->|"显存莫名暴涨几个 GiB 甚至 OOM"| T3["查 TP/WORLD 通信组显存<br/>+ 冗余副本与 KV 显存交换账"]
    S -->|"权重搬完不报错，但回答变了或乱码"| T4["读迁移正确性验收 + 跨 Batch 数值分叉<br/>先逐前缀锁死第一处分叉"]
```

| 你在查什么问题 | 对应文章 |
| :--- | :--- |
| 怎样先做固定状态 A→update→B→restore A，再做干净 OFF/ON 服务对照 | [动态 EPLB 的 Decode 收益怎么测](../performance/dynamic-eplb-decode-benefit-measurement.md) |
| 为什么整机输出吞吐涨了，平均 TPOT 反而变差 | [吞吐提高，平均 TPOT 为什么变差](../performance/tpot-worse-throughput-better.md) |
| 同样的输入换了 batch，输出文字变了该怎么定位第一处分叉 | [同样输入换个 batch，为什么答案会变](../performance/same-prompt-different-batch-numerics.md) |

排查输出变化时，记住 `temperature=0` 和固定 seed 都不能替代逐前缀找第一处分叉：要先区分数据、索引、映射错位与正常浮点累加顺序差异。

## 六、生产演进：自适应间隔与 PD 选择性迁移

在把基础动态迁移和物理存储路径跑稳之后，专题还收录了两篇面向生产落地的进阶设计，重点解决“更新间隔靠手调”和“PD 分离下如何控制迁移风险”两个核心难题：

| 设计方向 | 对应文章 |
| :--- | :--- |
| 检查间隔怎样在线自动推荐，并通过三臂影子回放与可逆试跑验证收益 | [Ascend 动态 EPLB 间隔自适应设计（PR #53290）](../performance/ascend-dynamic-eplb-interval-tuning-design.md) |
| PD 分离下怎样做留出评分选择性迁移、单层热点否决、租约管理与灰度验收 | [Ascend PD 分离动态 EPLB 下一阶段设计](../performance/ascend-pd-dynamic-eplb-selective-migration-design.md) |

## 七、沿 PR #49701 提交线复盘与实验资料

如果你想对照代码提交逐项复核改造细节，下面按 PR #49701 的关键提交整理了直达索引：

| 演进问题 | 主要提交或证据 | 对应文章 |
| :--- | :--- | :--- |
| NZ→ND 中转与独立写回 | `4c9a1c24` | [物理存储重构](../performance/ascend-eplb-physical-storage-migration.md) |
| 打包 ND 的 dtype view 与 reshape | `83a22098` | [ND 专家字节边界](../performance/eplb-packed-nd-byte-boundaries.md) |
| 视图命名、存储描述与生命周期 | `a9430a31`、`a4d6fc31` | [提交演进](../performance/eplb-pr49701-commit-evolution.md)、[图与地址](../performance/graph-capture-tensor-storage.md) |
| TP 复用、预热和拓扑约束 | `d84edc66`、`240f795f`、`2914be60` | [TP / WORLD 显存实验](../performance/ascend-eplb-tp-world-memory.md) |
| FP4 packed NZ 格式 | `e7fc1cdd`、`a29d6456` | [格式补全与边界保留](../performance/eplb-fp4-nz-format-validation.md) |
| PP 与计划/复制分支的收敛 | `4802d2bb`、`08865d16` | [哪些尝试最后撤回了](../performance/eplb-pr49701-commit-evolution.md) |
| draft 与 padding 的统计边界 | 原始计数与固定源码 | [零记录](../performance/eplb-zero-record-rolling-window.md)、[有效路由](../performance/deepep-received-vs-valid-routes.md) |

完整 40 位提交 SHA 保存在 [提交索引 JSON](../../assets/eplb-study-lab/commit-index.json)；覆盖负载、槽位复用、I/W 时间尺度、收益上限与字节预算的 CPU 复算脚本打包在 [算例包](https://raw.githubusercontent.com/AkiYangDev/llm-inference-notes/main/assets/eplb-study-lab/examples.zip)（真实 NPZ 样本放在热度表文章的独立下载包里）。

如果想按顺序系统通读并记录本地阅读进度，可以直接前往新版 [阅读地图 · EPLB 系列](https://akiyangdev.github.io/llm-inference-notes/series/#eplb)；排查具体问题时，随时回到这页按阶段或症状跳转即可。

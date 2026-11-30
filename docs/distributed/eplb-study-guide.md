# EPLB 专题：从专家热度、权重迁移到服务收益

MoE 推理里常遇到一个很直观的瓶颈：同一层的专家计算没有均匀摊开，几张热点卡跑满，其余卡在集合通信前干等。EPLB（专家负载均衡）通过给热点专家增配副本、重新摆放物理位置来拉平负载，但同时也会带来热度统计、布局规划、跨卡搬权重和切换映射的开销。

这个专题基于 SGLang 与 Ascend 的真实代码和实测数据，把动态 EPLB 从头到尾拆开讲清：先用小例子建立逻辑专家、物理副本与槽位的直觉，再追进统计、规划和权重迁移源码，最后拿 profiling、显存水位、服务吞吐和正确性验收来判断一项改动到底值不值得留。每篇文章固定了对应的代码提交和实测条件，教学算例、源码事实与设备实测均各自标明来源。

```mermaid
flowchart LR
    S1["一、统计与窗口"] --> S2["二、热度与布局"]
    S2 --> S3["三、迁移与硬件边界"]
    S3 --> S4["四、时间与显存成本"]
    S4 --> S5["五、收益验收与排障"]
```

如果是第一次接触 EPLB，按下面三篇入门顺着读就行；如果已经在排查线上或压测问题，直接跳到对应章节按问题查表。

## 先读这三篇入门

1. [EPLB 到底改了什么？从一次路由到一次专家搬家](eplb-routing-to-migration-primer.md)：先分清模型要算哪位逻辑专家、权重存在哪个物理槽位，以及什么条件下才真正触发搬权重。
2. [16 个冗余专家怎么分](eplb-redundant-expert-allocation.md)：用“4 专家、2 冗余”的小例子手算一遍副本分配和装箱，再对照真实线上布局。
3. [热度表到底记录了什么？把 NPZ 里的专家计数读明白](eplb-count-npz-reading.md)：实际拆开两份 200 条记录的 NPZ 文件，看懂三个维度、归约方式、角色区分和映射关系。

如果你更习惯先看全局再抠细节，有两个不错的总览入口：想看 GPU 与 NPU 代码到底共用了哪些、差在哪里，直接读 [SGLang 的 GPU / NPU 动态 EPLB 实现对照](sglang-eplb-gpu-npu-implementation.md)（四张源码图串起共用主链、计数入口、权重表示与更新顺序）；想顺着真实工程演进看一次大改动如何收口，可以从 [一个 EPLB PR 怎样收敛](../performance/eplb-pr49701-commit-evolution.md) 进入，它按 PR #49701 的提交记录拆解了核心方案、兼容性修复以及被撤回的尝试。

## 一、统计与窗口：喂给规划器的数据对不对

统计的最小单位是 forward，而不是客户端请求：一次 forward 可能混着多条请求或多个投机候选，一条请求也会横跨很多次 forward；物理槽位上采到的路由计数，还必须按当时生效的布局折回逻辑专家负载。

| 你在查什么问题 | 对应文章 |
| --- | --- |
| NPZ 导出文件的三个轴和每个字段代表什么 | [把专家计数读明白](eplb-count-npz-reading.md) |
| DeepEP 接收计数为什么不等同于真实有效路由 | [DeepEP 收到多少，与模型真正执行多少](../performance/deepep-received-vs-valid-routes.md) |
| 窗口里多了一条零记录，求和没变，布局为什么变了 | [零记录与滚动窗口](../performance/eplb-zero-record-rolling-window.md) |
| 1000 条热度记录都要跨卡传吗，能不能先归约再通信 | [1000 条统计都要跨卡传吗](../performance/eplb-count-reduction-before-communication.md) |
| 计数明明已经采到，为什么导出时还是报错 | [专家计数导出与 HCCL / Gloo](../performance/expert-count-export-hccl-gloo.md) |
| P 端和 D 端的更新间隔 I、统计窗口 W 怎么定 | [两端为什么不能照抄同一套参数](../performance/eplb-prefill-decode-parameter-design.md) |
| 新布局为什么总是慢半拍、追着旧热点跑 | [统计历史与热点延迟](../performance/dynamic-eplb-stale-hotspots.md) |

注意：[零记录与滚动窗口](../performance/eplb-zero-record-rolling-window.md)基于历史缺陷的固定提交，重点在于演示如何校验窗口组成和修复生命周期，并不代表当前主线仍有该问题；在新版本排障时，先核对自己部署的 recorder 与 runner 代码。

## 二、热度到布局：副本怎么分，位置怎么摆

Planner 需要在保底副本、冗余预算和每卡槽位上限之间同时找平衡。即使热度表看起来已经完全拉平，也不代表设备上的实际耗时一定会跟着降下来。

| 你在查什么问题 | 对应文章 |
| --- | --- |
| 热度为什么要除以副本数，单个热点为什么会连拿多个副本 | [冗余副本分配与 packing](eplb-redundant-expert-allocation.md) |
| 到了更新间隔，哪些门槛会决定跳过本轮迁移 | [到了更新间隔，为什么不一定要搬专家](eplb-skip-unnecessary-migration.md) |
| 同样的新布局，怎样尽量复用旧槽位、少搬权重 | [同样的新布局，怎样少搬一点权重](eplb-minimize-weight-movement.md) |
| 每张卡收到的 token 数已经一样多，为什么有的卡还是更慢 | [相同 token 数，为什么有的卡还是更慢](../performance/moe-equal-token-counts-unequal-latency.md) |
| 业务负载相对稳定时，只做静态布局够不够用 | [场景静态 EPLB](../performance/ascend-910c-prefill-scenario-static-eplb.md) |

静态布局与动态更新各自解决不同的负载波动问题，对比两者时务必对齐实际 KV 容量、冗余数与前缀缓存条件。

## 三、权重迁移与硬件边界：数据、地址和通信怎么安全切换

路由映射表很小，但表指向的权重数据必须安全、完整地落进目标槽位。这一段最容易踩坑的地方有三处：设备内部存储格式、覆盖前的源数据保护，以及写回原模型存储时对捕获图地址的约束。

| 你在查什么问题 | 对应文章 |
| --- | --- |
| GPU 和 NPU 到底共用了哪些搬运逻辑，差异收口在哪 | [SGLang 的 GPU / NPU 动态 EPLB 实现对照](sglang-eplb-gpu-npu-implementation.md) |
| 当前 Ascend 物理字节视图迁移怎么去掉 NZ→ND 整层中转 | [搬专家权重，还需要 NZ→ND 吗](../performance/ascend-eplb-physical-storage-migration.md) |
| 合法的 int32 打包权重为什么曾被拒绝（1088 字节专家块排查） | [合法 int32 view 为什么曾被拒绝](../performance/eplb-packed-nd-byte-boundaries.md) |
| FP4 packed NZ 格式为什么应补全格式检查而非放宽 stride | [FP4 格式补全为何不用放宽 stride](../performance/eplb-fp4-nz-format-validation.md) |
| 图捕获以后，为什么能原位改内容却不能随便换张量对象 | [图捕获以后，为什么不能随便换张量](../performance/graph-capture-tensor-storage.md) |
| 复用 TP 通信组避免激活默认 WORLD，到底省了哪笔显存 | [复用 TP 通信组，到底省在哪里](../performance/ascend-eplb-tp-world-memory.md) |
| 把搬权重放到后台异步执行，前台推理就真的不用等了吗 | [后台搬权重，前台就不用等了吗](../performance/async-eplb-foreground-wait.md) |
| 权重搬完没报错，怎么系统性证明模型还在算对的东西 | [搬完没报错，怎样证明模型仍在算对](../performance/eplb-weight-migration-correctness.md) |

专题里还保留了两篇旧方案的历史记录：[动态迁移的旧 ND 路径](ascend-dynamic-eplb-weight-migration.md)与[逐层转换为何仍堆出多层临时张量](../performance/ascend-eplb-memory-bounded-staging.md)。它们用于交代演进背景和显存排队问题，目前的物理字节路径已经移除了整层转换中转，阅读时不要把两代实现混成同一套当前代码。

## 四、成本核算：到底花了多少时间和显存

评估迁移开销要先数清真实工作量再看耗时：变化槽位数、远端新增专家数、传输字节数、通信 API 耗时与完整 update 墙钟，量的是五个不同的东西。

| 你在查什么问题 | 对应文章 |
| --- | --- |
| 一次更新到底搬了多少字节，P2P 耗时的理论下限在哪 | [一次更新到底搬了多少数据](../performance/eplb-migration-byte-budget.md) |
| 一轮更新的墙钟时间分别花在提交、通信、等待还是写回 | [一轮更新的时间究竟花在哪里](../performance/eplb-update-time-breakdown.md) |
| MoE 只占前向一部分时，EPLB 的理论提速上限有多大 | [EPLB 的收益上限在哪](../performance/eplb-speedup-upper-bound.md) |
| 同样的显存预算，该多放一份专家副本还是多留 KV Cache | [多放一份专家，还是多留一点 KV](../performance/eplb-expert-kv-memory-budget.md) |

读显存与耗时数据时要守住一条边界：新物理路径对比旧 ND 路径测的是“搬运实现本身的开销”，而动态 EPLB 的 OFF/ON 对照测的是“开启运行时更新的整机得失”，两组实验口径不同，数字不能跨组拼接成同一条收益链。

## 五、收益验收与排障：从固定单步到完整服务

把前面几段串起来，最终还是要拿真实服务结果拍板：先锁死状态确认布局本身有没有收益，再放回完整流量看吞吐、延迟和正确性。

| 你在查什么问题 | 对应文章 |
| --- | --- |
| 怎样先做固定状态 A→update→B→restore A，再做干净 OFF/ON 服务对照 | [动态 EPLB 的 Decode 收益怎么测](../performance/dynamic-eplb-decode-benefit-measurement.md) |
| 为什么整机输出吞吐涨了，平均 TPOT 反而变差 | [吞吐提高，平均 TPOT 为什么变差](../performance/tpot-worse-throughput-better.md) |
| 同样的输入换了 batch，输出文字变了该怎么定位第一处分叉 | [同样输入换个 batch，为什么答案会变](../performance/same-prompt-different-batch-numerics.md) |

排查输出变化时，记住 `temperature=0` 和固定 seed 都不能替代逐前缀找第一处分叉：要先区分数据、索引、映射错位与计算路径差异。

## 六、下一步演进：自适应间隔与 PD 选择性迁移

在把基础动态迁移和物理存储路径跑稳之后，专题也收录了两篇面向生产落地的进阶设计，重点解决“更新间隔靠手调”和“PD 分离下如何控制迁移风险”两个问题：

| 设计方向 | 对应文章 |
| --- | --- |
| 检查间隔怎样在线自动推荐，并通过可逆试跑验证收益 | [Ascend 动态 EPLB 间隔自适应设计（PR #53290）](../performance/ascend-dynamic-eplb-interval-tuning-design.md) |
| PD 分离下怎样做选择性迁移、租约管理与灰度生产验收 | [Ascend PD 分离动态 EPLB 下一阶段设计](../performance/ascend-pd-dynamic-eplb-selective-migration-design.md) |

## 沿 PR #49701 提交线复盘与实验资料

如果你想对照代码提交逐项复核改造细节，下面按 PR #49701 的关键提交整理了直达索引：

| 演进问题 | 主要提交或证据 | 对应文章 |
| --- | --- | --- |
| NZ→ND 中转与独立写回 | `4c9a1c24` | [物理存储重构](../performance/ascend-eplb-physical-storage-migration.md) |
| 打包 ND 的 dtype view 与 reshape | `83a22098` | [ND 专家字节边界](../performance/eplb-packed-nd-byte-boundaries.md) |
| 视图命名、存储描述与生命周期 | `a9430a31`、`a4d6fc31` | [提交演进](../performance/eplb-pr49701-commit-evolution.md)、[图与地址](../performance/graph-capture-tensor-storage.md) |
| TP 复用、预热和拓扑约束 | `d84edc66`、`240f795f`、`2914be60` | [TP / WORLD 显存实验](../performance/ascend-eplb-tp-world-memory.md) |
| FP4 packed NZ 格式 | `e7fc1cdd`、`a29d6456` | [格式补全与边界保留](../performance/eplb-fp4-nz-format-validation.md) |
| PP 与计划/复制分支的收敛 | `4802d2bb`、`08865d16` | [哪些尝试最后撤回了](../performance/eplb-pr49701-commit-evolution.md) |
| draft 与 padding 的统计边界 | 原始计数与固定源码 | [零记录](../performance/eplb-zero-record-rolling-window.md)、[有效路由](../performance/deepep-received-vs-valid-routes.md) |

完整 40 位提交 SHA 保存在 [提交索引 JSON](../../assets/eplb-study-lab/commit-index.json)；覆盖负载、槽位复用、I/W 时间尺度、收益上限与字节预算的 CPU 复算脚本打包在 [算例包](https://raw.githubusercontent.com/AkiYangDev/llm-inference-notes/main/assets/eplb-study-lab/examples.zip)（真实 NPZ 样本放在热度表文章的独立下载包里）。

如果想按顺序系统通读并记录本地阅读进度，可以走 [系列阅读顺序](https://akiyangdev.github.io/llm-inference-notes/series/#eplb)；排查具体问题时，随时回到这页按阶段跳转即可。

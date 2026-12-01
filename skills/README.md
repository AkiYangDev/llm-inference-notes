# AI Infra Skills

将大模型推理工程中反复验证过的分析方法、审查清单与写作规范整理成可复用的 Agent Skills，覆盖压测计量验证、多轮调优实验、Ascend Profiling 排障、分布式通信与张量契约审查、AscendC 算子精度调试、PR 逆向与技术写作。

| Skill | 适用场景 | 入口 |
|---|---|---|
| AI Infra Technical Writer (v1.7.0) | 撰写、重组、润色和评审 AI 推理基础设施技术文章、源码解读、性能报告与工程复盘 | [介绍与使用](ai-infra-technical-writer/README.md) · [规则](ai-infra-technical-writer/SKILL.md) |
| Inference Benchmark Validation | 核验 LLM 推理压测的计时事件、计数分母、样本窗口与对照条件，判断性能结论是否成立 | [介绍与使用](inference-benchmark-validation/README.md) · [规则](inference-benchmark-validation/SKILL.md) |
| Experiment Loop | 用可证伪假设、控制组、预先声明的验收标准和负例账本组织多轮调优实验 | [介绍与使用](experiment-loop/README.md) · [规则](experiment-loop/SKILL.md) |
| Ascend Profiling Anomaly | 分析 Ascend NPU trace 的设备空隙、通信重叠与 Host-Device 瓶颈，区分区间事实与归因假设 | [介绍与使用](ascend-profiling-anomaly/README.md) · [规则](ascend-profiling-anomaly/SKILL.md) |
| Collective Contract Review | 核对多 Rank Collective 的组成员、调用顺序、操作类型与不等长 AllToAll 分片契约 | [介绍与使用](collective-contract-review/README.md) · [规则](collective-contract-review/SKILL.md) |
| Tensor Contract Review | 审查张量在 Wrapper、分配器、Host/Device 与 Kernel 之间的布局、单位、容量与异步生命周期契约 | [介绍与使用](tensor-contract-review/README.md) · [规则](tensor-contract-review/SKILL.md) |
| AscendC Operator Precision Debug | 沿误差分布、代码审查、控制变量隔离与插桩五阶段定位 AscendC 算子的数值偏差、NaN 与全零问题 | [介绍与使用](ascendc-operator-precision-debug/README.md) · [规则](ascendc-operator-precision-debug/SKILL.md) |
| SGLang PR Reviewer (v0.2) | 以 Maintainer 视角筛选和逆向 SGLang Merged PR，拆解 History、Impact、Invariant 与可迁移 Review 规则 | [介绍与使用](sglang-pr-reviewer/README.md) · [规则](sglang-pr-reviewer/SKILL.md) |

每个 Skill 独立维护 `SKILL.md` 及配套参考资料，既可以直接放进支持 Skill 的 Agent 工具里加载，也可以当作团队日常排查、代码评审与写作检查单使用。

[返回仓库首页](../README.md)

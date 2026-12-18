# SGLang 开发 Skills

这里收录了我在 SGLang 和昇腾推理开发中整理的 18 个 Agent Skills。每个目录都包含使用示例和可独立加载的 SKILL.md。

| 技能 | 任务 | 来源 |
|---|---|---|
| [核对推理压测口径](inference-benchmark-validation/README.md) | 压测与调优 | 原创 |
| [设计下一轮对照实验](experiment-loop/README.md) | 压测与调优 | 深度优化 |
| [筛选满足时延要求的配置](ascend-serving-auto-benchmark/README.md) | 压测与调优 | 昇腾重写 |
| [估算服务并发上限](ascend-serving-capacity-planner/README.md) | 压测与调优 | 昇腾重写 |
| [找出时间线上的空档](ascend-profiling-anomaly/README.md) | 性能分析 | 深度优化 |
| [拆解算子热点与通信重叠](ascend-llm-profiler-analysis/README.md) | 性能分析 | 昇腾重写 |
| [定位变慢的模型层](ascend-llm-pipeline-analysis/README.md) | 性能分析 | 昇腾重写 |
| [追踪 CANN 数据库里的任务](ascend-profiler-db-explorer/README.md) | 性能分析 | 深度优化 |
| [检查张量布局与访存边界](tensor-contract-review/README.md) | 正确性与测试 | 原创 |
| [核对多卡通信分片](collective-contract-review/README.md) | 正确性与测试 | 原创 |
| [排查自动调优的结果漂移](autotune-correctness-review/README.md) | 正确性与测试 | 原创 |
| [找到算子的第一个数值错误](ascendc-operator-precision-debug/README.md) | 正确性与测试 | 深度优化 |
| [用不变量生成回归测试](property-based-testing/README.md) | 正确性与测试 | 深度优化 |
| [从一个缺陷查到同类路径](variant-analysis/README.md) | 代码评审 | 方法重编 |
| [整理 PR 的未解决意见](gh-address-comments/README.md) | 代码评审 | 深度优化 |
| [定位 CI 最先失败的步骤](gh-fix-ci/README.md) | 代码评审 | 深度优化 |
| [从论文公式追到执行分支](paper-to-code-reading/README.md) | 论文与写作 | 原创 |
| [写清推理优化的证据](ai-infra-technical-writer/README.md) | 论文与写作 | 深度优化 |

另见 [SGLang PR Reviewer](sglang-pr-reviewer/README.md)，学习如何从已合入的 PR 复盘改动。

[返回仓库首页](../README.md)

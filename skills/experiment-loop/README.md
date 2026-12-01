# Experiment Loop

面向多轮性能调优与方案探索的实验回路方法：用可证伪假设、明确控制组、预先声明的验收标准和负例账本，确保几周后换一个人或换一个 Agent 也能准确知道“试过什么、为什么有效或无效”。

[核心规则](SKILL.md) · [Artifact 契约](references/contract.md) · [统计判据](references/statistics.md) · [常见陷阱](references/traps.md) · [无人值守与多代理](references/unattended.md) · [领域示例](references/worked-examples.md)

## 为什么需要这套实验回路

做推理调优时，真正浪费时间的往往不是单次压测，而是三类隐性损耗：

- 没有在动手前写下验收阈值，跑完之后看着波动数据事后找理由。
- 失败的实验随手丢在聊天记录里，过几天另一个会话又把同一条死胡同重跑一遍。
- 一次同时改并发、图档、补批间隔和缓存配置，最后说不清到底是哪一项带来了收益。

这个 Skill 提炼了多轮实验最核心的不变量：每次实验落盘一份带 YAML 元数据的记录（失败与负例同样入账）、在测量前锁定判据、用脚本从原始产物自动生成总账本，避免手工拼表产生漂移。

## 怎样使用

适合有多组候选假设、需要跨会话持续推进的调优战役（单次随手验证不需要套用完整流程）。加载 `skills/experiment-loop/` 后可直接启用：

```text
使用 experiment-loop 为这次 DeepSeek-V4.1-Flash 128K 调优建一个最小实验账本：
先登记基线配置和验收门槛，列出 4 组待测假设与止损条件，
每轮跑完后自动更新结果和负例记录。
```

目录内的 `assets/` 提供了可直接拷贝裁剪的起步模板与校验脚本：

- [实验记录 Schema](assets/experiment.schema.yaml) · [假设 Schema](assets/hypothesis.schema.yaml) · [探索报告 Schema](assets/exploration.schema.yaml) · [系列 Schema](assets/series.schema.yaml)
- [Idea Board 模板](assets/ideas-template.md) · [自动账本与不变量校验脚本](assets/ledger.py)

## 相关博客文章

- [下一轮实验怎么选：AI 辅助推理调优的决策回路](../../docs/performance/ai-driven-inference-autotuning-decision-loop.md)
- [推理吞吐提升卡住时，下一组实验怎么选？](../../docs/performance/inference-tuning-next-experiment.md)
- [Ascend 910C 推理调优负例分析：为什么合理的优化没有带来吞吐收益](../../docs/performance/ascend-910c-inference-tuning-negative-results-and-stop-rules.md)
- [回看调优流程走过的弯路](../../docs/performance/inference-tuning-workflow-postmortem.md)

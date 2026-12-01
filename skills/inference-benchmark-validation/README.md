# Inference Benchmark Validation

先确认压测数据到底测到了什么，再解释吞吐和延迟为什么变化。用于审查已有 LLM 推理 benchmark 数据、压测报告与计量代码。

[核心规则](SKILL.md) · [计量契约](references/measurement-contracts.md) · [到达模型与 SLO](references/load-models-and-slos.md) · [分布汇总](references/distribution-aggregation.md) · [实验设计](references/experiment-design.md)

## 解决什么问题

大模型推理压测里最常见的误判不是模型跑慢了，而是口径没对齐：

- 客户端观察到的 TTFT/ITL 和服务端内部耗时混为一谈，甚至非流式请求把 E2E 直接当成了 TTFT。
- 缺失字段被静默填零，或者把 whole 窗口、稳态窗口、失败请求子集拼进同一张对比表。
- 把多组 worker 的 p99 直接求平均，或者在投机解码里只看 `AL` 和局部算子提速，就推断端到端吞吐一定变高。
- 编排超时、预检退出或解析脚本报错被当成性能回退，白白重启热态服务。

这个 Skill 提供一套只读取证与核验流程：先查原始结果、实际 `argv` 和计量源码，明确每个指标对应的事件、时钟、单位与分母，再决定哪些结论成立、哪些需要缩小或撤回。

## 怎样使用

将 `skills/inference-benchmark-validation/` 目录加载到支持 Skill 的 Agent 中。审查已有报告或压测日志时可以直接提问：

```text
使用 inference-benchmark-validation 核对这两组 AISBench 压测结果：
检查 whole 与 native 的样本窗口、TPOT/ITL 事件定义以及 DSpark 接受率分母，
告诉我吞吐提升的结论是否成立，还缺哪些证据。
```

该 Skill 仅用于审查已有数据与代码，本身不会自动发起压测、重启服务或采集新的 profiling。

## 参考资料按需加载表

| 检查重点 | 对应参考 |
|---|---|
| 计时事件、流式/非流式回退、批量返回与跨节点时钟 | [计量契约](references/measurement-contracts.md) |
| 并发数、目标速率、实际到达与 SLO / Goodput | [到达模型与 SLO](references/load-models-and-slos.md) |
| 多 Worker、多 Run 的均值、分位数与直方图合并 | [分布汇总](references/distribution-aggregation.md) |
| 远程超时、重复提交与重试幂等语义 | [执行状态与重试语义](references/remote-retry-semantics.md) |
| 离线回放与修复已有 Runner 的异常恢复逻辑 | [离线故障回放](references/offline-fault-replay.md) |
| 估算收益上界与最小补测成本 | [收益估计与测量成本](references/optimization-decisions.md) |
| 比较顺序、时间漂移、A/B/A 与多参数交互 | [实验设计](references/experiment-design.md) |
| Canary 分组验证、共享资源干扰与发布归因 | [分组验证与发布归因](references/canary-evaluation.md) |

## 相关博客文章

- [纯 P、纯 D、端到端压测，一条请求到底在测什么？](../../docs/performance/sglang-pure-p-pure-d-e2e-benchmark.md)
- [读懂 AISBench 的 whole 与 native 指标](../../docs/performance/aisbench-whole-native-tpot-itl.md)
- [保留流式计数与原始计时](../../docs/performance/sglang-stream-acceptance-cache-timing.md)
- [把 128K 前缀缓存场景跑准](../../docs/performance/128k-prefix-cache-benchmark-calibration.md)

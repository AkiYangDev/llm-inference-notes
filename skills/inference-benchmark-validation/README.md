# 核对推理压测口径

同样的并发，为什么两份报告的吞吐对不上？从请求起止事件、有效 token 数和计时窗口逐项复算。

## 什么时候用

**准备材料**　两份原始请求记录、压测命令、缓存命中情况。

**预期结果**　一份可比条件清单，以及可从原始计数复算的指标。

## 一个例子

假设 10 秒内完成的请求共生成 1,000 个 token，整段输出吞吐是 100 token/s。若只取中间 8 秒，分子也得重数。直接用 1,000 除以 8，报告就凭空多出 25%。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `inference-benchmark-validation` 目录，换成自己的输入或文件。

```text
$inference-benchmark-validation 核对两份 AISBench 结果。列出 TTFT、TPOT 和输出吞吐各自的起止事件、分母与失败请求处理，复算能从原始记录确认的部分。
```

## 来源与实现

从客户端事件定义一路查到汇总表，增加了投机解码计数和固定工作量 Prefill 的复算工具。

[技能规则](SKILL.md) · [metrics.py](scripts/metrics.py) · [prefill.py](scripts/prefill.py)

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

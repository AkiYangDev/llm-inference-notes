---
name: inference-benchmark-validation
description: 核验 LLM 推理压测的计时事件、计数分母、样本窗口及对照条件，判断报告结论是否成立。用于审查已有 benchmark 数据或计量代码；概念问答不自动触发采集。
---

# 推理压测计量验证

先确认数据测到了什么，再解释指标变化。优先检查现有原始结果、采集实现和本轮有效配置；该技能本身不授权运行请求、重启服务或采集 profiling。

## 按本次问题取证

只读取影响当前判断的源码、配置与原 run。核对模型与权重、软件版本、设备与拓扑、输入输出 token 长度、请求数、并发与速率、缓存、采样、预热和统计窗口。配置表示意图，实际 argv、运行元数据与请求记录支持本次执行事实。

已有基线在这些条件下仍可比时直接复用。来源不明或关键条件改变时明确限制，不能用新名字包装旧数据，也不为追求齐全机械重跑实验。

审查并发、目标速率、实际发送或 SLO/goodput 时，按需读 [到达模型与 SLO](references/load-models-and-slos.md)，区分负载意图、实际到达和达标样本。

## 核验指标来源

对影响结论的每个指标，明确：字段或源码位置 → 对应事件/计数 → 时钟、单位与分母 → 样本与窗口 → 能支持的结论。计时细节、批量返回和跨节点问题按需读 [计量契约](references/measurement-contracts.md)。

- TTFT、TPOT、ITL、E2E 的名称不能代替事件定义。客户端观察与服务端内部耗时分别命名；非流式响应结束不自动成为首 token 时刻。
- 缺失字段、无效回退和未验证来源记为 `NOT_OBSERVED`，不填零、不用其他阶段代替。仍有效的 E2E 或计数可以单独报告。
- 吞吐保留实际测量窗口、输出 token 数和失败情况；whole、稳态、成功请求子集分别标明。不同窗口的计数不拼成一行。
- DSpark 相关主表保留 AL、实测严格 draft 接受率、gamma、verify width 及可得的 actual accepted/proposed/verify 计数。核对 bonus、截断与 native/whole 范围；`(AL-1)/gamma` 只能作有假设的代理值。
- 微基准、device 局部区间和整模型端到端结果分层报告；高 AL、算子变快或设备忙碌比例都不能独立证明服务提速。

异常的字段关系应触发来源核查，不能仅凭关系直接判错。例如单输出 token 的 TTFT 接近 E2E 可能合理；多 token 非流式结果全部 TTFT=E2E、TPOT=0 则需检查回退路径。

涉及多 worker、多 run 的均值、分位数或直方图合并时，按需读 [分布汇总](references/distribution-aggregation.md)，核对观察单位、桶与总体；平均分组 p99 不能还原全体 p99。

## 区分实验与编排结果

判断正式负载是否真的运行、原进程是否结束及原产物是否完整。预检退出不是性能回退；推理成功但解析失败先修复原数据的后处理。状态未知时跟进原 owner，不启动第二负载；有效热态不因采集错误自动回滚。

不对暂停实验自行恢复，也不以“验证报告”为理由新增模型加载。需要补证时先说清它能改变哪个判断，优先最小、低成本且已授权的验证。

涉及远程超时、重复提交或重试时，按需读 [执行状态与重试语义](references/remote-retry-semantics.md)；请求 ID 本身不能证明后端幂等。

用户要离线验证或修复已有 runner 的异常恢复时，按需读 [离线故障回放](references/offline-fault-replay.md)；替换执行边界以检查实际控制逻辑，不把模拟结果当作当前远程状态。

## 选择后续验证

审查结果需要决定继续优化、保留方案或追加测量时，按需读 [收益估计与测量成本](references/optimization-decisions.md)。估算实际可影响的范围与收益上界，再选择能改变决定的最小验证；不把所有 benchmark 审查扩成完整调优任务。

涉及比较顺序、时间漂移、重复单位或多参数交互时，按需读 [实验设计](references/experiment-design.md)，复用有效观测并计算切换成本。

审查候选发布或小范围 canary 的已有结果时，按需读 [分组验证与发布归因](references/canary-evaluation.md)，保留组身份、绝对 SLO、共享资源与未完成请求的边界；审查本身不授权发布或切流。

## 输出

先给具体判断：哪些结论成立、哪些需要撤回或缩小。附支持主结论的原始来源、同口径指标与限制；保留可用结果，不让一个计量缺陷抹掉独立成立的证据。修正派生摘要时保留原始记录及旧结论被修正的原因。

## 方法来源

[Brendan Gregg Active Benchmarking](https://www.brendangregg.com/activebenchmarking.html) 强调确认测量目标与限制因素；[USE Method](https://www.brendangregg.com/usemethod.html) 提供资源利用、饱和与错误的调查视角。按当前疑点选用，不默认长时间运行或全量采集。

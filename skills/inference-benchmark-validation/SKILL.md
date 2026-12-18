---
name: inference-benchmark-validation
description: 核验 LLM 推理压测的计时事件、计数分母、样本窗口及对照条件，判断报告结论是否成立。用于审查已有 benchmark 数据或计量代码。
---

# 推理压测计量验证

先确认数据测到了什么，再解释指标变化。优先检查现有原始结果、采集实现和本轮有效配置。

## 按本次问题取证

只读取影响当前判断的源码、配置与原 run。核对模型与权重、软件版本、设备与拓扑、输入输出 token 长度、请求数、并发与速率、缓存、采样、预热和统计窗口。配置表示意图，实际 argv、运行元数据与请求记录支持本次执行事实。

已有基线在这些条件下仍可比时直接复用。来源不明或关键条件改变时明确限制，不能用新名字包装旧数据，也不为追求齐全机械重跑实验。

审查并发、目标速率、实际发送或 SLO/goodput 时，按需读 [到达模型与 SLO](references/load-models-and-slos.md)，区分负载意图、实际到达和达标样本。

## 纯 Prefill 离目标还有多少时间

已有同一窗口逐 rank 数据时，运行 `python -X utf8 scripts/prefill.py check.json --target 30000`。单条记录与 run 包装二选一。配对时传 base 和一个候选字段（candidate 或旧格式 local），两字段并存、候选为空或混入单条记录都会报错。结果的 candidate_source 标明实际来源。目标取本次约定。若源文件有 per_step_ms，步数要与矩阵一致。脚本针对未取整的本地记录，原 step_ms 或 throughput 与复算值相对偏差超过万分之一时提示检查窗口。只有取整汇总的外部数据按原有效位数解释。最小输入如下。

```json
{"rows":16384,"rank_gaps_ms":[[500,600],[610,490]]}
```

这里 rows 是每张物理卡每步的非缓存 token 数。固定工作量且共用窗口时，先算每个 rank 的平均间隔，再取最慢的 550 ms。每步换一张最慢卡得到 605 ms，属于另一统计量。rank 编号是数组下标。目标预算为 1000 × rows / target。--save-ms 代入假定的整步净节省量。核对原始计时方式、工作量和窗口后再解释差值。每卡工作量不一致时按总工作量与共同墙钟算。

## 从计数复算

在技能目录运行 `python -X utf8 scripts/metrics.py windows.json`。接受单窗口对象、对象数组或含 whole_acceptance 与 main_table 的本地 AIS FULL_REPORT.json。示例输入如下。

```json
{"window":"whole","elapsed_s":2,"physical_npus":4,"input_tokens":320000,"cached_tokens":80000,"output_tokens":50,"verify_calls":10,"accepted_drafts":39,"actual_proposals":48,"gamma":5,"verify_width":6,"failures":0}
```

得到非缓存输入 30000 token/s/NPU，输出 25 token/s，输出口径 AL 代理 5，严格 AR 81.25%。actual_proposals 只填实测生成的候选总数，accepted_drafts 取同一阶段同一范围计数。缺失可省略。若输出量与 accepted_drafts 加 verify_calls 不等，先核对首 token、bonus 和截断范围，两者没有普遍相等的保证。旧 AIS 的原表保存在 reported，复算值单列。接受计数覆盖不完整时查 acceptance_coverage，其他有效结果仍可引用。脚本不会从列名猜测计数来源。

纯 Prefill 取该窗口实际处理的输入减实测命中，除以共同墙钟秒数与参与的物理 NPU 数。例中 30000 是算例，实际门槛取当前任务目标。只有目标缓存率时报告总输入及缺口。对比多个长度逐点判断，保留失败数、实际前缀复用与正确性依据。吞吐聚合时，同期多 rank 共用墙钟，连续不重叠的窗口才累加时间。

批量复算时保留原顺序。异常窗口返回 `status=INVALID`、从零开始的 index 和错误原因，退出码 1。先保留其他窗口的有效结果，只排查坏行。退出码 2 表示整个输入无法处理。字段缺测仍为 `NOT_OBSERVED`，与无效窗口及实测零值分开。

## 核验指标来源

对影响结论的每个指标，明确：字段或源码位置 → 对应事件/计数 → 时钟、单位与分母 → 样本与窗口 → 能支持的结论。计时细节、批量返回和跨节点问题按需读 [计量契约](references/measurement-contracts.md)。

- TTFT、TPOT、ITL、E2E 的名称不能代替事件定义。客户端观察与服务端内部耗时分别命名；非流式响应结束不自动成为首 token 时刻。
- 缺失字段、无效回退和未验证来源记为 `NOT_OBSERVED`，不填零、不用其他阶段代替。仍有效的 E2E 或计数可以单独报告。
- 吞吐保留实际测量窗口、输出 token 数和失败情况；whole、稳态、成功请求子集分别标明。不同窗口的计数不拼成一行。
- DSpark 相关主表保留 AL、实测严格 draft 接受率、gamma、verify width 及可得的 actual accepted/proposed/verify 计数。核对 bonus、截断与 native/whole 范围；`(AL-1)/gamma` 只能作有假设的代理值。区分裁剪前 AL 和输出代理，结合端到端延迟、吞吐和 draft/verify 成本判断收益。
- 微基准、device 局部区间和整模型端到端结果分层报告；高 AL、算子变快或设备忙碌比例都不能独立证明服务提速。

异常的字段关系应触发来源核查，不能仅凭关系直接判错。例如单输出 token 的 TTFT 接近 E2E 可能合理；多 token 非流式结果全部 TTFT=E2E、TPOT=0 则需检查回退路径。

涉及多 worker、多 run 的均值、分位数或直方图合并时，按需读 [分布汇总](references/distribution-aggregation.md)，核对观察单位、桶与总体；平均分组 p99 不能还原全体 p99。

## 区分实验与编排结果

判断正式负载是否真的运行、原进程是否结束及原产物是否完整。预检退出不是性能回退；推理成功但解析失败先修复原数据的后处理。状态未知时跟进原 owner，不启动第二负载；有效热态不因采集错误自动回滚。

不对暂停实验自行恢复，也不以“验证报告”为理由新增模型加载。需要补证时先说清它能改变哪个判断，优先最小、低成本且已授权的验证。

涉及远程超时、重复提交或重试时，按需读 [执行状态与重试语义](references/remote-retry-semantics.md)；请求 ID 本身不能证明后端幂等。

用户要离线验证或修复已有 runner 的异常恢复时，按需读 [离线故障回放](references/offline-fault-replay.md)；替换执行边界以检查实际控制逻辑，不把模拟结果当作当前远程状态。

## 交接实验决策

只核验已有结果时，给出可比窗口、有效指标、计量缺口和证据位置即可。需要决定保留、撤回或追加实验时，将这些结果和已知成本交给 `experiment-loop`，避免重新读取整轮数据。单独审查报告中的收益估算、比较次序或发布归因时，分别参考[收益上界](references/optimization-decisions.md)、[实验设计](references/experiment-design.md)或[分组验证](references/canary-evaluation.md)。

## 当结论会影响候选去留

沿原始记录独立算一次决定方向的量，再与汇总对照。若方向相反，定位首个不同的请求、步数、时间边界或分母，分别报告两套算法的数值。修计量代码时同时覆盖缺字段、真实零和正常值。

## 输出

先给具体判断：哪些结论成立、哪些需要撤回或缩小。附支持主结论的原始来源、同口径指标与限制；保留可用结果，不让一个计量缺陷抹掉独立成立的证据。修正派生摘要时保留原始记录及旧结论被修正的原因。

## 方法来源

[Brendan Gregg Active Benchmarking](https://www.brendangregg.com/activebenchmarking.html) 强调确认测量目标与限制因素；[USE Method](https://www.brendangregg.com/usemethod.html) 提供资源利用、饱和与错误的调查视角。按当前疑点选用，不默认长时间运行或全量采集。

---
name: experiment-loop
description: 决定性能候选去留、收益上限和下一轮最小对照。适用于多轮优化、成本取舍与跨会话复盘。
---

# 让每轮实验解决一个问题

从项目当前状态、已有基线和上一次结果开始。直接找最可能改变决定的未知量。单次试验沿用已有入口和记录方式。若证据已经足够，交付判断及重开条件。

已有计量核验时复用其窗口、运行身份、可比条件、有效指标与缺口。只在条件变化、来源不清或异常足以改变取舍时补查对应证据。计时事件、计数分母或样本范围有争议时才用 `inference-benchmark-validation` 查该疑点。只问既有数据能否支撑结论时，无需另做实验设计。

## 决定下一步

1. 写清一个可推翻的预测。例如减少 Host 下发空档应让同负载下的 step 墙钟下降。如果原来可消除的独占空档仅 0.3 ms，单靠它无法解释 2 ms 收益。
2. 选对照。保留运行身份、有效配置、负载、统计窗口和正确性条件。只改请求参数就复用热态。换服务配置时，在加载前沿实际入口核对最后生效值与目标，计入切换和恢复时间。
3. 按预计收益和代价选最小验证。差距接近噪声且结果会改变取舍时，再考虑配对或交错顺序。若存在跨轮缓存或编译残留，先处理顺序效应。[Google Benchmark 的交错重复](https://google.github.io/benchmark/user_guide.html#benchmark_enable_random_interleaving)适合可交换的小实验。
4. 记下改动、预测、实际结果、成本、结论和再次尝试的条件。性能负例留存，解析失败从原产物恢复，预检失败说明负载未执行。远端状态未知时跟进原进程。只有已授权的范围进入执行。

已有配对记录直接用 `python -X utf8 scripts/paired.py pairs.json --direction lower`。返回绝对改善、胜负与顺序差异。先复用已有同口径样本，确定性差异直接给出事实和代价。重复观测按独立单位分组，[统计方法](references/statistics.md)有可运行示例。

## 局部变快，整步能省多少

固定工作量，已知串行阶段或两条同时开始、一起汇合的分支时，从技能目录算一次上限。

```powershell
python -X utf8 scripts/budget.py --step 50 --base 10 --candidate 8 --parallel 9 --overhead 0.2 --target-pct 4
```

所有时间单位为 ms。串行用 --serial 代替 --parallel 9。新整步 = 原整步 − max(原分支, 另一分支) + max(新分支, 另一分支) + 新增串行成本。示例为 49.2 ms。target-pct 是固定工作量的吞吐提升百分数，max_candidate_ms 为 null 表示即使该分支降至零也够不到目标。分别报告整步耗时变化和吞吐推算，注明假设。分支错峰、资源争用或瓶颈迁移时，先查实际关键路径；未知重叠可给明确标注的串行乐观情景。

若当前成本已经超过可实现的收益，写清哪条观测值得重新打开候选。复盘只查已有证据。预检、解析或采集失败先核实原作业状态和有效产物，保留可复用热态。

## 需要时选用

- 对照与误差看[统计方法](references/statistics.md)，异常结果看[常见陷阱](references/traps.md)，跨轮取舍看[案例](references/worked-examples.md)。
- 新建长期实验库时可参考[记录结构](references/contract.md)、[系列与搜索](references/campaign.md)和 [ledger.py](assets/ledger.py)。资产目录含配套 schema，沿用已有记录时直接在原处更新。
- 明确要求无人值守时查[运行方法](references/unattended.md)。按项目的预算、暂停点和资源归属执行。

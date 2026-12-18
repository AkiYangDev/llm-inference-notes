# 筛选满足时延要求的配置

让 AISBench 的吞吐排名带上约束。先核对负载和正确性，再找满足时延目标的配置。

## 什么时候用

**准备材料**　候选参数、实际生效配置和 AISBench 配套 CSV、JSON。

**预期结果**　候选排名、排除原因和仍缺少的观测值。

## 一个例子

假设要求首 token 延迟 P99 不超过 2 秒。吞吐最高的配置测得 2.3 秒，另一组缺少 P99。这两组分别记为超限和缺数据，保留不同原因。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `ascend-serving-auto-benchmark` 目录，换成自己的输入或文件。

```text
$ascend-serving-auto-benchmark 按相同输入输出长度和并发比较这些 AISBench 报告。列出延迟约束、失败项和配置差异，只给满足约束的候选排名。
```

## 来源与实现

参考 BBuf 的服务调优思路，重写了 AISBench 报告解析、搜索计划与约束筛选。脚本本身不启动压测。 [查看上游资料](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/a27c911b3cc855a900bd293f81b3cc86bd66eea8/skills/llm-serving-auto-benchmark/SKILL.md)

[技能规则](SKILL.md) · [bench.py](scripts/bench.py)

## 在技能目录运行

使用 Python 3.10 或更新版本，第一条命令预览示例计划。第二条读取结果目录。将 references/plan.json 复制为 plan.json，填入实际配置、结果路径和验收记录后，再运行第三条。

```sh
python -X utf8 scripts/bench.py plan references/plan.json
python -X utf8 scripts/bench.py report performances/model/normal
python -X utf8 scripts/bench.py rank plan.json
```

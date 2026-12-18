# 拆解算子热点与通信重叠

先找耗时集中的算子族，再看通信有多少与计算重合，哪些相邻算子值得继续检查。

## 什么时候用

**准备材料**　Ascend Profiler CSV 或 SQLite、设备和阶段窗口。

**预期结果**　热点表、计算与通信区间、同流相邻候选。

## 一个例子

假设通信跨度 6 ms，其中 4 ms 与计算重合。余下 2 ms 只说明没有被已识别的计算覆盖，通信可能还在等待，不能直接把它写成可节省的时间。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `ascend-llm-profiler-analysis` 目录，换成自己的输入或文件。

```text
$ascend-llm-profiler-analysis 用指定窗口统计每张卡的算子热点和通算重叠，挑出同流相邻的融合候选，列出还要核对的数据依赖和布局。
```

## 来源与实现

参考 BBuf 的热点分析流程，重写了 CANN 事件读取、区间统计和相邻算子筛选。 [查看上游资料](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/a27c911b3cc855a900bd293f81b3cc86bd66eea8/skills/llm-torch-profiler-analysis/SKILL.md)

[技能规则](SKILL.md) · [profile.py](scripts/profile.py) · [trace_io.py](scripts/trace_io.py)

## 在技能目录运行

使用 Python 3.10 或更新版本，以下命令中的文件名和筛选参数请按实际采集替换。

```sh
python -X utf8 scripts/profile.py kernel_details.csv --device 0 --stage decode --top 15 --max-gap-us 3
python -X utf8 scripts/profile.py ascend_pytorch_profiler_0.db --stage prefill
```

---
name: ascend-llm-pipeline-analysis
description: 用昇腾 kernel_details.csv 或 CANN SQLite 按已核实的锚点拆分 forward、层与 Perfetto 时间段，定位慢层和跨层任务。
---

# 昇腾层级时间线

在本技能目录执行。锚点正则匹配算子 Type 或 Name。先查单设备流分布，用真实模型路径验证锚点每层出现的次数和首层位置。

~~~sh
python -X utf8 scripts/layers.py kernel_details.csv --device 0 --anchor "^RmsNorm$" --stream 24 --stage decode
python -X utf8 scripts/layers.py ascend_pytorch_profiler_0.db --anchor "MyLayerStart" --stride 1 --layers-per-pass 40
~~~

- 同一采集文件。--stage 仅标注阶段，--window-us START END 用原始时钟截取窗口。多条流命中同一锚点时按源代码选择 --stream。--skip 跳过开头若干次命中，--stride 取每第 N 次命中。
- 默认仅报告相邻锚点之间的片段。--layers-per-pass 仅在确认每层一个选定锚点、且首锚点是第 0 层时使用。若某层缺少锚点、层类型交替或还有 draft/verify，分阶段核对，避免错位。complete 只按片段数判断。
- 保留前后未分配区间，末段仅用明确的 --end-ns 补齐。start_ns/end_ns 是原始整数纳秒，按 [start,end) 切分，跨界任务按交集计时。用相对时间定位 Perfetto 时减去正确的 trace 起点。通信跨度、跨层预取和并行分支可能跨锚点，时间归属不能证明源码归属。

设计参考 [BBuf / llm-pipeline-analysis](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/a27c911b3cc855a900bd293f81b3cc86bd66eea8/skills/llm-pipeline-analysis/SKILL.md)。此实现面向昇腾，使用 Python 3.10+ 标准库。

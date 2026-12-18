# 定位变慢的模型层

选择经过代码确认的重复事件作为分界，把一次 forward 切成可比较的时间段。

## 什么时候用

**准备材料**　原始时间线、锚点名称、流号和每层出现次数。

**预期结果**　分段耗时、跨界事件和未能归属的区间。

## 一个例子

一个 Transformer 层里可能出现两次 RMSNorm。若把每次命中都当成层起点，层数就会翻倍。先对照代码确认调用位置，再选择步长和起始点。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `ascend-llm-pipeline-analysis` 目录，换成自己的输入或文件。

```text
$ascend-llm-pipeline-analysis 检查这个锚点在每层出现几次，确认第一个完整层的位置。按层列出耗时和跨界任务，保留无法归属的首尾片段。
```

## 来源与实现

参考 BBuf 的分层思路，重写了昇腾多流锚点选择、纳秒边界切分和跨层计时。 [查看上游资料](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/a27c911b3cc855a900bd293f81b3cc86bd66eea8/skills/llm-pipeline-analysis/SKILL.md)

[技能规则](SKILL.md) · [layers.py](scripts/layers.py) · [trace_io.py](scripts/trace_io.py)

## 在技能目录运行

使用 Python 3.10 或更新版本，以下命令中的文件名和筛选参数请按实际采集替换。

```sh
python -X utf8 scripts/layers.py kernel_details.csv --device 0 --anchor "^RmsNorm$" --stream 24 --stage decode
python -X utf8 scripts/layers.py ascend_pytorch_profiler_0.db --anchor "MyLayerStart" --stride 1 --layers-per-pass 40
```

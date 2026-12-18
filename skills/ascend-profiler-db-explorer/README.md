# 追踪 CANN 数据库里的任务

从 PyTorch 算子追到设备任务。先核对真实表结构，再检查一次关联有没有把同一段耗时算多次。

## 什么时候用

**准备材料**　已采集的 SQLite、目标任务名和关联键。

**预期结果**　实际字段、匹配行数分布和可复用的查询路径。

## 一个例子

一条 30 微秒的设备任务如果关联出三行，直接对结果求和会得到 90 微秒。先按物理任务确定计量单位，再决定应在哪里聚合。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `ascend-profiler-db-explorer` 目录，换成自己的输入或文件。

```text
$ascend-profiler-db-explorer 只读检查这个 Profiler 数据库。列出目标表的列和关联键，统计左表每行匹配了几次，找出可能让耗时重复累计的关联。
```

## 来源与实现

沿用 Ascend/msagent 的表结构分析方法，增加只读检查与逐行关联计数。公开版聚焦这两项检查。 [查看上游资料](https://gitcode.com/Ascend/msagent/tree/a6731534ed72657cf864e9b6f3060cc59d139c32/skills/profiler/ascend-profiler-db-explorer)

[技能规则](SKILL.md) · [inspect_db.py](scripts/inspect_db.py)

在技能目录执行 `python -X utf8 scripts/inspect_db.py profile.db` 即可只读列出实际结构。

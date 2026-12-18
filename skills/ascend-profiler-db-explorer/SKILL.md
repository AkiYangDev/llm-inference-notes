---
name: ascend-profiler-db-explorer
description: 只读检查昇腾 Profiler SQLite 的表、列及关联基数，排查跨层任务关联中的漏算和重复计数。
---

# 在连接表之前确认计量单位

核实数据库来自哪个主机、设备和采集窗口。对照调用者要统计的对象，区分框架调用、运行时操作、设备任务和通信区间。

在技能目录运行以下命令。第二条命令中的表名与键仅作示意，请用第一条实际返回的名称替换。相同列名的复合键以逗号分隔。

```sh
python -X utf8 scripts/inspect_db.py profile.db
python -X utf8 scripts/inspect_db.py profile.db --join TASK COMPUTE_TASK_INFO globalTaskId
```

脚本以只读模式打开现有文件。关联检查会遍历左表，大库先评估查询代价。先看未匹配行和一对多的行，确认键的作用域是否还需要设备、进程或流。关联键中有空值时单独检查。

一条任务关联多个标签可能完全合理。按任务计算耗时时先固定任务身份，再汇总每个任务一次。需要时间线覆盖时，同一设备上并发的事件按区间并集计算。最后给出可重现的查询、关联前后行数、时间单位和未覆盖范围。

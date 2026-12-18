---
name: ascend-llm-profiler-analysis
description: 对昇腾 kernel_details.csv 或 CANN Profiler SQLite 的设备事件生成热点、计算通信重叠和同流融合候选表，按卡分组。
---

# 昇腾算子融合与重叠

在本技能目录执行。先选定同一采集、同一阶段与请求窗口。每个文件独立运行。

~~~sh
python -X utf8 scripts/profile.py kernel_details.csv --device 0 --stage decode --top 15 --max-gap-us 3
python -X utf8 scripts/profile.py ascend_pytorch_profiler_0.db --stage prefill
~~~

- 可加 --window-us START END，使用原始微秒左闭右开窗口。--stage 是调用者标签，不能替代筛选。各组保留 host、rank 和 device，缺失标识为短横线，分主机和 rank 采集的文件不要预先拼接。
- CSV 读取 Type 或 Name、Device_id、Start Time(us)、Duration(us)，相邻模式还需要 Stream ID。SQLite 只读关联 TASK、COMPUTE_TASK_INFO 和 STRING_IDS，按 TASK 物理行计数。COMMUNICATION_OP 如有提供通信跨度，跨度可能包含等待。缺少任务级 HCCL 数据时，不能据此推断通信引擎忙时。
- 比较 sum_us 与 union_us，后者消除同时执行的重叠。comm_without_compute_us 只表示未与识别到的计算重合的通信跨度。检查 HCCL 名称、MC² 混合任务和未覆盖流。没有独立事件的组为 NOT_OBSERVED。
- candidate_pairs 仅按同流相邻时间和算子族筛选。沿 example 的时间戳回查生产者消费者、shape、dtype、布局、量化 scale 和同步依赖，排除同名不同路径后再做端到端对照。通信与融合候选均不直接折算为加速。

设计参考 [BBuf / llm-torch-profiler-analysis](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/a27c911b3cc855a900bd293f81b3cc86bd66eea8/skills/llm-torch-profiler-analysis/SKILL.md)。此实现面向昇腾，使用 Python 3.10+ 标准库。

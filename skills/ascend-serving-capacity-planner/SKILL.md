---
name: ascend-serving-capacity-planner
description: 按 rank 拆解 SGLang 昇腾启动日志的权重、内存池、NPU Graph 和调度上限，读取 npu-smi info 的 HBM，估算请求容量。
---

# 昇腾 SGLang 容量

在本技能目录执行。一个输入对应一次启动、单主机。优先从有效配置核对 page size，长度是输入加预留输出。

~~~sh
python -X utf8 scripts/capacity.py server.log --lengths 8192 32768 131073 --page-size 128
python -X utf8 scripts/capacity.py server.log --smi npu-smi.txt
~~~

- 读取英文 Load weight end、Memory pool end、Capture ... graph end、DSV4 memory calculation 和 max_total_num_tokens 等日志。保留原始行号和分次分配，按 TP、DP、EP、PID 等前缀分组。GB 按 SGLang 常见的 GiB 日志约定处理，核对本机版本。多次加载、重捕获和共享内存时各次增量之和不能当成最终常驻量。
- sizing_only 只列池规划，使用最终 scheduler 限制。upper_bound 是无前缀共享、每请求按页取整后的整段 token 槽位估计，再按 context_len 和 max_running_requests 限制。默认 page-size 为 1，未知时只给理想上界。缺失 rank 不复制其他卡上限。多副本各算，TP 不累加，另查 SWA、投机槽位、碎片和调度保留。
- 可选 --smi 读单次 npu-smi info 的 HBM-Usage(MB) 表，按板卡号与 chip 输出原始 MB。核对可见设备映射及采样时间再与 rank 对齐，整卡占用还可能包括其他进程。

设计参考 [BBuf / llm-serving-capacity-planner](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/a27c911b3cc855a900bd293f81b3cc86bd66eea8/skills/llm-serving-capacity-planner/SKILL.md)。此实现面向昇腾，使用 Python 3.10+ 标准库。

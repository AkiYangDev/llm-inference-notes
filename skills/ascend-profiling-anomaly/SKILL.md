---
name: ascend-profiling-anomaly
description: 排查已有 Ascend 时间线中的设备空档、慢 rank、通信等待和 Host 下发，用相邻任务与窗口解释慢在哪里。
---

# 从时间线定位瓶颈

先回答哪个时间窗慢、差多少、下一步能改变哪个判断。定位一个 gap 时给相邻任务、stream、跨度与最可能的解释。只有需要看整网结构时才展开层级报告。

## 先量时间，再解释原因

有 kernel_details.csv 时，在技能目录运行标准库工具。按主机和设备分组，合并同卡跨流重叠，返回最长内部空档和两侧任务。window_fraction 是空档占窗口的比例，空档内的 uncovered_fraction 是其占全部未覆盖时间的比例。

```bash
python -X utf8 scripts/gaps.py kernel_details.csv --top 5
```

指定 step 用 `--window-us START END`，传原始时钟的微秒绝对值。默认窗口从首任务起到末任务结束。每次处理一个采集会话。多机合表要有主机标识，自动识别 host、Host Name、host_id、host_ip、node 等列，也可传 `--host-column machine` 指定唯一标识。此时读取 `hosts[主机].devices[设备号]`，重叠和空档也逐主机计算。仅有设备号时只能按单机处理，结果在 `devices`。已知多机却缺主机列时按原主机分文件，无法还原就注明缺口。跨机比较先核对时钟。

脚本解析 Device_id、Start Time(us)、Duration(us)，或 device_id、start_us、duration_us，按整数纳秒处理。
- 没有可用设备事件时标记 `NOT_OBSERVED`。核对采集范围、设备、时钟、数据丢失及过滤条件。只有汇总时长时可排热点，无法恢复时间线。
- 有事件时，uncovered 是所选事件没覆盖的时间。核实通信流、拷贝流和捕获边界后才能解释为空闲。首尾截断单列。Perfetto 原生 trace 可查 [丢包统计](https://perfetto.dev/docs/concepts/buffers)，其他格式用各自的采集记录。
- 计算与通信各自按并集计时，重叠 = 计算并集 + 通信并集 − 两者合并后的并集。例，计算 8 ms、通信 5 ms、合并后 10 ms，重叠 3 ms，通信独占 2 ms。判断能省多少要追到最后一个依赖它的消费者。高等待、短执行的任务先看它在等谁。
- 跨 rank 先比较同一轮到达时间和局部耗时。时钟未对齐时使用各 rank 内相对锚点。区分晚到的生产者与长时间等待的消费者。

## 两组事件重叠多少

例如 `python -X utf8 scripts/gaps.py kernel_details.csv --compare "Accelerator Core" "^AI_VECTOR_CORE$" "^AI_CORE$" --top 3`。给一列和两个互斥的正则表达式，按每个设备、同一窗口分别合并。comparison 返回 A、B 各自并集、独占、交集以及以各组为分母的两种比例。没有匹配的一组标缺测。顶层仍为全部事件的覆盖。

查通信隐藏量时，先核对实际名称或类型列和参与流。混合 kernel 的单行时长不能拆成两条重叠区间。未覆盖量含首尾，edge_gap_us 和 internal_gap_us 分列。

## 按问题展开

- 查字段、step 或热点归因用[原始数据](references/kernel_data_guide.md)、[异常规则](references/rulebook.md)。按 step 计算可复用 [Python 函数](scripts/reference_host_gap_branch.py)，先减去共同时间原点再转浮点。缺测 step 在组统计中单列 excluded_steps。
- 关联请求用[请求与批次](references/request-correlation.md)，判断访存上界用[Roofline](references/roofline-bounds.md)，专家倾斜用[路由负载](references/moe-load-evidence.md)。
- 需要多步周期、结构拆解或完整报告时，选读[分析方法](references/analysis.md)、[架构映射](references/architecture.md)、[报告样例](references/architecture_report_template.md)。[完整 JSON 格式](references/schema.json)适用于证据齐全的结构化交付，缺测组单列。阈值只用于筛选。只有新采集能区分候选时才提出具体缺口。

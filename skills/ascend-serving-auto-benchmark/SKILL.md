---
name: ascend-serving-auto-benchmark
description: 为昇腾 SGLang 生成受限的参数搜索计划，解析原生 AISBench 成对 CSV 和 JSON，按同负载、正确性与 SLA 筛选候选，保留失败。
---

# 昇腾 AISBench 调优

在本技能目录执行。样例 [plan.json](references/plan.json) 是格式示例，复制到项目并用真实环境、参数和证据替换。命令面向目标 Linux 机，脚本自身只读取文件、输出计划和结果。

~~~sh
python -X utf8 scripts/bench.py plan references/plan.json
python -X utf8 scripts/bench.py report performances/model/normal
python -X utf8 scripts/bench.py rank plan.json
~~~

1. server_argv 保存固定启动参数，baseline 写每个候选开关的初值，布尔 false 省略开关。search_space 按组合展开、去重并由 limit 限制，基线优先。核实当前版本 --help 和 torch_npu、CANN、算子包。aisbench_argv 指向本次实际 AISBench 配置，检查 endpoint、数据集、预热、请求速率和长度。不要运行未核实的样例。
2. 如需实际执行，在本次授权范围内先确认设备空闲、已有服务及复用条件，逐项运行计划中的 server，等就绪并核对有效配置后执行 benchmark，记录原始目录和服务日志。不可将其他用户流量算入结果。已有有效热态可直接复用。失败项写实际 status，保留预检与正式运行的区别。
3. report 自动配对同名 .csv 与 .json 的 total 阶段。输出原生统计窗口，列出均值、P95、P99、样本数、失败与吞吐。可传 --telemetry spec.json，或在 runs 项内写 telemetry。仅同轮同窗口写 window 为 same_run，另填可验证的 accepted、proposed、committed、verify_rounds、gamma、verify_width、al、draft_ms、verify_ms、uncached_input_tokens。committed 含 bonus，verify_rounds 按请求逐轮计。缺测留空或省略。严格接受率只用实际 accepted / proposed。不要使用历史服务均值或目标命中率补齐计数。
4. rank 对固定输入和输出长度做横向筛选。runs.result 相对计划文件，observed 按实际配置和工作负载填，effective_flags 从日志回读，correctness 需要独立验收。示例中各字段是声明，脚本不能证明现场配置为真。用 contract 增补版本、精度、并行切分、缓存实况与样本指纹等不变量，候选变动留在 flags。额外对照请求级数据。工具将 Max Concurrency 视为实测峰值且不应超过固定并发上限。对 aggregate throughput 以原始 token 总数及总窗口校验，允许 0.1% 相对误差或 0.001 token/s 绝对误差。若版本采用不同分母，先核对统计定义。ITL 按 token 间隔采样，不用请求总数校验。运行失败、长度不齐或 SLA 缺失均保留原因。best_observed 只是可比样本中的最大值，不能证明显著改进。

设计参考 [BBuf / llm-serving-auto-benchmark](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/a27c911b3cc855a900bd293f81b3cc86bd66eea8/skills/llm-serving-auto-benchmark/SKILL.md)。此实现面向昇腾，使用 Python 3.10+ 标准库。

# Ascend Profiling Anomaly

面向已有 Ascend NPU Profiling 数据（`kernel_details.csv`、`trace_view.json`、`op_summary`）的时间线分析方法：先用设备区间并集算清真实的空隙和重叠，再结合源码与配置做归因，避免把假热点或不可回收空隙当成优化空间。

[核心规则](SKILL.md) · [数据格式与分层指南](references/kernel_data_guide.md) · [异常判定规则书](references/rulebook.md) · [请求与批次关联](references/request-correlation.md) · [Roofline 边界](references/roofline-bounds.md) · [MoE 负载证据](references/moe-load-evidence.md)

## 核心设计：先分清“区间事实”与“归因假设”

直接拿算子耗时排行榜或肉眼看 trace 往往容易踩坑：

- 多流并行下，把所有 kernel 的 `duration` 直接相加会高估耗时；反过来，只看 `duration + wait` 又容易把高等待的同步点误判为算子热点（wait-anchor 假热点）。
- trace 里出现 19% 的空白区间，不代表优化掉它们就能拿到 19% 的端到端加速，因为跨 Rank 依赖、Host 下发边界和采样窗口都会限制真正可回收的时间。

这个 Skill 围绕 `Step → Structure（层）→ Block / Side → Op` 四层视图同时维护 `wall_ms`、`busy_union_ms`、`kernel_sum_ms` 和 `total_cost_ms` 四套口径，把“设备确实存在空泡”这一硬事实和“为什么出现空泡”这一软归因严格分开。

## 怎样使用

将 `skills/ascend-profiling-anomaly/` 加载到 Agent 后，直接指向你已采集好的 profiling 目录即可：

```text
使用 ascend-profiling-anomaly 分析当前目录下的 kernel_details.csv 和 trace_view.json：
先算每个 Step 的 device busy union 和空泡占比，排查是否存在 wait-anchor 假热点或
AICPU 回退算子，再判断哪些空隙真正可回收。
```

目录中附带了可直接参考的区间合并与空泡计算脚本 [reference_host_gap_branch.py](scripts/reference_host_gap_branch.py)、输出结构定义 [schema.json](references/schema.json) 和模型架构分析报告模板 [architecture_report_template.md](references/architecture_report_template.md)。

## 相关博客文章

- [NPU 时间线里有 19% 空隙，为什么不能直接得到 19% 加速？](../../docs/performance/npu-timeline-gaps-and-recoverable-speedup.md)
- [DeepSeek-V4 投机解码在 Ascend 910C 上的 Profiling 对照](../../docs/performance/deepseek-v4-speculative-decoding-ascend-profiling.md)
- [Ascend 关键路径拆解：Graph、Multi-Stream 与通信重叠](../../docs/performance/deepseek-v4-speculative-ascend-performance-critical-path-analysis.md)

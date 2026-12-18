# 找出时间线上的空档

算子变快了，整步却更慢。把同一设备不同流上的任务合并，找出真正没有事件覆盖的区间。

## 什么时候用

**准备材料**　同一阶段的 kernel_details.csv、设备号和时间窗口。

**预期结果**　最长空档、两侧相邻任务及可验证的原因。

## 一个例子

示例中，流 A 在 0 到 6 微秒执行，流 B 在 4 到 9 微秒执行。两者相加是 11 微秒，实际只覆盖 9 微秒。若采集缺少通信流，剩余时间也不能直接归给 Host。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `ascend-profiling-anomaly` 目录，换成自己的输入或文件。

```text
$ascend-profiling-anomaly 按主机和设备合并这段 Decode 时间线，找出最长的三个空档和两侧任务。分开写能直接观察到的事实与需要补查的证据。
```

## 来源与实现

在 Ascend 的分析流程上增加了跨流区间合并、窗口裁剪和两组任务的重叠分析。 [查看上游资料](https://github.com/Ascend/agent-skills/tree/155ac37bd169ddb89479af528297cfb2237400aa/skills/ascend-profiling-anomaly)

[技能规则](SKILL.md) · [上游许可](UPSTREAM-LICENSE.txt) · [gaps.py](scripts/gaps.py)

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

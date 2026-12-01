# 请求、batch 与设备区间的关联

当问题需要解释某个请求的延迟如何对应 batch/step 或设备活动时读取。先使用已有标记、日志和 trace，不默认重新采集或部署完整 tracing 系统。

## 建立身份关系

从可得的 run、request、batch/step、rank、stream、任务关联 ID 与 capture 窗口建立映射。记录每个关联来自哪个字段或源码；缺失映射时说明只能分析批次/设备区间，不能靠时间接近补出请求归属。

动态合批中，一个 batch 可包含多个请求，一个请求也可跨多个 step。用明确的关联表或 links 表达这些关系，不强制单一父子树。rank、物理设备与跨节点角色分别核对，不能只因 ID 数字相同就视为同一对象。

## 关联不等于耗时归属

共享 kernel 的完整耗时不能逐请求重复计入后再相加。没有成本分配方法时报告“这些请求共享该批次区间”，不编造每请求独占 kernel 时间。嵌套 span、重叠通信和跨 rank 活动也不能直接求和作关键路径。

保留每份日志与 trace 的时钟域、单位和窗口。跨主机单调时钟不能直接相减；身份关联可以成立而精确时差仍不可得。trace links 表达关联意图，不单独证明代码依赖、同步完成或根因。

输出先说明可可靠映射的范围，再给相关区间与对延迟解释的限制。缺关联字段时，仅在该缺口会改变判断且任务已授权时建议最小补采；不要为完善图而制造组件、排队事件或网络边。

方法参考 [OpenTelemetry spans and links](https://opentelemetry.io/docs/concepts/signals/traces/#span-links)。可先复用现有 ID 和日志，不要求安装 OpenTelemetry SDK 或 collector。

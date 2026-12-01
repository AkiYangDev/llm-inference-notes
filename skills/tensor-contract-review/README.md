# Tensor Contract Review

沿着一条有实际入口的张量路径，从调用者走到 Wrapper、分配器、Host/Device 搬运与 Kernel，系统审查布局、语义单位、容量边界、别名覆盖、异步生命周期与计算图捕获契约。

[核心规则](SKILL.md) · [运算有效域与选择契约](references/padding-and-selection.md) · [Ascend 契约审查案例](references/ascend-review.md)

## 重点抓哪六类契约失配

很多隐蔽的推理 Bug 和显存泄漏，单看每一层函数都“合情合理”，拼到一起却因为隐式假设不一致而踩坑：

| 契约维度 | 典型失配场景 |
|---|---|
| 布局与类型 | 只看 `shape` 相同，忽略 `stride`、`storage_offset`、非连续 view 或 FRACTAL_NZ 特殊排布 |
| 语义单位 | `byte` 与 `element`、`page` 与 `token`、逻辑专家索引与物理槽位在算术换算中混用 |
| 容量与有效范围 | 尾块、零长度或打包量化切片的读写上限超出底层真实分配字节 |
| 修改与别名 | 原位写回覆盖了上游仍在依赖的 view，或共享缓冲跨层踩踏 |
| 所有权与异步使用 | 底层大存储被小 view 意外钉住导致显存不释放，或跨 Stream 提前复用缓冲区 |
| 缓存与 Graph | 计算图捕获后静态地址被重新赋值破坏，或缓存 Key 漏掉决定结果的参数 |

这个 Skill 要求对每个疑点做双向反证（向上查上游约束、向下查消费者实际读法），并用最小可区分输入（如非恒定数据、尾块、strided view、A→B→A 序列）验证，而不是泛泛扫描全库。

## 怎样使用

将 `skills/tensor-contract-review/` 加载到 Agent 后，用于内核集成排障或涉及内存/布局/Graph 的 PR 评审：

```text
使用 tensor-contract-review 审查这段 EPLB 权重搬运与原位写回改动：
核对字节跨度、NZ/打包 ND 边界、跨 Stream 缓冲区生命周期以及 Graph 重放地址是否安全。
```

## 相关博客文章

- [保留物理字节搬运：Ascend EPLB 物理存储迁移](../../docs/performance/ascend-eplb-physical-storage-migration.md)
- [打包 ND 为什么必须按字节检查边界](../../docs/performance/eplb-packed-nd-byte-boundaries.md)
- [计算图怎样读取原位更新的权重](../../docs/performance/graph-capture-tensor-storage.md)
- [PR #39120 精读：Logical Payload、Backing Storage 与显存生命周期](../../docs/pr-reviews/sglang-pr-39120-tensor-view-storage-cache.md)

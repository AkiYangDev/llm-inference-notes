# 检查张量布局与访存边界

沿着分配、切片、搬运到 kernel 的路径，追踪 shape、stride、字节单位和真实有效长度。

## 什么时候用

**准备材料**　调用路径、张量元数据、分配与搬运代码。

**预期结果**　第一个约定不一致的位置、触发条件与最小反例。

## 一个例子

两个视图的总字节数相等，每个专家占用的字节数却可能不同。若导出端每个专家占 1,024 字节，搬运端按 256 字节递增，第二个专家的起点就错了。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `tensor-contract-review` 目录，换成自己的输入或文件。

```text
$tensor-contract-review 沿这个 MoE 权重搬运路径核对 dtype、stride、每个专家的字节数和 scale 布局。给出一个能区分新旧实现的合法小输入。
```

## 来源与实现

把 SGLang 评审中反复出现的布局、别名、padding 和 Graph 重放问题整理成一套逐层检查方法。

[技能规则](SKILL.md)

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

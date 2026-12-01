---
name: tensor-contract-review
description: 审查张量在 wrapper、分配器、host/device 和 kernel 之间的接口契约，定位布局、单位、容量、缓存及异步生命周期不一致。用于相关 PR 或集成排障；普通张量概念问答不自动启动审计。
---

# 张量接口契约审查

围绕当前变更或故障，跟踪一条有实际入口的张量路径。目标是说明每段代码依赖什么前提、谁建立这个前提，以及不一致会如何触发；不默认全库扫描或写回注释。

## 确定路径与证据

固定相关源码版本、实际 backend 和本次范围，从调用者走到 wrapper、分配/搬运与 kernel。先复用已有源文件和运行材料；函数名字、类型标注和文档约定不能单独证明本次走到了该路径。

按当前问题选择下列契约，无关项不展开：

| 契约 | 需要核对的内容 |
|---|---|
| 布局与类型 | shape 每轴的语义、stride、storage offset、连续性、dtype、广播、mask 与特殊布局；kernel 如何寻址 |
| 语义单位 | byte/element、page/token、逻辑/物理索引、rank/物理卡等；沿算术与转换追踪来源，不能只看变量名 |
| 容量与有效范围 | 实际分配大小、合法输入范围、有效长度、尾块和零长度；每次读写的最大地址是否落在分配内 |
| 修改与别名 | 哪些输入会被修改、返回值是 view 还是新存储、共享缓冲何时被覆盖；上游是否依赖旧值 |
| 所有权与异步使用 | 谁保留底层存储，最后消费者何时结束，何时可释放或复用；确认当前 stream/event 语义 |
| 缓存与 graph | 缓存的具体产物受哪些输入影响，key 是否足以支持复用；捕获后哪些地址和参数仍有效，重放数据如何更新 |

例如每页字节数通常需结合整页有效布局与元素大小推导，不能把未知语义的 `shape[1]` 直接当作页大小。相同 shape 也不能代替 stride、别名或布局契约。换算公式必须从实际定义推导，不推广某个模型的固定维数。

涉及 padding、mask、归约阈值或 TopK/argmin/argmax 时，按需读 [运算有效域与选择契约](references/padding-and-selection.md)。加载范围安全与后续数学有效域分别检查。

涉及 Ascend host tiling、UB 容量、异步缓冲或 graph 重放时，按需读 [Ascend 契约审查案例](references/ascend-review.md)，选择与当前变更相关的检查和最小反例。

## 对候选做反证检查

对每个疑点向上查：是否已有范围校验、显式布局转换、分配保证、缓存分区或资源持有者？再向下查：被调函数是否真按当前假设消费数据？有效的上游约束可以排除“当前调用必错”的判断，但不自动代表独立公开接口支持所有输入。

区分接口声明、调用者保证与本次实测。源码可以直接支持某些范围矛盾；设备复现、性能和整模型影响仍是不同证据层级。未走到的后端不声称影响当前 DeepSeek 服务，未发现约束时保留具体缺口，不直接宣告全局不存在。

## 验证与交付

优先选择能区分当前候选的最小输入：非恒定数据、合法 strided/view、边界前后、尾块、空输入，或 A→B→A 的状态序列。只选择契约允许的输入；对潜在越界先使用源码范围推导或安全隔离夹具，不在热服务里直接试探。

缓存 key 是否充分取决于缓存产物的依赖，不是参数越多越好。graph 的地址与生命周期要求须核实实际框架/硬件版本，不能把 CUDA 文档当作 Ascend API 支持证明。需要更完整序列时可设计小型状态模型，不默认引入依赖或模型加载。

先交付成立的具体问题，再给位置、触发条件、数据流/单位推导、已有约束和实际验证范围。用户只要评审时不改实现；没有明确问题时如实说明本次覆盖，不制造形式性建议或扩大审计。

## 方法来源

- [Trail of Bits dimensional-analysis](https://github.com/trailofbits/skills/blob/main/plugins/dimensional-analysis/skills/dimensional-analysis/SKILL.md)：单位与缩放追踪。
- [Trail of Bits audit-context-building](https://github.com/trailofbits/skills/blob/main/plugins/audit-context-building/skills/audit-context-building/SKILL.md)：前提、保证与调用关系。
- [PyTorch CUDA Graphs](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)：地址与资源生命周期的参考案例，具体后端需独立核实。

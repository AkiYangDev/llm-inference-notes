# Ascend 契约审查案例

从实际调用者追到 wrapper、分配/搬运、host tiling 与 kernel，核对当前版本、设备和 backend。以下是 2026-11-02 查读已合并修复后提取的检查方法；案例说明历史机制，当前是否仍有同类缺陷需沿本次代码验证。

## 按疑点选择检查

| 疑点 | 关键检查 | 有区分力的验证 |
|---|---|---|
| 容量与访问范围 | 将 kernel 的最大访问偏移与 tensor 的逻辑范围、底层真实分配范围分别核对；固定最大支持长度不等于调用者已分配长度 | 用合法短输入检查范围推导，隔离夹具可在分配内布置保护区域；读后原样写回可能保持数值和哨兵不变，仍需检查读写地址或使用受支持的内存检查 |
| UB 与 tiling | 按补齐后的维度，计入同时存活的输入、输出、FP32 中间量和多缓冲；核对编译器资源报告 | 选择触发 padded width 或分支变化的边界前后，而非只测最大的 shape；资源估算、编译通过与数值通过分别判断 |
| 异步缓冲 | 分清生产完成、消费者开始、最后读取、释放/复用；既检查存储持有者，也检查后续调用是否提前覆盖 | 缓存溢出、跨流消费、连续不同输入等与当前机制相关的序列；持久持有只排除提前释放，不证明并发复用安全 |
| graph 重放 | 地址是否保持有效，以及动态长度、索引、tiling 和数据内容是否在 replay 前更新 | 固定受支持的 graph 路径，改变动态输入后重放；确认实际 replay 命中，Python wrapper 日志可能只覆盖 capture |

选择 stream/event、record_stream 或缓冲持有方案时，以本版本 torch_npu/CANN 的真实语义判断。建立执行顺序和维持存储生命周期是两个需要分别检查的问题。

## 回归证据应覆盖什么

针对已确认缺陷，说明修复前的合法输入会在哪个行为断言失败，并让修复后通过。使用独立参考、非恒定数据与相关副作用检查；按需选择 A→B→A、冷热缓存或 replay 序列，不机械展开全部组合。

记录实际模块/源码身份和路径命中证据。模型运行成功只支持它确实走过的 shape、backend 和分支；未触发缺陷边界的模型兼容性检查不能代替算子回归。观察到差异时，先核对输入、位置、状态和数值基线，再归因；确定采样下的 token 一致性、数值容差和任务质量各按本次契约判断。

## 工具与上游材料

- [msSanitizer 官方指南](https://github.com/Ascend/mssanitizer/blob/master/docs/en/user_guide/mssanitizer_user_guide.md)：按疑点选 memcheck、racecheck、initcheck 或 synccheck。查读版本的 Triton 场景要求 `TRITON_ALWAYS_COMPILE=1`、`PYTORCH_NO_NPU_MEMORY_CACHING=1` 和 `TRITON_ENABLE_SANITIZER=1`；实际使用先核对本机版本和支持限制。禁用内存缓存会改变 allocator 复用条件，内存检查与原配置的生命周期复现分别解释。无告警只支持实际被检查的范围。
- [SGLang write-sglang-test](https://github.com/sgl-project/sglang/blob/main/.agents/skills/write-sglang-test/SKILL.md)：需要补测试时参考当前分支的注册、runner 和 fixture；检查断言验证可观察行为，而非只确认 mock 调用。
- [SGLang kl-consistency-test](https://github.com/sgl-project/sglang/blob/main/.agents/skills/kl-consistency-test/SKILL.md)：数值/缓存疑点可借鉴相同 token 与上下文下的 prefill/decode、cache-hit 对照。sampled-token KL 估计与完整词表 KL 分开说明。
- [SGLang multi-graph-check](https://github.com/sgl-project/sglang/blob/main/.agents/skills/sglang-multi-graph-check/SKILL.md)：借鉴生命周期、数值、覆盖分别核验的方法。查读时工具依赖 CUDA，执行前确认 backend 支持，不直接作为 NPU 检查入口。

## 历史案例

- [sgl-kernel-npu #833](https://github.com/sgl-project/sgl-kernel-npu/pull/833)：L2Norm 的 padded width 与 FP32 中间量、多缓冲共同造成 UB 超限；D=128 的模型兼容性证据和 D=129～512 的缺陷回归分别报告。
- [sgl-kernel-npu #824](https://github.com/sgl-project/sgl-kernel-npu/pull/824)：kernel 使用 `batch * MAX_STEP` 而非实际输出长度，读后原样写回掩盖越界。原始故障报告来自 Ascend 950，PR 中设备回归证据需按其具体记录判断。
- [sgl-kernel-npu #861](https://github.com/sgl-project/sgl-kernel-npu/pull/861)：tiling 缓存溢出分支的临时缓冲生命周期；用于提示检查罕见 fallback 的所有权，不直接推广其持久 slab 方案。

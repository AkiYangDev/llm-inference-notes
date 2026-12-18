# 找到算子的第一个数值错误

从 NaN、全零或局部偏差出发，把首个错误坐标映射回核号、分块和尾块。

## 什么时候用

**准备材料**　参考输出、实际输出、误差阈值及 tiling 参数。

**预期结果**　首错坐标、非有限值分布和下一组判别实验。

## 一个例子

假设长度 128 时通过，129 时最后一个元素出错。再测 127 和 130，观察错误是否总跟着尾块移动，比直接放宽容差更容易区分边界问题。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `ascendc-operator-precision-debug` 目录，换成自己的输入或文件。

```text
$ascendc-operator-precision-debug 对照两份输出，单列 NaN 和 Inf，给出首错坐标。把坐标映射到核与尾块，设计能区分寻址和舍入误差的对照。
```

## 来源与实现

在 Ascend 精度排查方法上增加首错检查、非有限值处理和保留故障条件的样例缩减。 [查看上游资料](https://github.com/Ascend/agent-skills/tree/155ac37bd169ddb89479af528297cfb2237400aa/skills/ascendc-operator-precision-debug)

[技能规则](SKILL.md) · [上游许可](UPSTREAM-LICENSE.txt) · [compare_arrays.py](scripts/compare_arrays.py)

## 五阶段排障脉络

调自定义算子最忌讳一上来就盲改精度或全篇加同步。这个 Skill 把排查过程拆成从低成本到高成本的五个阶段：

1. **误差分析**：先看数据分布（MaxAbsErr、首个错位坐标、周期性条纹、尾块误差、全零或 NaN），按误差特征收敛候选方向。
2. **五层代码审查**：按高频到低频依次核对累积精度与公式、GM 元素/字节偏移与尾 tile 对齐、Host/Kernel Tiling 与多核边界、归约改写源张量等 API 陷阱，以及除零与 `int32` 溢出。
3. **控制变量隔离**：每次只改一个变量，依次用 `blockDim = 1`（多核隔离）、临时同步屏障（时序隔离）、全 1 / 等差 / 随机输入（地址隔离）和缩小 shape 二分（边界隔离）锁定问题域。
4. **插桩定位与修复验证**：在最小复现用例上确认根因，再回归原 shape 与边界用例验证修复。

## 内置典型排障案例

目录里的 `examples/` 收录了五类高频真实坑点，可直接对照查表：

- [FP16 中间计算未升精度](examples/fp16-no-upcast.md)
- [GM 偏移单位混淆（元素 vs 字节）](examples/gm-offset-error.md)
- [多核 Tiling 边界重叠或遗漏](examples/multicore-tiling-overlap.md)
- [尾 Tile 未做 32B 对齐](examples/tail-tile-misalign.md)
- [异步流水线缺少同步依赖](examples/async-sync-missing.md)

## 怎样使用

将 `skills/ascendc-operator-precision-debug/` 加载到 Agent 后，提供算子源码和失败的误差日志即可：

```text
使用 ascendc-operator-precision-debug 排查这个 AscendC 算子的精度失败：
FP32 用例通过但 FP16 尾部元素持续报错，请按五阶段流程先分析误差分布，
再核对 op_host 与 op_kernel 代码并给出最小隔离实验方案。
```

## 相关博客文章

- [换 Batch，为什么同一条 Prompt 的答案会变？](../../docs/performance/same-prompt-different-batch-numerics.md)
- [GSM8K 精度排查：从 200 题失败到全量与逐题对照](../../docs/sglang/gsm8k-accuracy-debugging-from-200-to-full-evaluation.md)
- [为什么 Engram 在 Ascend 950 上用乘法替代左移？](../../docs/performance/engram-e8m0-int64-leftshift-ascend-950.md)

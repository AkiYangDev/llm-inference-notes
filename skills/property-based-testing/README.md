# 用不变量生成回归测试

把批次重排、分块和缓存重放应该保持的性质写成测试，再把失败输入缩到最小。

## 什么时候用

**准备材料**　待测函数、合法输入域、参考实现及容差。

**预期结果**　可检验的性质、生成策略与最小失败样本。

## 一个例子

对互不依赖的请求，交换 batch 中两行，再把输出换回原顺序。若只有第二行出错，就可以进一步缩短序列，检查是否错误复用了前一行的状态。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `property-based-testing` 目录，换成自己的输入或文件。

```text
$property-based-testing 为这段缓存实现设计性质测试。覆盖分块和重排，明确前提与误差容限，用独立参考判断，再给出一个旧实现会失败的用例。
```

## 来源与实现

在 Trail of Bits 的方法上补充数值算子、推理状态机和测试区分力。公开版集中提供这三份专项参考。 [查看上游资料](https://github.com/trailofbits/skills/tree/5c99c03fb8a9ea568432ecbcba5d86e9f4ac2bf0/plugins/property-based-testing/skills/property-based-testing)

[技能规则](SKILL.md) · [数值算子](references/numerical-kernels.md) · [状态机](references/stateful-inference.md) · [回归用例](references/test-discrimination-and-regressions.md)

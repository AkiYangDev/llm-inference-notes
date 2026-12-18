# 写清推理优化的证据

把源码、日志和实验表写成同行能复核的技术文章，让每个性能结论都能追到测量条件。

## 什么时候用

**准备材料**　目标读者、实现版本、原始结果和要回答的问题。

**预期结果**　可直接阅读的技术稿、关键算例和结论边界。

## 一个例子

假设每轮提交从 4 个 token 增至 5 个，耗时从 20 ms 增至 30 ms。轮内摊销由 5 ms 增到 6 ms。写清这个分母，读者就能理解为何接受得更多却没有变快。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `ai-infra-technical-writer` 目录，换成自己的输入或文件。

```text
$ai-infra-technical-writer 面向第一次跑推理压测的同事整理这份报告。先讲请求路径和对照条件，再用一组数据演示指标如何计算，区分实测与推算。
```

## 来源与实现

从早期写作规则持续修订，补充推理实测口径、读者起点、可复现实验和公开稿核查。

[技能规则](SKILL.md)

## 适合哪些任务

- 将源码调研笔记、排障记录或实验日志整理成完整技术文章（长文默认约 3000–5000 中文字起步，短任务保持精炼）。
- 对已有长文做整篇结构重组、技术准确性复核或去 AI 味润色。
- 评审技术稿件与性能报告，按证据强度指出站不住脚的推论和缺失条件。

普通概念问答、现场代码修改或排障对话不会自动套用这套写作流程。

## 怎样使用

将 `skills/ai-infra-technical-writer/` 目录放到你的 Agent Skills 路径中（保持 `SKILL.md` 与 `references/` 相对路径不变），按任务直接下达指令即可：

```text
使用 ai-infra-technical-writer 将这些排障笔记改写成面向后端工程师的技术文章，
先交代具体现象和硬件环境，再沿真实调用链解释根因，保留所有实测边界。
```

```text
使用 ai-infra-technical-writer 评审下面这篇性能报告，重点核对比较条件、
whole/native 口径、单卡吞吐分母和接受率定义。只给修改意见，先不改原文。
```

## 参考资料按需加载表

| 任务场景 | 对应参考 |
|---|---|
| 新写、整篇重组、PR 说明与设计取舍 | [文章结构](references/article-structures.md) |
| 长文展开与作者语气校准 | [深度与叙事](references/depth-and-voice.md) · [长文展开示例](references/longform-example.md) |
| 润色、去套话与调整叙述密度 | [风格与表达](references/style-guide.md) · [改稿示例](references/revision-examples.md) |
| 博客批量精修与自动化发布检查 | [博客实战打磨手册](references/blog-polishing-playbook.md) |
| 源码结论核查与公开脱敏 | [准确性与公开内容](references/accuracy-checklist.md) |
| 核对文章里的代码输出、算例与启动命令 | [可执行示例](references/executable-examples.md) |
| 性能数据、压测口径与投机解码报告 | [性能报告口径](references/benchmark-reporting.md) |
| Mermaid、表格、时序图与 trace 展示 | [图表指南](references/visual-guide.md) |

## 相关文章示例

本博客的 [大模型推理零基础入门](../../docs/fundamentals/prefill-vs-decode-performance.md)、[什么是 EPLB 和动态 EPLB](../../docs/distributed/what-is-eplb-and-dynamic-eplb.md) 及 [DeepSeek-V4.1-Flash 128K 解码调优实录](../../docs/performance/deepseek-v41-flash-128k-hot-decode-tuning.md) 等文章均按这套规范打磨。

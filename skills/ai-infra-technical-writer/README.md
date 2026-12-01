# AI Infra Technical Writer (v1.7.0)

把 SGLang、vLLM、DeepSeek 与 Ascend 领域的源码、日志和实验材料，写成机制清楚、证据可追溯、读起来像真人工程师交流的技术文章。

[核心规则](SKILL.md) · [文章结构](references/article-structures.md) · [风格与表达](references/style-guide.md) · [博客实战打磨手册](references/blog-polishing-playbook.md) · [性能报告口径](references/benchmark-reporting.md)

## 相比早期版本升级了什么

v1.7.0 对整套规则做了重构，把原来堆在一起的长规则拆成“核心流程 + 按需加载的 10 份参考资料”：

- **默认更聚焦问题与证据**：先给具体发现，再沿执行路径和状态变化展开，不再套用固定章节数或模板化开场。
- **补齐性能报告与可执行示例规范**：新增 [性能报告口径](references/benchmark-reporting.md) 与 [可执行示例](references/executable-examples.md)，明确 whole/native 指标、单卡分母、投机解码接受率与命令复现边界。
- **沉淀完整去 AI 味与发布流程**：新增 [博客实战打磨手册](references/blog-polishing-playbook.md) 与 [风格与表达](references/style-guide.md)，从段落节奏、具体因果和双轮精修入手消除机械腔，而不是只做表面替词。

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

# 定位 CI 最先失败的步骤

对齐 PR 最新提交和失败 job，从矩阵任务中分清首个错误、后续取消和仍在等待的检查。

## 什么时候用

**准备材料**　PR、提交 SHA、Actions 检查与可读日志。

**预期结果**　失败步骤、关键日志、最小复验命令及待查状态。

## 一个例子

同一矩阵中一个 job 编译失败，另外三项被取消。此时能确认的只有第一个编译错误，不能把四个任务都计为精度回归。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `gh-fix-ci` 目录，换成自己的输入或文件。

```text
$gh-fix-ci 只分析这个 PR 最新提交的检查。列出失败、取消和等待的任务，定位第一条可操作错误，给出本地复验命令。
```

## 来源与实现

改造 OpenAI 的检查脚本，按状态分组并优先提取失败 job 的日志。 [查看上游资料](https://github.com/openai/skills/tree/49f948faa9258a0c61caceaf225e179651397431/skills/.curated/gh-fix-ci)

[技能规则](SKILL.md) · [inspect_pr_checks.py](scripts/inspect_pr_checks.py) · [Apache 2.0](LICENSE.txt)

读取评审或检查记录需要已登录的 GitHub CLI 和相应仓库的读取权限。

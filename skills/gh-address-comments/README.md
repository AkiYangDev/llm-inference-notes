# 整理 PR 的未解决意见

把普通评论、整轮 Review 和行内讨论串对回最新代码，识别已修复、过期和仍待处理的意见。

## 什么时候用

**准备材料**　目标 PR、最新 diff 与评审讨论。

**预期结果**　按问题合并的处理清单、文件位置和回复草稿。

## 一个例子

当普通评论只有一页，行内线程却有三页时，两类游标应分别前进。每次都重读第一页会把同一条建议算上三次。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `gh-address-comments` 目录，换成自己的输入或文件。

```text
$gh-address-comments 整理当前 PR 的评审意见，按同一根因合并。对照最新提交区分已修复和仍有效的建议，先给回复草稿。
```

## 来源与实现

改进 OpenAI 的评论读取脚本，处理 fork 仓库定位、独立分页和长线程补取。 [查看上游资料](https://github.com/openai/skills/tree/49f948faa9258a0c61caceaf225e179651397431/skills/.curated/gh-address-comments)

[技能规则](SKILL.md) · [fetch_comments.py](scripts/fetch_comments.py) · [Apache 2.0](LICENSE.txt)

读取评审或检查记录需要已登录的 GitHub CLI 和相应仓库的读取权限。

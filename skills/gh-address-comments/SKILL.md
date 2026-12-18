---
name: gh-address-comments
description: 读取 GitHub PR 对话与行内评审，核实评论，按用户范围修复并验证。
metadata:
  short-description: Address comments in a GitHub PR review
---

# 处理 PR 评审

优先使用已有的目标 PR 和最新 diff。当前分支可在仓库内运行本技能的 [fetch_comments.py](scripts/fetch_comments.py)，通过现有 gh 登录读取对话、评审和线程。按 [GitHub 分页规则](https://docs.github.com/en/graphql/guides/using-pagination-in-the-graphql-api) 分别推进游标。按 PR 所属仓库定位，fork 分支可能在另一个仓库。区分无关联 PR、凭证、限流与权限问题。

按主题合并同源评论。先看未解决且仍适用的线程，过期评论对照最新代码确认。指出具体文件位置、触发条件和证据，合理的反例也要保留。用户已经指定范围或要求全部处理就直接修复并跑相关验证。有冲突且会改变接口或行为时再澄清。

交付时对应每个主题说明已改、已在新版本解决或仍有争议的原因。用户要求草稿时直接给可粘贴的回复，发送、标记解决、推送按授权执行。

---
name: gh-fix-ci
description: 定位 GitHub PR 的失败检查、读取 Actions job 日志，按用户要求修复并验证。也用于区分等待、取消、权限和测试失败。
---

# 从失败 job 追到具体原因

先看目标 PR、最新提交与检查结果。已有日志足够时直接定位。需要补数据时从技能目录运行下面的命令。

```powershell
python -X utf8 scripts/inspect_pr_checks.py --repo . --pr 123 --json
```

把点号换成目标仓库目录。省略 --pr 时解析当前分支。脚本按 [gh pr checks](https://cli.github.com/manual/gh_pr_checks) 的 bucket 和 state 分组。有检查结果时，退出 0 表示有通过项且没有待处理项，1 表示失败，8 表示等待，2 表示取消、被阻塞、跳过全部或未取得有效结论。以 JSON 和实际错误为准。

优先取失败 job 的日志，排查第一处可操作报错，核实 run 的 head SHA、矩阵参数和失败步骤。只有外部链接时保留链接和已知状态。单独说明无日志、权限或服务异常对结论的影响。

用户要定位时交付原因和证据。要求修复时直接改相关代码并复验最小对应命令。报告本地验证与远端状态各自的证据。推送、重跑远端和发评论依用户授权执行。

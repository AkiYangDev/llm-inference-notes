# 估算服务并发上限

读 SGLang 启动日志，拆开权重、内存池和 NPU Graph 占用，再看请求长度和页大小怎样限制并发。

## 什么时候用

**准备材料**　一次启动的各 rank 日志、实际页大小、输入与预留输出长度。

**预期结果**　各 rank 的容量估计、调度限制与缺失条件。

## 一个例子

假设可用池有 32,768 个 token 槽位，每页 128 个。请求需要 8,193 个槽位，向上取整后占 8,320 个。没有前缀共享时，池里最多放下 3 条这样的完整请求。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `ascend-serving-capacity-planner` 目录，换成自己的输入或文件。

```text
$ascend-serving-capacity-planner 从这份 SGLang 日志提取每个 rank 的容量、页大小和调度上限。按输入加预留输出估算并发，说明哪些额外开销还没算进去。
```

## 来源与实现

参考 BBuf 的容量估算方法，改用昇腾启动日志与 HBM 采样，分别报告 token 池上限和调度限制。 [查看上游资料](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/a27c911b3cc855a900bd293f81b3cc86bd66eea8/skills/llm-serving-capacity-planner/SKILL.md)

[技能规则](SKILL.md) · [capacity.py](scripts/capacity.py)

## 在技能目录运行

使用 Python 3.10 或更新版本，以下命令中的文件名和筛选参数请按实际采集替换。

```sh
python -X utf8 scripts/capacity.py server.log --lengths 8192 32768 131073 --page-size 128
python -X utf8 scripts/capacity.py server.log --smi npu-smi.txt
```

# 核对多卡通信分片

AllToAll 的收发总量相等，为什么还会卡住？把每个发送方和接收方的约定逐对对齐。

## 什么时候用

**准备材料**　同一通信组、同一次调用的各 rank 收发分片。

**预期结果**　不匹配的源和目标 rank、数量与调用顺序。

## 一个例子

假设 rank 0 向 rank 1 发送 3 行，rank 1 只预留 2 行。即使另一个方向多预留了 1 行，全局总量也发现不了这对错位。

## 试着这样问

在支持 Agent Skills 的工具中加载整个 `collective-contract-review` 目录，换成自己的输入或文件。

```text
$collective-contract-review 按组内 rank 顺序逐对核对这次 AllToAll 的 send 和 recv。检查零 token 分支是否仍然参与同一轮调用。
```

## 来源与实现

把通信组、调用次序、逐对分片和异步生命周期放在同一次通信中核对，并提供分片检查脚本。

[技能规则](SKILL.md) · [splits.py](scripts/splits.py)

## 为什么需要专门的通信契约核对

分布式推理一旦卡住，报错日志里往往只有一句通信超时。仅凭超时或某个 Rank 等待时间最长，并不能断定根因在网络、HCCL 还是某个特定进程，常见根因反而藏在上游契约分歧里：

- 不同进程对同一通信组的成员顺序、全局 Rank 与组内 Rank 映射理解不一致。
- 某张卡遇到空 Batch 或条件分支跳过了 Collective，而其他参与者仍进入等待。
- 不等长 AllToAll 中，全体发送总量看似等于接收总量，但具体到点对点 `send[i][j]` 与 `recv[j][i]` 却对不上。
- 异步通信只等了 Host 侧 `wait()` 返回，却没确认跨 Stream 的设备可见性与缓冲区复用时机。

这个 Skill 约束 Agent 先基于已有源码、逐 Rank 日志和元数据定位最早成立的协议分歧，不盲目加全局 barrier、拉长超时或重启热态服务。

## 怎样使用

将 `skills/collective-contract-review/` 加载到 Agent 后，用于分布式卡死排障或分布式 PR 评审：

```text
使用 collective-contract-review 核对这组多卡日志和对应 AllToAll 代码：
确认通信组成员、全局/组内 Rank 映射、send/recv split 矩阵以及空 Batch 分支，
找出最早出现协议不一致的位置。
```

## 相关博客文章

- [SGLang Rank 与通信组坐标系](../../docs/distributed/sglang-rank-group-deepseek-v4.md)
- [集合通信与 Tensor 归属：AllReduce、Gather、ReduceScatter 与 A2A](../../docs/distributed/sglang-collectives-deepseek-v4.md)
- [DeepSeek-V4 多卡投机解码一致性源码解析](../../docs/distributed/deepseek-v4-speculative-distributed-consistency-source-analysis.md)
- [DeepEP 接收路由与有效路由的区分](../../docs/performance/deepep-received-vs-valid-routes.md)

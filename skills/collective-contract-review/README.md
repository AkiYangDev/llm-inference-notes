# Collective Contract Review

面向多卡分布式卡死、HCCL / NCCL 超时、通信不匹配与相关 PR 评审的有界诊断方法：沿着一条真实通信路径，逐项核对通信组成员、调用顺序、操作类型、不等长 AllToAll 分片矩阵与异步生命周期。

[核心规则](SKILL.md)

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

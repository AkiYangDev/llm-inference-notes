# DeepEP 收到了多少路由，不等于模型真正执行了多少有效路由

两个 Ascend 910C 逻辑设备上，DeepEP 统计到的专家路由接收计数都是 `64` 条，看上去均衡得像教科书。但在同一次实验里，真实 token 产生的 `64` 条路由其实全部砸在了 rank 0 上，rank 1 一条有效请求也没接到。

造出这层假象的元凶是图 padding。DeepEP 数的是通信层交付到接收端的总条目，EPLB 规划要看的则是真实 token 究竟选了哪些专家。一旦补齐行也跟着走进 dispatch，这两笔账就再也对不上了。

下文把真实 token 产生的专家需求称作“有效路由”。padding 行即便把路由权重清零，依然可能占用通信带宽和缓冲区，甚至继续走完后续算子；接收计数在排查通信开销时自有价值，但直接喂给 EPLB 规划专家布局，就会把固定图形状凑出来的条目误当成真实业务热点。下面顺着 NPU TopK、DeepEP low-latency dispatch 和统计工厂追查这两份计数的来源，用双 rank 实测逐项对照，最后复用现有 TopK 计数器，让 recorder 改读屏蔽 padding 后的专家 ID。

## 一、一行 token，会变成多条专家路由

在 TopK 8 下，单个真实 token 会选出 8 个路由专家，对应 8 条 `token → expert` 关系，4 个真实 token 就是 `32` 条有效路由。这里数的是专家分配次数，与请求数、生成 token 数处于不同维度。

问题出在图回放的形状对齐上。为了匹配捕获好的 Decode 图桶，这 4 个真实 token 可能会被塞进一个 8 行的张量里，后 4 行全是 padding。TopK 算子按完整的 8 行形状跑完，每一行照样吐出 8 个专家 ID 和 8 个路由权重：

| 每逻辑设备的行 | 行数 | TopK 槽位数 | 是否属于真实 token |
| --- | ---: | ---: | --- |
| 有效区域 | 4 | 32 | 是 |
| padding 区域 | 4 | 32 | 否 |
| 分配的完整形状 | 8 | 64 | 包含两者 |

本例真实的专家需求只有 `32` 条，但如果 dispatch 原封不动把全部 8 行 ID 都发出去，接收端就会数出 `64` 条。光一个图 padding 就足以制造翻倍的差额，根本用不着先怀疑丢包或重发。

在这条 NPU 路径上，有效行的边界由 `num_token_non_padded` 显式给出。既不能拿全零 hidden state 去猜哪行是 padding，也不能靠路由权重极小去反推——真实 token 选中的专家同样可能分到很小的权重。

## 二、把权重清零，为什么接收计数还在

[NPU TopK 后处理](https://github.com/AkiYangDev/sglang/blob/9f037d735636e56efc2b2fb372900404bcbc3a25/python/sglang/srt/hardware_backend/npu/moe/topk.py)会先把逻辑专家映射成当前布局下的物理专家（因为动态 EPLB 会不断挪动槽位和设备位置），再把物理 ID 与权重交给 dispatch。

关键就在这里：padding 行的权重会被清零，但它们的专家 ID 依然保持合法。如果图省事把所有补齐行都强行指向专家 0，大量无效条目扎堆砸向同一个专家，反而容易撞穿融合 dispatch 的单专家容量上限，所以后处理特意保留了合法的分散 ID。结果 dispatch 拿到的 padding 行长这样：

```text
专家 ID：  [0, 1, 2, 3, 32, 33, 34, 35]
路由权重：[0, 0, 0, 0,  0,  0,  0,  0]
```

ID 决定往哪张卡发，权重只决定 combine 时怎么加权合并。把权重设为零，并不会让通信层跳过这条路由。

接收完成后，low-latency dispatcher 把按专家汇总的接收计数 `masked_m` 交给 `on_deepep_dispatch_low_latency`，再由接收计数器累进当前层。这个回调手里只有 dispatch 的返回值，压根看不到原始 token 的有效行边界。只要 padding ID 跟着走了 dispatch，接收端就再也分不清哪些来自真实 token、哪些来自补齐行。哪怕最终 combine 算出来的数值分毫不差，EPLB 收集到的热点直方图却已经被 padding 彻底掺水了。

这也解释了为什么单靠输出精度校验抓不出这个问题。接收计数回答的是“通信层送达了多少专家条目”，有效计数回答的是“真实 token 选了哪些专家”；若想进一步换算成通信字节数或 kernel FLOPs，还需要把打包、对齐、量化和算子执行方式一并算进来。

## 三、同一份 TopK，给 dispatch 和 recorder 两个视图

其实 NPU TopK 早就替 recorder 准备好了另一份干净视图：有效行保留物理专家 ID，padding 行统统填成 `-1`。只要让统计器去读这份视图，dispatch 依然可以继续用原来的合法 ID，互不干扰：

```python
# 摘录关键关系：routed_ids 已完成逻辑到物理专家映射。
recorder_ids = routed_ids
if num_token_non_padded is not None:
    rows = torch.arange(topk_ids.shape[0], device=topk_ids.device)
    recorder_ids = routed_ids.masked_fill(
        (rows >= num_token_non_padded)[:, None], -1
    )

recorder.on_select_experts(topk_ids=recorder_ids)
# 返回给 dispatch 的仍是原来的 topk_ids 和已处理的 topk_weights。
```

`masked_fill` 产出的是新张量，不会原地污染 dispatch 的输入。8 行里只有 4 行有效时，两条路径就此分道扬镳：

```mermaid
flowchart TD
    A[TopK：8 行，每行 8 个专家 ID] --> B[逻辑专家映射到物理槽位]
    B --> C[dispatch 视图：8 行保留合法 ID]
    C --> D[padding 行权重为零]
    D --> E[DeepEP 接收计数：含补齐路由]
    B --> F[recorder 视图：后 4 行 ID 填为 -1]
    F --> G[已有 TopK gatherer 忽略无效 ID]
    G --> H[有效路由直方图：4 × 8 = 32]
```

现成的 `_SelectExpertsSinglePassGatherer` 本就支持消费这套视图：NPU 实现展开 TopK ID 后，给每个合法物理专家加 1，`-1` 的贡献为 0。代码里为了避免越界访问，会先把无效索引临时映射成 `0`，但对应的累加值也是 `0`，绝不会把 padding 错记到专家 0 头上。

整条统计链由此顺畅衔接：源 rank 在本地记下真实 token 的选择，accumulator 在窗口内汇总物理专家计数，再按当前布局映射回逻辑副本并跨 rank 求和交给 planner；完成一轮迁移后，下一个窗口自动按新布局解读物理槽位。至于 shared slots，后处理会先切出 routed 部分再映射和计数；本实验的 TopK 8 全是路由专家，因此可以直接用“有效行数 × 8”验算总数。

## 四、双逻辑设备实验：形状不变，有效行数改变

为了把两套口径的差异钉死在实测数据上，我们在两个 Ascend 910C 逻辑设备上搭了一组最小双卡实验：每设备分配 8 行、hidden size `7168`，总共 `64` 个专家、TopK `8`，前 `32` 个专家放 rank 0，后 `32` 个放 rank 1。

第一组实验里，每一行都固定选 `[0, 1, 2, 3, 32, 33, 34, 35]`，保证两端接收条目对称。张量形状和专家 ID 纹丝不动，只把每 rank 的有效行数依次改成 `8`、`4`、`0`、`2`，其余 padding 行权重清零。

统计端直接走生产 gatherer 的真实 NPU 方法，捕获一次图后，靠修改设备上的有效行数反复回放，验证计数图能否跟着动态有效行数变化；通信端则跑已安装 DeepEP 的默认 low-latency dispatch/combine（eager 执行），核对接收计数和加权 combine 的结果：

| 每 rank 有效行数 | 每 rank 分配行数 | 两 rank 接收总数 | 两 rank 有效 TopK 总数 |
| ---: | ---: | ---: | ---: |
| 8 | 8 | 128 | 128 |
| 4 | 8 | 128 | 64 |
| 0 | 8 | 128 | 0 |
| 2 | 8 | 128 | 32 |

8 行全有效时，两边严丝合缝都是 `2 × 8 × 8 = 128`。有效行砍半，TopK 统计立刻降到 `2 × 4 × 8 = 64`，而 DeepEP 接收总数纹丝不动还是 `128`。哪怕有效行降到 `0`（完全没有真实 token 需求），dispatch 依然老老实实交付了 `128` 条路由。

同时每个 case 都逐元素验收了 combine 输出：输入 hidden state 全设为 1，有效行的 8 个权重各给 `1/8`，接收结果直接送回 combine，期望有效行还原成全 1、padding 行归零。两个 rank、两组布局合计 `16` 条 rank-case 记录全部通过。这里特意用恒等映射代替专家计算，只为精确核对计数语义与加权往返，不包含真实专家 MLP 耗时。

## 五、总数偏大，还会把倾斜看成均衡

第一组实验里所有行都对称选专家，接收计数虽然从 `64` 虚高到 `128`，各 rank 比例倒还没变。真正危险的场景是真实需求与 padding 落在不同 rank 上。

第二组实验继续用每 rank 8 行、4 行有效，但把路由拉开：前 4 行真实 token 的路由全部指向 rank 0，后 4 行 padding 全指向 rank 1。两套口径立刻给出了截然相反的画面：

| 统计口径 | rank 0 的专家收到的路由 | rank 1 的专家收到的路由 | 描述的状态 |
| --- | ---: | ---: | --- |
| DeepEP 接收计数 | 64 | 64 | 两端接收条目相同 |
| 有效 TopK 计数 | 64 | 0 | 真实专家需求全部落在 rank 0 |

注：`64/64` 是两个 rank 上各自本地 32 个专家的合计，不是单个专家收到 64 条；原始记录保留了完整 64 维向量，可以对前后 32 个槽位分别求和复核。

按“rank 平均负载 / 最大负载”算均衡度，接收计数算出 `64 / 64 = 1`，看起来完美无瑕；有效 TopK 计数算出来却是 `32 / 64 = 0.5`，暴露出严重的单边倾斜。padding 不仅把总数吹大了，还直接抹平了相对分布。

如果把这份 `64/64` 喂给 EPLB，planner 根本察觉不到所有真实热点都压在 rank 0 上；只有 `64/0` 才能把真实信号送进去（至于最终迁不迁移、给谁补副本，仍取决于当前布局和统计窗口，这里比较的是规划输入本身）。反过来，排查通信压力时 `64/64` 依然有留存价值——两端确实实打实收了这么多条目，recorder 过滤掉 padding 并不会凭空省下传输开销。修准统计输入和削减 padding 通信成本，是两件各自独立的事。

## 六、选择 TopK 计数，不会把 low-latency 改成 normal

翻开 [`expert_distribution.py`](https://github.com/AkiYangDev/sglang/blob/9f037d735636e56efc2b2fb372900404bcbc3a25/python/sglang/srt/eplb/expert_distribution.py) 的 gatherer 工厂就能看到症结：原先 `normal` 模式走 TopK 统计，`low_latency` 模式走接收统计。NPU 侧明明早就生成了屏蔽 padding 的有效 ID 视图，low-latency 分支却没接上消费它的 gatherer。

于是改动非常克制，只落在工厂的 NPU 常规聚合分支：

```python
# 位于 DeepEP 的统计 gatherer 选择分支。
if get_platform().is_npu or get_exec().moe.deepep_mode == "normal":
    return _SelectExpertsSinglePassGatherer(metadata, rank)
elif get_exec().moe.deepep_mode == "low_latency":
    return _DeepepLowLatencySinglePassGatherer(metadata, rank)
```

这里改的纯粹是统计数据来源：配置 `low_latency` 照旧跑 low-latency dispatch/combine，配置 `auto` 照旧交给 dispatcher 运行时决策，只是 NPU 常规 EPLB 聚合统一改读有效 TopK ID。前面的 `per_token`、`stat_approx` 分支以及其他后端、GPU 的规则统统不动，这次实验结论也只针对当前 NPU 路径，不能外推成所有平台的接收统计都有问题。

TopK 后处理、gatherer 和 accumulator 原先就各自备齐了屏蔽、计数、窗口映射与聚合能力，把这根线接上就能把规划输入纠偏，完全没必要另起炉灶重写一套 NPU recorder 或 planner。

经过这一趟，以后再审 MoE 专家均衡度，我一定会把计数采集点、真实有效行数和图桶大小摆在一起核对。否则，接收端那句“各卡分得一样多”，很可能只是图 padding 恰好把缺口填平了。

## 源码与实验记录

实验于 2026-10-31 执行，统计实现来自 `950433a6fdb7c378c132f6cf38fba95d47e3f30e`，工厂链接固定在后续整理版 `9f037d73`。环境为 PyTorch `2.10.0+cpu`、torch_npu `2.10.0.post6`、sgl-kernel-npu `2026.9.0`、DeepEP `1.0.0+00db6cd6.cann.9.1.0.b243`；硬件为 Ascend 910C，2 ranks、64 experts、TopK 8、hidden size 7168，每 rank 分配 8 行。

[完整实验记录](../../assets/deepep-received-vs-valid-routes/deepep-counts.json)保存了逐专家接收向量、有效 TopK 向量、图回放和 combine 校验结果及原材料校验值，[汇总 CSV](../../assets/deepep-received-vs-valid-routes/count-summary.csv)可直接重算各表（注意各 rank 回执存的是同一份全局归约向量，读一份即可，不要把两份再相加）。公开材料同时留存于[固定提交的数据目录](https://github.com/AkiYangDev/sglang/blob/b091064f791ab77afd47b9ffb2e8f49b58dd4c67/eplb-micro-20261031/deepep_counts.json)。

[返回 EPLB 专题](../distributed/eplb-study-guide.md)。

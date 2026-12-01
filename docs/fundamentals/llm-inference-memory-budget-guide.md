# 大模型推理显存到底被谁吃光了？权重、KV Cache、激活值、Graph 池与 OOM 手算指南

部署大模型的第一天，几乎每个人都会遇到同一个令人抓狂的瞬间：

模型权重转成 FP8 后明明只有 70 GB，机器配了两张 80 GB 显卡一共 160 GB 显存，算下来足足空余 90 GB。结果服务一启动，或者刚打进一条 128K 的长文档，屏幕立刻甩出一行冰冷的 `Out Of Memory (OOM)`。更让人困惑的是，有时候把 `--mem-fraction-static` 从 0.85 往高调到 0.92，本想“多给点显存”，结果反而死得更快。

原因在于，**模型权重只是推理显存里的六大食客之一**。如果不把显存的静态区和动态余量区分开，只盯着权重大小去估机器配置，上线几乎一定会踩 OOM 的坑。

这篇文章面向零基础读者，用 7 张示意图和一笔完整的单卡手算账，把权重、KV Cache、激活值、Graph 池、通信缓冲和分配器碎片六笔账一次理顺，并给出遇到不同阶段 OOM 时的直接排障路线。

## 一张图看懂显存的“六大食客”与静动态切分

在 SGLang（通过 `--mem-fraction-static`）和 vLLM（通过 `--gpu-memory-utilization`）这类现代推理引擎里，单张卡的物理显存并不会任由所有组件混在一起乱抢，而是会在启动时被一刀切成两块：**静态区**和**动态余量区**。

```mermaid
flowchart LR
    subgraph CARD["单张加速卡总显存（如 64 GB / 80 GB）"]
        direction TB
        subgraph STATIC["静态区（由 --mem-fraction-static 划定，如 85%）"]
            W["1. 模型权重<br/>主模型 + Draft/MTP + EPLB 冗余副本 + NZ 对齐"]
            KV["2. KV Cache 静态池<br/>吃掉静态区剩余全部空间（决定最大并发与上下文容量）"]
        end
        subgraph DYN["动态余量区（剩余的 15%，不能被静态池侵占）"]
            ACT["3. 前向激活与临时工作区<br/>由 Chunk 大小与并发决定"]
            GRP["4. CUDA / ACL Graph 静态池<br/>由最大图档与档位数决定"]
            COMM["5. 多卡通信缓冲<br/>NCCL / HCCL / DeepEP"]
            FRAG["6. 分配器缓存与碎片余量<br/>PyTorch Reserved 空洞"]
        end
    end
```

看懂这张切分图，就能马上明白一个非常反直觉的参数逻辑：**`--mem-fraction-static` 控制的是“静态区（权重 + KV 池）”占总显存的比例**。引擎加载完模型权重后，会把静态区里剩下的全部空间一次性划成 KV Cache 显存池；而剩下的 `1 - mem_fraction_static` 才是留给激活值、捕图、多卡通信和分配器碎片的“安全呼吸空间”。

## 三分钟手算一遍：我的 8 卡机器到底能留出多少 KV Cache？

光看概念不够直观，我们用一台常见的 **8 卡 64 GB 显存**机器、部署一个 W8A8/FP8 后总权重约 **320 GB** 的大模型，亲手算一遍单卡显存账。

每张卡的固定条件：
- 单卡物理显存：`64.0 GB`
- 模型权重分摊到每卡：`320 / 8 = 40.0 GB`
- 额外常驻权重（比如投机解码 Draft 层 + EPLB 冗余专家副本）：约 `2.0 GB`

现在对比两种 `--mem-fraction-static` 配法：

- **配法 A（稳健：`--mem-fraction-static 0.85`）**
  - 静态区总额：`64.0 × 0.85 = 54.4 GB`
  - 扣除主权重 `40.0 GB` 和冗余/草稿权重 `2.0 GB` → 实际可用于 **KV Cache 池的显存 = `12.4 GB`**；
  - 动态余量区：`64.0 - 54.4 = 9.6 GB`。这里面要装下：多卡通信缓冲约 `2.5 GB` + Graph 静态池约 `2.0 GB` + 4096 Chunk Prefill 峰值激活约 `3.0 GB` + 分配器碎片安全垫 `2.1 GB` → **刚好稳稳放下，高并发不 OOM**。
- **配法 B（激进：`--mem-fraction-static 0.93`）**
  - 静态区总额：`64.0 × 0.93 = 59.5 GB`，KV Cache 池看似多了 5 GB（涨到 `17.5 GB`）；
  - 可留给动态余量区的只剩 **`4.5 GB`**！光多卡通信缓冲（`2.5 GB`）+ Graph 静态池（`2.0 GB`）就已经把 `4.5 GB` 吃干抹净，启动末尾刚捕到最后一个图档，或者第一条 128K Prefill 进来申请 `3.0 GB` 激活缓冲时，瞬间直接 OOM！

```mermaid
flowchart TD
    A["配法 A：--mem-fraction-static 0.85<br/>静态区 54.4 GB（权重 42 + KV 12.4）<br/>动态余量 9.6 GB ≥ 实际动态峰值 7.5 GB → 稳定运行"]
    B["配法 B：--mem-fraction-static 0.93<br/>静态区 59.5 GB（权重 42 + KV 17.5）<br/>动态余量仅 4.5 GB < 实际动态峰值 7.5 GB → 捕图或预热直接 OOM"]
```

这就是为什么线上遇到“启动捕图 OOM”或“128K 预热 OOM”时，**第一反应往往是把 `--mem-fraction-static` 调小而不是调大**（完整 128K 三参数手算实录见 [服务能启动，128K 预热为什么会 OOM？](../performance/sglang-serving-capacity-128k-warmup-oom.md)）。

## 为什么“能启动，128K 预热却 OOM”？三类 OOM 时机速查

同样报 OOM，发生在不同时间点，根因和改法完全不同：

```mermaid
flowchart LR
    S1["时机 1：加载权重期 OOM<br/>连模型本身都塞不下<br/>解法：上更低精度量化或加卡（TP/EP）"] --> S2["时机 2：启动捕图期 OOM<br/>静态区把动态余量挤爆<br/>解法：调低 mem-fraction-static 或减图档"]
    S2 --> S3["时机 3：128K 预热 / 高并发 OOM<br/>Prefill 激活峰值或临时缓冲超限<br/>解法：调小 chunked_prefill_size 与最大并发"]
```

把三个时机记住，以后排障就不会盲猜：

1. **权重还没加载完就 OOM**：说明单卡物理显存连模型权重本身都装不下。调任何 KV 或 Chunk 参数都没用，只能换更低比特量化（如 BF16 → FP8/W8A8/W4A16）或增加并行卡数。
2. **权重和 KV 池都建好了，在 CUDA/ACL Graph Capture 或算子编译时 OOM**：典型原因是静态区划得太满，没给 Graph 池留够余量。优先调低 `--mem-fraction-static`，或者降低最大图档 `--cuda-graph-max-bs`。
3. **服务顺利启动，但打进 128K 长文本或突发高并发时 OOM**：此时触发峰值的是 **Prefill 中间激活张量**（或临时通信/跨 Stream 缓冲）。最直接的办法是调小 `--chunked-prefill-size`（把单步激活峰值腰斩，原理见 [什么是 Continuous Batching 与 Chunked Prefill](what-is-continuous-batching-and-chunked-prefill.md)），同时适当降低 `--mem-fraction-static` 腾出动态余量。

## 为什么 `nvidia-smi` / `npu-smi` 显示满载，PyTorch 却说有空闲？

刚接触 PyTorch 显存管理的人，经常会被两个数字搞糊涂：`allocated`（已分配）和 `reserved`（已预留）。

为了避免每次建一个临时张量都去调用极慢的底层驱动接口（`cudaMalloc` / `aclrtMalloc`），PyTorch 在驱动之上包了一层**缓存内存分配器（Caching Allocator）**：

- **`allocated`**：当前正在被活跃 Tensor 真正占用的显存；
- **`reserved`**：PyTorch 已经向驱动圈下来、握在自己池子里的总显存（包含活跃 Tensor + 释放后暂时留着复用的空闲块）。你在终端敲 `nvidia-smi` 或 `npu-smi` 看到的进程显存占用，其实是 **`reserved` 加上驱动和通信库上下文**，并不是实时活跃占用！

如果随着请求进出，池子里不断申请和释放大小不一的临时张量，就会产生**外部碎片（External Fragmentation）**：池子里明明还剩两块各 1 GB 的空闲显存（总共 2 GB 空闲），但它们在物理地址上不连续。这时来了一个需要 1.5 GB 连续显存的张量，分配器塞不进去，只好再向驱动要新显存；而驱动手里已经没余量了，于是直接 OOM！

```mermaid
flowchart LR
    subgraph POOL["PyTorch Reserved 显存池（看似还有 2 GB 空闲）"]
        M1["活跃张量 A"] --- F1["空闲空洞 1 GB"] --- M2["活跃张量 B"] --- F2["空闲空洞 1 GB"]
    end
    REQ["新请求申请 1.5 GB 连续显存"] -. "两块 1 GB 拼不成 1.5 GB 连续块" .-> OOM["触发 OOM！"]
```

在真实的大模型服务里，除了常规碎片，还有两个特别隐蔽的“内存钉子户”会让你排查半天：

1. **跨 Stream 临时张量堆积**：Python 循环下发速度远快于设备计算速度，如果前一层在另一个 Stream 上还没算完，它的临时张量就不能立即复用，逐层累积下来瞬间就能多占 3 GiB 以上（真实排障实录见 [临时张量为何堆积](../performance/ascend-eplb-memory-bounded-staging.md)）。
2. **小 View 钉住大 Storage**：在 PyTorch 里对一个 50 MB 的大张量做切片（view / slice）并缓存下来，逻辑上你只留了 1 MB，但因为这个小切片还引用着底层 Storage，整整 50 MB 物理显存永远不会被释放（经典 PR 案例见 [PR #39120：View 与 Storage 生命周期](../pr-reviews/sglang-pr-39120-tensor-view-storage-cache.md)）。

现代引擎对 KV Cache 已经用 **PagedAttention** 彻底消灭了外部碎片（详见 [什么是 KV Cache](what-is-kv-cache.md)）；对于动态区的常规碎片，可以在启动环境里加上 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（昇腾对应 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`），允许分配器通过虚拟内存映射动态拼接非连续段，大幅减少碎片导致的假性 OOM。

## 新手手算最容易漏掉的 4 个“隐形显存刺客”

很多人手算显存时只算了“模型权重 + KV Cache”，上线却差出 5 到 10 GB，差额通常藏在这四个隐形项目里：

```mermaid
flowchart TD
    HID["四大隐形显存刺客"]
    HID --> H1["1. 多卡通信组缓冲<br/>NCCL / HCCL / DeepEP / TP+WORLD 多组初始化<br/>轻松吃掉 2 ~ 6 GiB"]
    HID --> H2["2. EPLB 冗余专家副本<br/>每层多配 16 个冗余槽位 × 60 层<br/>常驻权重直接挤掉可观的 KV Cache"]
    HID --> H3["3. 投机解码 Draft / MTP<br/>额外草稿权重 + 验证期候选位置临时 KV 与激活"]
    HID --> H4["4. 大词表 Logits 与 NZ 对齐<br/>128K~152K 词表 FP32 Logits 峰值 +<br/>昇腾 FRACTAL_NZ 16/32 对齐 Padding"]
```

- **多卡通信组缓冲**：每初始化一个额外的分布式通信组（例如同时开 TP、EP 和 WORLD 通信组，或者开启对称显存），底层通信库都会划走一批不在 PyTorch 权重账里的固定显存（实测对照见 [TP 与 WORLD 的资源占用](../performance/ascend-eplb-tp-world-memory.md)）。
- **EPLB 冗余专家副本**：开启 MoE 负载均衡后，冗余槽位是常驻在显存里的，等于直接从 KV Cache 池里切肉（预算手算见 [副本与 KV 怎样取舍](../performance/eplb-expert-kv-memory-budget.md)）。
- **大词表 `lm_head` 临时 Logits**：现代大模型词表普遍在 128K 到 152K 之间。如果 Prefill 或大并发一次性对几千个 Token 算 FP32 Logits，`[4096, 152000] × 4 字节 ≈ 2.5 GB` 瞬间就冲出来了，所以引擎通常会只对每条请求最后一个需要采样的 Token 算 `lm_head`。

## OOM 排障决策树与 4 个常见误区

线上真撞上 OOM 时，别急着乱改参数，按这四步查完基本能精准定位：

```mermaid
flowchart TD
    OOM["服务报 OOM"] --> Q1{"1. 发生在加载权重阶段吗？"}
    Q1 -- "是" --> A1["权重本身超单卡容量<br/>换更低比特量化或增加并行卡数"]
    Q1 -- "否" --> Q2{"2. 发生在启动捕图 / 预热阶段吗？"}
    Q2 -- "是" --> A2["动态余量不足<br/>调低 --mem-fraction-static 或减小最大图档"]
    Q2 -- "否" --> Q3{"3. 发生在长文本 Prefill 阶段吗？"}
    Q3 -- "是" --> A3["峰值激活超限<br/>调小 --chunked-prefill-size 并核对最大并发"]
    Q3 -- "否" --> A4["查 memory_summary：看 reserved >> allocated？<br/>开 expandable_segments，排查碎片、View 泄漏或跨 Stream 堆积"]
```

同时把显存与性能之间的三角权衡记在心里：

```mermaid
flowchart LR
    T1["适当留足动态余量<br/>（防捕图与长 Prefill OOM）"] <--> T2["尽量做大 KV 静态池<br/>（支撑高并发与长前缀命中）"]
    T2 <--> T3["控制 Chunk 与图档上限<br/>（压低瞬时峰值与静态池开销）"]
    T3 <--> T1
```

最后再避开四个新手最常踩的显存误区：

1. **以为“`nvidia-smi` / `npu-smi` 显示显存占了 90% 就是内存泄漏”**：现代推理引擎启动时就会主动把 `--mem-fraction-static` 对应的空间全部圈给 KV Cache 池，刚启动就占满 85%–90% 是完全正常的健康状态。
2. **以为“报 OOM 就把 `--mem-fraction-static` 调大”**：如果是捕图或长 Prefill 激活阶段报 OOM，调大静态占比只会把动态余量压得更死，正确方向是**调小**它。
3. **以为“代码里到处加 `empty_cache()` 就能防 OOM”**：在推理热路径里频繁调 `empty_cache()` 会触发设备同步并迫使后续算子重新向驱动申请显存，既拖慢延迟，也救不了真正的峰值超限。
4. **以为“只要模型权重小于显卡显存，就一定能跑通 128K 并发”**：不把 KV Cache、Prefill 激活、Graph 静态池、通信缓冲和碎片余量六笔账合在一起算，128K 场景下极其容易“空跑能启动，一压测就 OOM”。

## 下一步怎么接着读

如果你已经把这六笔显存账理清楚了，接下来可以直接看本站对应的真实生产案例：

- **看 128K 预热 OOM 的三个容量参数实测**：读 [服务能启动，128K 预热为什么会 OOM？SGLang 的三个容量参数怎么配](../performance/sglang-serving-capacity-128k-warmup-oom.md)。
- **看 KV Cache 显存爆炸与压缩全链**：读 [什么是 KV Cache？从显存爆炸、PagedAttention、RadixCache 到 MLA 压缩](what-is-kv-cache.md)。
- **看 MoE 冗余副本与 KV 显存的真实取舍**：读 [副本与 KV 怎样取舍：EPLB 专家与 KV 显存预算](../performance/eplb-expert-kv-memory-budget.md)。
- **看跨 Stream 临时张量堆积与 View 泄漏源码案例**：读 [临时张量为何堆积](../performance/ascend-eplb-memory-bounded-staging.md) 和 [PR #39120：View 与 Storage](../pr-reviews/sglang-pr-39120-tensor-view-storage-cache.md)。

## 参考资料

- SGLang & vLLM Documentation, *Memory Management (`--mem-fraction-static` / `--gpu-memory-utilization` and KV Cache Pool Sizing)*。
- PyTorch Documentation, *CUDA Semantics: Memory Management (`allocated` vs `reserved`, Caching Allocator & `expandable_segments`)*。

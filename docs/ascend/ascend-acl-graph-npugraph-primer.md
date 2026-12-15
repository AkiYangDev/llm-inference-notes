# 昇腾 ACL Graph（NPUGraph）入门：录制、重放、Workspace 静态化与 Update 机制怎么避免碎图

在昇腾 NPU 上部署大模型做小 Batch Decode 推理时，开不开静态图（**ACL Graph**，在 `torch_npu` 里对应的类是 `torch.npu.NPUGraph`），端到端延迟经常能拉开一倍左右的差距。

很多熟悉 NVIDIA CUDA Graph 的开发者上手昇腾时，直觉上以为只要把 `torch.cuda.CUDAGraph` 替换成 `torch.npu.NPUGraph` 就万事大吉。可真往引擎里一接，立刻会撞上几个 CUDA 里没见过的新概念：为什么捕图上下文要多传一个 `auto_dispatch_capture=True`？为什么重放前还要在后台线程跑一遍 `graph.update(cpu_update_input=...)`，并且末尾还要挂一个 `Event` 栅栏？为什么给 `FIA` 传了 CPU Tensor 会算出一堆乱码，换成 Python `list` 就对了？又为什么有的模型录成了 1 张全图飞快，有的模型却被切成了几十段“碎图”？

下面对照 SGLang 昇腾后端的真实源码，把 `NPUGraph` 的录制、重放、Workspace 静态化、`graph.update` 热更新以及防碎图规则一次拆透。

<details markdown="1">
<summary>源码基线说明</summary>

文中涉及的 SGLang 昇腾全图、分段图与 FIA 捕图处理器核对自 `sgl-project/sglang@0386fe33ee504d095f35cb6c0debd0efd1eeef14`（核心文件包括 `npu_cudagraph_backend.py`、`breakable_npu_graph_backend.py`、`ascend_backend.py` 与 `npu_batch_invariant_ops.py`）。

</details>

## 先看时间线，为什么 Decode 必须开图、又为什么最怕碎图

大模型 Decode 每生成一个新 Token，要串行穿过 40 到 80 层 Transformer，一层里算上归一化、QKV 投影、RoPE、Attention、MoE 路由与专家矩阵乘、通信和残差相加，整步前向往往要发射 **600 到 1,400 个小算子**。

在 Eager 模式下，这几百个算子每一步都要完整走一遍前一篇 [CANN、torch_npu、op-plugin 与 ACLNN 全链路](cann-torch-npu-op-plugin-aclnn-primer.md) 讲的六层下发：Python 解释 → `PrivateUse1` 分发 → `TaskQueue` 入队 → ACLNN 两段式提交。尤其是昇腾服务器常见的 aarch64 主机 CPU 单核发射能力偏弱，算子在 AI Core 上跑完只需要十几微秒，Host 侧准备下一条发射却花了二三十微秒，打开 `msprof` 时间线就会看到整片 AI Core 断断续续全在等 CPU 喂指令。

ACL Graph（底层对应 CANN 的 `aclmdlRICaptureBegin / aclmdlRICaptureEnd / aclmdlRIExecuteAsync`）解决的正是这笔发射账：在服务启动预热阶段，把一整步前向里这 600 多个算子的调用关系、参数和物理显存地址一次性录成一张**设备端静态执行图**；真正推理时，Host 侧每步只需要发 **1 次** `graph.replay()`，剩下的几百个核由芯片上的 Task Scheduler 硬件级无缝连发，中间完全不回 Python。

![Eager 逐算子、碎图分段图与 Full ACL Graph 时间线对比图](../../assets/ascend-acl-graph-npugraph-primer/01-eager-vs-full-acl-graph-vs-fragmented.svg)

理解了单图连发的好处，立刻就明白工程上常说的 **“碎图”** 为什么伤性能。所谓碎图（Piecewise / Breakable Graph），是指一整步前向里夹杂了无法录进静态图的算子（比如读 Host 变量的 Attention 或动态路由通信），被迫在每个断点处切开：录一段小图 → 退回 Python/Eager 跑那个特殊算子 → 再进下一段小图。

如果是 Prefill 阶段，单层计算量很大、断点开销占比低，SGLang 确实会主动用 [`BreakableNPUGraphBackend`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py#L14-L44) 做有计划的分段捕图；但在 **Decode 阶段**，如果每一层都在 Attention 或 MoE 处断一次，60 层就会碎成 60 到 120 段小图，每步重新冒出上百次 Host-Device 往返气泡，静态图的红利会被啃掉大半。

## 一次完整的 NPUGraph 录制与重放，背后到底发生了什么

看真实生产代码是怎么录一张全图的，最不容易漏掉关键步骤。在 SGLang 的 [`NPUCudaGraphBackend`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py#L445-L478) 里，录一个图档严格按四步推进：

```python
# 1. 捕图前先跑 2 轮预热，多卡对齐，再清理被预热改脏的状态
for _ in range(2):
    self._device_module.synchronize()
    self._tp_group.barrier()
    forward_fn()
    if post_warmup_hook is not None:
        post_warmup_hook()

# 2. 在独立的捕获流与共享显存池里静默录制整步前向
graph = torch.npu.NPUGraph()
with torch.npu.graph(
    graph,
    pool=self._pool,
    stream=self._capture_stream,
    auto_dispatch_capture=True,
):
    out = forward_fn()
```

这短短十几行里藏着四个实操细节，少一个都会埋雷：

1. **为什么捕图前必须预热 2 轮加 `post_warmup_hook`**。第一次跑 `forward_fn()` 时，CANN 要加载设备二进制、填满 ACLNN Executor Cache、初始化 HCCL 通信缓冲；这些一次性动作如果放进捕图窗口，轻则报错，重则被误录进图里。预热 2 轮并配合 `synchronize() + tp_group.barrier()` 把多卡进度拉齐，能保证捕图窗口极其干净。同时，预热会推进注意力后端或状态池里的临时计数，所以必须靠 `post_warmup_hook()` 把预热弄脏的状态重置回起跑线。
2. **为什么必须在独立的 `capture_stream` 上录，不能用默认流**。默认流在底层存在隐式跨流同步语义，不支持图录制；切到新建的专用捕获流上录，才能把整条计算链干净收拢。
3. **为什么 `torch.npu.graph` 要传 `auto_dispatch_capture=True`**。这是昇腾特有的开关，用来把像 `FIA` 注意力这种带 Host 侧动态长度参数的节点登记到可热更新通道里（下文第四节详拆）。
4. **录完之后图里记死的全部是物理显存地址**。图里根本不知道 Python 变量名 `x` 指向谁，它只认录制瞬间算子入参的那几串 HBM 指针。因此推理重放时，每轮新来的 Token 必须用 `static_buf[:bs].copy_(live_buf)` 原位拷进捕图时那块静态输入张量，再调 `graph.replay()`。

![昇腾 NPUGraph 全图录制与重放的四阶段生命周期图](../../assets/ascend-acl-graph-npugraph-primer/02-npugraph-capture-and-replay-lifecycle.svg)

## ACLNN 的临时显存怎么静态化，get_max_workspace 与 .out 怎么配合

结合前一篇讲过的 ACLNN 两段式原理，这里会冒出一个很棘手的工程问题：ACLNN 算子每次执行前都要先调 `aclnnXxxGetWorkspaceSize` 报出临时显存需求，再找 `NPUCachingAllocator` 临时申请一块 `workspace`。可一旦进了 ACL Graph，**静态图重放期间严禁调用 `aclrtMalloc` 动态扩容**。

普通矩阵乘（GEMM）还好办，因为某个图档的 `Batch` 大小是固定的，输入形状定了，`workspace` 大小也就定了，捕图时切一次进图显存池就够用。

麻烦出在 **Attention（如 CANN 的 `FIA`，`npu_fused_infer_attention_score`）** 这类算子上。同一个 `bs = 8` 的 Decode 图档，捕图时你随便喂了个哑输入 `seq_len = 1`，`GetWorkspaceSize` 一算觉得只需要 `2 MB` 临时显存，把这块 `2 MB` 地址焊死了；等到真实线上重放时，这 8 条请求的 KV 长度涨到了 `8,192`，实际需要 `16 MB` 临时缓冲。静态图里没法临时扩容，轻则当场报 `507011` 越界踩内存，重则直接拒绝捕图。

SGLang 昇腾后端的 [`NativeFIAGraphHandler`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L75-L114) 完整示范了标准工业解法，一共四步：

1. 通过 `@register_npu_graph_handler` 给目标算子挂上 `NpuGraphOpHandler`，在进入捕图录制时由 `prepare_capture(func, args, kwargs)` 拦截调用。
2. 补齐 `actual_seq_lengths`、`actual_seq_lengths_kv` 这些可选 Host 关键字参数（哪怕此刻是 `None` 也先把键名占位，方便后续 `graph.update` 按键名匹配替换）。
3. 调专门的 **`get_max_workspace(*args, **kwargs)`** 按当前服务支持的最大上下文上限一次性把**最坏情况下的最大 `workspace`** 申请出来，再调 `infer_output(Q, V, ...)` 预先分配好 `attention_output` 和 `softmax_lse` 两块固定输出张量。
4. 把原调用改写并转交给 **`.out` 重载版本**（`out_op(..., workspace=workspace, out=list(output))`），让图直接把最大 `workspace` 和固定输出指针录死在图内存池里。

![ACLNN 临时显存静态化与 NativeFIAGraphHandler 拦截流程图](../../assets/ascend-acl-graph-npugraph-primer/03-workspace-staticization-and-handler.svg)

这样一来，只要线上实际序列长度不超过服务上限，无论重放时 `seq_len` 从 `128` 涨到 `32,768`，这块预绑好的 `workspace` 永远够用且地址纹丝不动，全程零动态分配。

## 昇腾独有的 graph.update 机制，为什么必须传 Python list 又要配事件栅栏

这是从 NVIDIA CUDA Graph 迁到昇腾 ACL Graph 时最容易懵、也最容易写出隐蔽精度 Bug 的地方。

在 NVIDIA GPU 上，FlashAttention / FlashInfer 读取每条请求当前的 KV 长度（`seq_lens`）时，直接从 GPU 显存上的一个 `int32` 设备张量里读，所以每步 Decode 只需要把新长度 `.copy_()` 进固定 GPU 地址，直接 `graph.replay()` 就行。

但在昇腾上，常规 CANN `FIA` 算子的 `actual_seq_lengths_kv` 需要作为 **Host 侧参数** 传入（驱动 Host Tiling 决定怎么给各个请求分配 KV 块）。如果你在捕图时随手传进去一个普通的 CPU `torch.Tensor`，就像 SGLang [`ascend_backend.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py#L3536-L3538) 源码注释里一针见血指出的那样：**CPU Tensor 在捕图瞬间会被焊成常量（baked as constant）**，后面根本改不动，模型每一步都会拿着捕图时的假长度算 Attention，直接胡言乱语。

正确的做法分捕图和重放两半配合。捕图时开启 `auto_dispatch_capture=True`，并把 `actual_seq_lengths_kv` 显式绑定成一个 **Python `list`**（padding 补齐出来的空行填 `0`，让 Attention 自动跳过），让 `NPUGraph` 把它登记进可热更新槽位。到了重放阶段，调 `graph.update(cpu_update_input=[{"actual_seq_lengths_kv": seq_lens}])` 把本步最新长度刷新进图里，再跑 `graph.replay()`（EAGLE 投机草稿这种一次跑多步的图，则会传入一个列表 `[{attr: len+1}, {attr: len+2}, ...]`，每步对应一份字典）。

如果同步先等 `graph.update()` 跑完再调 `graph.replay()`，Host 更新耗时就会裸露在关键路径上。看看 SGLang [`replay_with_input_update`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py#L577-L615) 是怎么优雅压掉这笔延迟并防踩踏的：

```python
if self._rebind_fence is not None:
    self._rebind_fence.synchronize()

update_future = self._update_executor.submit(
    graph.update, cpu_update_input=cpu_update_input
)
graph.replay()
update_future.result()

fence = self._device_module.Event()
fence.record()
self._rebind_fence = fence
```

这段 10 行代码非常值得细品：主线程把 `graph.update` 丢进后台线程池 `_update_executor` 的同时立刻发起 `graph.replay()`，把 Host 参数重绑定和重放准备尽量重叠起来，随后用 `update_future.result()` 确保本步更新结束。更关键的是首尾呼应的 **`_rebind_fence`（NPU `Event` 栅栏）**：本步重放发完后在流末尾打一个 Event，下一轮准备调用 `graph.update` 之前先等上一轮的 Event 完成，彻底杜绝“第 `t` 步的图还在 NPU 上跑着，第 `t+1` 步的 `graph.update` 就把内部长度参数提前踩脏”的并发竞态。

![昇腾 graph.update 传 Python list 规范与 _rebind_fence 并发时序图](../../assets/ascend-acl-graph-npugraph-primer/04-graph-update-and-rebind-fence.svg)

顺便提一句硬件与算子的演进方向：当你的注意力后端改用纯设备侧读长度的实现（例如 SGLang `npu_cudagraph_backend.py:515-523` 里的 DeepSeek DSA / V4 路径或 `use_quant_flash_attn` 量化注意力），不再依赖 Host 长度重绑定时，`needs_cpu_seq_lens` 为假，整条路径直接跳过 `graph.update` 和 `_rebind_fence`，回归最轻量的裸 `graph.replay()`。

## 图档分桶、共享显存池，以及动态 EPLB 必须遵守的静态地址铁律

因为一张 ACL Graph 只能固定服务某一个 `Batch Size`（比如 `bs = 8`），线上并发每秒都在变，推理引擎通常会在启动时预先录制一串图档（例如 `bs = 1, 2, 4, 8, 16, 32, 64`）。真实请求凑出 `bs = 5` 时，就向上补 3 行 Padding 塞进 `bs = 8` 的图档里重放，算完再切片丢掉后 3 行。

录十几二十档图，第一道生死线就是显存。如果每张图各占一份独立的中间激活和 `workspace` 显存池，20 档图能把 HBM 吃掉几十 GB，直接挤死 KV Cache。

解法在前面的捕图代码里已经出现过：**给所有图档传同一个 `pool = torch.npu.graph_pool_handle()`**。因为同一条硬件流上任意时刻只会重放其中 1 张图，各档图的中间激活缓冲在时间上完全互斥，共享一个显存池就能把 20 份中间显存压成“最大那一档的 1 份峰值”。工程上通常会**从最大档往最小档倒序录制**，让最大档先把共享池撑足，后续小档进来直接零新增复用。在极致优化的引擎（如 Ascend 950DT 上的 DeepInfer）里，甚至连主模型 Decode、TargetSampling 和草稿模型三张不同用途的图也共用同一个静态内存池。

![多档捕图共享显存池与静态地址三条铁律对比图](../../assets/ascend-acl-graph-npugraph-primer/05-shared-graph-pool-and-buckets.svg)

开着 ACL Graph 跑生产服务，还必须死守三条静态地址铁律：

1. **输入必须原位拷入**：永远用 `static_input[:raw_bs].copy_(live_input)` 往固定指针里灌数，绝不能写成 `static_input = live_input`。
2. **权重迁移必须原位写回**：在昇腾上开动态 EPLB 迁移 MoE 专家权重时，绝对不能 `new` 一块新张量去替换模型参数；必须像站内 [Ascend EPLB 物理存储迁移](../performance/ascend-eplb-physical-storage-migration.md) 拆解的那样，按 `FRACTAL_NZ` 物理字节视图原位写回原来的 HBM 地址，否则静态图里焊死的权重指针立刻失效或读到旧专家。
3. **输出缓冲在下一轮重放前消费完**：`self._outputs[shape_key]` 每次重放都会被覆盖，异步采样或调度器如果要延后读上一轮 Logits，必须先拷出或者靠流/事件隔开生命周期。

## 为什么会出现碎图，Decode 避坑与 CUDA Graph 对照速查

把前面的机制串成一张排障网，昇腾上导致“捕图失败”或“被迫退化成碎图”的元凶，九成九都落在这五个具体写法里：

![昇腾 ACL Graph 五类碎图与捕图失败根因速查图](../../assets/ascend-acl-graph-npugraph-primer/06-five-fragmentation-traps-and-checklist.svg)

其中第二条特别容易在 MoE 模型上踩中：SGLang [`breakable_npu_graph_backend.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/graph_runner/breakable_npu_graph_backend.py#L63-L83) 在构造阶段就直接拦住了 `ascend_ops` 下 `prefill=alltoallv` 和 CANN MegaMoE，原因正是它们需要在 Host 侧读取本步真实的各专家路由计数来动态定发送缓冲大小，这在静态图录制期是做不到的，必须换成走定长对称缓冲的 DeepGEMM 路径或者 `AllGather`。

最后附一张 **NVIDIA CUDA Graph 与昇腾 ACL Graph（`NPUGraph`）速查对照表**，带 CUDA 经验转昇腾时可以随时核对差异点：

| 维度 | NVIDIA CUDA Graph | 昇腾 ACL Graph（`NPUGraph`） |
| --- | --- | --- |
| PyTorch 接口 | `torch.cuda.CUDAGraph` / `torch.cuda.graph` | `torch.npu.NPUGraph` / `torch.npu.graph` |
| 底层 Runtime 接口 | `cudaStreamBeginCapture` / `cudaGraphLaunch` | `aclmdlRICaptureBegin` / `aclmdlRIExecuteAsync` |
| 捕获模式特殊参数 | `capture_error_mode` | `auto_dispatch_capture=True`（开启 Host 参数可更新通道） |
| 变长 KV 长度传递 | 直接拷入固定 GPU Device Tensor | 常规 FIA 需传 Python `list` + `graph.update(cpu_update_input=...)`；DSA/V4/QFA 可纯 Device 跳过 update |
| 异步更新防踩踏 | 同流顺序拷贝，天然保序 | 并发 `graph.update` 需配合 `_rebind_fence` Event 同步 |
| Workspace 静态化 | 显存池捕获 + cuBLASLt 固定工作区 | `NpuGraphOpHandler` + `get_max_workspace` + `.out` 重载 |
| 多档显存复用 | `torch.cuda.graph_pool_handle()` | `torch.npu.graph_pool_handle()`（同样建议大档到小档倒序录） |

## 延伸阅读

把昇腾静态图这套机制摸透后，顺着下面几篇可以直接看到它在真实引擎、多图共享池和生产压测里的落法：

- 先补通用静态图直觉与图档 Padding 手算账：[什么是 CUDA Graph / ACL Graph？为什么 Decode 开图能变快，图档又为什么要手算？](../fundamentals/what-is-cuda-graph-and-acl-graph.md)。
- 往上承接昇腾软件栈六层调用链与 ACLNN 两段式原理：[CANN、torch_npu、op-plugin 与 ACLNN 入门：一行 PyTorch 代码是怎么一路落到昇腾 AI Core 上的](cann-torch-npu-op-plugin-aclnn-primer.md)。
- 往下看真实 Ascend 950DT 生产引擎怎么用三图共享内存池把 23 ms Decode 里的主机气泡压平：[三图共享内存池与 ZOS 异步调度：DeepInfer 如何在 Ascend 950DT 压掉 23 ms Decode 里的主机气泡](../performance/deepinfer-ascend-950dt-three-graph-zos-source-analysis.md)。
- 看静态图权重地址铁律如何影响动态 EPLB 的 NZ 原位搬运与使用配置：[保留物理字节搬运：Ascend EPLB 物理存储迁移](../performance/ascend-eplb-physical-storage-migration.md) 和 [SGLang Ascend NPU 动态 EPLB 使用与全参数指南](../distributed/dynamic-eplb-practical-config-guide.md)。
- 学会从 `msprof` 时间线里肉眼辨认 Eager 发射空泡、碎图断层和满载重放：[GPU / NPU Profiling Trace 怎么看：从时间线定位 5 类常见性能瓶颈](../fundamentals/how-to-read-gpu-npu-profiling-trace.md)。

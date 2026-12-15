# CANN、torch_npu、op-plugin 与 ACLNN 入门：一行 PyTorch 代码是怎么一路落到昇腾 AI Core 上的

习惯了 NVIDIA GPU 的开发者第一次在华为昇腾 NPU 上跑模型、看报错或者翻 SGLang 源码时，往往会被一连串软件栈名词绕晕：PyTorch 里调个普通的 `torch.matmul(x, w)`，报错堆栈里怎么蹦出了 `PrivateUse1`、`torch_npu`、`op-plugin`、`EXEC_NPU_CMD`、`aclnnMmGetWorkspaceSize`、`aclOpExecutor`，再往下还有 `CANN`、`ops-nn`、`Task Scheduler` 和 `AI CPU`？明明在 CUDA 上感觉就是“PyTorch 调 cuBLAS 跑 GPU”，怎么到了昇腾中间多出来这么多层？

其实把这几层摊开之后，每一层的边界都划得很干净，没有任何一层是多余的。下面我们就跟着一行再普通不过的 `y = torch.matmul(x, w)`（再顺带看一个 `torch_npu.npu_rms_norm` 和一个自研的 `torch.ops.npu.*`），从 Python 一路追到昇腾芯片的 AI Core 上，把每层到底干了什么、为什么这么设计、以及出了报错怎么一眼反推故障层全部讲透。

## 先看全景，一行矩阵乘法落到昇腾芯片要过哪六关

把从业务代码到硬件硅片的整条链路切开，一共正好六层。先建立整体地图，后面再一层层拆开看细节：

1. **Python 与推理引擎层**。SGLang、vLLM-Ascend 或普通训练脚本里写下 `y = torch.matmul(x, w)`，或者显式调用昇腾专有融合接口 `torch_npu.npu_rms_norm`、`torch.ops.npu.npu_fused_infer_attention_score`。
2. **`torch_npu`（PyTorch Ascend 后端插件）**。PyTorch 主干源码里并没有把昇腾写死在核心里，而是靠 `torch_npu` 作为外部插件接入 `PrivateUse1` 扩展槽，接管 `.npu()` 设备、显存缓存池 `NPUCachingAllocator`、流管理 `NPUStream`、异步下发队列 `TaskQueue` 和静态图 `NPUGraph`（ACL Graph）。
3. **`op-plugin`（算子适配胶水层）**。负责把 PyTorch 的标准算子签名（`aten::mm`、`aten::add`）以及昇腾扩展算子签名（`npu::npu_rms_norm`），翻译成底层 CANN 接口，并在调用前推导出输出张量形状、申请输出显存、核对昇腾私有内存格式。
4. **ACLNN（AscendCL Neural Network，单算子两段式 C 接口）**。CANN 现代主力单算子执行入口。它把一次算子执行拆成 `aclnnXxxGetWorkspaceSize`（Host 侧算切块与临时显存大小）和 `aclnnXxx`（真正把任务压进硬件流）两步，并自带 `aclOpExecutor` 缓存。
5. **CANN Runtime 与底层算子库（`ops-nn` / `ops-math`）**。把 Host 侧算好的 Tiling 参数结构体、设备侧编译好的 Ascend C / TBE 二进制核函数打包成硬件任务，按顺序推进 `aclrtStream`。
6. **Ascend NPU 硬件层**。芯片上的任务调度器（Task Scheduler / Stars）从硬件流里不断捞出任务，派发给 `AIC`（Cube 矩阵核）和 `AIV`（Vector 向量核）执行；如果某个算子根本没有 AI Core 实现，就会在硬件层回退到通用 ARM 核 `AI CPU`。

![一行 PyTorch 代码落到昇腾 AI Core 的六层全链路图](../../assets/cann-torch-npu-op-plugin-aclnn-primer/01-pytorch-to-aicore-six-layers.svg)

把右侧的 NVIDIA CUDA 对照列扫一眼，直觉马上就立住了：`torch_npu` 相当于 PyTorch 的 CUDA 后端，`op-plugin` 相当于 ATen 的 CUDA 算子绑定层，ACLNN 对应 cuBLAS / cuDNN 这类高性能算子库，而 CANN Runtime + `aclrtStream` 对应的就是 CUDA Runtime + `cudaStream_t`。

## PyTorch 为什么认得 .npu()，PrivateUse1 与异步任务队列怎么配合

你写下 `x = x.to("npu")` 再跑 `torch.matmul(x, w)`，PyTorch 自己明明不认识华为昇腾，为什么不会报错，反而精准跳进了昇腾的代码？

关键在 PyTorch 的 **Dispatcher（分发器）** 和 **`PrivateUse1` Dispatch Key**。PyTorch 内部给每一个算子维护了一张按设备类型查表的函数路由表（`CPU`、`CUDA`、`MPS` 等）。为了不再把各家 AI 芯片的代码全塞进 PyTorch 官方仓库，PyTorch 预留了一个专门给第三方加速器用的扩展键 **`PrivateUse1`**。当你的脚本执行 `import torch_npu` 时，插件在启动瞬间干了三件事：把 `PrivateUse1` 注册重命名为面向用户的 `"npu"`、挂上昇腾自己的显存池 `NPUCachingAllocator` 和流管理，再把 `op-plugin` 编译出来的几百个算子实现全部注册到 `PrivateUse1` 这张路由表上。

此后只要输入张量位于 `npu` 设备，PyTorch 分发器就会自动命中 `PrivateUse1`，把调用交给 `op-plugin`。

紧接着是一个新手在排障时几乎人人都会踩的机制：**`torch_npu` 的双级异步下发（`TaskQueue`）**。

在普通推理前向里，Python 主线程跑 `y = torch.matmul(x, w)` 时，并不会傻等 NPU 把矩阵乘算完，甚至不会在 Python 主线程里亲自调用底层的 `aclnnMm`。`op-plugin` 里的核心宏 `EXEC_NPU_CMD` 会先把输出空张量 `y` 的元数据建好、把入参和要执行的 ACLNN 回调打成一个轻量闭包，往 `torch_npu` 维护的内存队列 **`TaskQueue`** 里一塞，然后 Python 主线程立刻拿着占位输出 `y` 往下跑下一行代码。后台专门有一条 C++ 下发线程不停从 `TaskQueue` 里取任务，真正执行 ACLNN 两段式调用并压入硬件 `aclrtStream`，最后 NPU 的 AI Core 再异步从 `aclrtStream` 里取活干。

![torch_npu PrivateUse1 分发与三轨异步任务队列时序图](../../assets/cann-torch-npu-op-plugin-aclnn-primer/02-privateuse1-dispatch-and-taskqueue.svg)

这套“Python 主线程 → 后台下发线程 → NPU 硬件流”的三轨流水，把 Python 解释器和 C++ 胶水层的耗时彻底藏在了芯片计算背后。但副作用也很直接：当第 1 个算子 `torch.matmul` 在 NPU 硬件上越界崩掉（报 `507011 AICORE Error`）时，Python 主线程早就跑到 20 行之后的某个 `.cpu()` 或 `.item()` 同步点了，堆栈指出来的行号往往是个完全无辜的替罪羊。

遇到这种异步报错，第一反应和 CUDA 里的 `CUDA_LAUNCH_BLOCKING=1` 完全一样：临时加上 **`ASCEND_LAUNCH_BLOCKING=1`** 重跑一次，强迫主线程每发一个算子就死等硬件跑完，真正的罪魁祸首行号立刻现形。

## op-plugin 在背地里干什么，从 aten 翻译到隐藏的私有格式转换

穿过 `PrivateUse1` 之后，代码就落进了开源仓库 **`op-plugin`**。很多人以为它只是写了一堆 `if-else` 调 CANN，其实它在昇腾推理性能里扮演着两个极其关键的角色：算子路由分流，和私有格式门卫。

先看路由分流。在 `op-plugin` 仓库里，一份核心配置表 `op_plugin_functions.yaml` 声明了每个 PyTorch 算子在昇腾上走哪条底层路。因为昇腾软件栈经历过代际演进，这里存在三条去向：

1. **`op_api` 快车道（ACLNN）**。现代 Ascend 910B、910C 和 950 上绝大多数高频算子（GEMM、Attention、RMSNorm、RoPE、量化矩阵乘）都走这条线，直接调两段式 ACLNN，执行快、支持 Executor Cache 和 ACL Graph。
2. **`acl_op` 老路径**。早期 CANN 的单算子接口，Host 侧调度偏重，现在只剩少量历史遗留或冷门私有格式算子还在走。
3. **`AI_CPU` 兜底回退**。当某个冷门算子或冷门数据类型组合（例如在 Ascend 950 上对 `int64` 张量做位移）没有对应的 AI Core 实现时，底层会静默把任务交给片上的通用 ARM 核 `AI CPU` 算完再同步回来，结果没错，但单次调用能从几十微秒飙到毫秒级。

再看更容易让人莫名其妙掉吞吐甚至 OOM 的第二个动作：**私有格式门检**。

在 PyTorch 眼里，一个权重张量只有逻辑上的 `shape`（比如 `[4096, 4096]`）、`stride` 和 `dtype`。但在昇腾 `torch_npu` 底层，每个张量的存储对象上还额外挂着一份 **`NPUStorageDesc`**，记录它在 HBM 里的真实硬件排布格式（比如普通行优先 `ACL_FORMAT_ND = 2`，或者专门喂给 Cube 矩阵单元的 512 字节分形块 `ACL_FORMAT_FRACTAL_NZ = 29`，以及 FP4/INT8 下的 `C0` 变体 `50`–`54`）。在 Python 里随时可以用 `torch.ops.npu.get_npu_format(t)` 查出它的真实格式编号。

![op-plugin 三路算子分流与 NPUStorageDesc 隐式格式转换图](../../assets/cann-torch-npu-op-plugin-aclnn-primer/03-op-plugin-routing-and-format-cast.svg)

问题往往出在相邻算子的格式胃口不合：假设权重 `w` 为了加速矩阵乘已经被提前转成了 `FRACTAL_NZ (29)`，后面某段代码不小心对它做了一个只支持 `ND (2)` 的切片、拼接或者常规逐元素算子。`op-plugin` 在调底层之前一检查格式对不上，就会在背地里悄悄插进一次 **`npu_format_cast`**（在 Profiling 时间线上常显示为 `TransData` 或 `FormatCast`）：先向显存池多申请一整块新内存，再跑一遍搬运重排核把它转回 `ND`。如果在热循环里意外触发隐式转换，吞吐会断崖式下跌，大权重场景甚至直接炸 OOM。

## 为什么 ACLNN 一定要拆成 GetWorkspaceSize 和 Execute 两段式

翻开 `op-plugin` 的 `op_api` 源码，或者读到 SGLang 的 `npu_fused_infer_attention_score_batch_invariant` 时，你会发现几乎每一个 ACLNN 算子调用都长得一模一样，必须拆成两句来写：

```cpp
// 阶段 1：纯 Host CPU 运行，算 Tiling、报临时显存大小、生成执行计划
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnMmGetWorkspaceSize(x, w, out, cubeMathType, &workspaceSize, &executor);

// 中间交接：由上层框架（torch_npu）从自己的显存池里切出临时 workspace
void* workspaceAddr = nullptr;
if (workspaceSize > 0) {
    workspaceAddr = NPUCachingAllocator::allocate(workspaceSize);
}

// 阶段 2：把 workspace 和执行计划压进硬件流，异步启动 AI Core
aclnnMm(workspaceAddr, workspaceSize, executor, aclrtStream);
```

刚从 CUDA 转过来的人常觉得这写法多此一举：“为什么不直接一个 `aclnnMm(x, w, out, stream)` 搞定，临时显存你算子库自己 `malloc` 不就行了？”

这恰恰是现代推理框架里非常老练的工程解耦设计（事实上 NVIDIA 的 `cublasLtMatmul` 和 `cudnn` 现代接口也是同一套路），背后有两条硬理由：

1. **避免绕过框架显存池触发高昂的驱动分配**。PyTorch 和 SGLang 启动时会把整卡大部分 HBM 预先圈进 `NPUCachingAllocator` 缓存池里。如果 ACLNN 自己在内部调用底层的 `aclrtMalloc / aclrtFree`，一方面会触发缓慢的驱动级同步，另一方面此时卡上空闲的裸 HBM 早就所剩无几，立刻会报假 OOM。把 `workspaceSize` 报回给 `torch_npu`，框架就能从自己的缓存池里 `O(1)` 切一块临时显存递进去，算子跑完立刻归还池子给下一个算子复用。
2. **让静态图录制（ACL Graph / `NPUGraph`）成为可能**。在静态图捕图期间，驱动严禁在图里动态申请和释放显存。有了两段式接口，框架可以在捕图阶段先调一次 `GetWorkspaceSize` 拿到所需的最大 `workspaceSize`（比如 SGLang 昇腾 FIA 路径里的 `npu_fia_batch_invariant_get_max_workspace`），把这块临时显存的物理地址提前静态绑死在图内存池里，后续重放几万次 Decode 全程零分配。

![ACLNN 两段式执行流程、框架显存池交接与 Executor Cache 机制图](../../assets/cann-torch-npu-op-plugin-aclnn-primer/04-aclnn-two-stage-and-cache.svg)

顺带看清图下半部分的 **ACLNN Executor Cache**。阶段 1 里要在 Host CPU 上算完 Tiling 参数并构造 `aclOpExecutor`，如果 Decode 每一步都从头重算，几百个算子叠起来 CPU 早就忙不过来。因此 CANN 在底层维护了一套按 `(算子名, 输入 shape, stride, dtype, format, 关键属性)` 索引的执行计划缓存：

如果输入形状固定或者按图档做了分桶，缓存就能稳定命中，直接跳过 Host Tiling 重算，微秒级完成发射；反之，如果是未分桶的变长动态 shape，每来一条新长度的序列就会打穿 Cache，逼着 CPU 反复重算 Tiling 和重建执行计划，Profiling 时间线上立刻出现大片 CPU 下发追不上设备执行的空白气泡。这也是昇腾推理强烈依赖输入分桶和 ACL Graph 捕图的重要原因之一。

## sgl-kernel-npu、TileLang 和 CANN 内置算子各自挂在哪一层

弄懂了标准路径后，很多人在读 SGLang 或 DeepInfer 源码时会冒出第二个疑问：项目里经常看到 `sgl-kernel-npu`、`vllm-ascend` 的自研 C++ 算子，还有 `TileLang-Ascend` / `Triton-Ascend` 写的 Python 核，它们和 `op-plugin`、ACLNN 到底是什么关系？是不是也要改 CANN 源码才能加新算子？

完全不用动 CANN 或 `op-plugin`。在真实的昇腾大模型推理引擎里，一共有三条并行跑在上面的算子接入路线，最后统一汇进同一条 `aclrtStream` 硬件流：

![标准 CANN 算子库、sgl-kernel-npu 与 TileLang 三条算子接入路线图](../../assets/cann-torch-npu-op-plugin-aclnn-primer/05-three-operator-paths-and-sgl-kernel-npu.svg)

第一条是 **标准 CANN / ACLNN 路线**，也就是前面一路拆解的 `PyTorch → torch_npu → op-plugin → ACLNN (ops-nn / ops-math)`。标准矩阵乘、量化矩阵乘 `QuantBatchMatmulV3`、融合注意力 `FIA`（`npu_fused_infer_attention_score`）、常规归一化都走这里，开箱即用，但新模型刚发布时如果缺特殊融合算子，得等 CANN 发版。

第二条是 **自研 C++ / Ascend C 扩展路线（以 `sgl-kernel-npu` 为代表）**。引擎团队把新模型的融合算子（比如自定义 RoPE、MoE 门控、批不变算子或极限融合核）单独放在 `csrc/<op>/` 下，分成设备侧核代码 `op_kernel/` 和 Host 侧切块发射代码 `op_host/`，然后在 `csrc/pytorch_extensions.cpp` 里直接用 PyTorch 原生扩展宏注册：

- 用 `TORCH_LIBRARY_FRAGMENT(npu, m)` 声明算子签名和原地修改别名（如 `Tensor(a!)`），把它暴露成 Python 里的 `torch.ops.npu.<op_name>`。
- 用 `TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)` 直接绑定到 `PrivateUse1` 分发键上。

编译成 wheel 安装后，运行时 Python 调用 `torch.ops.npu.<op_name>` **直接绕过 `op-plugin` 和 ACLNN**，由自家的 `op_host` 算完 Tiling，直接把 Ascend C 核函数提交进当前 `aclrtStream`，既能和前面的 ACLNN 算子无缝衔接，也能一并录进同一张 ACL Graph。

第三条是 **Python 算子 DSL 路线（`TileLang-Ascend` / `Triton-Ascend`）**。开发者直接在 Python 里用 `@tilelang.jit` 或 `@triton.jit` 写切块和片上内存搬运，编译器通过 TVM TIR 或 MLIR 后端自动生成 Ascend C / 设备二进制并注入运行时流，连手写 `op_host` C++ 模板和重新编译整包 wheel 的环节都省掉了，非常适合快节奏的新架构首日适配和消融实验。

## 看报错和 Trace 反推故障层，新手最常撞上的四类现场

把这六层彻底串起来之后，日常在昇腾机器上干活最大的收益，是看到任何报错或异常 Trace 时心里有了一张精准的定位图，不用再盲猜重启：

![昇腾软件栈四类高频报错与 Trace 症状反推故障层速查图](../../assets/cann-torch-npu-op-plugin-aclnn-primer/06-ascend-stack-debugging-map.svg)

对照这四类最高频的现场，每次排障只要抓准关键字就能一步落到对应层级：

1. **报 `NotImplementedError: Could not run 'aten::...' with arguments from the 'PrivateUse1' backend`**。代码还没碰到 CANN，直接死在 `torch_npu` / `op-plugin` 注册层。先查是不是漏了 `import torch_npu`、算子本身没给昇腾绑实现，或者自研算子改完代码后忘了重编重装 `sgl-kernel-npu` wheel。
2. **报 `EZ1001`、`aclnnXxxGetWorkspaceSize failed` 或 `check format/dtype failed`**。已经进了 ACLNN 阶段 1，但被 Host 侧校验挡在了门外。九成原因是输入张量不连续（缺 `.contiguous()`）、dtype 组合不在当前芯片支持列表里，或者把一个 `FRACTAL_NZ` 格式的权重喂给了只认 `ND` 的算子；把几个输入张量的 `shape`、`stride`、`dtype` 和 `torch.ops.npu.get_npu_format(t)` 打出来立刻一目了然。
3. **报 `507011 (AICORE Error)`、`507035` 或 `Memory access fault`**。Host 校验和两段式下发都已经通过，崩溃真实发生在 AI Core 硬件执行期，常见根因是自定义算子 Tiling 边界算错、UB 搬运没按 32 字节对齐、或者静态图重放时绑定的张量地址已经失效。别信默认异步堆栈里的行号，立刻加 `ASCEND_LAUNCH_BLOCKING=1` 重现并抓准出事算子。
4. **程序完全没报错，但推理慢得离谱**。立刻用 `msprof` 或 `torch_npu.profiler` 抓一段 Trace，优先筛三件事：主链路里有没有冒出耗时上毫秒的 `AI_CPU` 任务（有就换等价 AI Core 原生算子）、是不是满屏 `TransData / FormatCast`（检查是哪个算子逼出了隐式格式转换），以及是不是因为输入长度每步都在变、把 ACLNN Executor Cache 打穿导致 CPU 下发拖垮了整条时间线。

## 延伸阅读

把这六层软件栈和硬件底座拼在一起，就可以顺着下面几篇直接钻进真实生产代码和性能剖析里：

- 往下补齐芯片硅片层（1:2 分离式 AIC/AIV、L1/UB 容量、Tiling 双缓冲、`FRACTAL_NZ` 与 910B→950 演进）：[昇腾 NPU 架构完全入门：Cube / Vector / Scalar、UB / L1 片上内存、MTE 搬运与 HCCS 怎么协同工作](ascend-npu-architecture-primer.md)。
- 看一个真实量化矩阵乘怎么穿过 `SGLang → op-plugin → ACLNN → QuantBatchMatmulV3`：[DeepSeek-V4 W8A8 执行链：从量化权重到 Ascend INT8 算子](deepseek-v4-w8a8-ascend-910c.md) 和 [SGLang 请求生命周期：从 Chat Completion 到 Ascend NPU](../sglang/sglang-ascend-request-lifecycle.md)。
- 看一条 `int64` 左移如何在 Ascend 950 上跌进慢路径、改成乘法直接快 44 到 1,000 倍的真实案例：[为什么 Engram 在 Ascend 950 上用乘法替代左移？](../performance/engram-e8m0-int64-leftshift-ascend-950.md)。
- 深入了解 Python DSL 路线与 950DT 生产核实战：[TileLang 入门：为什么新一代算子 DSL 能在 NVIDIA GPU 和昇腾 NPU 上一套写法通吃？](../fundamentals/tilelang-gpu-npu-dsl-primer.md) 和 [DeepInfer 在 Ascend 950DT 上的 33 个 TileLang 算子模块](../performance/deepinfer-ascend-950dt-tilelang-ops-source-analysis.md)。
- 学会从时间线里一眼抓出 `AI_CPU` 回退、发射空泡和慢卡：[GPU / NPU Profiling Trace 怎么看：从时间线定位 5 类常见性能瓶颈](../fundamentals/how-to-read-gpu-npu-profiling-trace.md)。

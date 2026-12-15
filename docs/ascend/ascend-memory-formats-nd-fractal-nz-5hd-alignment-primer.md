# 昇腾内存格式与张量存储入门：ND、FRACTAL_NZ、5HD 与 32 字节对齐为什么总让你踩坑

在 NVIDIA GPU 上写久了 PyTorch，脑子里会刻下一套非常稳的直觉：一个张量在显存里长什么样，完全由 `data_ptr`、`dtype`、`shape`、`stride` 四个字段说了算。想知道它占了多少字节，直接算 `numel() * element_size()`；想要按第 0 维切出第 `i` 个专家，把指针往前挪 `i * stride(0) * element_size()` 字节就严丝合缝。

切到华为昇腾 NPU 之后，这套直觉往往会在最意想不到的地方突然失灵。一张逻辑形状是 `[6, 17, 64]` 的 BF16 专家权重，按数学算明明只有 `13,056` 字节，真去查设备实际占用却冒出 `24,576` 字节，凭空翻了将近一倍；打印 `w.shape` 还是 `(4096, 7168)`、`w.is_contiguous()` 也是 `True`，把 HBM 里的原始字节倒出来却发现元素被折成了奇怪的 N 字和 Z 字；对转完格式的权重顺手补了一句 `.contiguous()`，性能掉一半甚至直接报错；写个自定义 Ascend C 算子，最后一维塞进 `17` 个 FP16（`34` 字节），`DataCopy` 搬运当场踩脏相邻数据。

把这些看似毫无关联的坑并排放在一起，背后的根因其实只有一条：**昇腾 NPU 把 PyTorch 的逻辑形状和 HBM 里的物理内存排布拆成了两层，中间多了一张 `NPUStorageDesc` 存储描述符，而所有硬件加速格式都死死咬着 32 字节对齐**。下面沿着真实源码和具体字节账，把 `ND`、`FRACTAL_NZ`、`5HD` 和 32 字节对齐从底到顶讲透。

<details markdown="1">
<summary>源码基线说明</summary>

文中涉及的 `NPUACLFormat` 枚举、`_is_nz_aligned` 对齐预检、`npu_format_cast`、EPLB 物理字节视图与 MegaMoE 借用存储切片核对自 `sgl-project/sglang@0386fe33ee504d095f35cb6c0debd0efd1eeef14`（核心文件包括 `utils.py`、`eplb.py` 与 `mega_moe.py`）；`[6, 17, 64]` BF16 专家权重的物理字节数据与动态 EPLB 重平衡前后实测对照引自本仓库 [保留物理字节搬运：Ascend EPLB 物理存储迁移](../performance/ascend-eplb-physical-storage-migration.md)。

</details>

## 逻辑形状和物理排布脱钩，为什么昇腾张量多了一层存储描述符

在常规 GPU PyTorch 里，张量的元数据只有一层：`shape` 和 `stride` 直接把逻辑下标线性映射到连续 HBM 字节偏移。只要张量是连续的，`t.nbytes`（即 `t.numel() * t.element_size()`）就精确等于它在显存里排布的有效字节数。

昇腾 NPU 上为了喂饱 AI Core 内部的 Cube 矩阵单元，许多权重或特征图在 HBM 里不能按普通的逐行顺序摆放，必须重排成硬件专用的分块私有格式（最常见的就是 `FRACTAL_NZ` 和 `5HD`）。但如果直接把 PyTorch 的 `t.shape` 也改成 4D 或 5D 的物理分块形状，上层所有模型代码里的 `x.shape[-1]`、矩阵维度检查和 `nn.Linear` 都会瞬间崩溃。

因此 `torch_npu` 在底层存储对象（`StorageImpl`）上挂了一张额外的 **`NPUStorageDesc`（存储描述符）**，把一个张量拆成两套坐标：

1. **上层 PyTorch 逻辑视图**。继续保留人类熟悉的 `shape`、`stride` 和 `dtype`（例如 `[6, 17, 64]` BF16），让模型组网、层间推导和日志打印和 GPU 代码保持完全兼容。
2. **底层设备物理描述**。由 `NPUStorageDesc` 记录真正的 `npu_format`（格式编号）、`base_sizes`（原始逻辑形状）以及 `storage_sizes`（补齐分块后的物理形状，例如 `[6, 4, 2, 16, 16]`）。底层 CANN / ACLNN 算子拿到张量时，真正信任的是这张描述符，而不是只看 `t.shape`。

![PyTorch 逻辑视图 vs 昇腾 NPUStorageDesc 物理存储对比图](../../assets/ascend-memory-formats-nd-fractal-nz-5hd-alignment-primer/01-logical-vs-physical-storage-desc.svg)

也正因为这两层故意脱钩，在昇腾上排障时千万别只盯着 `t.shape` 和 `t.nbytes`。想看清一张张量在 HBM 里的真实面目，直接打印四行诊断代码最管用：

```python
import torch, torch_npu

print("logical shape / stride:", tuple(t.shape), t.stride())
print("logical nbytes        :", t.nbytes)
print("npu_format id         :", torch_npu.get_npu_format(t))      # 2=ND, 3=5HD, 29=NZ, 50=NZ_C0_16
print("physical storage bytes:", torch_npu.get_storage_size(t) * t.element_size())
```

在 SGLang [`eplb.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/eplb.py#L34-L50) 和 [`utils.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/utils.py#L121-L125) 里，你会反复见到这几个 `aclFormat` 编号：`0` 是 `NCHW`，`1` 是 `NHWC`，`2` 是最普通的 `ND`，`3` 是 `NC1HWC0`（俗称 `5HD`），`29` 是大模型权重主力 `FRACTAL_NZ`，而 `50` 到 `54` 则是针对不同 `C0` 宽度的分形变体（例如打包 FP4 权重会产出 `50`，即 `FRACTAL_NZ_C0_16`）。只要 `get_npu_format(t)` 不是 `0` 或 `2`，`get_storage_size(t) * t.element_size()` 就可能大于 `t.nbytes`，多出来的那截全都是硬件对齐补上的 Padding。

## 从硬件视角看 32 字节对齐，为什么所有分块都卡在 32B 的倍数上

不管是 `5HD` 里的 `C0`、`FRACTAL_NZ` 里的 `N0`，还是写 Ascend C 算子时天天被编译器和运行期报错提醒的“32B 对齐”，它们都不是软件工程师拍脑袋定出来的规矩，而是昇腾 Da Vinci AI Core 的三条硬件总线共同锁死的物理粒度：

1. **MTE2 / MTE3 片内外搬运总线**。AI Core 把数据从全局显存（GM / HBM）搬进片上缓冲区（UB / L1），或者计算完写回 GM，底层 DMA 引擎的最小突发搬运单位是 **1 个 DataBlock = 32 字节**。传统的 `DataCopy` 指令要求源地址、目的地址和每次连续搬运长度都必须是 32 字节的整数倍。
2. **Vector 向量引擎与 UB Bank**。片上 Unified Buffer（UB）按 32 字节分块寻址，Vector SIMD 单元每拍（1 Repeat）一次性吞吐 `8` 个 DataBlock，也就是 `8 × 32 B = 256` 字节。如果数据在 UB 里没有从 32 字节边界起跳，向量指令要么触发地址对齐异常，要么被迫拆成零碎标量搬运。
3. **Cube 矩阵乘引擎的 512 字节分形块**。Cube 阵列一次吃进 L0A / L0B 寄存器的最小矩阵计算块固定是 **16 行 × 每行 32 字节 = 512 字节**。只要把“每行 32 字节”换算成不同数据类型的元素个数，就能直接推导出昇腾生态里所有神秘的数字 `8 / 16 / 32 / 64`。

![32 字节对齐的硬件源头与不同精度分形块换算图](../../assets/ascend-memory-formats-nd-fractal-nz-5hd-alignment-primer/02-32byte-alignment-and-fractal-tile.svg)

拿这张换算规则对一遍常见精度，所有对齐数字立刻串成了一条线：

- `FP32 / INT32` 每个元素占 `4` 字节，`32 / 4 = 8` 个元素凑满一个 32B 块，Cube 分形块是 `16 × 8`（`512 B`）。
- `FP16 / BF16` 每个元素占 `2` 字节，`32 / 2 = 16` 个元素凑满一个 32B 块，Cube 分形块是 `16 × 16`（`512 B`）。
- `INT8 / FP8` 每个元素占 `1` 字节，`32 / 1 = 32` 个元素凑满一个 32B 块，Cube 分形块是 `16 × 32`（`512 B`）。
- `INT4 / FP4` 每个元素占 `0.5` 字节，`32 / 0.5 = 64` 个元素凑满一个 32B 块，Cube 分形块是 `16 × 64`（`512 B`）。

在 Ascend 910B / 910C 及更新硬件上，CANN 新增了 `DataCopyPad` 指令，允许搬运非 32 字节倍数的尾块并自动在 UB 尾部补零，写自定义算子处理非整除长度（例如 `hidden_size` 不是 16 倍数或变长序列尾块）时不用再手写复杂的越界保护。但 `DataCopyPad` 只是在硬件入口替你兜底补齐，UB 里的物理槽位依然按 32 字节对齐向上取整，而且频繁触发非对齐尾块拷贝的带宽利用率仍不如整块 32B 对齐搬运。

## 彻底拆透 FRACTAL_NZ，为什么大模型权重都要重排成大 N 和小 Z

理解了 `16 行 × 32 字节 = 512 字节` 这个 Cube 最小食量，再看 `FRACTAL_NZ` 就不神秘了。名字里的两个字母 **N** 和 **Z**，直接画出了两种层级的摆放轨迹：

1. **块内走小 Z 字**。把逻辑矩阵 `[M, N]` 切成无数个 `M0 × N0` 的 512 字节小块（BF16/FP16 是 `16 × 16`，INT8/FP8 是 `16 × 32`）。在每一个小块内部，元素老老实实按行优先排布：第 0 行从左到右，折回第 1 行从左到右，就像写一个扁平的字母 **Z**。
2. **块间走大 N 字**。把所有小块串成 HBM 里的连续字节流时，顺序不是横向扫完一整排块，而是**先沿着列方向（`M1` 维）从上往下排完这一整列小块，再跳到右边下一列（`N1` 维）继续从上往下排**，轨迹画出来像一个拉长的字母 **N**。

用维度的语言写出来，逻辑 2D 矩阵 `[M, N]` 转成 `FRACTAL_NZ` 后，在物理 HBM 里对应的 4D 存储形状就是：

```text
[M, N]  -->  [N1, M1, M0, N0]
其中 M0 = 16，N0 = 32 / sizeof(dtype)
     M1 = ceil(M / M0)，N1 = ceil(N / N0)
```

为什么要费劲排成先 `N1` 后 `M1` 的大 N 字？想象一下矩阵乘法 `C = A × B` 在 `K` 维上做分段累加。对于右矩阵 `B`（形状 `[K, N]`，此时 `M` 对应 `K`），Cube 算完输出矩阵的某一条竖带（固定 `N1`），需要沿着 `K` 维连续不断地把一整列 512 字节分形块搬进 L0B 乘加。如果 `B` 按普通 `ND` 存，每取下一行都要跨过整整 `N` 列的步长，访存支离破碎；排成 `FRACTAL_NZ` 后，固定一个 `N1`、沿 `M1` 递增的整列分形块在 HBM 里首尾相接完全连续，MTE1 一次突发读取就能把满带宽的 512B 分形块直接灌进 L0B。

现在拿文章开头那个真实设备测出来的 `[6, 17, 64]` BF16 专家权重手算一遍，立刻就能看清 Padding 是怎么吃掉将近一倍显存的：

- 单个专家的逻辑形状是 `[M=17, N=64]`，BF16 每元素 `2` 字节，逻辑有效大小是 `17 × 64 × 2 = 2,176` 字节。
- `M = 17` 刚好比 `16` 多出 `1` 行，按 `M1 = ceil(17 / 16) = 2`，硬件必须补齐到 `32` 行，第 `17..31` 行整整 `15` 行全是零填充。
- `N = 64` 正好被 `16` 整除，`N1 = 64 / 16 = 4`，列方向零填充。
- 单个专家最终的物理分形形状是 `[N1=4, M1=2, M0=16, N0=16]`，共 `4 × 2 = 8` 个 512B 分形块，物理占用 `8 × 512 = 4,096` 字节。6 个专家合起来就是 `6 × 4,096 = 24,576` 字节，比逻辑大小 `13,056` 字节暴涨了 `88%`。

![FRACTAL_NZ 大 N 小 Z 物理地址映射与 Padding 算账图](../../assets/ascend-memory-formats-nd-fractal-nz-5hd-alignment-primer/03-fractal-nz-address-mapping.svg)

正是为了避免非对齐维度既浪费显存又踩算子边界，SGLang 在 [`utils.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/utils.py#L375-L462) 的 `npu_format_cast()` 里专门加了一道 `_is_nz_aligned()` 预检门禁：

- `FP16 / BF16` 权重必须满足 `K % 16 == 0` 且 `N % 16 == 0`。
- `INT8 / FP8` 权重必须满足 `K % 16 == 0` 且 `N % 32 == 0`。
- 打包 `INT4`（`uint8` / `int32`）保守要求 `K % 16 == 0` 且 `N % 64 == 0`。

只要普通权重没过这道对齐检查，`npu_format_cast()` 会打印一条 `Skipping FRACTAL_NZ format cast ... Falling back to 'ND' format` 告警并直接退回 `ND`。唯一的例外是带 `customize_dtype` / `input_dtype` 参数的 packed MXFP4（`float4_e2m1fn_x2`），因为 Ascend 950 的 FP4 量化矩阵乘算子强依赖 `FRACTAL_NZ_C0_16`（格式号 `50`），源码特意绕过 ND 回退，宁可暴露问题也不允许静默降级算错结果。

## 5HD（NC1HWC0）和 ND 怎么分工，为什么大模型里少见 5HD 却在 VLM 里复活

除了 `FRACTAL_NZ`，很多读过昇腾早期 CV / ResNet 文档的工程师还会反复看到 **`5HD`**（正式名称 **`NC1HWC0`**，`aclFormat = 3`），容易把它和 `FRACTAL_NZ` 搞混。其实把 **`ND`**、**`5HD`**、**`FRACTAL_NZ`** 三者放在一起，分工清清楚楚：

![昇腾三大核心内存格式 ND、5HD 与 FRACTAL_NZ 分工对比图](../../assets/ascend-memory-formats-nd-fractal-nz-5hd-alignment-primer/04-nd-5hd-fractal-nz-comparison.svg)

先看 **`ND`（Format = 2）**。它就是最朴素的多维行优先连续数组，和 GPU PyTorch 默认布局完全一致，零分形补齐。在大语言模型里，**所有动态激活 `[M, K]`、KV Cache、RMSNorm、RoPE、Softmax 输出以及磁盘上的 Safetensors 权重全都是 `ND`**。原因很现实：推理时每个 step 的 batch 和序列长度都在变，Vector 算子只需要线性的 32B 连续流，给动态激活反复折腾私有格式反而白白增加 `TransData` 转换开销。

再看 **`5HD`（`NC1HWC0`，Format = 3）**。它是专门为 4D 图像卷积张量 `[N, C, H, W]` 设计的。卷积核滑过空间位置 `(h, w)` 时需要同时读取该像素所有通道 `C`，昇腾把通道维 `C` 拆成外层 `C1 = ceil(C / C0)` 和最内层 `C0`（FP16/BF16 取 `16`，INT8 取 `32`，同样凑满 32 字节），把 4D 张量重排成 5D 的 **`[N, C1, H, W, C0]`**。

这样一来，只要通道数 `C` 不是 `16` 的倍数，就会瞬间发生惊人的体积膨胀。拿一张最普通的 RGB 图像 `[1, 3, 224, 224]` FP16 算一笔账：

- `ND`（`NCHW`）下，物理占用是 `1 × 3 × 224 × 224 × 2 = 301,056` 字节（约 `294 KiB`）。
- 转成 `5HD`（`NC1HWC0`）后，`C = 3` 必须补齐到 `C0 = 16`（`C1 = 1`），物理形状变成 `[1, 1, 224, 224, 16]`，占用直接飙到 `1,605,632` 字节（约 `1.53 MiB`），整整膨胀了 **5.33 倍**，其中 `13 / 16` 的显存装的都是零。

在纯文本 LLM 里几乎见不到 `5HD`，因为 Transformer 主干全是 2D/3D 矩阵乘，没有 4D 卷积。可一旦切到**多模态 VLM（如 Qwen-VL / DeepSeek-VL）或者文生图/视频 DiT 模型**，视觉编码器入口的 `Conv2d` / `Conv3d` Patch Embedding 以及 VAE 卷积层里，`5HD`（特征图）和 `FRACTAL_Z`（卷积核权重）就会立刻复活。如果此时打开了隐式私有格式转换，你会在 Profiling Trace 里看到视觉塔和语言模型衔接处突然插进一排 `TransData` 算子，把 `5HD` 翻回 `ND` 再喂给后续 Linear。

## 跨卡通信、视图切片与动态 EPLB，物理格式怎么悄悄改变张量行为

真正让昇腾工程老手栽跟头的，往往不是不知道 `FRACTAL_NZ` 的公式，而是在**切片、转置、多卡通信和热更新权重**这些看似平平无奇的操作里，忘了底层挂着 `NPUStorageDesc`。SGLang 昇腾后端源码里留下了三个极具代表性的真实案例。

### 3D 批专家 NZ 权重切片，逻辑 stride 不包含 Padding

MoE 层的专家权重通常堆成 3D 张量 `[num_experts, K, N]` 并整体转成 `FRACTAL_NZ`。逻辑上看，`weight.stride(0)` 等于 `K * N`，似乎乘上 `element_size()` 就是单个专家的字节跨度。但在 HBM 里，每个专家矩阵的末尾都拖着 NZ 对齐补出来的 Padding，逻辑 `stride(0)` 根本没把这截 Padding 算进去。

在 SGLang [`mega_moe.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L155-L195) 的 `_arch22_expert_views()` 里，为了把 3D 堆叠的 NZ 专家权重无拷贝拆成 `num_experts` 个独立的 2D 矩阵视图喂给 CANN，代码特意写了注释提醒 `The logical stride excludes NZ padding`，然后老老实实用真实物理容量算步长：

```python
storage_bytes = torch_npu.get_storage_size(stacked) * stacked.element_size()
expert_bytes = storage_bytes // num_experts
for offset in range(0, storage_bytes, expert_bytes):
    storage = torch_npu._C._construct_storage_from_data_pointer(
        base_ptr + offset, device, expert_bytes
    )
    expert = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
        metadata, storage
    )
```

套回前面 `[6, 17, 64]` BF16 的例子，如果按逻辑步长 `2,176 B` 往后切，第 1 个专家的起始指针会直接插进第 0 个专家的 Padding 中间，读出来的全是错位废字节；按 `expert_bytes = 4,096 B` 跳步，才能稳稳落在第 1 个专家真正的物理起点。

### 动态 EPLB 跨卡搬专家，直接搬物理字节省掉 80ms 和上 GB 显存

同样的原理直接决定了 MoE 动态负载均衡（EPLB）的搬运代价。早期昇腾实现为了复用公共搬运代码，每轮重平衡前都先调 `npu_format_cast(weight, ND).contiguous()` 把整层 NZ 权重拆回普通 ND，用 HCCL P2P 发完后再重新转回 NZ 写回原槽位。这么来回折腾一次，在 Ascend 910C 实测里白白多吃掉 **72–85 ms** 重平衡耗时以及 **839.5 MiB（P 端）到 1,641.5 MiB（D 端）** 的峰值中转显存。

新版 SGLang [`eplb.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/eplb.py#L260-L333) 干脆绕开了格式转换：它先通过 `_tensor_construct_from_storage(weight.untyped_storage())` 还原完整底层存储，校验 `npu_format` 和 `storage_bytes = get_storage_size(...) * elem_size`，再把整块物理内存包装成 `[num_experts, expert_bytes]` 的 `uint8` 原生字节视图直接交给 P2P 通信。发端连同 NZ 分形和 Padding 整块发走，收端原位写回目标槽位，原张量的 `NPUStorageDesc` 纹丝不动，零格式转换、零中转显存，甚至连内部转置过的专家视图也能直接搬。

![3D 批专家 NZ 权重的物理字节步长与 EPLB 原生搬运对比图](../../assets/ascend-memory-formats-nd-fractal-nz-5hd-alignment-primer/05-nz-storage-slicing-and-eplb-bytes.svg)

### 隐式 `allow_internal_format` 与显式 `npu_format_cast` 的边界

很多从 910B/910C 切到 Ascend 950 的同学还会被一个全局开关坑到：**`torch.npu.config.allow_internal_format`**。在 910B/910C 上它默认是 `True`，`op-plugin` 觉得某个算子适合私有格式时可能会在运行期悄悄插进 `TransData` 自动把张量翻成 `FRACTAL_NZ` 或 `5HD`，这不仅会在推理热路径里制造莫名其妙的耗时毛刺，还极易打断 ACL Graph 捕图。到了 Ascend 950 上，这个开关默认变成了 `False`，不再偷偷做隐式转换；但你在权重加载末期显式调用 `npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)` 依然会按预期产出 `FRACTAL_NZ` / `FRACTAL_NZ_C0_16`。把所有格式转换收敛在起服加载期显式完成，推理热路径严禁出现隐式 `TransData`，是昇腾部署最省心的铁律。

## 排查昇腾内存格式与对齐问题的五个实战动作

上线前和排障时撞上显存异常、算子报错或者吞吐掉速，顺着下面五步逐一核对，基本能在几分钟内定性：

![昇腾内存格式与 32 字节对齐五步排障速查图](../../assets/ascend-memory-formats-nd-fractal-nz-5hd-alignment-primer/06-format-and-alignment-debug-playbook.svg)

1. **先打印四件套核对真实格式与物理字节**。只要发现模型显存账和手算对不上，或者怀疑某个张量悄悄变了格式，直接打印 `t.shape`、`t.nbytes`、`torch_npu.get_npu_format(t)` 和 `torch_npu.get_storage_size(t) * t.element_size()`。格式号不是 `0`/`2`、物理字节大于逻辑 `nbytes`，就立刻坐实了私有格式与 Padding 的存在。
2. **在 Profiling Trace 里全局搜 `TransData` 或 `FormatCast`**。正常稳态推理的 Decode / Prefill 时间线里不该出现成片的格式转换核。一旦冒出来，顺着它的输入输出张量往上查，通常是某层权重漏做了加载期 `npu_format_cast`，或者 VLM 视觉卷积产出的 `5HD` 特征图在未对齐处触发了隐式转换。
3. **对转完 `FRACTAL_NZ` 的权重做视图转置后绝不补 `.contiguous()`**。尤其是 `W4A8_MXFP` 这类先转 `FRACTAL_NZ_C0_16` 再 `.transpose(-1, -2)` 调整逻辑维度的权重，`.transpose()` 只翻逻辑元信息不动物理字节，多写一个 `.contiguous()` 会触发显存拷贝把分形布局彻底打散。
4. **维度不满足 16 / 32 / 64 倍数时，检查静默 ND 回退和 Padding 膨胀**。排查某几层线性算子或特殊词表投影层变慢时，先搜启动日志里有没有 `Skipping FRACTAL_NZ format cast`；反过来想做纯 ND 性能对照排查格式嫌疑时，可以临时加环境变量 `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1`（针对普通可回退层）做一次 A/B 对比。
5. **写自定义核死守 32B 边界，手切 NZ 指针死守物理字节**。写 Ascend C / TileLang 核函数时，GM 与 UB 之间的 `DataCopy` 地址和长度必须卡准 32 字节倍数，遇到非整除尾块显式改用 `DataCopyPad`；做 HCCL P2P、EPLB 迁移或底层指针借用切片时，步长一律按 `get_storage_size(t) * t.element_size()` 算，绝对不能拿 `numel() * element_size()` 直接当物理偏移。

## 延伸阅读

把内存格式和 32 字节对齐摸清楚之后，下面几篇可以把上下游知识完整拼起来：

- 先巩固 PyTorch 通用的逻辑视图、Shape、Stride 与连续性概念：[PyTorch Tensor 内存布局入门：Shape、Stride、View、Reshape 与 Contiguous](../fundamentals/pytorch-tensor-memory-layout-primer.md)。
- 回到硬件底座看 UB、L1、L0A/L0B 与 Cube 阵列的片上微架构细节：[昇腾 NPU 架构完全入门：Cube / Vector / Scalar、UB / L1 片上内存、MTE 搬运与 HCCS 怎么协同工作](ascend-npu-architecture-primer.md)。
- 看 `op-plugin` 里的私有格式门检与 `npu_format_cast` 在昇腾软件栈里处于哪一层：[CANN、torch_npu、op-plugin 与 ACLNN 入门：一行 PyTorch 代码是怎么一路落到昇腾 AI Core 上的](cann-torch-npu-op-plugin-aclnn-primer.md)。
- 深入看 INT8 与 MXFP4 权重在 ModelSlim 加载末期怎么打包进 `FRACTAL_NZ` / `FRACTAL_NZ_C0_16`：[昇腾大模型量化工具链入门：ModelSlim、W8A8 / W8A8_DYNAMIC / MXFP4 与 FRACTAL_NZ 权重打包](ascend-quantization-modelslim-fractal-nz-primer.md)。
- 沿着 SGLang PR #49701 看生产级 EPLB 如何不拆 NZ 直接搬物理字节并校验 FP4 NZ 格式：[搬专家权重，还需要 NZ→ND 吗？一次 Ascend EPLB 存储路径重构](../performance/ascend-eplb-physical-storage-migration.md)、[把打包 ND 权重的专家字节边界讲清](../performance/eplb-packed-nd-byte-boundaries.md) 与 [FP4 专家权重为什么过不了原 NZ 格式校验](../performance/eplb-fp4-nz-format-validation.md)。

# 搬专家权重，还需要 NZ→ND 吗？一次 Ascend EPLB 存储路径重构

动态 EPLB 会根据运行期的专家热度重新排布专家副本。某张卡上的热门专家过载时，系统会在另一张卡上补出副本，让后续 token 多一个分发去处。布局一变，权重就得跟着搬动，有的专家原地不动，有的跨卡发走，还有的只在本卡换一个物理槽位。

早期的 Ascend 实现走了一条绕远的路。它先把要搬的 NZ 权重转成连续的 ND 张量，套用公共专家迁移算法，搬完后再转回 NZ 格式并复制回原模型权重。这种做法把通信和底层存储格式解了耦，代价则是每轮重平衡都要多付一次整层格式转换、中转缓冲和写回开销。

后来我们把这段改成了直接搬运专家的物理存储。在 Ascend 910C 上固定实际 KV 容量的完整服务对照中，两边都开启动态 EPLB：P 端（Prefill）完整重平衡耗时的三轮中位数从 696 ms 降到 611 ms，D 端（Decode）一次观测从 730 ms 降到 658 ms；同芯片配对的采样显存差值，中位数分别减少了 839.5 MiB 和 1,641.5 MiB（两端权重的存储路径完全一致，差别只在更新频率和运行负载）。

省下来的时间和显存，全来自迁移时砍掉了格式转换与整层中转。模型推理照旧用原来的 NZ 权重，跨卡通信照旧要收发，安全交换专家也照旧需要 scratch 临时缓冲。下面从一次最简单的专家交换说起，讲清这几件事怎样同时成立。

<details markdown="1">
<summary>源码基线与数据口径说明</summary>

下文源码按 [SGLang PR #49701](https://github.com/sgl-project/sglang/pull/49701) 的固定提交 [`2914be608`](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/hardware_backend/npu/eplb.py) 解读；文末的新旧性能对照使用更早的两份已测提交并分别注明，用于解释机制的小矩阵和真实 NPU 探针数据也会各自标清。

</details>

## 一、搬一个专家，究竟要搬什么

先把模型缩到四个逻辑专家 A、B、C、D，每张卡留两个物理槽位，这次只交换 B 和 C。

| 物理位置 | 更新前 | 更新后 |
| --- | --- | --- |
| rank 0，槽位 0 | A | A |
| rank 0，槽位 1 | B | C |
| rank 1，槽位 0 | C | B |
| rank 1，槽位 1 | D | D |

更新完成后，Router 选的依然是逻辑专家 B，只是分发层查新映射表会把它送到 rank 1 的槽位 0。B 的数学含义和数值一分未动，变化的仅仅是存它的物理位置。

落到 DeepSeek 这类 MoE 层，搬一位专家也不只是一张矩阵，而是同时牵动上投影、下投影以及量化执行配套的 scale 等辅助张量。公共 updater 接收的是一整个张量列表，每个张量的第 0 维都是本卡物理槽位，取同一行就得到同一位专家在这份权重或辅助参数里的数据。因此搬 B 时必须对列表里的所有张量同步执行同一套排列，只换主权重不换对应 scale，算出来就不再是原来的 B。

更关键的约束是覆盖顺序。rank 0 既要把旧的 B 发走，又要把收到的 C 写进 B 原来的槽位；如果先写 C 再发 B，发出去的就成了 C。本卡换槽也一样，直接写 `slot0 = slot1` 再写 `slot1 = slot0`，最后两个槽位全变成了旧的 slot1。

因此在[单层 updater 源码](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/expert_location_updater.py#L232-L592)里，算法严格按四步组织：先把本卡源与远端接收放进 scratch，再用尚未覆盖的原权重发送，等 P2P 完成后，最后从 scratch 写回目标槽位。本次重构完整保留了这套交换算法，只改变交给它的权重视图。

## 二、看懂 shape 之前，先区分张量和它背后的存储

代码里拿到的一个 Tensor 对象，本质上分成两半。设备内存里静静躺着的那串原始字节是“数据”，而地址、dtype、shape、stride 则是告诉算子怎么把这串字节读成矩阵的“访问说明”。两个 Tensor 可以共享同一段内存，却给出完全不同的访问顺序，最典型的例子就是转置视图。

```python
import torch

x = torch.arange(24).reshape(2, 3, 4)
y = x.transpose(1, 2)

print(tuple(x.shape), x.stride())  # (2, 3, 4) (12, 4, 1)
print(tuple(y.shape), y.stride())  # (2, 4, 3) (12, 1, 4)
print(x.data_ptr() == y.data_ptr())  # True
```

把第 0 维看作 2 个专家。原来每个专家是一张 3×4 矩阵，转置成 4×3 后，虽然 `y` 不再满足默认连续性，但每个专家依然独占一段连续的 12 个元素，内部没有任何空洞。这正是新版允许“专家内部转置”的底层原因：搬运时只需把这 12 个元素原封不动整块运走，接收端照着原来的矩阵描述读它就行，完全没必要按转置顺序重排一遍。

### NZ 还多了一层设备存储描述

Ascend 的 FRACTAL_NZ 是面向 AI Core 计算的分块格式。逻辑上它仍表现为 `[M, N]`，设备内部却按硬件分块排布，未对齐的维度会带出物理 padding，而 `torch_npu` 的 storage descriptor 保存着解读这份物理排布所需的元数据。

因此对 NZ 张量而言，`numel() * element_size()` 算出来的只是逻辑有效字节，未必覆盖全部物理存储。在我们的一次真实设备小实验中，一张 BF16 NZ 权重的逻辑 shape 为 `[6, 17, 64]`（第 0 维为 6 个专家），按逻辑算每位专家只有 `17 × 64 × 2 = 2,176` 字节；但生产适配器拿到的传输视图却是 `[6, 4096] uint8`，每位专家实际占了 4,096 字节。哪怕把内部两维转置成 `[6, 64, 17]`，传输视图依然是 `[6, 4096]`，逻辑元素没变，物理分块带来的 padding 也没有因转置消失。

对着这组数把三个问题分开看，边界就彻底清楚了：

| 要回答的问题 | 看哪一层信息 | `[6, 17, 64]` BF16 NZ 实测示例 |
| --- | --- | --- |
| 模型认为一位专家有多少有效参数 | 逻辑 shape 与 dtype | `17 × 64 × 2 = 2,176` 字节 |
| 设备实际为它留了多大物理块 | NZ 分块布局与 padding | 4,096 字节 |
| 跨卡迁移必须搬走哪一段 | 完整物理存储块 | 完整的 4,096 字节（若按 2,176 字节截断，搬走的只是半截残缺的 NZ 存储） |

`torch_npu` 对 NZ 及其 C0 变体的定义可对照 [FormatHelper](https://github.com/Ascend/pytorch/blob/e945b7088a865036fbd06bc02c3097005526469a/torch_npu/csrc/framework/FormatHelper.cpp#L51-L75)。这也顺带标出了本文的前提：收发双方必须使用相容的专家权重布局。原始字节本身没有跨格式自动适配能力，不能把一种格式的字节塞进另一种格式的目标槽位再指望计算核替你猜。

## 三、旧路径为什么先把 NZ 转成 ND

对公共 updater 来说，最省心的输入是普通、连续、按第 0 维切片的张量。先把 NZ 展开成 ND，迁移算法就完全不用操心硬件分块和 padding。在旧对照版本的 [_ExpertWeightStaging](https://github.com/sgl-project/sglang/blob/ddc2a3ababd82db41cd097470fc51569577a0dff/python/sglang/srt/hardware_backend/npu/eplb.py#L192-L250) 中，`load()` 先做一次转换，等 updater 搬完，`store()` 再转回原格式并原位 `copy_` 回原权重。

```python
# 旧版 load() 中的关键表达式，省略列表与条件分支。
torch.ops.npu.npu_format_cast(weight, _FORMAT_ND).contiguous()
```

```python
# 旧版 store() 中的关键代码。
restored = torch.ops.npu.npu_format_cast(
    buffer, torch.ops.npu.get_npu_format(weight)
)
weight.copy_(restored)
```

最后一步必须 `copy_` 回原 `weight`，是因为已捕获的计算图仍然引用着原来的设备地址，在 Python 里把变量重绑到新张量并不会让捕获图跟着改指针。把旧路径展开，能看到三块各自独立的空间：

```text
模型里的原 NZ 权重                 一直存在，供 forward 使用
    ↓ NZ→ND，必要时整理连续性
ND 中转权重                       updater 修改的对象
    ↔ scratch / P2P               保全来源、接收远端专家
    ↓ ND→NZ
恢复原格式的结果
    ↓ copy_
模型里的原 NZ 权重                 地址保持不变
```

ND 中转权重和 scratch 并不是同一份显存，前者用来把整张权重改造成 updater 认得的格式，后者用于安全交换；写回时还会再冒出一份恢复原格式的临时张量。更麻烦的是设备异步执行会拉长这些临时分配的存活期，Python 已经在准备下一层，上一层的转换结果可能还没用完。之前那篇[逐层处理为何仍会堆积临时显存](ascend-eplb-memory-bounded-staging.md)解决的是限制同时排队的临时层数，而这次重构直接把整层格式转换和中转副本去掉。

## 四、新路径：给同一块存储增加一个字节视图

搬运专家 B 的时候，我们压根不需要拿 B 做矩阵乘，只要原样运走它占用的全部字节。只要能精确算出每位专家的物理边界，就可以把整张权重表看成一个二维字节视图：

```text
迁移张量：[本卡 routed 专家槽位数，每个专家的物理字节数]
dtype：uint8
```

比如某位专家占 8 MiB，迁移器眼里它就是一行 8,388,608 个字节；接收端把它原样写进另一个同布局槽位，计算核继续按原 NZ 描述读取。这里的 `uint8` 只是按字节搬运的计数单位，BF16、INT8 或 FP4 打包数据的每一个 bit 都原封不动，绝没有调用 `.to(torch.uint8)` 去重新量化或把 BF16 数值取整成 0～255。

对已经连续的基础格式权重，直接做普通 `weight.view(torch.uint8).view(layout.expert_byte_shape)` 就够了。但对 NZ 或专家内部转置的 ND 权重，不能直接拿原 storage 改元数据，否则会把模型正在用的原 NZ 描述符一起改坏。因此在 [当前 `_expert_storage_view()`](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/hardware_backend/npu/eplb.py#L334-L365) 里，代码基于同一个 `data_ptr()` 建了一个独立的 storage 包装，再在这个新包装上挂一套 ND 字节元数据（对应 Ascend 的 [storage 构造绑定](https://github.com/Ascend/pytorch/blob/e945b7088a865036fbd06bc02c3097005526469a/torch_npu/csrc/npu/Module.cpp#L708-L720) 与 [张量元数据构造绑定](https://github.com/Ascend/pytorch/blob/e945b7088a865036fbd06bc02c3097005526469a/torch_npu/csrc/npu/Module.cpp#L662-L690)）。

```python
# 摘自 _expert_storage_view()，生命周期处理见下一节。
storage = torch_npu._C._construct_storage_from_data_pointer(
    weight.data_ptr(),
    weight.device,
    layout.storage_bytes,
)
_, bytes_per_expert = layout.expert_byte_shape
view = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
    {
        "dtype": torch.uint8,
        "size": layout.expert_byte_shape,
        "stride": (bytes_per_expert, 1),
        "storage_offset": 0,
        "npu_format": _FORMAT_ND,
    },
    storage,
)
```

这两步全程零拷贝，没有申请一整份新权重。建完之后，模型参数和迁移视图同时指着设备上的同一块数据。

![模型与迁移视图共享同一块 NPU 数据的示意图](../../assets/ascend-eplb-physical-storage-migration/shared-storage-views.svg)

顺着一次写入看懂这张图：迁移器拿到专家 B 的完整字节行，直接写进目标 `view` 对应的那一行，数据就已经原位落进了原模型槽位；后续 forward 继续按自己的 NZ 描述去读这个槽位，读出来的就是 B。代码里的 `"npu_format": _FORMAT_ND` 只是写在新建字节视图上的描述标签，不是在做 NZ→ND 数据重排。

把新旧两条路径并排对照，砍掉和保留的部分一目了然：

| 环节 | 旧路径（NZ↔ND 中转） | 新路径（共享物理存储字节视图） |
| --- | --- | --- |
| 迁移前准备 | 整层 `NZ→ND` 转换并整理连续性 | 零拷贝构造 `[E, bytes_per_expert] uint8` 视图 |
| 整层中转副本 | 需要独立 ND 权重副本 | 取消，直接原地读写模型存储 |
| 安全交换缓冲 | 需要 scratch 与 P2P 收发 | 保留，复用同一套公共 updater |
| 迁移后写回 | 整层 `ND→NZ` 恢复后再 `copy_` 回原权重 | scratch 写回目标字节行即收尾，原地址不变 |

## 五、能否直接搬，取决于专家块的边界

既然要绕开逻辑格式按字节硬搬，最不能出错的就是每行专家从哪字节开始、到哪字节结束。新版把这套推导和校验集中在 [`_validated_full_storage_tensor()` 与 `_expert_storage_layout()`](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/hardware_backend/npu/eplb.py#L238-L309)，产出的 `_ExpertStorageLayout` 同时驱动视图创建和 scratch 分配。

### 专家内部可以转置，不能掏掉一半元素

当前实现要求导出权重从存储起点开始（`storage_offset() == 0`），并且每位专家独占一段无空洞的内存。前面那个 `[2, 4, 3]` 转置例子把内部两维按 stride 从小到大排好后，依然严密覆盖连续的 12 个元素，第 0 维 stride 也正好是 12，所以合法；反过来，`weight[:, :, ::2]` 会在专家内部每隔一个元素留一个洞，`weight[::2]` 会跳过中间专家，这类带空洞的视图会被校验直接拒掉。这也说明单看 `not weight.is_contiguous()` 不够精准，内部转置虽然不连续，却依然完整覆盖一整块专家内存。

### ND 按字节划分，不能把底层 dtype 当成唯一答案

量化加载器经常会把同一段 ND 内存重新解释成另一种 dtype 视图，比如把单个专家 `[17, 64]` 的 int8 权重打包成 `[17, 16]` 的 int32 视图。

| 表示 | 单个专家的逻辑 shape | 元素大小 | 单个专家的字节数 |
| --- | --- | ---: | ---: |
| 底层 int8 数据 | `[17, 64]` | 1 字节 | 1,088 |
| 导出 int32 view | `[17, 16]` | 4 字节 | 1,088 |

两种表示的元素数不同，但单专家占用的字节范围完全一致，如果强行校验 `element_size()` 相等反而会误杀合法打包。因此 ND 分支直接从导出张量按字节算边界（先确认总存储能被单专家字节数整除且基础格式无额外 padding），这样即便底层当初分配成平面的 `[E*K, N]` 再 reshape 成 `[E, K, N]` 也能顺利通过。

```python
bytes_per_expert = weight.stride(0) * weight.element_size()
total_experts = storage_bytes // bytes_per_expert
```

### NZ 用完整分配计算 padding，再只暴露 routed 前缀

NZ 没法套用普通逻辑 stride，因为它可能藏着物理 padding。实现先从底层 storage 恢复完整张量的元数据（只恢复描述符、不拷贝数据），拿到完整分配的专家数、格式和物理总字节数。这里也刻意绕开了 Python 的 `weight._base`，因为完整参数的 `parameter.data` 同样可能没有 `_base`，靠它判断会把合法完整 NZ 参数错杀成不完整切片。

经过三维形状、元素大小、专家轴 stride 以及物理总字节整除等严格校验后，单专家物理大小和视图行数由下面两行确定：

```text
每个专家的物理字节数 = 完整存储的物理字节数 ÷ 完整分配的专家数
迁移视图的行数       = 导出的 routed 专家数
```

注意这两个“专家数”未必相等。拿 Ascend 950PR 上 FP4 权重的真实探针数据来看：

```text
导出 weight：
  shape  = (80, 2048, 4096)
  stride = (8388608, 1, 2048)
  dtype  = uint8
  format = 50，FRACTAL_NZ_C0_16

从完整 storage 恢复的张量：
  shape  = (81, 4096, 2048)
  stride = (8388608, 2048, 1)
  物理存储 = 679477248 字节
```

完整分配里有 81 行，前 80 行是导出的 routed 专家，最后 1 行是共享专家后缀。单专家大小必须拿完整容量除以 81，得到 `679477248 ÷ 81 = 8388608` 字节（8 MiB）。由此建出的通信视图是 `[80, 8388608] uint8`（覆盖 640 MiB），完整分配 648 MiB 里末尾那 8 MiB 共享专家原地不动；要是误用 80 去除完整容量，整张表的边界全都会错位。

这组探针虽无 padding 差额，却把内部转置、完整分配和导出前缀一次演全了；加上前面的 BF16 小实验（逻辑 2,176 字节对应物理 4,096 字节），两种情况走的都是同一套布局计算。而且沿专家轴截出前 80 行并不改变单行 stride，无需为了共享专家后缀放松校验。

因此，那个 FP4 适配问题最终只需把[格式常量](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/hardware_backend/npu/eplb.py#L33-L50)里允许的 NZ 家族从单一的 29 扩充到 `29、50～54`，并照旧执行完整的[NZ 专家块校验](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/hardware_backend/npu/eplb.py#L312-L331)。格式 50 在恢复原严格校验后经设备实测跑完 124 次重平衡（P 12 次、D 112 次）零异常，其余枚举的本轮依据为源码与 CPU 边界回归。整套校验不按芯片型号硬写分支，Ascend 910C 与 Ascend 950PR / 950DT 共享同一套基于实际格式与布局的存储契约。

## 六、接回迁移流程：scratch、生命周期和图地址都要保住

布局算清楚之后，[`_ExpertWeightAdapter`](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/hardware_backend/npu/eplb.py#L368-L402) 只保留三件职责：校验同批（一个 chunk 内）各层的权重个数、shape、dtype、格式和容量布局是否一致，为整批层分配一套逐层复用的 scratch，以及通过 `make_weight_views()` 生成指向原权重的可写视图。特意把旧名 `load()` 改成 `make_weight_views()`，就是为了提醒调用方拿到的不是可随意修改的独立副本，往里写字节会直接改模型权重。

这套方案对后端的具体依赖集中体现在三个 `torch_npu._C` 内部接口（恢复存储元数据、借用数据指针、按元数据构造张量）。我们把它们全部收口在同一个 NPU 文件里，公共 updater 无需知晓后端细节；日后升级 `torch_npu` 时，只需集中复核这三个接口的参数与所有权行为，重跑 padding、dtype view、转置和前缀几组边界用例即可。

### 本卡没变化，也可能要给别人发送

在 [`migrate_expert_weights()` 的选择逻辑](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/hardware_backend/npu/eplb.py#L124-L178)里，代码先挑出全局布局有变动的层，再判断本 rank 需不需要参与。这里不能偷懒按“本卡槽位没变”就直接跳过，哪怕本卡的 B 原地不动，只要另一张卡准备新增 B 的副本，本卡依然可能是发送源。只有既无写入也无发送任务的 rank，才会在完成 chunk 布局校验后、分配 scratch 之前提前返回。

### 借来的指针不会自动拥有原权重

独立 storage 包装只是借用了 `weight.data_ptr()`，本身不延长原始内存的生命周期。为防止异步拷贝还在跑时原始张量就被回收，代码显式加了两道保险：

```python
view._eplb_weight_owner = weight
weight.record_stream(torch.npu.current_stream())
```

第一行把原 `weight` 挂在 `view` 上保活，第二行向当前 NPU stream 登记使用记录。需要分清边界，`record_stream` 管的是显存分配器不要提前释放，既不会替你拦住正在跑的旧 forward，也不会自动完成跨流读写同步；真正的读写互斥与数据安全仍由既有迁移流程和单层 updater 的执行顺序保证。

### 写完权重，再让新映射生效

权重迁移全部写完返回后，[外层 `ExpertLocationUpdater.update()`](https://github.com/sgl-project/sglang/blob/2914be608009b65099c4c52ba118a597bf1b1421/python/sglang/srt/eplb/expert_location_updater.py#L43-L83) 才提交新的专家路由元数据。整个过程里，模型参数张量的地址、dtype、shape、stride 和 NZ 格式全部保持不变，已经捕获好的 NPU Graph 下一轮继续读原地址，自然读到新搬进来的专家内容。

在并行范围上，当前实现校验 `PP=1`、`TP=EP=EPLB group=WORLD`。同一 PR 中还有 TP 复用和通信预热两项配套改动（显存追踪详见[TP 与 WORLD 的显存追踪](ascend-eplb-tp-world-memory.md)），本文聚焦的字节视图解决的是权重表示与中转问题。

## 七、少掉的空间和时间，在完整服务里怎样体现

看实测数据前，先对齐三类显存空间的去留。模型原权重常驻供 forward 读取，scratch 负责安全交换，这两类都照常保留；新方案砍掉的是旧路径的整层 ND 中转，以及恢复格式、写回时的额外临时分配。

这次既没把权重量化得更小，也没承诺迁移显存峰值为零。甚至在存在物理 padding 的布局下，按物理块搬运的网络传输字节数还可能略高于逻辑字节数，是否划算看的是省掉格式转换和整层中转后的总账。

### 同 KV 容量下的新旧服务对照

2026 年 11 月 11 日我们在 Ascend 910C 上做了一组严格对齐的服务对照，两边均开启动态 EPLB：旧版为 [`ddc2a3ababd8`](https://github.com/sgl-project/sglang/commit/ddc2a3ababd82db41cd097470fc51569577a0dff)（NZ↔ND 中转），新版为 [`4eb587cad078`](https://github.com/sgl-project/sglang/commit/4eb587cad0780ef1cb69b0b32563bd2d364a375e)（物理字节视图）。

| 对照条件 | 两个版本 |
| --- | --- |
| 模型 | DeepSeek-V4-Flash-0731，W8A8 / modelslim |
| 设备 | Ascend 910C；P、D 各 16 个逻辑芯片，共 16 张双芯物理卡 |
| 每端并行 | TP16、EP16、attention DP16、CP1、PP1，PD 分离 |
| 冗余专家 | 每层、每 EP 组 16 个；256 个逻辑专家对应 272 个物理槽位 |
| 更新间隔 / 统计窗口 | P 50/50，D 4000/1000 |
| 投机解码 | DSpark gamma 5，target verify width 6 |
| 实际 KV 容量 | P 911,104 token，D 514,304 token；BF16 |
| 缓存 | 前缀缓存关闭，实测命中率 0%；index cache 关闭 |
| 负载 | 相同 256 条输入；模板前输入 16,380 token，约 16K；输出 1,024 token |
| 客户端 | 原生 `sglang.benchmark.serving`，并发上限 32，不限速 |
| 软件 | Python 3.12.13、PyTorch 2.10、torch-npu 2.10.0.post6、CANN 9.1 |

对照特意锁死了实际 KV token 容量，而不只是填同一个显存比例参数，避免把少分 KV 带来的显存差误算成权重路径省下的空间。正式测试前两边均经过预热：旧版长预热完成 64/64 条；新版完成 63/64 条，最后一条在 profiling 后处理期间遭遇路由拒绝，刷新路由并跑完四条短检查后发起正式测试。两次正式压测均完成 256/256 条、零失败，下面的 HBM 对比反映这两份预热后的服务状态。

### 重平衡日志：P 三轮，D 一轮

重平衡耗时取自 EPLBManager 原生日志，覆盖统计导出、布局计算、权重迁移和同步全过程；每轮取 16 个 rank 中的最慢端，不把 16 份时间相加。

| 端 | 各自运行中的轮次 | 旧版最慢 rank | 新版最慢 rank |
| --- | ---: | ---: | ---: |
| P | 1 | 696 ms | 576 ms |
| P | 2 | 711 ms | 621 ms |
| P | 3 | 689 ms | 611 ms |
| D | 1 | 730 ms | 658 ms |

P 端三轮中位数从 696 ms 降到 611 ms（降幅 12.21%），D 端一次观测从 730 ms 降到 658 ms（降幅 9.86%）。由于每次运行都按实时负载独立生成重平衡计划，并非把同一份静态计划喂给两版实现，因此这组数字反映的是完整服务对照下的总重平衡耗时，不能把全部差值都归给格式转换算子，更不能标作纯 P2P 通信耗时。

```text
old P: [EPLBManager] rebalance end time=0.696s
new P: [EPLBManager] rebalance end time=0.611s
old D: [EPLBManager] rebalance end time=0.730s
new D: [EPLBManager] rebalance end time=0.658s
```

上面是去掉时间戳与 rank 前缀后的原始日志示例，完整 128 条 rank 记录和各轮汇总可分别下载 [update_per_rank.csv](https://github.com/AkiYangDev/sglang/releases/download/eplb-pr49701-update-memory-20261111/update_per_rank.csv) 与 [update_per_round.csv](https://github.com/AkiYangDev/sglang/releases/download/eplb-pr49701-update-memory-20261111/update_per_round.csv)。

### HBM：先在同一芯片内比较，再汇总

显存占用通过 `npu-smi` 在 benchmark 进程窗口内每隔五秒采样一次。P 端旧版每芯片 25 个样本、新版 26 个，D 端两边各 25 个，其中 D 侧取窗同时校正了实测主机时钟偏移。统计时先求每块芯片各自运行的中位数，再算同芯片“旧版减新版”，最后汇总 16 块芯片：

| 端 | 同芯片 HBM 减少量的中位数 | 16 个芯片差值范围 |
| --- | ---: | ---: |
| P | 839.5 MiB | 678～843 MiB |
| D | 1,641.5 MiB | 1,637～1,645 MiB |

以 P 端 chip 0 为例，中位数从旧版 58,224 MiB 降到新版 57,422 MiB，减少 802 MiB。这组采样反映的是进程级的设备总占用，包含分配器缓存、scratch 及其他运行时资源。代码解释了为何有机会省空间，采样证实了这两次服务实际省了多少，但五秒级采样不能替代连续峰值监测，也不能直接把每个字节都贴上“转换缓冲”标签。原始数据见[逐芯片统计](https://github.com/AkiYangDev/sglang/releases/download/eplb-pr49701-update-memory-20261111/memory_per_chip.csv)与[全部选中样本](https://github.com/AkiYangDev/sglang/releases/download/eplb-pr49701-update-memory-20261111/memory_selected_samples.csv)。

### 整服务吞吐没有随 update 一起提高

把同一轮实验的客户端 whole-run 成绩也如实摊开：

| whole-run 指标 | 旧版 | 新版 |
| --- | ---: | ---: |
| 成功 / 失败请求数 | 256 / 0 | 256 / 0 |
| 输出吞吐，token/s | 1,761.24 | 1,721.98 |
| 平均 TTFT，ms | 7,678.71 | 7,547.08 |
| 平均 TPOT，ms | 9.61 | 9.50 |
| 平均 E2E，ms | 17,505.27 | 17,265.96 |

新版平均 TTFT、TPOT 和 E2E 略降，但包含起量与排空的整轮输出吞吐反而低了 2.23%（并非 AISBench 原生稳态）。仅凭这一组运行，绝不能把几次重平衡变快夸大成整服务吞吐提升。

DSpark 遥测口径也一并留档：两次测试末尾，D 端各 rank 最新原生窗口都报 `AL=6.0`、接受率 `gauge=1.0`，但正式全程的实际 `accepted/proposed` 分母未采集，记为 `NOT_OBSERVED`，末尾窗口不能冒充整轮严格接受率。

下面两张图是旧、新版本原生 benchmark 终端的原始截图（未重绘数字），完整上下半屏及校验值见[公开实验附件](https://github.com/AkiYangDev/sglang/releases/tag/eplb-pr49701-update-memory-20261111)。

![旧版 NZ↔ND 路径的原生 benchmark 输出](../../assets/ascend-eplb-physical-storage-migration/old_benchmark_top.jpg)

![新版物理字节路径的原生 benchmark 输出](../../assets/ascend-eplb-physical-storage-migration/new_benchmark_top.jpg)

### 验证回到最初的问题：搬完的还是不是那位专家

谈性能之前，最先验证的是数据有没有搬坏。我们在 Ascend 910C 上跑了十项设备小实验，覆盖基础 ND、int8→int32 打包 view、平面分配后 reshape、带 padding 的 format 29 与内部转置 NZ，每类各测完整 `parameter.data` 和专家前缀。P、D 两端均完整通过字节重排与恢复，且权重地址、shape、stride 与格式分毫未变，逐项记录保存在 [P 端原始探针输出](../../assets/ascend-eplb-physical-storage-migration/storage-smoke-P.jsonl) 和 [D 端原始探针输出](../../assets/ascend-eplb-physical-storage-migration/storage-smoke-D.jsonl) 中。

端到端模型精度方面，同一 PR 在 `08865d168` 上跑了全量 GSM8K（`sgl_eval 0.1.3`、thinking 关闭、`temperature=0`、`seed=0`、最大输出 4,096 token、并发 16）：1,319 题答对 1,283 题，准确率 97.2707%，错误与截断均为 0，逐题预测见[评测附件](https://github.com/AkiYangDev/sglang/releases/download/eplb-pr49701-validation-20261111/gsm8k-final-evidence.zip)。这份评测对应 `08865d168`，正文解读的 `2914be608` 随后补上了 NZ 格式家族和 review 修正，不同日期提交各自记账。

最终决定保留物理存储路径，依据很实在：专家数据和模型地址完好维持，完整服务的采样显存明显下降，已测重平衡耗时更短。它既没有取消 scratch，也没有改写推理格式，更不是把原始字节当成无条件通用接口；省下那轮 NZ↔ND 的前提，是先把专家边界、存储生命周期和覆盖顺序逐一卡稳。后续如果要继续优化 P2P 提交或本卡重排，都可以直接站在这份共享存储视图上往前推。

代码与数值来源集中整理在[本文配套证据索引](../../assets/ascend-eplb-physical-storage-migration/evidence.json)中。相关前置阅读可依次查看[动态专家怎样安全迁移](../distributed/ascend-dynamic-eplb-weight-migration.md)、[逐层迁移的临时显存](ascend-eplb-memory-bounded-staging.md)与[如何测 decode 的布局收益](dynamic-eplb-decode-benefit-measurement.md)；关于原位更新如何与图回放配合，见[图捕获以后，为什么还能改权重，却不能随便换张量？](graph-capture-tensor-storage.md)。如需回到系列目录，可[返回 EPLB 专题](../distributed/eplb-study-guide.md)。

# 昇腾 910B / 910C（910_93）到 Ascend 950（950PR / 950DT）型号与超节点完全导览

刚接手昇腾集群的大模型工程师，十个里有九个会在第一天被名字绕晕。机房同事说给你分了一台“8 卡 Atlas A3 910C 机器”，登上去敲一行 `npu-smi info`，屏幕却赫然列出 `16` 张卡，芯片型号写着 `Ascend910_93`；点开 SGLang 或 CANN 算子源码，里面既不叫 910C 也不叫 A3，而是满屏 `DAV_2201`、`ASCEND910B`、`arch22` 和 `dav-c220`；隔壁机柜又来了新一批 `Ascend 950PR` 和 `Ascend 950DT`，代号一下跳成了 `Atlas A5`、`DAV_3510`、`arch35`，整排机柜还连成了一个叫 `SuperPoD` 的超节点。

把营销名、服务器代际、软件 `SocVersion`、微架构号和集群拓扑这五层拆开对齐，整条昇腾硬件谱系其实非常清晰。下面对照《昇腾 950 NPU 架构白皮书》、CANN 平台映射表以及 SGLang 昇腾后端的真实检测代码，把从 `910B`、`910C（910_93）` 到 `Ascend 950（950PR / 950DT）` 以及两代超节点一次理顺。

<details markdown="1">
<summary>规格与源码基线说明</summary>

文中微架构参数与芯片型号映射核对自《昇腾 950 NPU 架构白皮书》（表 3-1 与表 4-2）及 CANN `platform_config/*.ini` 平台配置；SGLang 运行时架构判定逻辑核对自 `sgl-project/sglang@0386fe33ee504d095f35cb6c0debd0efd1eeef14`（`python/sglang/srt/hardware_backend/npu/utils.py`）；CloudMatrix 384（Atlas 900 A3 SuperPoD）与 Atlas 950 SuperPoD 集群参数取自华为公开技术发布资料。

</details>

## 先拆名字迷宫，为什么同一颗芯片会有五套代号

昇腾生态里之所以“一颗芯片五个名字”，是因为销售侧、系统软件侧、编译器侧和开源算子仓各自沿用了不同的命名体系。把它们列成一张对照表，以后不管在机房工单、CANN 日志还是 CMake 报错里见到哪个词，都能一秒对上号：

| 服务器代际 | 常见称呼与芯片型号 | CANN 运行时 `SocVersion` | 微架构 `NpuArch` | `__NPU_ARCH__` 宏 | 算子仓简写 / 编译 `arch-token` |
| --- | --- | --- | --- | --- | --- |
| Atlas A2 | `Ascend 910B`（`910B1~B4`、`910B2C`） | `ASCEND910B` | `DAV_2201` | `2201` | `arch22` / `dav-c220` |
| Atlas A3 | `Ascend 910C`（软件型号 `Ascend910_93`） | `ASCEND910B` | `DAV_2201` | `2201` | `arch22` / `dav-c220` |
| Atlas A5 推理 | `Ascend 950PR`（Prefill / 推荐） | `ASCEND950` | `DAV_3510` | `3510` | `arch35` / `dav-c310`（内部宏 `__DAV_C310__`） |
| Atlas A5 训推 | `Ascend 950DT`（Decode / 训练） | `ASCEND950` | `DAV_3510` | `3510` | `arch35` / `dav-c310`（内部宏 `__DAV_C310__`） |

![昇腾芯片五套命名对照图：产品代际、型号、SocVersion 与微架构号](../../assets/ascend-910b-910c-950-models-and-superpod-guide/01-ascend-naming-and-arch-map.svg)

这张表里藏着两个新人最常中招的“一对多”映射关系：

1. **`Ascend 910C`、`Ascend910_93` 和 `Atlas A3` 说的是同一代硬件，而且微架构和 `910B` 同属 `DAV_2201`**。你在 `npu-smi` 或 CANN 日志里永远看不到“910C”这三个字，它对应的软件名字是 `Ascend910_93`；更微妙的是，CANN 运行时查询 `SocVersion` 时，`"Ascend910_93"` 会直接映射回 `SocVersion::ASCEND910B`，微架构同样是 `DAV_2201`。写 Ascend C 算子时，910B 和 910C 共享同一份 `arch22`（`dav-c220`）编译产物。
2. **`Ascend 950PR` 和 `Ascend 950DT` 同属 `DAV_3510`（`arch35`）**。两者指令集、片上缓存架构和 `dav-c310` 编译器入口完全一致，差异不在算子编程模型，而在芯片外部的显存规格、带宽档位与核数分档。

记住一条总纲就够了：**聊采购和机房拓扑时看 `A2 / A3 / A5` 和 `910B / 910C / 950PR / 950DT`；聊算子兼容性、编译分支和底层能力时，只看 `DAV_2201（arch22）` 和 `DAV_3510（arch35）` 两个大代际**。

## 从 910B 到 910C（910_93），为什么同属 DAV_2201 却改写了部署拓扑

既然 910B 和 910C（`910_93`）单颗计算芯片（Die）的微架构都是 `DAV_2201`（以典型量产 SKU `Ascend910B2` 为例：单 Die 含 `24` 个 CubeCore、`48` 个 VectorCore，`1.8 GHz`，`192 MB` L2，`64 GB` HBM，原生加速 FP16 / BF16 / INT8），那 910C 究竟升级了什么？

答案是**双 Die 合封 + 超节点级互联**。910B 是单颗 Die 独立封装，一颗物理芯片占 `64 GB` 显存，常规 Atlas A2 服务器装 8 颗 910B，系统里清清楚楚就是 8 张逻辑卡（`NPU 0..7`），总显存 `512 GB`，机内靠 HCCS 互联。

到了 910C（`Ascend910_93` / Atlas A3），华为把两颗完全对等的 `DAV_2201` 计算 Die 封装进了同一块基板，单颗物理封装的指标直接翻倍：**总显存 `128 GB`（每 Die `64 GB`），合并显存带宽约 `3.2 TB/s`，单封装稠密 FP16/BF16 算力约 `800 TFLOPS`**。

![910B 单 Die 与 910C 双 Die 封装逻辑卡拓扑差异图](../../assets/ascend-910b-910c-950-models-and-superpod-guide/02-910b-vs-910c-dual-die-topology.svg)

这个封装变化带来了一个部署时必须刻在脑子里的事实：**在操作系统、`npu-smi` 和 PyTorch（`torch.npu.device_count()`）眼里，910C 的每一颗 Die 都会暴露成 1 张独立的逻辑 NPU**。

也就是说，一台装了 8 颗 910C 物理芯片的 Atlas A3 服务器，进系统之后你会看到 **`16` 张逻辑卡（`NPU 0..15`）**，总显存 `1,024 GB`。其中相邻的偶/奇逻辑卡（`0-1`、`2-3`、……、`14-15`）住在同一颗物理封装里，彼此走高速片间互联（Die-to-Die）；跨封装则走高速 UnifiedBus / HCCS 互联。起服 SGLang 时，以前在 8 卡 A2 上配 `--tp 8` 或 `--ep-size 8`，搬到 8 芯片 A3 上自然就能拉满 `--tp 16` 或 `--dp-size 16 --ep-size 16`，做 CPU 绑核、NUMA 亲和和显存规划时也要一律按 `16` 个逻辑 Rank 来算，千万别按“8 张卡”把显存和并行度全算少一半。

## 跨代跳到 Ascend 950（DAV_3510），芯片内部改了哪五件大事

如果说 910B 到 910C 是同架构下的“双芯合封 + 集群扩域”，那从 `DAV_2201` 跳到 **`Ascend 950（DAV_3510 / Atlas A5）`**，就是一次实打实的底层微架构大换代。它保留了昇腾标志性的 `CubeCore : VectorCore = 1 : 2` 分离式 AI Core 骨架，但把大模型推理最卡脖子的五块短板一口气全改了：

![从 DAV_2201 到 DAV_3510：Ascend 950 五大底层架构跨越图](../../assets/ascend-910b-910c-950-models-and-superpod-guide/03-dav2201-vs-dav3510-microarch-leap.svg)

1. **Cube 单元原生接入 FP8、MXFP8、MXFP4 与 HiF8**。`DAV_2201` 没有原生 FP8 / FP4 硬件指令，跑 DeepSeek 官方 FP8 权重只能转 ModelSlim `W8A8_DYNAMIC`（INT8）；`DAV_3510` 去掉了旧的 4:2 结构化稀疏，直接把原生低比特微缩放浮点做进了 Cube MMAD。以 `Ascend 950DT` 三档核数（`36 / 32 / 28` Cube 核）为例，官方白皮书标称 BF16 算力 `486 / 432 / 378 TFLOPS`，FP8 / MXFP8 / HiF8 算力翻倍到 `973 / 865 / 756 TFLOPS`，MXFP4 再翻倍到 `1,946 / 1,730 / 1,513 TFLOPS`（近 `2 PFLOPS`）。
2. **片上缓存扩容并打通 Cube ↔ Vector 片上直连**。`DAV_3510` 把 `L0C` 从 `128 KB` 翻倍到 `256 KB`，`BT`（Bias Table）从 `1 KB` 扩到 `4 KB`，单个 AIV 的用户可用 `UB` 从 `192 KB` 提到 `248 KB`（提醒一个常被读混的口径：白皮书里写的 `512 KB per AI Core` 是 `1 AIC + 2 AIV` 一整个核组的物理合计，两个 AIV 各自物理 `256 KB` 且完全独立不可共享，扣掉 `8 KB` 系统预留就是单 AIV `248 KB`）。同时新增了 **`L0C → UB`（支持随路量化）** 和 **`UB ↔ L1`** 片上直通通路，Cube 算完的矩阵结果不用再绕道片外 GM/L2 就能直接递给 Vector 做激活或量化，整条融合算子链的访存压力大降。
3. **Vector 引擎升级为 `SIMD-Regbase`（乱序双发）+ `SIMT` 混合架构**。`DAV_2201` 的 Vector 是纯 `SIMD-Membase`，指令直接读写 UB 地址，碰上带分支、查表、变长 Top-K 采样这类标量逻辑就很难写快；`DAV_3510` 一边引入向量寄存器组和乱序双发（`SIMD-Regbase`），一边加上了类 GPU 的 `SIMT` 线程块与 Warp 调度器。这也是为什么 DeepInfer 能在 950DT 上用 TileLang 的 `SimdVF / SimtVF` 写出免除法量化和无状态批不变采样等 33 个高性能自定义核。
4. **同步机制换代为 `BufferID`，搬运新增 `NDDMA`**。以前手写 Ascend C 要小心翼翼配对 `set_flag / wait_flag` 防死锁，如今 `DAV_3510` 用更轻量的 `BufferID` 替代强配对同步，并加入了硬件原生的高维跨步搬运引擎 `NDDMA`（带 ND-DMA Cache），处理 MoE 专家拼接、KV 分页这类高维非连续切片轻松得多。
5. **硬件原生 `CCU` 通算融合单元 + `2 TB/s` UnifiedBus**。芯片内置专职通信与计算协同的 `CCU` 单元，配合单芯片双向 `2 TB/s` 的 UnifiedBus，让 AllGather/ReduceScatter 通算重叠、AIV 侧直调 UDMA 单边 `GET` 拉取远程权重与 KV Cache 成了原生硬件通路，不再需要把宝贵的算力核拴死在通信搬运上。

## 同是 Ascend 950，为什么分成 950PR 和 950DT 两颗芯片

第一次看 Ascend 950 产品线，很多人会疑惑：既然 `950PR` 和 `950DT` 都是 `DAV_3510`，算子代码都能通用，华为为什么非要流片做成两颗型号？

把大模型推理的 **Prefill（首字填充）** 和 **Decode（逐字生成）** 放到 Roofline 模型里算一笔账，答案瞬间就透明了：

| 核心规格（据 950 白皮书表 3-1） | `Ascend 950PR`（Prefill / 推荐） | `Ascend 950DT`（Decode / 训练） |
| --- | --- | --- |
| 华为自研内存栈 | **`HiBL 1.0`**（高性价比大容量） | **`HiZQ 2.0`**（超高带宽） |
| 显存容量与带宽 | `128 GB @ 1.6 TB/s`（Server）<br>`112 GB @ 1.4 TB/s`（PCIe） | `144 GB / 96 GB @ 4.0 TB/s` |
| 核心分档（Cube / Vector） | `32/64`（Server）、`28/56`（PCIe） | `36/72`、`32/64`、`28/56` |
| L2 Cache | `128 MB` / `112 MB` | `128 MB` |
| Vector FP16/BF16 算力 | `54 / 47 TFLOPS` | `60 / 54 / 47 TFLOPS` |
| 主攻负载 | 大模型 Prefill、多模态 ViT、推荐系统 | 大模型 Decode、预训练与后训练 |

![为什么 Ascend 950 拆成 950PR 和 950DT：把 PD 分离做进芯片选型](../../assets/ascend-910b-910c-950-models-and-superpod-guide/04-950pr-vs-950dt-pd-hardware-split.svg)

两颗芯片最核心的分水岭，就是内存带宽差出了整整 **2.5 倍（`1.6 TB/s` vs `4.0 TB/s`）**。

- **看 Prefill 阶段**。一次把几千上万个输入 Token 打包送进矩阵乘，权重只从显存读一遍就要乘上几千行输入，算术强度动辄超过 `1,000 FLOPs/Byte`，死死卡在 Cube 算力上限上，根本吃不满 `4.0 TB/s` 显存带宽。给 Prefill 池全配高价的高带宽内存纯属浪费。`Ascend 950PR` 换上自研 `HiBL 1.0` 内存，用 `1.6 TB/s` 带宽稳稳喂饱高算力 Cube，同时给足 `128 GB` 大显存来扛超长上下文和多模态视觉特征，把 Prefill 的单位算力成本压到最低。
- **看 Decode 阶段和训练阶段**。Decode 每生成一个 Token 都要把整套活跃权重和历史 KV Cache 从显存完整扫一遍，算术强度低到个位数，完完全全卡在显存带宽上。拿一个每步需读取 `100 GB` 权重和 KV 的场景算笔直白账：在 `1.6 TB/s` 的 `950PR` 上，光读数据下限就要 `100 / 1.6 = 62.5 ms`；换到 `4.0 TB/s` 的 `950DT`（`HiZQ 2.0`），读取下限直接压到 `100 / 4.0 = 25.0 ms`，硬生生快了 `2.5` 倍。

这等于华为直接**把 PD 分离（Prefill-Decode Disaggregation）从软件调度下沉成了硅片级的硬件分工**：机房里用 `950PR` 组 P 池扛大吞吐首字计算，算完的 KV Cache 顺着 `2 TB/s` UnifiedBus 直传给 `950DT` 组的 D 池做低延迟吐字，每张卡的每一分成本都花在刀刃上。

## 什么是昇腾超节点（SuperPoD），从 CloudMatrix 384 到 Atlas 950 SuperPoD

聊完单颗芯片，最后看大家讨论最多的词：**超节点（SuperPoD）**。

为什么传统“单机 8 卡 + 机间 RoCE 以太网”的机房架构，碰到 DeepSeek-V3/V4 这类 600B+ 超大 MoE 模型就变得处处掣肘？因为在传统架构里，卡间的高速互联（HCCS / NVLink）只覆盖单机 8 张卡；一旦并行度跨出第 8 张卡，通信立刻从高速 Scale-Up 总线跌落到延迟高得多、带宽窄得多的 Scale-Out 以太网。你想做 `EP64` 甚至 `EP320` 大专家并行，每次 MoE 的 AllToAll 通信都在跨机以太网上堵成一锅粥；你想在 P 池和 D 池之间秒级搬运几百 MB 的长上下文 KV Cache，也会撞上跨机网卡瓶颈。

昇腾超节点要解决的就是这道“8 卡断崖”：**通过自研的灵衢互联协议 UnifiedBus（UB），把跨几十上百个机柜的数百乃至数千颗 NPU 连成一张全对等、内存语义的超高带宽 Scale-Up 大网，让整片机柜在软件眼里像一台共享大内存的超级计算机**。

![昇腾超节点演进：从传统 8 卡机柜、CloudMatrix 384 到 Atlas 950 SuperPoD](../../assets/ascend-910b-910c-950-models-and-superpod-guide/05-superpod-cloudmatrix384-vs-atlas950.svg)

目前昇腾超节点已经清晰演进出两代标志性形态：

1. **CloudMatrix 384（Atlas 900 A3 SuperPoD，910C 时代）**。整套超节点塞进 `16` 个机柜（`12` 个液冷计算柜 + `4` 个总线交换柜），把 **`384` 颗 Ascend 910C（对应 `768` 颗逻辑 Die）** 和 `192` 颗鲲鹏 920 CPU 用全光/电混合 UnifiedBus 拉成全互联大域。整机聚合 **`49.2 TB` HBM**、约 **`1.2 PB/s`** 聚合显存带宽、约 **`307.2 PFLOPS`** FP16/BF16 算力，每颗 910C 的双向 UB 带宽约 **`784 GB/s`**。靠着这个 384 卡平面大域，DeepSeek 671B 模型可以在一个超节点里轻松摊开 `EP64 / EP128 / EP320`（每张逻辑卡只放一两个专家），同时在同一个 UB 域里灵活切出 P 池和 D 池并直接池化共享 KV Cache。
2. **Atlas 950 SuperPoD（Ascend 950 时代）**。规模直接跃升一个数量级，单超节点最高容纳 **`8,192` 颗 Ascend 950DT**（`128` 个计算柜 + `32` 个通信柜），聚合 **`1,152 TB`** 超大 HBM 内存池；单芯片双向 UnifiedBus 带宽从 910C 的 `784 GB/s` 暴涨到 **`2 TB/s`**，整套超节点总互联带宽高达 **`16 PB/s`**，峰值算力冲到约 **`8 EFLOPS`（FP8）** 与 **`16 EFLOPS`（MXFP4）**。千卡级的专家并行、万亿参数训练的超大通信域以及全局内存池化，都可以全部留在同一个高速 Scale-Up 平面里完成。

换个接地气的比喻：传统集群是“几百套独立小公寓靠狭窄走廊相连”，单卡再强也施展不开超大 MoE；超节点则是把隔断墙全拆掉，用 UnifiedBus 铺成一块能容纳 384 到 8,192 颗芯片的大平层，靠**系统级互联放大整个集群的有效吞吐**。

## 进机房和写代码怎么认卡、怎么选型

拿到一台新昇腾机器，第一步别急着凭口头信息改启动脚本，先用三段真实代码把硬件身份核实清楚：

```python
# 1. SGLang 运行时区分 arch22 (910B/910C) 与 arch35 (Ascend 950) 的真实写法
# 源码位置: python/sglang/srt/hardware_backend/npu/utils.py
import acl, torch
from torch_npu.npu._backends import get_soc_version

print("logical NPU count:", torch.npu.device_count())      # 8 芯 910C 会打印 16
print("is arch22 (2201) :", acl.rt.get_device_info(0, 601) == (2201, 0))
print("is arch35 (3510) :", acl.rt.get_device_info(0, 601) == (3510, 0))
print("is Ascend 950+   :", get_soc_version() >= 260)      # ASCEND_950_SOC_VERSION = 260
```

在 SGLang [`utils.py`](https://github.com/sgl-project/sglang/blob/0386fe33ee504d095f35cb6c0debd0efd1eeef14/python/sglang/srt/hardware_backend/npu/utils.py#L29-L95) 里，`is_npu_arch22()` 和 `is_npu_arch35()` 就是靠 `acl.rt.get_device_info(0, 601)` 返回的 `2201` 与 `3510` 来切分整套算子后端的。如果你在写 C++ Ascend C Tiling 代码，同样不要硬编码核数、UB 大小或 L2 容量，统一调用 `PlatformAscendC::GetCurNpuArch()`、`GetCoreNumAic()`、`GetCoreNumAiv()` 和 `GetCoreMemSize()` 动态读取，同一份算子就能无缝跑在 950PR 的 28/32 核和 950DT 的 28/32/36 核各档 SKU 上。

![昇腾上机认卡代码与四款主力芯片部署选型速查图](../../assets/ascend-910b-910c-950-models-and-superpod-guide/06-chip-detection-and-selection-guide.svg)

最后给出一份四款主力芯片的直接选型口诀：

- **手头是 `Ascend 910B（Atlas A2）`**。单机 8 卡、每卡 `64 GB`，最适合 `7B~72B` 模型或中小规模微调推理。量化死守 ModelSlim **`W8A8_DYNAMIC`（INT8）**，不要往 910B 上硬塞社区原生 FP8 权重（反量化回 BF16 会撑爆 64 GB 显存）。
- **手头是 `Ascend 910C（910_93 / Atlas A3 / CloudMatrix 384）`**。时刻牢记 **1 物理封装 = 2 逻辑卡**，8 芯片节点按 16 卡规划并行度和绑核；量化依然以 **`W8A8_DYNAMIC`** 为主力，在超节点内果断开启大 EP（EP32/EP64+）与 PD 分离，把 `784 GB/s` 的 UnifiedBus 吃满。
- **手头是 `Ascend 950PR`**。把它精准放在 **PD 分离的 Prefill 池**、多模态 VLM 视觉编码或者大规模推荐排序场景，搭配 **`W8A8_MXFP8` / `W4A8_MXFP`**，用 `128 GB` 显存和低内存成本把首字算力性价比拉到最高，别让它去扛低延迟大批量 Decode。
- **手头是 `Ascend 950DT` 或 `Atlas 950 SuperPoD`**。把它放在 **Decode 池** 和大规模训练主力位置，配齐 **`W4A8_MXFP` / `W4A4_MXFP4` + `MXFP8 KV Cache` + 硬件 CCU / UDMA 单边通信**，让 `4.0 TB/s` 显存带宽、`1,946 TFLOPS` MXFP4 算力和 `2 TB/s` UnifiedBus 一起发力。

## 延伸阅读

认清芯片型号、架构代际和超节点拓扑之后，可以顺着下面几篇继续往片上微架构、软件栈、量化打包与通信融合深挖：

- 钻进单颗 AI Core 内部看 Cube / Vector / Scalar、L1/L0/UB 双缓冲手算和 `DAV_2201 -> DAV_3510` 微架构细节：[昇腾 NPU 架构完全入门：Cube / Vector / Scalar、UB / L1 片上内存、MTE 搬运与 HCCS 怎么协同工作](ascend-npu-architecture-primer.md)。
- 沿着一行矩阵乘法串起 PyTorch `PrivateUse1`、`torch_npu`、`op-plugin` 与 ACLNN 两段式：[CANN、torch_npu、op-plugin 与 ACLNN 入门：一行 PyTorch 代码是怎么一路落到昇腾 AI Core 上的](cann-torch-npu-op-plugin-aclnn-primer.md)。
- 深入理解 910C 上 `W8A8_DYNAMIC` 到 950 上 `W4A8_MXFP / MXFP4` 量化工具链与 `FRACTAL_NZ` 打包：[昇腾大模型量化工具链入门：ModelSlim、W8A8 / W8A8_DYNAMIC / MXFP4 与 FRACTAL_NZ 权重打包](ascend-quantization-modelslim-fractal-nz-primer.md) 和 [昇腾内存格式与张量存储入门：ND、FRACTAL_NZ、5HD 与 32 字节对齐为什么总让你踩坑](ascend-memory-formats-nd-fractal-nz-5hd-alignment-primer.md)。
- 拆解 910C 与 950 三代 MC2 通算融合路线以及 950DT 真实生产级算子与图优化源码：[昇腾 HCCL 集合通信与 MC2 通算融合入门](ascend-hccl-and-mc2-fusion-primer.md) 和 [DeepInfer 的 Ascend 950DT 源码拆解：对照 SGLang 最新主线与在途 PR，哪些优化还值得迁？](../performance/deepinfer-ascend-950dt-to-sglang-porting-analysis.md)。

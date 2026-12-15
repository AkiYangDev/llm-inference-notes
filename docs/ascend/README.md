# Ascend 部署

运行环境、模型部署、量化执行、设备后端与故障排查。对外统一使用 Ascend 910C 作为主要硬件称呼。

## 算子与量化

- [昇腾 910B / 910C（910_93）到 Ascend 950（950PR / 950DT）型号与超节点完全导览](ascend-910b-910c-950-models-and-superpod-guide.md)：昇腾全代际型号与超节点全景入门，对照《昇腾 950 NPU 架构白皮书》与 `sgl-project/sglang@0386fe33`，配 6 张自绘深浅色 SVG 理清 A2/A3/A5 与 `DAV_2201/3510` 五套命名、910C（`910_93`）双 Die 暴露 2 逻辑卡拓扑、`DAV_3510` 五大微架构跨越、950PR（`1.6 TB/s`）与 950DT（`4.0 TB/s`）PD 分工、CloudMatrix 384 到 Atlas 950 SuperPoD 超节点及上机认卡选型指南。
- [昇腾 NPU 架构完全入门：Cube / Vector / Scalar、UB / L1 片上内存、MTE 搬运与 HCCS 怎么协同工作](ascend-npu-architecture-primer.md)：零基础与 CUDA 迁移入门，配 6 张自绘深浅色 SVG 与 1 张软件栈图讲清 1:2 分离式 AI Core（Cube/Vector/Scalar/MTE）、L1/L0/UB 精确容量与双缓冲手算、`FRACTAL_NZ` 分形布局、910B/910_93 到 Ascend 950 五处微架构升级、AI CPU 回退、MC2 通算融合与 HCCS/RoCE 互联。
- [CANN、torch_npu、op-plugin 与 ACLNN 入门：一行 PyTorch 代码是怎么一路落到昇腾 AI Core 上的](cann-torch-npu-op-plugin-aclnn-primer.md)：昇腾软件栈零基础入门，配 6 张自绘深浅色 SVG 沿着 `y = torch.matmul(x, w)` 拆清六层调用链、`PrivateUse1` 与异步 `TaskQueue`、`op-plugin` 路由与隐式 `npu_format_cast`、ACLNN 两段式与 Executor Cache、`sgl-kernel-npu` / TileLang 三路接入及四类高频报错定位。
- [昇腾 ACL Graph（NPUGraph）入门：录制、重放、Workspace 静态化与 Update 机制怎么避免碎图](ascend-acl-graph-npugraph-primer.md)：昇腾静态图专项入门，对照 `sgl-project/sglang@0386fe33` 与 6 张自绘深浅色 SVG 拆清 Eager / 碎图 / 全图时间线差异、2 轮预热与 `auto_dispatch_capture`、FIA `get_max_workspace` 与 `.out` 静态化、`graph.update` 必传 Python `list` 与 `_rebind_fence` 事件护栏、多档共享显存池及五类碎图避坑。
- [昇腾 HCCL 集合通信与 MC2 通算融合入门：HCCS、RoCE、通信域拆分与 AllGather / ReduceScatter 融合原理](ascend-hccl-and-mc2-fusion-primer.md)：昇腾多卡通信与通算融合入门，对照 `sgl-project/sglang@0386fe33` 与 6 张自绘深浅色 SVG 拆清 HCCS/RoCE 两层互联、HCCL 通信域与 `HCCL_BUFFSIZE` 显存账、`AllGatherMatmul` / `MatmulReduceScatter` 四拍重叠流水、三代 MC2 底层硬件路线及四步排障清单。
- [昇腾大模型量化工具链入门：ModelSlim、W8A8 / W8A8_DYNAMIC / MXFP4 与 FRACTAL_NZ 权重打包](ascend-quantization-modelslim-fractal-nz-primer.md)：昇腾量化工具链零基础入门，对照 `sgl-project/sglang@0386fe33` 与 6 张自绘深浅色 SVG 拆清 ModelSlim 导出到 AI Core 四阶段、`quant_model_description.json` 逐层混精度保护、静态 `W8A8` 与动态 `W8A8_DYNAMIC` 数值差异、MXFP4 双数打包进 `FRACTAL_NZ_C0_16` 与 `UE8M0` 3D 重排、910C 到 950 硬件换挡及五个高频排坑。
- [昇腾内存格式与张量存储入门：ND、FRACTAL_NZ、5HD 与 32 字节对齐为什么总让你踩坑](ascend-memory-formats-nd-fractal-nz-5hd-alignment-primer.md)：昇腾内存格式与张量存储零基础入门，对照 `sgl-project/sglang@0386fe33` 与 6 张自绘深浅色 SVG 拆清 `NPUStorageDesc` 逻辑与物理脱钩、MTE/UB/Cube 32 字节与 512 字节对齐源头、`FRACTAL_NZ` 大 N 小 Z 映射与 `[6, 17, 64]` Padding 算账、`ND / 5HD / NZ` 分工与 VLM 膨胀案例、MegaMoE/EPLB 物理字节切片及五步排障速查。
- [DeepSeek-V4 W8A8 执行链：从量化权重到 Ascend INT8 算子](deepseek-v4-w8a8-ascend-910c.md)：从官方 ModelSlim `W8A8_DYNAMIC` 配方出发，追踪 Dense / MoE 的 INT8 数据流、DeepEP INT8 dispatch、`npu_quant_matmul` 到 op-plugin / ACLNN / CANN QuantBatchMatmulV3 的真实边界。
- [DeepSeek-V4 W8A8 性能分析：小 M、NZ 布局与测量方法](../performance/deepseek-v4-w8a8-ascend-910c-performance.md)：承接 W8A8 执行链，进一步核对 DynamicQuant 小 M 并行度、WeightNz Tiling、NZ/ND A/B 与 MoE Expert-local `M_e` 性能边界。
- [SGLang 请求生命周期：从 Chat Completion 到 Ascend NPU](../sglang/sglang-ascend-request-lifecycle.md)：以 DeepSeek-V4 为例，连接请求调度、ForwardBatch / ModelRunner、Ascend 算子入口与流式输出。
- [DeepInfer 的 Ascend 950DT 源码拆解：对照 SGLang 最新主线与在途 PR，哪些优化还值得迁？](../performance/deepinfer-ascend-950dt-to-sglang-porting-analysis.md)：对照 `DeepInfer@70081482`、`sglang@c92a64a1`、`sgl-kernel-npu@2308203e` 与在途 PR，梳理 Ascend 950DT 上 10 项移植点的现状、优先级与实操坑点。

[返回仓库首页](../../README.md)

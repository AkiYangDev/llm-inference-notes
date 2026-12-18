## Model Architecture Analysis Pipeline (Separate Markdown Report)

This pipeline produces a **standalone Markdown report file** that documents the model architecture as reverse-engineered from profiling data. Read `references/architecture_report_template.md` for the full template, formatting rules, and analysis techniques.

For a standalone report, an example filename is `model_architecture_report_<profiling_dir_name>.md`.

### When to produce the architecture report

Produce a separate architecture report when the user requests it or model structure is needed to interpret a model-level trace. For bounded operator or host-gap questions, report the relevant evidence directly; do not expand into a mandatory full-model reverse-engineering task.

### Architecture Analysis Phases

#### Phase A1: FIA_TIMELINE_ANALYSIS

Use FusedInferAttentionScore (FIA) invocations as the primary structural marker:

1. Extract all FIA kernels from `kernel_details.csv` (match by name containing `FusedInferAttentionScore`)
2. Sort by `Start Time(us)`
3. Classify prefill, decode, target verification, and draft passes using runtime markers, query/KV lengths, shapes, and the actual source path. Duration is descriptive evidence, not a universal phase threshold.
4. Confirm per-pass invocation multiplicity from the source and trace, including split attention, CP/DP copies, and fused paths, before using counts to infer pass boundaries.
5. Identify phase transitions by timestamp gaps between prefill and decode FIA clusters

#### Phase A2: PASS_BOUNDARY_DETECTION

For each forward pass, determine:
- FIA index range (e.g., #0–#94)
- Time span (absolute timestamps)
- Wall time from first kernel to last kernel
- Average prefill FIA duration
- Total kernel count

Cross-pass variation (FIA duration, wall time) should be noted — it may reveal KV cache growth or memory pressure effects.

#### Phase A3: LAYER_CLASSIFICATION

For each layer (delimited by consecutive FIA invocations), extract the kernel sequence and classify:

| Classifier kernel | Layer type |
|---|---|
| No MoE markers (no MoeGatingTopK, no DFC, no GroupedMatmul) | **Dense** |
| DispatchFFNCombine present | **MoE+DFC** |
| GroupedMatmul + alltoallv present (no DFC) | **MoE+GMM** |
| Sampling ops (ArgMax, rejection_*) present | **includes decode/sampling logic** |

Build a summary table: Layer Type | Layer Range | Count | Characteristics

#### Phase A4: CROSS_VERIFICATION

Count key ops per pass and verify they match the layer classification:
- Reconcile FIA count with the source-confirmed number of calls per layer, pass, rank, and attention path; do not assume one call per layer
- DispatchFFNCombine count should match MoE+DFC layer count
- GroupedMatmul count should match MoE+GMM layers + decode layers
- MoeGatingTopK count should match all MoE layers (DFC + GMM + decode)

Discrepancies indicate classification errors — resolve before proceeding.

#### Phase A5: PER_LAYER_SUBSTRUCTURE

For EACH distinct layer type, analyze the kernel execution sequence:

1. Group kernels by functional role (attention, projection, TP comm, MoE routing, expert dispatch, expert FFN, post-MoE norm, next-layer prep, EP comm, sampling)
2. Measure wall time per functional group
3. Identify which stream each group runs on
4. Compute timing breakdown: Component | Wall time | Share of layer
5. Note anomalies specific to the layer type (warm-up overhead in layer 0, extra kernels in transition layer, AICPU ops that should be on AI_CORE)

Present as kernel sequence trees with timing annotations and stream labels. See the template for the exact tree notation format.

#### Phase A6: DECODE_ANALYSIS

Decode layers require separate analysis because they have fundamentally different cost profiles:
- Compare FIA duration within this actual workload after phase labels are independently established; example timings do not identify the phase
- Communication (especially all-to-all for EP) often dominates
- Expert compute shifts from fused (DFC) to explicit (GroupedMatmul)

Produce a dominant costs table and explain why the cost profile differs from prefill.

#### Phase A7: COMMUNICATION_PIPELINE

Document the multi-stream overlap strategy:
1. Map each stream to its purpose (main compute, AI_CPU comm, HCCL, alltoall)
2. Measure overlap ratios between streams
3. Draw an ASCII pipeline diagram showing how communication hides behind compute
4. Compute what fraction of total communication is hidden (overlapped)
5. Explain the kernel_sum >> wall relationship

#### Phase A8: ARCH_REPORT_RENDER

When an architecture report is relevant, use `references/architecture_report_template.md`. The sections below are a menu: include applicable sections and state evidence gaps, without manufacturing missing structure:

1. Configuration Context
2. Model Architecture Determination (evidence chain table)
3. Forward Pass Boundaries (per-pass table)
4. Layer Classification (type table)
5. Cross-Verification Table
6. Per-Layer Sub-Structure (kernel sequence trees + timing breakdowns for EACH layer type)
7. Decode Phase Analysis (dominant costs + prefill vs decode comparison)
8. Communication Pipeline Structure (stream table + ASCII pipeline diagram)
9. Layer-to-Layer Variation (comparative table)
10. Model Architecture Summary (ASCII model diagram + execution timeline)

#### Phase A9: ARCH_REPORT_SAVE

For a requested file, follow the project naming convention.

---

- Produce a separate model architecture report only when it is relevant to the requested analysis.
- Include per-layer sub-structure when layers are reliably mapped and this detail helps answer the request.
- Explain how markers support the layer count and pass structure. Tables help when comparing multiple signatures.
- **Always cross-verify** op counts against layer classification before finalizing the architecture report. Discrepancies must be resolved or explicitly noted.

## Recommendations

For structured output, use the requested schema. Otherwise describe the evidence and the smallest useful next step.

Common follow-up patterns:
- High bubble + missing stacks → re-profile with `with_stack=true`
- Missing shapes + unstable grouping → `record_shapes=true`
- High host risk + low evidence → host-side sampling / thread view
- High wait pollution → check communication and sync paths
- Large inter-structure bubble → check host-side layer dispatch latency

## Local interpretation notes

Use existing traces first; propose additional collection only when it can resolve a consequential evidence gap. Kernel duration sums and duration-plus-wait sums are diagnostic aggregates, not elapsed critical-path time. Threshold labels are screening heuristics, not causal proofs. A missing or truncated capture can invalidate apparent device-idle gaps.

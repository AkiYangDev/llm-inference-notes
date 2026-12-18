# Numerical and metamorphic tests

Use this reference when a kernel or inference-path test has a meaningful relation
between transformed inputs. Existing examples and a small standalone harness may
be sufficient; this workflow does not require adding Hypothesis or running a model.

## Define the comparison contract

Separate mathematical correctness within a justified tolerance, repeatability for
identical inputs and state, invariance under batch/chunk changes, and end-to-end
token or quality agreement. Passing one does not establish the others.

Use bitwise equality only when the implementation promises it or the data is exact
under the specified operations. Do not silently tighten an ordinary numerical API
to that contract, or loosen an explicit batch-invariant contract to `allclose`.
Record dtype, accumulation/reference precision, non-finite behavior and tolerance.

## Useful relations, with preconditions

| Transformation | Relation to check | Preconditions |
|---|---|---|
| Insert the same row into different batches | Selected output agrees under the chosen contract | Rows are mathematically independent; no intended batch statistics or cross-row state |
| Permute rows | Output follows the same permutation | Permute masks, lengths, indices and row-associated state together |
| Split/merge chunks | Reassembled output satisfies the contract | Preserve logical positions, attention visibility and cache/state transition semantics |
| Replay a graph with changed inputs | Each replay agrees with the corresponding eager/reference result | Update captured buffers correctly; preserve geometry; synchronize observation |
| Cross a tile/capacity boundary | Each output matches an independent reference; guards remain intact | Inputs are valid for the documented domain; guard allocation makes the probe safe |
| Change physical padding or legal tile geometry | Valid outputs satisfy the same mathematical contract | Preserve the logical values, positions, visibility and state; do not demand bitwise reduction equivalence without a promise |

BatchNorm training or an attention operation across the tested dimension is not a
row-independent function. A failed relation may reveal an invalid property rather
than a kernel bug. Never reorder a reduction and assume exact floating-point equality.

For changed-input graph replay, use inputs with distinguishable expected outputs,
snapshot outputs before the next replay overwrites captured buffers, and check
each result against its own input. Comparing two aliases of the last output can
pass while proving nothing.

## Choose discriminating inputs

Pin boundary cases derived from the actual tile or capacity: zero where supported,
one, boundary minus one, boundary, boundary plus one, and a mixed-row tail case.
Include nonconstant values so an offset bug cannot hide behind identical rows.
Test masks and non-finite values only according to the operation's defined domain.

Use an independent indexing oracle or separately derived reference where possible.
Avoid copying the optimized code's tiling or offset formula into the oracle. High
precision is useful for numerical comparison, but it does not define every backend's
rounding contract and a small maximum error does not establish task quality.

## Selection and padding properties

For a finite largest-k contract with enough valid inputs, check output count, valid
unique indices, values matching those indices, the selected/unselected threshold,
and sorting only if promised. Tied values may admit different valid index sets;
compare the contract rather than exact index equality to one arbitrary reference.
Missing a strictly better valid candidate is still an error, not a tie allowance.

Pin non-power-of-two k, valid candidates arriving in later chunks, and boundaries
that actually require replacement. Constant inputs or fewer candidates than k can
hide a selection defect. Padding neutral for one reduction may contaminate the
next; mask loads alone do not establish reduction validity. Empty/all-masked and
NaN/Inf cases follow the API's defined domain, not an invented universal result.

See [Triton load semantics](https://triton-lang.org/main/python-api/generated/triton.language.load.html)
and [PyTorch topk tie behavior](https://docs.pytorch.org/docs/2.15/generated/torch.topk.html).

## Budget and failure triage

Start with the smallest counterexample and reuse unaffected evidence. A model load,
NPU run or profiler capture needs the task's existing authorization; generating a
test plan does not provide it. Do not run thousands of device cases merely because
that is a property-testing default.

When a relation fails, verify its preconditions, input/state identity and observation
method before assigning cause. Keep batch-dependent arithmetic distinct from
run-to-run nondeterminism, and preserve the shrunk failing input for repair.

## Sources

- [PyTorch Numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html): mathematically equivalent batched and sliced computations need not be bitwise identical.
- [Thinking Machines: Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/): batch invariance is distinct from repeatability for a fixed computation. Its GPU implementations do not establish Ascend API support.

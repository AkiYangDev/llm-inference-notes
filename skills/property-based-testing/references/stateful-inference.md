# Stateful inference tests

Use when correctness depends on the history of calls, not just the current input.
A few explicit sequences may be enough; do not add a state-machine framework for
a simple example. With an existing Hypothesis setup, rules can generate actions
as well as values and shrink a failure to a short action sequence.

## Model the state that matters

Identify operations, legal transitions, owners and observable invariants. Separate
intended persistent state (cache contents, allocation ownership, captured buffers)
from accidental state leakage. Reset to the same known initial state per independent
trial; preserve the history inside a trial. Resetting between every action can hide
the very bug being tested.

For caches, state what is cached: compiled code, tiling, metadata, storage or output.
The property is that equal keys imply the cached artifact is valid for reuse, not
that every argument must be in the key. Include device, dtype, layout, scalar or
version only where it influences that artifact or its lifetime. Hashing all tensor
values is not required for a value-independent tiling cache.

## Choose short, discriminating sequences

| Sequence | What it can expose | Necessary control |
|---|---|---|
| A → B → A | Incomplete keys, stale metadata, overwritten shared resources | A and B differ in one relevant dependency and have independently checked expectations |
| Cold → warm → changed configuration | Reuse differs from first-use behavior | Keep the same stateful instance and identify intended cache invalidation |
| Capture A → capture B → replay A/B interleaved | Captured resources alias later state | Observe each graph against its own inputs and save independent output snapshots |
| Allocate → use → release → reallocate | Lifetime and reuse mistakes | Follow the API's legal completion and ownership rules; no intentional use-after-free |
| Destroy → recreate → execute | State outlives its intended owner | Verify teardown actually completed and no other permitted owner remains |

Use data whose reference outputs differ so stale-input or stale-output behavior
cannot pass accidentally. Validate the oracle's model of state separately: a cache
may legally retain entries, training statistics may intentionally evolve, and a
documented rejection is not an implementation failure.

## Budget and observation

Start with targeted local sequences and existing artifacts. A CPU cache-key model
can prove aliasing in that model, not numerical failure on an NPU. Do not clear
production caches, destroy live graphs or restart services to obtain a clean state.
Device concurrency, streams and allocator reuse require their actual runtime
semantics and authorization, not a fabricated Python simulation.

Save the failing sequence, initial state, input/config identity, observation points
and comparison contract. An unexpected exception caused by an invalid transition
is a bad test input or unresolved reduction, not automatically the target defect.

## Sources

- [Hypothesis stateful tests](https://hypothesis.readthedocs.io/en/latest/stateful.html): generate and shrink sequences of interacting actions.
- [Bazel hermeticity](https://bazel.build/basics/hermeticity): input identity and dependency isolation as a transferable model for artifact reuse.

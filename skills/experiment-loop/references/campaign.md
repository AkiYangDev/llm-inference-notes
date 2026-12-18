## The idea board

One page, `ideas.md`, carrying the **whole idea space** — every idea anyone has had
about the campaign, one line each, whether or not it has been formalized, tried, or
killed. It is the first thing an arriving agent reads, and usually the only thing it
needs before picking up work.

It exists because the two artifact stores either side of it are the wrong shape for
orientation. The exploration reports are deep and many: reading them all to learn what
has been considered costs more context than the work does.
The registry is strict and narrow: it holds only what survived formalization, so an idea
that was thought of and not yet shaped is invisible there — and gets proposed again.
The board is the wide, shallow middle, and it is the piece that makes a campaign cheap
to join.

A row is one line, with a status (`raw`, `shaped`, `registered`, `parked`, `dead`), a
link to the exploration report behind it, and the crux in a clause.
Once a row reaches `registered` it names its `H-NNN` and stops carrying outcome — the
ledger owns that from then on, which is what stops the board becoming a second, drifting
record. Dead ideas are moved to a section, never deleted; an idea deleted for tidiness
gets reproposed within the month.

**The board is the one hand-written link in the chain, and the only one.** It is an
input, not a view, because grouping ideas and saying why they matter is judgment.
What is mechanical is its *referential integrity*, and that is checked both ways: every
`H-NNN` the board names must exist in the registry, and every registered hypothesis must
appear on the board.
Start from `assets/ideas-template.md`.

## Setting up a campaign

Read `references/contract.md` first — it has the artifact contract, the result shapes,
and the design choices below spelled out.
Then:

1. **Write the campaign question.** One sentence, falsifiable, in the runbook.
   “Which search strategies reach the standing best for this instance within a four-hour
   budget, and what do the ones that fail find instead?”
   is a campaign question.
   “Improve packing” is not.
2. **Declare the subject and the instance axis.** The subject is what decides what a
   result *means* (host and cache regime; corpus and viewport; problem instance and its
   constraints). Separate out the **instance axis** — the dimension you may hold fixed
   now and sweep later (`n`, corpus size, model, dataset).
   Every result records its point on that axis, so a later sweep merges into the same
   record instead of starting a new one.
3. **Declare the metric vector — multidimensional, fixed, with roles.** A small set of
   metrics recorded on *every* experiment, each with a role: `outcome` (the accept rule
   scores it), `cost` (qualifies the win), `guard` (independent limit; a breach rejects
   regardless of outcome), `mechanism` (explains, never decides).
   Fixing the set is what prevents metric-shopping; multiple benchmarks per run are
   normal — record them all, and let the roles say which may conclude what.
4. **Choose comparison shape(s)**: `paired` (control vs candidate), `conditions`
   (labeled arms, median + range), `record` (score against a standing best),
   `determination` (categorical pass/fail or proved/refuted).
   A campaign may use more than one — a packing round typically carries a `record` score
   *and* a `determination` on whether it beat the record.
5. **Choose the evidence tier** (`exploratory` or `confirmatory`) and write the accept
   rule down — see `references/statistics.md`. Do this before the first measurement.
6. **Write the runbook** (`README.md` in the campaign directory): the campaign question,
   the loop steps for this subject, how to produce one valid run, the accept rule, and
   the budget and stop conditions.
   Test it against the **resume rule**: everything needed to pick the loop up mid-stream
   lives in three places — the registry (what to try next and why), the record and its
   views (what has been tried), and the runbook (how to run one round).
   Nothing needed is only in someone’s head.
7. **Seed the idea board and the registry** — commission one or more exploration
   reports, land their ideas on `ideas.md`, codify the ones that can be stated so they
   could be wrong, and only then start measuring.
   A hypothesis whose instrument does not exist yet is `blocked`, not measured badly.
   Status is *generated* from the experiments that reference it.
8. **Run a baseline round first** (`decision: baseline`) so later experiments have
   numbers to be measured against.
   Where the subject has a *known* answer at some point of the instance axis, make that
   the baseline: a searcher that cannot recover a solved case has not earned an opinion
   about an open one.

A layout that has worked (adapt freely):

```
<campaign>/
  README.md                    # the runbook: question, loop, accept rule, budget
  ideas.md                     # the idea board: the whole idea space on one page
  schemas/                     # the contracts, copied from assets/ and cut down
  explorations/X-001-....md    # the idea trail, free-form
  hypotheses/H-001-....md      # the registry, one artifact per claim
  series/001-smoke-.../
    README.md                  # the series artifact: goal, instrument, why it exists
    experiments/exp-001-....md # the record, one artifact per round
    results/                   # raw runs (jsonl or per-run files)
  ledger.md                    # generated view — never hand-edited
```

## Series: running the loop more than once

A campaign that lives long enough will want to run its loop again — with a rewritten
engine, a different solver, a better instrument — and the old numbers will not be
comparable to the new ones.
A **series** is one full pass of the loop under one generation of tooling.

The split that makes this work:

| Spans the campaign | Belongs to a series |
| --- | --- |
| the idea board | the experiments |
| the hypothesis registry (`H-NNN`) | the raw run data |
| the schemas and the checker | the series’ own ledger view |

Hypotheses span series because a claim about the world does not become a different claim
when the engine improves — and because the most valuable question a long campaign can
answer is *what did series 001 and series 003 each conclude about H-007?* Experiments
belong to a series because their numbers were taken on one instrument, and invariant 7
says never to extrapolate across regimes.
A series is that invariant applied at campaign scale.

**Experiment ids stay globally monotonic across the whole campaign.** The series is a
directory and a field, not a namespace: `exp-042` means one round, forever, wherever it
lives. Numbering per series would make `exp-001` mean several things and break invariant
8 on the first merge.

```
<campaign>/
  ideas.md, hypotheses/, schemas/, ledger.py     # span every series
  series/
    001-smoke-<slice>/
      README.md            # the series artifact: goal, instrument, why it exists
      experiments/         # exp-001 .. exp-037
      results/
    002-<next>/
      README.md            # supersedes: series-001, carries_forward: [exp-012]
      experiments/         # exp-038 ..
```

The field that earns a series its existence is `opened_because`: what changed since the
last one. If nothing changed, the work belongs in the series already open.
The natural first series is a **smoke pass** — the obvious hypotheses, the reproductions
of known results, the cheap sweeps — run precisely to prove the loop itself works end to
end before anything subtle is attempted.
Its `carries_forward` is empty, and that is correct.

A later series may declare `carries_forward: [exp-012]` for rounds whose conclusions
survive the tooling change.
Listing one is a claim that its numbers still hold; leaving it out costs a re-run and is
the safer default. Start from `assets/series.schema.yaml`.

## Running one round

```
1. PICK      the top open hypothesis from the registry, and claim it.
2. PREDICT   restate its criterion, direction, regime, and instance. If you are
             about to measure something it did not predict, register that first.
3. BASELINE  measure the control (or confirm the standing best) under the runbook.
4. CHANGE    the smallest diff that tests the one hypothesis. Reference the code
             by commit and entry point.
5. MEASURE   the candidate the same way. Pair and interleave if the harness can;
             same corpus, same regime, same instance, recorded either way.
6. DECIDE    apply the accept rule mechanically; write the one judgment sentence.
7. RECORD    one artifact, validated, whatever the verdict. Lift every number
             from the run data — never retype. Then regenerate the views.
8. RE-SCREEN the queue: the change you landed may have eaten the next
             hypothesis's headroom, and two hypotheses can compete for one cost.
```

For search campaigns (packing, proofs, strategy portfolios), steps 4–5 become “spend the
declared budget exploring the approach”, and the verdict may be `abandoned`: budget
spent, best result reached, and what would justify reopening — distinct from `rejected`,
because the claim was not refuted; the search ran out of promise.

## Sweeps

A **sweep** runs one hypothesis across several points of the instance axis, or one
instance across several hypotheses.
Both are ordinary rounds; the sweep is a *view*, not a new artifact type.
That is the whole reason the instance is a declared field rather than prose.

- Fix the hypothesis, vary the instance: does the effect hold across `n`, or was it a
  property of the one case you tuned on?
- Fix the instance, vary the hypothesis: which strategy wins *here*, which is the
  portfolio question.
- Fix both, vary the operator: does a different agent or model do better on the same
  claim? This is a replication, not a conflict — see `references/unattended.md`.

Declare the sweep’s points in the hypothesis (`sweep.axis`, `sweep.points`) so the
ledger can show which cells are filled and which are still open.
An unfilled cell is a queue item; a hypothesis “confirmed” on one cell of a declared
sweep is confirmed on that cell only, and the ledger should say so.


## Tooling

The artifact format is **softschema** (validation, self-describing envelope, schema
compilation). Prefer a project-installed command; pin the zero-install fallback rather
than floating it, because an unpinned runner re-resolves on every invocation:

```bash
softschema validate <doc.md>                    # if installed
uvx softschema==0.8.0 validate <doc.md>         # pinned fallback
uvx softschema==0.8.0 docs spec                 # the exact artifact format
uvx softschema==0.8.0 skill --brief             # operating brief
```

Real implementations to crib from:

- **fdu** ([github.com/jlevy/fdu](https://github.com/jlevy/fdu)) — the heavy end:
  [the performance loop](https://github.com/jlevy/fdu/blob/main/docs/project/guides/performance-loop.md)
  (protocol and hypothesis registry),
  [the instrumentation playbook](https://github.com/jlevy/fdu/blob/main/docs/project/guides/performance-instrumentation-playbook.md)
  (the domain-neutral method — worth reading in full before any measurement campaign),
  [`experiment.py`](https://github.com/jlevy/fdu/blob/main/benchmarks/realtree/experiment.py)
  (typed contract), `docs/project/experiments/` (64 artifacts;
  [exp-051](https://github.com/jlevy/fdu/blob/main/docs/project/experiments/exp-051-memoize-the-parent-resolved-for-the-previous-upsert.md)
  is the gold standard), and
  [the generated ledger](https://github.com/jlevy/fdu/blob/main/docs/project/reports/report-2026-08-10-fdu-performance-experiments.md),
  which leads with its failures.
- **metabrowser** ([github.com/jlevy/metabrowser](https://github.com/jlevy/metabrowser))
  — the light end: `explorations/README.md` (runbook), `explorations/run.py` (772-line
  harness), `explorations/experiments/exp-003-*.md` (a full round in ~150 lines of
  file).

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->

## Existing projects

Use the project's current runner, records, resource budget, and comparable baseline.
For a requested single experiment, reuse its existing entry point and record the
delta. Treat invalid instrumentation and failed orchestration as invalid runs.
A campaign request authorizes its stated scope. Apply project and user instructions
before starting unattended runs, consuming shared devices, or publishing artifacts.
On Windows, run this from the campaign directory to load the ledger dependencies and use UTF-8:

```powershell
uv run --no-project --with pyyaml --with jsonschema python -X utf8 ./ledger.py
```

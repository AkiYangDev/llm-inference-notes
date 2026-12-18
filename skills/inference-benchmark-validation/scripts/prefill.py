"""Compute rank-window throughput and the wall-time budget of a pure prefill step."""

import argparse
import json
import math
import statistics
from pathlib import Path


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def analyze(run, target=None, savings=None):
    rows = run["rows"]
    if type(rows) is not int or rows < 1:
        raise ValueError("rows is the noncached token count per physical NPU per step")
    ranks = run["rank_gaps_ms"]
    if not ranks or not ranks[0] or any(len(rank) != len(ranks[0]) for rank in ranks):
        raise ValueError("expected a complete rectangular rank x step matrix")
    if not all(positive(x) for rank in ranks for x in rank):
        raise ValueError("expected finite positive step durations in ms")
    if "per_step_ms" in run and len(run["per_step_ms"]) != len(ranks[0]):
        raise ValueError("rank_gaps_ms and per_step_ms cover different step counts")
    means = [statistics.fmean(r) for r in ranks]
    slow = max(means)
    throughput = 1000 * rows / slow
    report = {
        "name": run.get("name"),
        "rows": rows,
        "ranks": len(ranks),
        "steps": len(ranks[0]),
        "step_ms": slow,
        "rank_mean_ms": means,
        "slow_rank_indices": [i for i, m in enumerate(means) if m == slow],
        "mean_step_max_ms": statistics.fmean(map(max, zip(*ranks))),
        "noncached_tok_s_npu": throughput,
    }
    for key, computed in (("step_ms", slow), ("throughput", throughput)):
        if key in run:
            if not positive(run[key]):
                raise ValueError(f"invalid source {key}")
            report[key + "_residual"] = computed - run[key]
    material_difference = any(
        key in run and not math.isclose(value, run[key], rel_tol=1e-4, abs_tol=1e-6)
        for key, value in (("step_ms", slow), ("throughput", throughput))
    )
    if material_difference:
        raise ValueError(
            f"{run.get('name', 'run')}: rank window disagrees with reported step or throughput; "
            f"computed step_ms={slow}, throughput={throughput}"
        )
    for key in ("wide", "ttft_avg_ms", "ttft_p99_ms", "failures", "activated"):
        if key in run:
            report["reported_" + key] = run[key]
    if target is not None:
        if not positive(target):
            raise ValueError("target must be positive")
        budget = 1000 * rows / target
        report.update(
            target_tok_s_npu=target,
            target_step_ms=budget,
            required_saving_ms=max(0.0, slow - budget),
            margin_ms=budget - slow,
        )
    if savings is not None:
        if not math.isfinite(savings) or not 0 <= savings < slow:
            raise ValueError("saving must be in [0, step_ms)")
        report["hypothetical_tok_s_npu"] = 1000 * rows / (slow - savings)
    return report


def summarize(doc, target=None, savings=None):
    if not isinstance(doc, dict):
        raise TypeError("expected a run or a comparison object")
    sources = [k for k in ("candidate", "local") if k in doc]
    if "rank_gaps_ms" in doc or "run" in doc:
        if sources or "base" in doc or ("rank_gaps_ms" in doc and "run" in doc):
            raise ValueError("ambiguous run and comparison inputs")
        run = doc if "rank_gaps_ms" in doc else doc["run"]
        if not isinstance(run, dict) or not {"rows", "rank_gaps_ms"} <= run.keys():
            raise ValueError("run must contain rows and rank_gaps_ms")
        result = analyze(run, target, savings)
        result["source_precision"] = doc.get(
            "precision", run.get("precision", "NOT_OBSERVED")
        )
        return result
    if len(sources) != 1:
        raise ValueError("provide exactly one candidate or local field with base")
    source = sources[0]
    for key in ("base", source):
        if (
            not isinstance(doc.get(key), dict)
            or not {"rows", "rank_gaps_ms"} <= doc[key].keys()
        ):
            raise ValueError(f"{key} must contain rows and rank_gaps_ms")
    a = analyze(doc["base"], target)
    b = analyze(doc[source], target, savings)
    if (a["rows"], a["ranks"], a["steps"]) != (b["rows"], b["ranks"], b["steps"]):
        raise ValueError("incompatible lengths, ranks or window sizes")
    return {
        "base": a,
        "candidate": b,
        "candidate_source": source,
        "delta_ms_saved": a["step_ms"] - b["step_ms"],
        "throughput_change_pct": 100 * (a["step_ms"] / b["step_ms"] - 1),
        "source_precision": doc.get("precision", "NOT_OBSERVED"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--target", type=float, help="noncached token/s/NPU")
    p.add_argument("--save-ms", type=float, help="hypothetical net step saving")
    args = p.parse_args()
    try:
        doc = json.loads(args.input.read_text(encoding="utf-8-sig"))
        result = summarize(doc, args.target, args.save_ms)
    except (ValueError, TypeError, OSError, KeyError) as exc:
        p.error(str(exc))
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )

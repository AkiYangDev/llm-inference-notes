"""Fixed work, one fork/join region with a common start. All times in ms."""

import argparse
import json
import math


def project(step, base, candidate, *, parallel, overhead=0, target_pct=None):
    for value in (step, base, candidate, parallel, overhead, target_pct):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("expected finite nonnegative inputs")
    if step <= 0 or max(base, parallel) > step:
        raise ValueError("branches must fit in one positive step")
    rest = step - max(base, parallel)
    projected = rest + max(candidate, parallel) + overhead
    floor = rest + parallel + overhead
    if not math.isfinite(projected) or projected <= 0:
        raise ValueError("invalid modeled step")
    result = {
        "kind": "projection_only",
        "baseline_ms": step,
        "projected_ms": projected,
        "net_saved_ms": step - projected,
        "step_reduction_pct": 100 * (1 - projected / step),
        "fixed_work_rate_gain_pct": 100 * (step / projected - 1),
        "best_possible_ms": floor,
    }
    if target_pct is not None:
        budget = step / (1 + target_pct / 100)
        result.update(
            target_step_ms=budget,
            candidate_meets_target=projected <= budget
            or math.isclose(projected, budget, rel_tol=1e-12),
            max_candidate_ms=max(0, budget - rest - overhead)
            if floor <= budget or math.isclose(floor, budget, rel_tol=1e-12)
            else None,
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", type=float, required=True)
    p.add_argument("--base", type=float, required=True)
    p.add_argument("--candidate", type=float, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--parallel", type=float, help="unchanged concurrent branch, ms")
    group.add_argument("--serial", dest="parallel", action="store_const", const=0)
    p.add_argument("--overhead", type=float, default=0, help="extra serial cost in ms")
    p.add_argument(
        "--target-pct", type=float, help="desired fixed-work throughput gain in percent"
    )
    try:
        print(json.dumps(project(**vars(p.parse_args())), indent=2, allow_nan=False))
    except ValueError as exc:
        p.error(str(exc))

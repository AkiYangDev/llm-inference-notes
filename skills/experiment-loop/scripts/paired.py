"""Paired observations with explicit IDs. Positive improvement is always favorable."""

import argparse
import json
import math
import random
import statistics
from pathlib import Path


def compare(pairs, direction, draws=0, seed=680):
    if not pairs or direction not in ("lower", "higher"):
        raise ValueError("need nonempty pairs and lower/higher direction")
    ids = set()
    delta = []
    percent = []
    by_order = {}
    grouped = {}
    sign = 1 if direction == "higher" else -1
    for row in pairs:
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError(f"duplicate or missing pair id: {key}")
        ids.add(key)
        a, b = row["base"], row["candidate"]
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (a, b)):
            raise ValueError(f"invalid observation in {key}")
        change = sign * (b - a)
        delta.append(change)
        if a > 0:
            percent.append(100 * change / a)
        order = row.get("order", "unknown")
        if order not in ("AB", "BA", "unknown"):
            raise ValueError("order must be AB or BA")
        by_order.setdefault(order, []).append(change)
        unit = row.get("unit", key)
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("unit must identify an independent block")
        grouped.setdefault(unit, []).append(change)
    if any("unit" in p for p in pairs) and not all("unit" in p for p in pairs):
        raise ValueError("provide unit for every observation or omit it throughout")
    units = [statistics.fmean(group) for group in grouped.values()]
    orders = {
        k: dict(n=len(v), median=statistics.median(v)) for k, v in by_order.items()
    }
    out = dict(
        n=len(pairs),
        direction=direction,
        wins=sum(d > 0 for d in delta),
        losses=sum(d < 0 for d in delta),
        ties=delta.count(0),
        mean_improvement=statistics.fmean(delta),
        median_improvement=statistics.median(delta),
        improvement_range=[min(delta), max(delta)],
        order=orders,
        median_improvement_pct=statistics.median(percent)
        if len(percent) == len(delta)
        else None,
        units=len(units),
        median_unit_mean_improvement=statistics.median(units),
    )
    if "AB" in orders and "BA" in orders:
        out["order_sign_flip"] = orders["AB"]["median"] * orders["BA"]["median"] < 0
    if draws:
        if draws < 2 or len(units) < 2:
            raise ValueError("bootstrap requires multiple independent units and draws")
        rng = random.Random(seed)
        sampled = [
            statistics.median(rng.choices(units, k=len(units))) for _ in range(draws)
        ]
        q = statistics.quantiles(sampled, n=40, method="inclusive")
        out["unit_median_percentile_95"] = [q[0], q[-1]]
        out.update(seed=seed, draws=draws)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("--direction", choices=["lower", "higher"], required=True)
    p.add_argument("--bootstrap", type=int, default=0, metavar="DRAWS")
    args = p.parse_args()
    rows = json.loads(args.pairs.read_text(encoding="utf-8-sig"))
    print(
        json.dumps(
            compare(rows, args.direction, args.bootstrap), indent=2, allow_nan=False
        )
    )

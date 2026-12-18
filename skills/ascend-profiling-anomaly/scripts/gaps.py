"""Measure observed device intervals per device, using exact ns for epoch timestamps."""

import argparse
import csv
import heapq
import json
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation


def ns(value):
    scaled = Decimal(value.strip()) * 1000
    if not scaled.is_finite() or scaled != scaled.to_integral_value():
        raise ValueError("expected finite microseconds at ns precision")
    return int(scaled)


def summarize(rows, window=None, top=3):
    rows.sort()
    if not rows:
        return {"status": "NOT_OBSERVED", "events": 0}
    lo, hi = window or (rows[0][0], max(r[1] for r in rows))
    cursor, busy, total, count = lo, 0, 0, 0
    gaps = []
    gap_count = gap_sum = 0
    previous = None
    for start, end, name, stream in rows:
        left, right = max(start, lo), min(end, hi)
        if right <= left:
            continue
        if previous and left > cursor:
            duration = left - cursor
            gap_sum += duration
            gap_count += 1
            if top:
                item = (duration, -cursor, previous, (name, stream))
                if len(gaps) < top:
                    heapq.heappush(gaps, item)
                elif item > gaps[0]:
                    heapq.heapreplace(gaps, item)
        total += right - left
        busy += max(0, right - max(cursor, left))
        if right > cursor:
            cursor, previous = right, [name, stream]
        count += 1
    if not count:
        return {"status": "NOT_OBSERVED", "events": 0}
    uncovered = hi - lo - busy
    top_gaps = [
        {
            "start_ns": str(-neg),
            "gap_us": duration / 1000,
            "before": prev,
            "after": nxt,
            "window_fraction": duration / (hi - lo),
            "uncovered_fraction": duration / uncovered,
        }
        for duration, neg, prev, nxt in sorted(gaps, reverse=True)
    ]
    return {
        "status": "OBSERVED_INTERVALS",
        "events": count,
        "uncovered_fraction": uncovered / (hi - lo),
        "window_ns": [str(lo), str(hi)],
        "window_us": (hi - lo) / 1000,
        "busy_union_us": busy / 1000,
        "duration_sum_us": total / 1000,
        "uncovered_us": uncovered / 1000,
        "internal_gaps": gap_count,
        "internal_gap_us": gap_sum / 1000,
        "edge_gap_us": (uncovered - gap_sum) / 1000,
        "top_gaps": top_gaps,
    }


def overlap(rows, window, indices):
    """Merge two groups separately. Leave unobserved categories unmeasured."""
    lo, hi = window

    def merged(ids):
        spans = []
        for i in sorted(ids, key=lambda x: rows[x][0]):
            x, y = rows[i][:2]
            x, y = max(lo, x), min(hi, y)
            if y <= x:
                continue
            if spans and x <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], y)
            else:
                spans.append([x, y])
        return spans

    a, b = map(merged, indices)
    if not a or not b:
        return {"status": "NOT_OBSERVED", "a_observed": bool(a), "b_observed": bool(b)}
    ua, ub = (sum(y - x for x, y in spans) for spans in (a, b))
    common = i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i]
        z, t = b[j]
        common += max(0, min(y, t) - max(x, z))
        if y <= t:
            i += 1
        if y >= t:
            j += 1
    return {
        "status": "OBSERVED_INTERVALS",
        "a_us": ua / 1000,
        "b_us": ub / 1000,
        "overlap_us": common / 1000,
        "a_only_us": (ua - common) / 1000,
        "b_only_us": (ub - common) / 1000,
        "union_us": (ua + ub - common) / 1000,
        "overlap_over_a": common / ua,
        "overlap_over_b": common / ub,
    }


def analyze(file, window=None, top=3, compare=None, host_column=None):
    reader = csv.DictReader(file)
    columns = reader.fieldnames or []

    def pick(*choices):
        for field in choices:
            if field in columns:
                return field
        raise ValueError("missing " + "/".join(choices))

    start = pick("Start Time(us)", "start_us")
    duration = pick("Duration(us)", "duration_us")
    device = pick("Device_id", "Device ID", "device_id")
    if host_column is not None:
        host_column = pick(host_column)
    else:
        host_fields = [
            field
            for field in columns
            if re.sub(r"[ _-]", "", field.casefold())
            in {"host", "hostname", "hostid", "hostip", "node", "nodeid", "nodename"}
        ]
        if len(host_fields) > 1:
            raise ValueError("ambiguous host columns, select one with --host-column")
        host_column = next(iter(host_fields), None)
    groups = defaultdict(list)
    selected = defaultdict(lambda: [[], []])
    if compare:
        column = pick(compare[0])
        patterns = [re.compile(regex) for regex in compare[1:]]
    for row in reader:
        try:
            device_id = (row[device] or "").strip()
            host = (row[host_column] or "").strip() if host_column else None
            if host == "":
                raise ValueError("empty host")
            dev = (host, device_id)
            a, d = ns(row[start]), ns(row[duration])
            if not device_id or d < 0:
                raise ValueError("empty device or negative duration")
        except (AttributeError, InvalidOperation, ValueError) as err:
            raise ValueError(
                f"invalid host/device/time at CSV line {reader.line_num}"
            ) from err
        if d:
            if compare and (window is None or (a < window[1] and a + d > window[0])):
                hits = [
                    i for i, p in enumerate(patterns) if p.search(row[column] or "")
                ]
                if len(hits) > 1:
                    raise ValueError(
                        f"both groups match the same event on CSV line {reader.line_num}"
                    )
                if hits:
                    selected[dev][hits[0]].append(len(groups[dev]))
            groups[dev].append(
                (a, a + d, row.get("Name") or "", row.get("Stream ID") or "")
            )
    hosts = {}
    found = False
    for dev, rows in groups.items():
        host, device_id = dev
        devices = hosts.setdefault(host, {"devices": {}})["devices"]
        if compare:
            bounds = window or (min(r[0] for r in rows), max(r[1] for r in rows))
            result = overlap(rows, bounds, selected[dev])
        devices[device_id] = summarize(rows, window, top)
        found |= bool(devices[device_id]["events"])
        if compare:
            devices[device_id]["comparison"] = dict(
                column=column, patterns=compare[1:], **result
            )
    status = "OBSERVED_INTERVALS" if found else "NOT_OBSERVED"
    if host_column:
        return {"status": status, "host_column": host_column, "hosts": hosts}
    return {"status": status, "devices": hosts.get(None, {}).get("devices", {})}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    p.add_argument("--window-us", type=ns, nargs=2, metavar=("START", "END"))
    p.add_argument("--top", type=int, default=3)
    p.add_argument(
        "--host-column", help="CSV column identifying the machine, e.g. Host Name"
    )
    p.add_argument("--compare", nargs=3, metavar=("COLUMN", "REGEX_A", "REGEX_B"))
    args = p.parse_args()
    if args.window_us and args.window_us[0] >= args.window_us[1] or args.top < 0:
        p.error("need increasing window bounds and nonnegative top")
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        print(
            json.dumps(
                analyze(f, args.window_us, args.top, args.compare, args.host_column),
                ensure_ascii=False,
                indent=2,
            )
        )

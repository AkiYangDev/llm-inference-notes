"""Partition a trace at verified layer or pass boundaries."""

import re
from collections import Counter

from trace_io import run, union


def options(p):
    p.add_argument("--anchor", required=True, help="regex on Type or Name")
    p.add_argument("--stream")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--layers-per-pass", type=int)
    p.add_argument("--end-ns", type=int, help="independently verified final boundary")


def layers(rows, window, args):
    pattern = re.compile(args.anchor, re.I)
    n = args.layers_per_pass
    if args.stride < 1 or args.skip < 0 or n is not None and n < 1:
        raise ValueError("invalid stride, skip or layers-per-pass")
    anchors = [
        e
        for e in rows
        if (args.stream is None or args.stream == e.stream)
        and (pattern.search(e.op) or pattern.search(e.name))
        and not e.clipped
    ]
    streams = Counter(e.stream for e in anchors)
    if len(streams) > 1:
        raise ValueError(f"ambiguous anchor streams {dict(streams)}, specify --stream")
    points = [e.start for e in anchors[args.skip :: args.stride]]
    if not points:
        raise ValueError("NOT_OBSERVED: no complete anchor")
    if args.end_ns is not None:
        if not points[-1] < args.end_ns <= window[1]:
            raise ValueError("final boundary outside capture or before last anchor")
        points.append(args.end_ns)
    if len(points) < 2:
        raise ValueError("need a second anchor or verified --end-ns")
    out = []
    j = 0
    active = []
    for i, (a, b) in enumerate(zip(points, points[1:])):
        if b <= a:
            raise ValueError("non-increasing anchors")
        active = [e for e in active if e.end > a]
        while j < len(rows) and rows[j].start < b:
            if rows[j].end > a:
                active.append(rows[j])
            j += 1
        spans = [e._replace(start=max(a, e.start), end=min(e.end, b)) for e in active]
        work = Counter()
        for e in spans:
            work[e.op] += e.end - e.start
        busy = union(spans)
        segment = dict(
            index=i,
            start_ns=a,
            end_ns=b,
            wall_us=(b - a) / 1000,
            busy_us=busy / 1000,
            uncovered_us=(b - a - busy) / 1000,
            crossing=sum(e.start < a or e.end > b or e.clipped for e in active),
            top_by_sum_us={k: v / 1000 for k, v in work.most_common(3)},
        )
        if n:
            segment.update(pass_index=i // n, layer_index=i % n)
        out.append(segment)
    return dict(
        anchor_counts=streams,
        unassigned_head_us=(points[0] - window[0]) / 1000,
        unassigned_tail_us=(window[1] - points[-1]) / 1000,
        pass_summary=[
            dict(
                first_index=i,
                segments=len(out[i : i + n]),
                complete=len(out[i : i + n]) == n,
                wall_us=(points[min(i + n, len(out))] - points[i]) / 1000,
            )
            for i in range(0, len(out), n)
        ]
        if n
        else [],
        segments=out,
    )


if __name__ == "__main__":
    run(layers, options)

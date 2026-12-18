"""Time unions, kernel hotspots, communication exposure and fusion candidates."""

import re
from collections import Counter, defaultdict

from trace_io import NA, run, union


def options(p):
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--max-gap-us", type=float, default=5)


def profile(rows, window, args):
    if args.top < 1 or not 0 <= args.max_gap_us < 1e9:
        raise ValueError("invalid top or gap")
    streams = defaultdict(list)
    kernels = defaultdict(list)
    groups = defaultdict(list)
    for e in rows:
        groups[e.kind].append(e)
        kernels[(e.kind, e.op)].append(e)
        streams[e.stream].append(e)
    busy = union(rows)
    a, b = groups["compute"], groups["comm"]
    ca, cb = union(a), union(b)
    overlap = ca + cb - union(a + b) if ca and cb else None
    hotspots = []
    for (kind, op), events in kernels.items():
        work = sum(x.end - x.start for x in events)
        hotspots.append(
            dict(
                op=op,
                kind=kind,
                count=len(events),
                sum_us=work / 1000,
                union_us=union(events) / 1000,
                example_start_ns=events[0].start,
            )
        )
    pairs = Counter()
    examples = {}
    for stream, events in streams.items():
        if stream == "?":
            continue
        for x, y in zip(events, events[1:]):
            if x.kind != "compute" or y.kind != "compute" or x.clipped or y.clipped:
                continue
            if not 0 <= y.start - x.end <= args.max_gap_us * 1000:
                continue
            u, v = x.op.lower(), y.op.lower()
            if any(
                re.search(left, u) and re.search(right, v)
                for left, right in [
                    ("rmsnorm|layernorm", "quant|cast"),
                    ("^add(v2)?$", "^rmsnorm"),
                    ("silu|swiglu", "mul|quant"),
                    ("^cast", "quant|transdata"),
                    ("matmul|gemm", "^add$|^cast$|^dequant"),
                ]
            ):
                key = (x.op, y.op)
                pairs[key] += 1
                examples.setdefault(
                    key,
                    dict(
                        start_ns=x.start, stream=stream, gap_us=(y.start - x.end) / 1000
                    ),
                )
    return dict(
        events=len(rows),
        start_ns=window[0],
        end_ns=window[1],
        busy_union_us=busy / 1000,
        uncovered_us=(window[1] - window[0] - busy) / 1000,
        by_kind_us={
            k: union(groups[k]) / 1000 if groups[k] else NA
            for k in ["compute", "comm", "mixed", "copy"]
        },
        overlap=dict(
            compute_comm_us=overlap / 1000 if overlap is not None else NA,
            comm_without_compute_us=(cb - overlap) / 1000
            if overlap is not None
            else NA,
            fraction_of_comm=overlap / cb if overlap is not None else NA,
        ),
        kernels=sorted(hotspots, key=lambda k: -k["sum_us"])[: args.top],
        candidate_pairs=[
            dict(ops=k, count=n, example=examples[k])
            for k, n in pairs.most_common(args.top)
        ],
    )


if __name__ == "__main__":
    run(profile, options)

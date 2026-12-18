"""Read one CANN capture. Never sum API and device spans as physical tasks."""

import argparse
import csv
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import NamedTuple

NA = "NOT_OBSERVED"


class Event(NamedTuple):
    start: int
    end: int
    stream: str
    op: str
    kind: str
    name: str
    clipped: bool = False


def ns(x):
    v = Decimal(str(x).strip()) * 1000
    if not v.is_finite() or v != v.to_integral_value():
        raise ValueError("expected microseconds at nanosecond precision")
    return int(v)


def csvrows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        for i, r in enumerate(rows, 2):
            r = {
                re.sub(
                    "[^a-z0-9]", "", k.lower().replace("μ", "u").replace("µ", "u")
                ): v.strip()
                for k, v in r.items()
                if k and v and v.strip()
            }

            def pick(*ks, default=None, r=r, i=i):
                for k in ks:
                    if k in r:
                        return r[k]
                if default is None:
                    raise ValueError(f"missing {ks[0]} on row {i}")
                return default

            a = ns(pick("starttimeus", "startus"))
            op = pick("type", "optype", "name", "opname")
            yield (
                (
                    pick("host", "hostname", "hostid", default="-"),
                    pick("rank", "rankid", default="-"),
                    pick("deviceid", "device"),
                ),
                a,
                a + ns(pick("durationus")),
                pick("streamid", "stream", default="?"),
                op,
                pick("name", "opname", default=op),
                pick("tasktype", "acceleratorcore", default=""),
            )


def dbrows(path):
    with closing(
        sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("pragma query_only=on")
        db.execute("pragma trusted_schema=off")

        def columns(t):
            return {r[1] for r in db.execute("pragma table_info(" + t + ")")}

        for table, key in [("STRING_IDS", "id"), ("COMPUTE_TASK_INFO", "globalTaskId")]:
            if db.execute(
                f"select 1 from {table} group by {key} having count(*)>1 limit 1"
            ).fetchone():
                raise ValueError("ambiguous metadata key " + table + "." + key)
        if db.execute(
            "select 1 from TASK where globalTaskId in (select globalTaskId from COMPUTE_TASK_INFO) group by globalTaskId having count(distinct deviceId)>1 limit 1"
        ).fetchone():
            raise ValueError("globalTaskId crosses devices, use per-device export")
        sql = """select t.deviceId,t.startNs,t.endNs,t.streamId,o.value,n.value
        from TASK t join COMPUTE_TASK_INFO c on t.globalTaskId=c.globalTaskId
        left join STRING_IDS o on o.id=c.opType left join STRING_IDS n on n.id=c.name"""
        for dev, a, b, stream, op, name in db.execute(sql):
            if not (op or name):
                raise ValueError("missing name in STRING_IDS")
            yield (
                ("-", "-", str(dev)),
                a,
                b,
                str(stream) if stream is not None else "?",
                op or name,
                name or op,
                "",
            )
        cols = columns("COMMUNICATION_OP")
        if {"opName", "startNs", "endNs"} <= cols:
            dev = (
                "c.deviceId"
                if "deviceId" in cols
                else "(select min(deviceId) from TASK)"
            )
            if (
                "deviceId" not in cols
                and db.execute("select count(distinct deviceId) from TASK").fetchone()[
                    0
                ]
                != 1
            ):
                raise ValueError("ambiguous communication device")
            for d, a, b, n in db.execute(
                f"select {dev},c.startNs,c.endNs,s.value from COMMUNICATION_OP c left join STRING_IDS s on c.opName=s.id"
            ):
                yield (
                    ("-", "-", str(d)),
                    a,
                    b,
                    "?",
                    n or "collective",
                    n or "collective",
                    "HCCL",
                )


def parse(args):
    path = args.input
    db = path.suffix.lower() in (".db", ".sqlite", ".sqlite3")
    lo, hi = map(ns, args.window_us) if args.window_us else (None, None)
    if lo is not None and lo >= hi:
        raise ValueError("empty window")
    events = defaultdict(list)
    for key, a, b, st, op, name, typ in (dbrows if db else csvrows)(path):
        if args.device is not None and key[2] != args.device:
            continue
        if (
            not isinstance(a, int)
            or not isinstance(b, int)
            or b < a
            or key[2] == "None"
        ):
            raise ValueError("invalid device interval")
        if a == b or (lo is not None and (b <= lo or a >= hi)):
            continue
        info = " ".join((typ, op, name))
        kind = (
            "comm"
            if re.search(
                r"hccl|hcom|all_?(?:reduce|gather|toall)|reduce_?scatter|broadcastcommunication",
                info,
                re.I,
            )
            else "copy"
            if re.search("memcpy|memset", info, re.I)
            else "compute"
        )
        if re.search(
            "mc2|matmulallreduce|allgathermatmul|matmulreducescatter", info, re.I
        ):
            kind = "mixed"
        start, end = (max(a, lo), min(b, hi)) if lo is not None else (a, b)
        events[key].append(
            Event(start, end, st, op, kind, name, start != a or end != b)
        )
    if not events:
        raise ValueError("NOT_OBSERVED: no usable device events")
    for key in sorted(events):
        rows = sorted(events[key])
        yield (
            dict(zip(("host", "rank", "device"), key)),
            rows,
            (lo, hi) if lo is not None else (rows[0].start, max(x.end for x in rows)),
        )


def union(rows):
    total = 0
    tail = None
    for x in sorted(rows):
        total += max(0, x.end - max(tail if tail is not None else x.start, x.start))
        tail = x.end if tail is None else max(tail, x.end)
    return total


def run(fn, options):
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--device")
    p.add_argument("--window-us", nargs=2)
    p.add_argument(
        "--stage",
        choices=["prefill", "decode", "verify", "draft", "unknown"],
        default="unknown",
    )
    options(p)
    args = p.parse_args()
    try:
        data = [
            dict(**key, **fn(rows, window, args)) for key, rows, window in parse(args)
        ]
        print(
            json.dumps(
                dict(source=args.input.name, stage=args.stage, groups=data),
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
        )
    except (
        ValueError,
        InvalidOperation,
        OSError,
        sqlite3.Error,
        csv.Error,
        re.error,
    ) as e:
        p.error(str(e))

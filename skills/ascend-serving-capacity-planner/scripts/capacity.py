"""Extract memory checkpoints and a full-token upper bound from one SGLang launch."""

import argparse
import json
import re
from pathlib import Path

NA = "NOT_OBSERVED"


def smi(path):
    out = {}
    board = None
    header = False
    for s in path.read_text("utf-8-sig", errors="replace").splitlines():
        if "HBM-Usage(MB)" in s:
            header = True
        if not header:
            continue
        if "Process id" in s or "Process name" in s:
            break
        m = re.match(r"\|\s*(\d+)\s+([a-zA-Z]\S*)\s*\|", s)
        if m:
            board = m[1]
            continue
        m = re.match(r"\|\s*(\d+)\s+(\d+)\s*\|[^|]+\|.*?(\d+)\s*/\s*(\d+)\s*\|\s*$", s)
        if m and board is not None:
            key = f"{board}:{m[1]}"
            if key in out:
                raise ValueError("multiple npu-smi captures, select one")
            used, total = int(m[3]), int(m[4])
            if not 0 <= used <= total or total == 0:
                raise ValueError("invalid HBM in npu-smi")
            out[key] = dict(
                phy_id=m[2], used_mb=used, total_mb=total, free_mb=total - used
            )
            board = None
    if not out:
        raise ValueError("no HBM-Usage(MB) in npu-smi table")
    return out


def number(s, key):
    m = re.search(
        r"(?<!\w)" + key + r"\s*[:=]\s*(\d+(?:\.\d+)?)\s*(GiB|GB|MiB|MB)\b", s, re.I
    )
    return float(m[1]) / (1024 if m[2].lower().startswith("m") else 1) if m else NA


def count(s, key):
    m = re.search(r"(?<!\w)" + key + r"\s*[:=]\s*(\d+)\b", s)
    return int(m[1]) if m else NA


def parse(path, lengths, page):
    ranks = {}
    for no, line in enumerate(path.open(encoding="utf-8-sig", errors="replace"), 1):
        s = re.sub(r"\x1b\[[0-9;]*m", "", line)
        if not re.search(
            r"load weight (?:begin|end)|memory pool end|graph (?:capture )?end|KV Cache is allocated|DSV4 memory calculation|max_total_num_tokens\s*=\s*\d+",
            s,
            re.I,
        ):
            continue
        if "server_args=" in s:
            continue
        prefix = s.rsplit("]", 1)[0] if "]" in s else ""
        label = (
            " ".join(
                re.findall(
                    r"\b(?:ATTN_CP|TP|DP|PP|EP|RANK|PID)[ =:]?\d+\b", prefix, re.I
                )
            )
            or "unlabeled"
        )
        r = ranks.setdefault(
            label,
            dict(
                weight_loads=[],
                graph_captures=[],
                kv_allocations=[],
                weight_gib=NA,
                graph_gib=NA,
                pool_free_gib=NA,
                max_total_num_tokens=NA,
                max_running_requests=NA,
                context_len=NA,
            ),
        )
        low = s.lower()
        if "load weight begin" in low:
            r.setdefault("weight_begin_free_gib", number(s, "avail mem"))
        if "load weight end" in low:
            r["weight_loads"].append(
                dict(
                    line=no,
                    usage_gib=number(s, "mem usage"),
                    free_gib=number(s, "avail mem"),
                )
            )
        if "memory pool end" in low:
            r["pool_free_gib"] = number(s, "avail mem")
        if "dsv4 memory calculation" in low:
            r["sizing_only"] = dict(
                line=no,
                full_token=count(s, "full_token"),
                budget_gib=number(s, "available_bytes"),
            )
        if "kv cache is allocated" in low:
            r["kv_allocations"].append(
                dict(
                    line=no,
                    tokens=count(s, "#tokens"),
                    k_gib=number(s, "K size"),
                    v_gib=number(s, "V size"),
                    kv_gib=number(s, "KV size"),
                )
            )
        if re.search(r"graph (?:capture )?end", low):
            r["graph_captures"].append(
                dict(
                    line=no,
                    usage_gib=number(s, "mem usage"),
                    free_gib=number(s, "avail mem"),
                )
            )
        if count(s, "max_total_num_tokens") != NA:
            if "scheduler_line" in r:
                raise ValueError(
                    "multiple scheduler snapshots on " + label + ", select one launch"
                )
            r["scheduler_line"] = no
            for k in ["max_total_num_tokens", "max_running_requests", "context_len"]:
                r[k] = count(s, k)
            r["scheduler_free_gib"] = number(s, "available_(?:gpu|npu)_mem")
    if not ranks:
        raise ValueError("NOT_OBSERVED: unsupported log")
    for r in ranks.values():
        for target, bucket in [
            ("weight_gib", "weight_loads"),
            ("graph_gib", "graph_captures"),
        ]:
            values = [x["usage_gib"] for x in r[bucket]]
            if values and NA not in values:
                r[target] = round(sum(values), 6)
        r["upper_bound"] = {}
        for n in lengths:
            charged = ((n + page - 1) // page) * page
            tokens, limit, ctx = [
                r[k]
                for k in ("max_total_num_tokens", "max_running_requests", "context_len")
            ]
            bound = tokens // charged if tokens != NA else NA
            if bound != NA and limit != NA:
                bound = min(bound, limit)
            if ctx != NA and n > ctx:
                bound = 0
            r["upper_bound"][n] = dict(charged_tokens=charged, requests=bound)
    return ranks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--smi", type=Path)
    p.add_argument("--lengths", nargs="+", type=int, default=[])
    p.add_argument("--page-size", type=int, default=1)
    a = p.parse_args()
    try:
        if min([a.page_size] + a.lengths) <= 0:
            raise ValueError("lengths and page-size must be positive")
        print(
            json.dumps(
                dict(
                    page_size=a.page_size,
                    ranks=parse(a.log, a.lengths, a.page_size),
                    hbm_by_board_chip=smi(a.smi) if a.smi else NA,
                ),
                indent=2,
                allow_nan=False,
            )
        )
    except (OSError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()

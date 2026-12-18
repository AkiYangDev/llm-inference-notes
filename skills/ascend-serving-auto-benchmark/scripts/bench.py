"""Generate bounded launch alternatives and evaluate completed native AISBench runs."""

import argparse
import csv
import itertools
import json
import math
import re
import shlex
from pathlib import Path

NA = "NOT_OBSERVED"


def load(path):
    return json.loads(path.read_text("utf-8-sig"))


def scalar(v, unit=""):
    if v in (None, "", "-", "N/A", NA):
        return NA
    if isinstance(v, bool):
        raise ValueError("invalid boolean metric")
    m = re.fullmatch(r"\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)\s*([^\s]*)\s*", str(v))
    if not m:
        raise ValueError(f"invalid metric {v!r}")
    x = float(m[1])
    if not math.isfinite(x) or x < 0:
        raise ValueError("negative or nonfinite metric")
    if unit == "ms" and m[2] in ["ms", "s", "us", "μs", "µs"]:
        return x * {"ms": 1, "s": 1000, "us": 0.001, "μs": 0.001, "µs": 0.001}[m[2]]
    if m[2] != unit:
        raise ValueError(f"unit mismatch {v!r}, expected {unit}")
    return x


def integer(v):
    x = scalar(v)
    if x == NA:
        return NA
    if not x.is_integer():
        raise ValueError("expected integer count")
    return int(x)


def telemetry(t):
    if t is None:
        t = {}
    if not isinstance(t, dict):
        raise ValueError("telemetry must be an object")
    window = t.get("window", NA)
    if window != "same_run":
        t = {}
    out = {
        k: integer(t.get(k))
        for k in [
            "accepted",
            "proposed",
            "verify_rounds",
            "committed",
            "gamma",
            "verify_width",
            "uncached_input_tokens",
        ]
    }
    for k in ["draft_ms", "verify_ms", "al"]:
        out[k] = scalar(t.get(k))
    out["strict_acceptance"] = NA
    out["al_source"] = "measured" if out["al"] != NA else NA
    out["window"] = window
    if out["window"] != "same_run":
        return {k: NA for k in out} | {"window": out["window"]}
    a, p = out["accepted"], out["proposed"]
    if NA not in (a, p):
        if a > p:
            raise ValueError("accepted exceeds proposed")
        if p:
            out["strict_acceptance"] = a / p
    if (
        out["al"] == NA
        and out["committed"] != NA
        and out["verify_rounds"] not in (NA, 0)
    ):
        out["al"] = out["committed"] / out["verify_rounds"]
        out["al_source"] = "committed_per_verify_including_bonus"
    v = out["verify_rounds"]
    if v == 0 and any(out[k] not in (NA, 0) for k in ("accepted", "committed", "al")):
        raise ValueError("tokens without verify rounds")
    if out["verify_width"] != NA:
        if out["verify_width"] == 0:
            raise ValueError("verify width must be positive")
        if out["al"] != NA and out["al"] > out["verify_width"]:
            raise ValueError("AL exceeds verify width")
        if (
            v != NA
            and out["committed"] != NA
            and out["committed"] > v * out["verify_width"]
        ):
            raise ValueError("committed exceeds verify capacity")
    if a != NA and out["committed"] != NA and a > out["committed"]:
        raise ValueError("accepted exceeds committed in the same scope")
    return out


def report(path, t):
    base = path.with_suffix("") if path.suffix in (".csv", ".json") else path
    meta = load(Path(str(base) + ".json"))

    def raw(name):
        v = meta.get(name)
        return v.get("total") if isinstance(v, dict) else v

    data = {
        k: integer(raw(name))
        for k, name in [
            ("requests", "Total Requests"),
            ("success", "Success Requests"),
            ("failed", "Failed Requests"),
            ("input_tokens", "Total Input Tokens"),
            ("output_tokens", "Total Generated Tokens"),
            ("max_concurrency", "Max Concurrency"),
        ]
    }
    data["duration_ms"] = scalar(raw("Benchmark Duration"), "ms")
    for k in ["input", "output", "total"]:
        data[k + "_tps"] = scalar(raw(k.title() + " Token Throughput"), "token/s")
    for k in ["ttft", "tpot", "itl", "e2e"]:
        for stat in ("mean", "p95", "p99"):
            data[k + "_" + stat + "_ms"] = NA
    counts = {}
    with Path(str(base) + ".csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("Stage", "total").lower() != "total":
                continue
            key = row["Performance Parameters"].lower().strip()
            if key == "e2el":
                key = "e2e"
            if key not in ("ttft", "tpot", "e2e", "itl", "inputtokens", "outputtokens"):
                continue
            if key in counts:
                raise ValueError("duplicate total row " + key)
            counts[key] = integer(row.get("N"))
            if key.endswith("tokens"):
                data[key + "_range"] = [integer(row.get(col)) for col in ("Min", "Max")]
            else:
                for stat, col in [("mean", "Average"), ("p95", "P95"), ("p99", "P99")]:
                    data[key + "_" + stat + "_ms"] = scalar(row.get(col), "ms")
    if not counts:
        raise ValueError("no total rows")
    data["samples"] = counts
    checks = data["inconsistencies"] = []
    for key in ["ttft", "e2e", "tpot", "inputtokens", "outputtokens"]:
        if key == "tpot" and data.get("outputtokens_range") == [1, 1]:
            continue
        if key in counts and data["success"] != NA and counts[key] != data["success"]:
            checks.append(key + " sample count")
    if data["duration_ms"] not in (NA, 0) and NA not in (
        data["input_tokens"],
        data["output_tokens"],
    ):
        for key, num in [
            ("input", data["input_tokens"]),
            ("output", data["output_tokens"]),
            ("total", data["input_tokens"] + data["output_tokens"]),
        ]:
            actual = data[key + "_tps"]
            expected = num * 1000 / data["duration_ms"]
            if actual != NA and not math.isclose(
                actual, expected, rel_tol=0.001, abs_tol=0.001
            ):
                checks.append(key + " throughput vs duration")
    data["spec"] = telemetry(t)
    data["uncached_input_tps"] = NA
    u = data["spec"]["uncached_input_tokens"]
    if u != NA and data["input_tokens"] != NA:
        if u > data["input_tokens"]:
            raise ValueError("uncached > total")
        if data["duration_ms"] not in (0, NA):
            data["uncached_input_tps"] = u * 1000 / data["duration_ms"]
    if data.get("outputtokens_range") == [1, 1]:
        for k in list(data):
            if k.startswith(("itl_", "tpot_")):
                data[k] = NA
    return data


def plan(cfg):
    base = cfg["baseline"]
    grid = cfg["search_space"]
    cap = cfg.get("limit", 12)
    if not isinstance(cap, int) or not 1 <= cap <= 128:
        raise ValueError("limit must be 1..128")
    if not set(grid) <= set(base):
        raise ValueError("missing baseline for search knob")
    if not all(re.fullmatch(r"--[A-Za-z0-9_-]+", k) for k in base):
        raise ValueError("invalid flag")
    fixed = cfg["server_argv"]
    client = cfg["aisbench_argv"]
    if not all(
        isinstance(v, list) and v and all(isinstance(x, str) for x in v)
        for v in [fixed, client]
    ):
        raise ValueError("use argv arrays")
    if any(x.split("=")[0] in base for x in fixed):
        raise ValueError("duplicate launch flag")
    if not all(isinstance(v, list) and v for v in grid.values()):
        raise ValueError("empty or invalid grid")
    if math.prod(len(v) for v in grid.values()) > 10000:
        raise ValueError("narrow search grid")
    out = []
    for flags in itertools.chain(
        [base],
        (
            base | dict(zip(grid, values))
            for values in itertools.product(*grid.values())
        ),
    ):
        argv = fixed.copy()
        for key, val in flags.items():
            if not isinstance(val, (int, float, str, bool)):
                raise ValueError("flag value must be scalar")
            if val is False:
                continue
            argv.append(key)
            if val is not True:
                argv.append(str(val))
        cmd = shlex.join(argv)
        if any(r["server"] == cmd for r in out):
            continue
        out.append(
            dict(
                id="baseline" if not out else "trial-" + str(len(out)),
                flags=flags,
                server=cmd,
                benchmark=shlex.join(client),
            )
        )
        if len(out) == cap:
            break
    return out


def rank(path):
    cfg = load(path)
    contract = cfg["contract"]
    required = "model revision device npu_count cann workload cache requests concurrency rate input_len output_len window".split()
    if any(contract.get(k) in (None, "", NA) for k in required):
        raise ValueError("incomplete workload contract")
    for key in ["requests", "concurrency", "npu_count", "input_len", "output_len"]:
        if type(contract[key]) is not int or contract[key] <= 0:
            raise ValueError("invalid " + key)
    obj = cfg["maximize"]
    if obj not in ("input_tps", "output_tps", "total_tps", "uncached_input_tps"):
        raise ValueError("unknown objective")
    sla = cfg["sla_max_ms"]
    if not sla or any(
        not re.fullmatch("(e2e|ttft|tpot|itl)_(p95|p99|mean)_ms", k) or scalar(v) == NA
        for k, v in sla.items()
    ):
        raise ValueError("invalid SLA")
    candidates = {r["id"]: r for r in plan(cfg)}
    seen = set()
    artifacts = set()
    for row in cfg["runs"]:
        rid = row["id"]
        if rid not in candidates or rid in seen:
            raise ValueError("unknown/duplicate candidate " + rid)
        seen.add(rid)
        dst = candidates[rid]
        why = dst["excluded"] = []
        if row.get("status") != "ok":
            why.append(row.get("status") or "missing status")
            continue
        if row.get("observed") != contract:
            why.append("contract mismatch")
        if row.get("effective_flags") != dst["flags"]:
            why.append("effective flags mismatch")
        if row.get("correctness") != "pass":
            why.append("correctness not verified")
        try:
            stem = (path.parent / row["result"]).resolve()
            if stem.suffix in (".json", ".csv"):
                stem = stem.with_suffix("")
            if stem in artifacts:
                raise ValueError("duplicate result artifact")
            artifacts.add(stem)
            m = report(stem, row.get("telemetry", {}))
            dst["result"] = str(row["result"])
            dst["metrics"] = m
            why.extend(m["inconsistencies"])
            if (
                m["max_concurrency"] in (NA, 0)
                or m["max_concurrency"] > contract["concurrency"]
            ):
                why.append("observed concurrency outside cap")
            if (
                m["failed"] != 0
                or m["requests"] != contract["requests"]
                or m["success"] != m["requests"]
            ):
                why.append("requests/failed")
            for side in ("input", "output"):
                expected = contract[side + "_len"]
                if (
                    m.get(side + "tokens_range") != [expected, expected]
                    or m[side + "_tokens"] != expected * contract["requests"]
                ):
                    why.append(side + " length")
            if m[obj] == NA or m["duration_ms"] in (NA, 0):
                why.append("missing throughput/window")
            for k, v in sla.items():
                sample = m["samples"].get(k.split("_")[0], NA)
                if sample in (0, NA) or m[k] == NA or m[k] > float(v):
                    why.append("SLA " + k)
        except (
            ValueError,
            KeyError,
            OSError,
            TypeError,
            AttributeError,
            csv.Error,
        ) as err:
            why.append("artifact: " + str(err))
    for rid in candidates.keys() - seen:
        candidates[rid]["excluded"] = ["not run"]
    eligible = [r for r in candidates.values() if not r["excluded"]]
    best = max(eligible, key=lambda r: r["metrics"][obj])["id"] if eligible else NA
    return dict(
        contract=contract,
        objective=obj,
        sla=sla,
        best_observed=best,
        rows=list(candidates.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["plan", "report", "rank"])
    p.add_argument("path", type=Path)
    p.add_argument("--telemetry", type=Path)
    a = p.parse_args()
    try:
        if a.mode == "plan":
            out = plan(load(a.path))
        elif a.mode == "report":
            out = report(a.path, load(a.telemetry) if a.telemetry else {})
        else:
            out = rank(a.path)
        print(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        p.error(str(exc))

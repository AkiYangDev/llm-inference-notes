"""Recompute one observation window at a time. Use '-' for JSON on stdin."""

import argparse
import json
import math
import sys

NA = "NOT_OBSERVED"


def measure(row):
    if not isinstance(row.get("window"), str) or not row["window"].strip():
        raise ValueError("window must identify the measured population")

    def count(key):
        n = row.get(key)
        if n in (NA, None):
            return None
        if type(n) is not int or n < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
        return n

    def ratio(a, b):
        return a / b if a is not None and b else NA

    names = [
        "output_tokens",
        "verify_calls",
        "accepted_drafts",
        "actual_proposals",
        "verified_slots",
        "input_tokens",
        "cached_tokens",
        "physical_npus",
        "failures",
        "gamma",
        "verify_width",
    ]
    c = {k: count(k) for k in names}
    for x, y in [
        ("cached_tokens", "input_tokens"),
        ("accepted_drafts", "actual_proposals"),
    ]:
        if None not in (c[x], c[y]) and c[x] > c[y]:
            raise ValueError(f"{x} exceeds {y} in {row['window']}")
    sec = row.get("elapsed_s")
    if sec in (None, NA):
        sec = None
    elif type(sec) not in (int, float) or not math.isfinite(sec) or sec <= 0:
        raise ValueError("elapsed_s must be positive wall time")
    if c["physical_npus"] == 0:
        raise ValueError("physical_npus must be positive")
    net = None
    if None not in (c["input_tokens"], c["cached_tokens"]):
        net = c["input_tokens"] - c["cached_tokens"]
    card_s = sec * c["physical_npus"] if sec and c["physical_npus"] else None
    out = dict(
        window=row["window"],
        **{k: NA if v is None else v for k, v in c.items()},
        elapsed_s=sec or NA,
        AL_output_proxy=ratio(c["output_tokens"], c["verify_calls"]),
        strict_AR=ratio(c["accepted_drafts"], c["actual_proposals"]),
        output_tok_s=ratio(c["output_tokens"], sec),
        output_tok_s_npu=ratio(c["output_tokens"], card_s),
        noncached_input_tok_s_npu=ratio(net, card_s),
    )
    if "reported" in row:
        out["reported"] = row["reported"]
        out["acceptance_coverage"] = row.get("coverage", NA)
    return out


def report_window(doc, columns, values):
    if not isinstance(values, list):
        raise TypeError("expected a report row array")
    if not isinstance(doc.get("workload"), dict):
        raise TypeError("invalid report workload")

    r = dict(zip(columns, values, strict=True))
    population = r["纳入N"]
    result = {
        "window": r["区间"],
        "physical_npus": doc["workload"]["physical_cards"],
        "reported": r,
        "coverage": NA,
    }
    if result["window"] == "whole":
        a = doc.get("whole_acceptance")
        if a is None:
            a = {}
        if not isinstance(a, dict):
            raise ValueError("invalid whole_acceptance")
        observed = a.get("coverage")
        expected = a.get("expected")
        result.update(
            coverage={
                "observed": observed,
                "expected": expected,
                "population": population,
            }
        )
        if (
            all(type(v) is int for v in (observed, expected, population))
            and observed > 0
            and observed == expected == population
        ):
            result.update(
                output_tokens=a.get("output_tokens"),
                verify_calls=a.get("verify_calls"),
                accepted_drafts=a.get("accepted_drafts_before_output_stop"),
                verified_slots=a.get("verified_draft_slots"),
                actual_proposals=a.get("actual_generated_proposals"),
            )
        else:
            result["coverage"]["reason"] = "incomplete_or_mismatched"
    return result


def inputs(doc):
    if isinstance(doc, list):
        return doc, None
    if not isinstance(doc, dict):
        raise TypeError("expected a window, array or report")
    if "main_table" not in doc:
        return [doc], None
    table = doc["main_table"]
    if not isinstance(table, dict) or not isinstance(table.get("rows"), list):
        raise TypeError("invalid report table")
    columns = table.get("columns")
    if not isinstance(columns, list) or not all(isinstance(x, str) for x in columns):
        raise ValueError("invalid report columns")
    if len(set(columns)) != len(columns) or not {"区间", "纳入N"}.issubset(columns):
        raise ValueError("duplicate or missing report columns")
    return table["rows"], columns


def windows(doc):
    rows, columns = inputs(doc)
    for row in rows:
        yield report_window(doc, columns, row) if columns is not None else row


def calculate(doc):
    rows, columns = inputs(doc)
    results = []
    for index, raw in enumerate(rows):
        window = NA
        try:
            row = report_window(doc, columns, raw) if columns is not None else raw
            if not isinstance(row, dict):
                raise TypeError("expected a window object")
            if isinstance(row.get("window"), str):
                window = row["window"]
            result = measure(row)
            json.dumps(result, allow_nan=False)
            results.append(result)
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            results.append(
                {
                    "status": "INVALID",
                    "index": index,
                    "window": window,
                    "error": str(exc),
                }
            )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json")
    args = p.parse_args()
    try:
        if args.json == "-":
            doc = json.load(sys.stdin)
        else:
            with open(args.json, encoding="utf-8-sig") as f:
                doc = json.load(f)
        results = calculate(doc)
        if not results:
            raise ValueError("empty window list")
        print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, OSError) as exc:
        p.error(str(exc))
    if any(item.get("status") == "INVALID" for item in results):
        sys.exit(1)

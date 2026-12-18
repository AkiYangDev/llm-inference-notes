"""Compare two real-valued NumPy arrays offline, including optional per-axis diagnostics."""

import argparse
import json
import math

import numpy as np


def metrics(got, ref, atol, rtol):
    n = int(got.size)
    if not n:
        return dict(status="EMPTY", elements=0)
    finite = np.isfinite(got) & np.isfinite(ref)
    diff = np.abs(got - ref)
    bad = ~finite | (diff > atol + rtol * np.abs(ref))
    count = int(np.count_nonzero(bad))
    out = dict(
        status="MISMATCH" if count else "MATCH",
        elements=n,
        mismatches=count,
        nonfinite=int(n - finite.sum()),
    )
    if count:
        first = tuple(int(x) for x in np.unravel_index(int(bad.argmax()), bad.shape))
        out["first"] = first
        out["first_values"] = [str(got[first]), str(ref[first])]
    if finite.any():
        d = diff[finite]
        r = ref[finite]

        def norm(x):
            scale = float(np.max(np.abs(x)))
            return scale * float(np.linalg.norm(x / scale)) if scale else 0.0

        den = norm(r)
        out.update(
            finite_max_abs=float(d.max()),
            finite_mean_abs=float(d.mean()),
            finite_relative_l2=norm(d) / den if den else None,
        )
    return out


def compare(actual, expected, atol, rtol, axis=None):
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch {actual.shape} vs {expected.shape}")
    if not all(x.dtype.kind == "f" for x in (actual, expected)):
        raise ValueError("compare decoded floating-point tensors, not packed codes")
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    a, b = (
        actual.astype(np.float64, copy=False),
        expected.astype(np.float64, copy=False),
    )
    with np.errstate(invalid="ignore", over="raise"):
        out = metrics(a, b, atol, rtol)
        out.update(
            shape=list(a.shape),
            dtypes=[str(actual.dtype), str(expected.dtype)],
            atol=atol,
            rtol=rtol,
        )
        if axis is not None:
            groups = [
                metrics(x, y, atol, rtol)
                for x, y in zip(np.moveaxis(a, axis, 0), np.moveaxis(b, axis, 0))
            ]
            out.update(axis=axis, groups=groups)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actual")
    p.add_argument("reference")
    p.add_argument("--atol", type=float, required=True)
    p.add_argument("--rtol", type=float, required=True)
    p.add_argument("--axis", type=int)
    args = p.parse_args()
    result = compare(
        np.load(args.actual, allow_pickle=False),
        np.load(args.reference, allow_pickle=False),
        args.atol,
        args.rtol,
        args.axis,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit({"MATCH": 0, "MISMATCH": 1, "EMPTY": 2}[result["status"]])

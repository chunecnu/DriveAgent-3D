"""Support counts and deterministic block intervals for measured rates."""

import numpy as np


def unit(ds, scene, scan):
    # Aligned non-overlapping blocks, never combine two recordings.
    return (scene, scan // 100 if ds == "semantickitti" else 0)


def minimum(value):
    if type(value) is not int or not 1 <= value <= 10**8:
        raise ValueError("Evidence thresholds must be positive integers.")
    return value


def support(ds, blocks, num, denom, min_samples=20, min_units=5, *, complete=True):
    """Resample whole scenes / scan blocks. Each sampled unit carries all its points."""
    minimum(min_samples)
    minimum(min_units)
    values = np.asarray([blocks[k] for k in sorted(blocks)], dtype=np.float64).reshape(
        -1, 2
    )
    values = values[values[:, 1] > 0]
    n = len(values)
    state = (
        "no_data"
        if not denom
        else "incomplete"
        if not complete
        else "insufficient"
        if denom < min_samples or n < min_units
        else "supported"
    )
    lo = hi = None
    if state == "supported" and n >= 5 and num is not None:
        rng = np.random.default_rng(42)
        out = []
        for _ in range(20):
            counts = values[rng.integers(n, size=(50, n))].sum(axis=1)
            out.extend(100 * counts[:, 0] / counts[:, 1])
        lo, hi = map(float, np.percentile(out, (2.5, 97.5)))
    return dict(
        evidence_status=state,
        sample_size=int(denom),
        units=n,
        unit="100_scans" if ds == "semantickitti" else "scene",
        min_samples=min_samples,
        min_units=min_units,
        ci_low=lo,
        ci_high=hi,
        largest_unit_pct=float(100 * values[:, 1].max() / denom)
        if n and denom
        else None,
    )

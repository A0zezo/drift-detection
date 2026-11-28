"""Detect distribution drift between a reference and a new batch of data.

Implements the three checks people actually use on tabular features:
  * PSI  (population stability index) for numeric and categorical features
  * KS   (two-sample Kolmogorov-Smirnov) for numeric features
  * chi-square test of independence for categorical features

Thresholds (rules of thumb, not laws):
  PSI  < 0.10 stable | 0.10-0.25 moderate | > 0.25 major shift
  KS   p < 0.05 means the two samples differ at the 95% level
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

PSI_MINOR = 0.10
PSI_MAJOR = 0.25


@dataclass
class FeatureDrift:
    feature: str
    kind: str            # numeric | categorical
    psi: float
    p_value: float | None
    statistic: float | None
    verdict: str         # stable | moderate | major
    detail: dict = field(default_factory=dict)


def _psi_bins(reference: np.ndarray, buckets: int = 10) -> np.ndarray:
    edges = np.quantile(reference, np.linspace(0, 1, buckets + 1))
    edges = np.unique(edges)
    if edges.size < 3:  # constant or near-constant feature
        edges = np.array([-np.inf, edges[0], np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi_numeric(reference, current, buckets: int = 10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("empty input")
    edges = _psi_bins(ref, buckets)
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    eps = 1e-6
    ref_pct = np.clip(ref_counts / ref_counts.sum(), eps, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_categorical(reference, current) -> float:
    ref = np.asarray(reference, dtype=object)
    cur = np.asarray(current, dtype=object)
    cats = sorted(set(ref.tolist()) | set(cur.tolist()), key=str)
    eps = 1e-6
    out = 0.0
    for c in cats:
        r = max((ref == c).mean(), eps)
        n = max((cur == c).mean(), eps)
        out += (n - r) * np.log(n / r)
    return float(out)


def _verdict(psi: float) -> str:
    if psi >= PSI_MAJOR:
        return "major"
    if psi >= PSI_MINOR:
        return "moderate"
    return "stable"


def check_numeric(name: str, reference, current, alpha: float = 0.05, buckets: int = 10) -> FeatureDrift:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    psi = psi_numeric(ref, cur, buckets)
    ks = stats.ks_2samp(ref, cur)
    return FeatureDrift(
        feature=name,
        kind="numeric",
        psi=round(psi, 4),
        p_value=float(ks.pvalue),
        statistic=float(ks.statistic),
        verdict=_verdict(psi),
        detail={
            "ref_mean": round(float(ref.mean()), 3),
            "cur_mean": round(float(cur.mean()), 3),
            "ks_significant": bool(ks.pvalue < alpha),
        },
    )


def check_categorical(name: str, reference, current, alpha: float = 0.05) -> FeatureDrift:
    ref = np.asarray(reference, dtype=object)
    cur = np.asarray(current, dtype=object)
    psi = psi_categorical(ref, cur)
    cats = sorted(set(ref.tolist()) | set(cur.tolist()), key=str)
    table = np.array([[int((ref == c).sum()) for c in cats], [int((cur == c).sum()) for c in cats]])
    # Drop categories that are empty in both rows; chi2 needs at least one nonzero row
    keep = table.sum(axis=0) > 0
    table = table[:, keep]
    if table.shape[1] < 2:
        p = None
        stat = None
    else:
        stat, p, _, _ = stats.chi2_contingency(table, correction=False)
        stat, p = float(stat), float(p)
    return FeatureDrift(
        feature=name,
        kind="categorical",
        psi=round(psi, 4),
        p_value=p,
        statistic=stat,
        verdict=_verdict(psi),
        detail={
            "ref_top": max(cats, key=lambda c: (ref == c).sum()),
            "cur_top": max(cats, key=lambda c: (cur == c).sum()),
            "chi2_significant": bool(p is not None and p < alpha),
        },
    )


def drift_report(reference: dict, current: dict, alpha: float = 0.05) -> list[FeatureDrift]:
    """`reference` and `current` map feature name -> 1-D array-like."""
    missing = set(reference) - set(current)
    if missing:
        raise ValueError(f"current batch missing features: {sorted(missing)}")
    out = []
    for name, ref_vals in reference.items():
        cur_vals = current[name]
        arr = np.asarray(ref_vals)
        if np.issubdtype(arr.dtype, np.number):
            out.append(check_numeric(name, ref_vals, cur_vals, alpha))
        else:
            out.append(check_categorical(name, ref_vals, cur_vals, alpha))
    return out


def any_major(report: list[FeatureDrift]) -> bool:
    return any(d.verdict == "major" for d in report)

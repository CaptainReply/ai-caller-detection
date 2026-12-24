"""EER, bootstrap confidence intervals, fixed-threshold FAR/FRR, DET points.

Convention: score = P(bona fide); higher means more likely real. A clip is accepted as real
when score >= threshold.
  FAR = share of spoofs (AI callers) accepted   = mean(spoof_scores >= t)
  FRR = share of bona fide (real callers) flagged = mean(real_scores < t)
"""
from __future__ import annotations

import numpy as np


def eer(real: np.ndarray, spoof: np.ndarray) -> tuple[float, float]:
    """Returns (EER, threshold at the EER point). Exact ROC-based computation."""
    real = np.asarray(real, dtype=np.float64)
    spoof = np.asarray(spoof, dtype=np.float64)
    scores = np.concatenate([real, spoof])
    labels = np.concatenate([np.ones(len(real)), np.zeros(len(spoof))])
    order = np.argsort(scores, kind="mergesort")
    s, lab = scores[order], labels[order]
    # threshold just above s[i]: everything up to i is rejected
    frr = np.concatenate([[0.0], np.cumsum(lab) / len(real)])  # real rejected
    far = np.concatenate([[1.0], 1 - np.cumsum(1 - lab) / len(spoof)])  # spoof accepted
    thr = np.concatenate([[s[0] - 1e-9], s])
    i = int(np.argmin(np.abs(far - frr)))
    # linear interpolation between the two closest points for a stable EER
    if i + 1 < len(far) and (far[i] - frr[i]) * (far[i + 1] - frr[i + 1]) < 0:
        a = far[i] - frr[i]
        b = far[i + 1] - frr[i + 1]
        w = a / (a - b)
        e = frr[i] + w * (frr[i + 1] - frr[i])
    else:
        e = (far[i] + frr[i]) / 2
    return float(e), float(thr[i] + 1e-12)


def far_frr(real: np.ndarray, spoof: np.ndarray, t: float) -> tuple[float, float]:
    return float(np.mean(np.asarray(spoof) >= t)), float(np.mean(np.asarray(real) < t))


def bootstrap_eer(real: np.ndarray, spoof: np.ndarray, n: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% CI of the EER, resampling real and spoof clips separately (stratified)."""
    rng = np.random.default_rng(seed)
    real = np.asarray(real)
    spoof = np.asarray(spoof)
    vals = np.empty(n)
    for k in range(n):
        vals[k] = eer(rng.choice(real, len(real)), rng.choice(spoof, len(spoof)))[0]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_diff(real_a, spoof_a, real_b, spoof_b, n: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Paired bootstrap of EER(a) - EER(b) when a and b score the same clips (same order).
    Returns (diff, lo, hi)."""
    rng = np.random.default_rng(seed)
    real_a, spoof_a, real_b, spoof_b = map(np.asarray, (real_a, spoof_a, real_b, spoof_b))
    d = np.empty(n)
    for k in range(n):
        ir = rng.integers(0, len(real_a), len(real_a))
        isp = rng.integers(0, len(spoof_a), len(spoof_a))
        d[k] = eer(real_a[ir], spoof_a[isp])[0] - eer(real_b[ir], spoof_b[isp])[0]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return eer(real_a, spoof_a)[0] - eer(real_b, spoof_b)[0], float(lo), float(hi)


def det_points(real: np.ndarray, spoof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(FAR, FRR) over all thresholds, for a DET plot."""
    t = np.unique(np.concatenate([real, spoof]))
    far = np.array([np.mean(spoof >= x) for x in t])
    frr = np.array([np.mean(real < x) for x in t])
    return far, frr

"""Statistics of the ablation: what is computed for one (arm, workload) and how an effect is called.

Q-error is max(est, true) / min(est, true) with both clamped to >= 1 row (decisions/0001), over the
queries with true > 0; it is reported as a distribution (p50 / p90 / p95 / p99 / max), never one number.

Arm and reference answer the same queries, so every comparison is paired, on the log scale:

    d_i   = log q_arm(i) - log q_ref(i)
    d_mlq = mean_i d_i            ("change in mean log q-error"; exp(d_mlq) = geometric-mean q-error ratio)

with a percentile bootstrap over queries (B resamples, the same index draw for arm and reference) for
the 95 % interval of d_mlq and of the p95 / p99 ratios, and a Wilcoxon signed-rank test on d.

Two sources of spurious "effects" are controlled explicitly:

* query sampling: the bootstrap interval. A p99 of a 150-query workload is one or two queries; its
  interval says so.
* retraining: only the flow nets depend on the seed, and re-training them moves the tail (EXP-052:
  corrpair p99 spans 81-113 over three seeds). The reference is therefore built on three seeds and the
  largest seed-to-seed |d_mlq| of a workload is its noise floor (``noise``).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

B = 2000                      # bootstrap resamples
PRACTICAL = 0.01              # |d_mlq| below 1 % in geometric mean is not called an effect, whatever its p-value


def qsum(q):
    q = np.asarray(q, np.float64)
    p = lambda k: float(np.percentile(q, k))
    return dict(n=int(q.size), p50=p(50), p90=p(90), p95=p(95), p99=p(99), max=float(q.max()), mlq=float(np.log(q).mean()))


def paired(q_arm, q_ref, seed=0):
    """Paired comparison of two q-error vectors over the same queries (see the module docstring)."""
    qa, qr = np.asarray(q_arm, np.float64), np.asarray(q_ref, np.float64)
    assert qa.shape == qr.shape and qa.size > 0
    assert qa.size <= 200_000, "paired() resamples B x n indices: use paired_units for millions of items"
    d = np.log(qa) - np.log(qr)
    n = d.size
    idx = np.random.default_rng(seed).integers(0, n, (B, n))
    dm = d[idx].mean(1)
    A, R = qa[idx], qr[idx]
    out = dict(d_mlq=float(d.mean()), d_mlq_lo=float(np.percentile(dm, 2.5)), d_mlq_hi=float(np.percentile(dm, 97.5)),
               better=int((d < -1e-9).sum()), worse=int((d > 1e-9).sum()), same=int((np.abs(d) <= 1e-9).sum()),
               moved_1pct=float((np.abs(d) > np.log(1.01)).mean()))
    for k in (95, 99):
        r = np.percentile(A, k, axis=1) / np.percentile(R, k, axis=1)
        out[f"p{k}_ratio"] = float(np.percentile(qa, k) / np.percentile(qr, k))
        out[f"p{k}_ratio_lo"], out[f"p{k}_ratio_hi"] = float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))
    nz = np.abs(d) > 1e-12
    out["wilcoxon_p"] = float(wilcoxon(d[nz]).pvalue) if nz.sum() >= 10 else float("nan")
    return out


def paired_units(d, unit, seed=0, chunk=50):
    """Mean of the paired log-ratio ``d`` with a cluster bootstrap over ``unit`` (for the copula-level boxes: all
    boxes of one (pair, cluster) unit share its copula and its rows, so the unit is the resampling unit, and the
    resample stays small however many boxes there are)."""
    d = np.asarray(d, np.float64)
    _, inv = np.unique(np.asarray(unit), return_inverse=True)
    s, c = np.bincount(inv, weights=d), np.bincount(inv).astype(np.float64)
    n = len(s); rng = np.random.default_rng(seed); out = np.empty(B)
    for i in range(0, B, chunk):
        idx = rng.integers(0, n, (min(chunk, B - i), n))
        out[i:i + chunk] = s[idx].sum(1) / c[idx].sum(1)
    return dict(d_mlq=float(d.mean()), d_mlq_lo=float(np.percentile(out, 2.5)), d_mlq_hi=float(np.percentile(out, 97.5)))


def boot_ci(q, k, seed=0):
    """95 % bootstrap interval of the k-th percentile of a q-error vector."""
    q = np.asarray(q, np.float64)
    idx = np.random.default_rng(seed).integers(0, q.size, (B, q.size))
    v = np.percentile(q[idx], k, axis=1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def verdict(p, noise):
    """'worse' / 'better' / '=' for one (arm, workload).

    An effect is called only when all three hold: the bootstrap interval of d_mlq excludes 0 (it is not
    query-sampling noise), |d_mlq| exceeds the workload's seed-to-seed band ``noise`` (it is not retraining
    noise), and |d_mlq| >= PRACTICAL (it is not a statistically visible but immaterial shift). The rule was
    fixed before any arm was run. '=' means 'not distinguishable from the reference by this study', which
    is not a proof of equality: the interval is in the table next to it."""
    if p is None:
        return ""
    sig = p["d_mlq_lo"] > 0 or p["d_mlq_hi"] < 0
    big = abs(p["d_mlq"]) > max(noise or 0.0, PRACTICAL)
    if sig and big:
        return "worse" if p["d_mlq"] > 0 else "better"
    return "="

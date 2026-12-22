"""Interval and test helpers (see docs/PREREGISTRATION.md)."""
import json
from math import comb
from pathlib import Path
import numpy as np

STARTS = 45                                  # distinct demo placements; each cell has trials i = 0..n-1, trial i sits on placement i % 45


def wilson(k, n, z=1.959964):
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return float(max(c - h, 0)), float(min(c + h, 1))


def band(y, i):
    """Success rate with a 95% Wilson interval, using fewer effective trials when repeats of one placement tend to agree."""
    y, g = np.asarray(y, float), np.asarray(i) % STARTS; n = len(y); p = y.mean(); G = [y[g == k] for k in np.unique(g)]; m = n / len(G); rho = 0.
    if m > 1 and 0 < p < 1:                      # one-way ANOVA estimate of the within-placement correlation
        msb = sum(len(a) * (a.mean() - p) ** 2 for a in G) / (len(G) - 1); msw = sum(((a - a.mean()) ** 2).sum() for a in G) / (n - len(G)); d = msb + (m - 1) * msw; rho = float(np.clip((msb - msw) / d, 0, 1)) if d else 0.
    ne = n / (1 + (m - 1) * rho); lo, hi = wilson(p * ne, ne); return dict(rate=float(p), lo=lo, hi=hi, k=int(y.sum()), n=n, n_eff=round(ne, 1))


def mcnemar(a, b):
    """Exact two-sided p for paired success lists."""
    a, b = np.asarray(a, bool), np.asarray(b, bool); x, y = int((a & ~b).sum()), int((~a & b).sum()); n = x + y
    return min(1., 2 * sum(comb(n, j) for j in range(min(x, y) + 1)) / 2 ** n) if n else 1.


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p)); m = 0.
    for r, j in enumerate(o): m = max(m, min(1., (len(p) - r) * p[j])); q[j] = m
    return q


def cluster_boot(f, i, B=2000, seed=0):
    """95% interval of f(index array) when whole demo placements are resampled."""
    g = np.asarray(i) % STARTS; ix = [np.where(g == k)[0] for k in np.unique(g)]; r = np.random.default_rng(seed)
    v = [f(np.concatenate([ix[j] for j in r.integers(0, len(ix), len(ix))])) for _ in range(B)]; return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def lines(f):
    """Rollouts in a result file. A line cut off when a job was killed is skipped, and that rollout is simply run again."""
    for l in open(f):
        try: yield json.loads(l)
        except json.JSONDecodeError: pass


def load(folder="results/ladder"):
    root = Path(__file__).resolve().parent.parent / folder; R = {}
    for f in root.rglob("*.jsonl"):
        for r in lines(f): R.setdefault((r["policy"], r["axis"], float(r["x"])), {})[r["i"]] = r
    return R

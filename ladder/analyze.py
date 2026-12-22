"""Turn rollouts into the numbers used everywhere: results/summary.json.   python -m ladder.analyze [folder]

Per policy and axis: success with a 95% band at every rung, the half-success point, the biggest single-step drop, the robustness area, and which rungs are reliably below the unshifted twin."""
import json, sys
import numpy as np
from ladder.axes import AXES
from ladder.stats import STARTS, band, cluster_boot, holm, load
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent


def signflip(d, B=20000, seed=0):
    """Two-sided p that the per-placement mean differences d are centred on zero (random sign flips, whole placements)."""
    d = d[d != 0]
    if not len(d): return 1.
    s = np.random.default_rng(seed).choice([-1, 1], (B, len(d))); return float((1 + (np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum()) / (B + 1))


def half_point(x, y):
    """Shift at which success first falls to half of its unshifted value (straight lines between rungs); nan if it never does."""
    t = y[0] / 2
    for a, b, u, v in zip(x, x[1:], y, y[1:]):
        if v <= t < u or (v <= t and u == t): return a + (b - a) * (u - t) / (u - v) if u != v else a
    return np.nan


def main(folder="results/ladder"):
    R = load(folder); P = sorted({k[0] for k in R}); shift = json.loads((ROOT / "results/shift.json").read_text())["axes"]; out = {}
    for p in P:
        base = R[p, "base", 0.]; ids = np.array(sorted(base)); yb = np.array([base[i]["success"] for i in ids], float); g = ids % STARTS; out[p] = dict(base=band(yb, ids), axes={}); tests = []
        for a in AXES:
            C = [R.get((p, a.key, float(x))) for x in a.rungs[1:]]
            if any(c is None or set(c) != set(base) for c in C): print("incomplete:", p, a.key); continue
            Y = np.array([yb] + [[c[i]["success"] for i in ids] for c in C], float); x = [abs(v - a.rungs[0]) for v in a.rungs] if a.key != "colour" else [1e6 / v - 1e6 / a.rungs[0] for v in a.rungs]           # colour in mired: equal steps look equal
            f = lambda ix: half_point(x, Y[:, ix].mean(1))                                                                                                                                            # noqa: E731
            q = lambda ix: Y[1:, ix].mean() / max(Y[0, ix].mean(), 1e-9)                                                                                                                              # noqa: E731
            m = Y.mean(1); boots = [f(ix) for ix in _resample(ids)]; ok = np.mean(np.isfinite(boots)); drop = m[:-1] - m[1:]; j = int(drop.argmax()); back = (lambda h: a.rungs[0] + np.sign(a.rungs[-1] - a.rungs[0]) * h) if a.key != "colour" else (lambda h: 1e6 / (h + 1e6 / a.rungs[0]))
            hp = f(np.arange(len(ids))); lohi = sorted(float(back(v)) for v in np.nanpercentile(np.where(np.isfinite(boots), boots, x[-1]), [2.5, 97.5]))
            cells = [dict(x=float(v), **band(y, ids), stages={s: sum(c[i]["stage"] == s for i in ids) for s in {c[i]["stage"] for i in ids}}, shift=sh) for v, y, c, sh in zip(a.rungs, Y, [base] + C, shift[a.key])]
            for n, y in enumerate(Y[1:], 1): tests.append((a.key, n, signflip(np.array([(yb - y)[g == k].mean() for k in np.unique(g)]))))
            out[p]["axes"][a.key] = dict(cells=cells, half=None if np.isnan(hp) else round(float(back(hp)), 3), half_ci=[round(v, 3) for v in lohi], half_found=round(float(ok), 3), area=round(float(q(np.arange(len(ids)))), 3), area_ci=[round(v, 3) for v in cluster_boot(q, ids)], cliff=dict(drop=round(float(drop[j]), 3), frm=float(a.rungs[j]), to=float(a.rungs[j + 1])))
        for (a, n, _), h in zip(tests, holm([t[2] for t in tests]) if tests else []): out[p]["axes"][a]["cells"][n]["p_holm"] = round(float(h), 5)
    (ROOT / "results/summary.json").write_text(json.dumps(out, indent=1)); return out


def _resample(ids, B=2000):
    g = ids % STARTS; ix = [np.where(g == k)[0] for k in np.unique(g)]; r = np.random.default_rng(1); return [np.concatenate([ix[j] for j in r.integers(0, len(ix), len(ix))]) for _ in range(B)]


if __name__ == "__main__":
    for p, r in main(*sys.argv[1:]).items():
        print(f"\n{p}: unshifted {r['base']['k']}/{r['base']['n']}")
        for a, v in r["axes"].items(): print(f"  {a:12}", " ".join(f"{c['x']:g}:{100 * c['rate']:.0f}" for c in v["cells"]), "| half at", v["half"], v["half_ci"], "| area", v["area"], "| cliff", v["cliff"]["drop"])

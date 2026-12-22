"""Scores the four pre-registered predictions exactly as written -> results/predictions.json.   python -m ladder.predictions"""
import json
import numpy as np
from ladder.axes import AXES
from ladder.stats import STARTS, load
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; GEO, APP = ("position", "rotation", "camera"), ("light", "colour")


def rungs_to_half(y):
    """Half-success point counted in rungs; 7 if success never halves (one past the last rung)."""
    t = y[0] / 2
    return next((k + (y[k] - t) / (y[k] - y[k + 1]) for k in range(6) if y[k] > t >= y[k + 1]), 7.)


def main():
    R = load("results/ladder"); Y = {}
    for p in ("act", "knn"):
        B = R[p, "base", 0.]; assert set(B) == set(range(180)), p
        for a in AXES:
            C = [B] + [R[p, a.key, float(x)] for x in a.rungs[1:]]; assert all(set(c) == set(range(180)) for c in C), (p, a.key); Y[p, a.key] = np.array([[c[i]["success"] for i in range(180)] for c in C], float)
    def score(ix):
        m = {k: v[:, ix].mean(1) for k, v in Y.items()}; cliff = {a: float((m["act", a][:-1] - m["act", a][1:]).max()) for a in GEO + APP}; half = {k: rungs_to_half(v) for k, v in m.items()}; near = [a.key for a in AXES if abs(half["act", a.key] - half["knn", a.key]) <= 1]
        pos = m["act", "position"]; area = {a.key: float(m["act", a.key][1:].mean() / m["act", a.key][0]) for a in AXES}
        return dict(H1=(all(cliff[a] >= .3 for a in GEO), all(cliff[a] < .3 for a in APP)), H2=(len(near) >= 6,), H3=(bool((pos[0] - pos[1:3]).max() <= .15), bool(pos[6] < .3)), H4=(all(area["payload"] > area[a] for a in GEO),)), dict(cliff=cliff, half_in_rungs={f"{p} {a}": round(v, 2) for (p, a), v in half.items()}, axes_within_one_rung=near, drop_at_1cm=float((pos[0] - pos[1:3]).max()), rate_at_5cm=float(pos[6]), area=area)
    v, d = score(np.arange(180)); r = np.random.default_rng(3); n = 2000; T = {k: np.zeros(len(x)) for k, x in v.items()}
    for _ in range(n):                                                               # how often each part would hold if whole placements were redrawn
        s = score((r.integers(0, STARTS, STARTS)[:, None] + STARTS * np.arange(4)).ravel())[0]
        for k in T: T[k] += np.array(s[k], float) / n
    out = {k: dict(parts=list(map(bool, v[k])), holds=all(v[k]), holds_in_resamples=T[k].round(3).tolist()) for k in v}; (ROOT / "results/predictions.json").write_text(json.dumps(dict(verdicts=out, numbers=d), indent=1)); print(json.dumps(dict(verdicts=out, numbers=d), indent=1))


if __name__ == "__main__": main()

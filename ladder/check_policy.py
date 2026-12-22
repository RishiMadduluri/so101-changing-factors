"""Is a policy wired up correctly? On real frames from its own training demos, does it predict what was recorded?   python -m ladder.check_policy act dp_real"""
import sys
import numpy as np, pandas as pd, torch
from ladder.bank import TRAIN, frames
from ladder.policies import POLICIES
if __name__ == "__main__":
    torch.set_num_threads(4); d = pd.concat(pd.read_parquet(f) for f in sorted((TRAIN / "data").rglob("*.parquet"))).sort_values("index"); X, A, E = np.stack(d["observation.state"]).astype(np.float32), np.stack(d["action"]).astype(np.float32), d["episode_index"].to_numpy(); s0 = [np.where(E == e)[0][0] for e in range(0, 12, 2)]
    want = sorted({t + o for t in s0 for o in (0, 1, 60, 61, 120, 121)}); I = {}
    for c in ("front", "wrist"):
        for i, b in enumerate(frames(c)):
            if i in want: I[c, i] = np.frombuffer(b, np.uint8).reshape(480, 640, 3).copy()
            if i == want[-1]: break
    for n in sys.argv[1:]:
        p = POLICIES[n]()
        for o in (1, 61, 121):
            err, hold = [], []
            for t in s0:
                i = t + o; w = type("W", (), dict(trial=dict(seed=0), before=lambda self, i=i: (X[i - 1], I["front", i - 1], I["wrist", i - 1])))(); p.start(w); a = p(X[i], I["front", i], I["wrist", i])[:32]; r = A[i:i + 32]; err.append(np.abs(a - r).mean(0)); hold.append(np.abs(X[i] - r).mean(0))
            print(f"{n:8} frame {o:3}: mean error per joint, deg", np.round(np.mean(err, 0), 1), "| doing nothing", np.round(np.mean(hold, 0), 1), flush=True)

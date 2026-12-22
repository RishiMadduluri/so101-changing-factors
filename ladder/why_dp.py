"""Why does the Diffusion Policy fail in the twin? Pilot starts only.   python -m ladder.why_dp <variant> <checkpoint>
exec32 = as registered | exec63 = runs all 63 steps it can plan | pushed = the demo's own actions until 20 steps after its arm started to move, then the policy | images = first plan with real against simulated camera frames"""
import sys
import numpy as np, pandas as pd, torch
from ladder.bank import TRAIN, frames
from ladder.policies import Diffusion
from ladder.world import World
if __name__ == "__main__":
    torch.set_num_threads(4); v = sys.argv[1]; p = Diffusion(sys.argv[2]); p.c.n_action_steps = p.net.diffusion.config.n_action_steps = 63 if v == "exec63" else 32; w = World()
    d = pd.concat(pd.read_parquet(f) for f in sorted((TRAIN / "data").rglob("*.parquet"))).sort_values("index"); X, A, E = np.stack(d["observation.state"]).astype(np.float32), np.stack(d["action"]).astype(np.float32), d["episode_index"].to_numpy()
    raw = np.load("data/brick_start.npy"); ids = [k for k in range(len(raw)) if np.isfinite(raw[k, 1])]; ep = lambda i: int(raw[ids[i % len(ids)], 0]); first = lambda e: int(np.where(E == e)[0][0])  # noqa: E731
    move = [int(np.argmax(np.abs(X[E == e] - X[E == e][0]).max(1) > 3)) for e in np.unique(E)]; print("demo steps before the arm has moved 3 deg: median", np.median(move), "min", min(move), "max", max(move), "| brick file column 0:", raw[:3, 0], flush=True)
    if v == "images":
        I, want = {}, {first(ep(i)) + o for i in range(1000, 1004) for o in (0, 1)}
        for c in ("front", "wrist"):
            for k, b in enumerate(frames(c)):
                if k in want: I[c, k] = np.frombuffer(b, np.uint8).reshape(480, 640, 3).copy()
                if k >= max(want): break
        for i in range(1000, 1004):
            x = w.reset(i); f, h = w.images(); k = first(ep(i)); r0 = (X[k], I["front", k], I["wrist", k]); r1 = (X[k + 1], I["front", k + 1], I["wrist", k + 1]); s0, s1 = w.before(), (x, f, h); truth = A[k + 1:k + 64]
            print(i, "start state sim", np.round(x, 1), "real", np.round(X[k + 1], 1))
            for n, a, b in (("real state real images", r0, r1), ("sim state sim images", s0, s1), ("real state sim images", (r0[0], *s0[1:]), (r1[0], *s1[1:])), ("sim state real images", (s0[0], *r0[1:]), (s1[0], *r1[1:]))):
                torch.manual_seed(0); o = type("W", (), dict(before=lambda self, a=a: a))(); p.w = o; q = p(*b); print(f"   {n:24} arm travel over plan, deg {np.abs(q - q[0]).max():6.1f} | error against the demo, deg {np.abs(q[:len(truth)] - truth[:len(q)]).mean():5.1f}", flush=True)
    else:
        for i in range(1000 + 3 * int(sys.argv[3]), 1003 + 3 * int(sys.argv[3])):
            x = w.reset(i); p.start(w); k = first(ep(i)); q = list(A[k:k + move[ep(i)] + 20]) if v == "pushed" else []; path = []
            for t in range(450):
                if t % 45 == 0: path.append(round(float(np.abs(x - x0).max()), 1) if t else 0.); x0 = x if t == 0 else x0
                if not q: f, h = w.images(); q = list(p(x, f, h))
                x = w.step(q.pop(0))
            print(v, i, "success", bool(w.env.success), "closest mm", round(w.far * 1000), "| arm distance from start every 1.5 s, deg", path, flush=True)

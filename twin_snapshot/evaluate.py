"""Closed-loop policy evaluation in the twin. Every result is SIMULATION and is saved as such.

evaluate.py <checkpoint> <name> [--n 45] [--light 1.0] [--dr 0] [--positions demo|grid] [--exec 100] [--workers 4]
"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

W = {}
def positions(kind, n, seed=0):
    B = np.load("data/brick_start.npy"); B = B[np.isfinite(B[:, 1])]; r = np.random.default_rng(seed)
    if kind == "demo": return B[np.arange(n) % len(B), 1:4]
    if kind == "new_rotation": P = B[np.arange(n) % len(B), 1:4].copy(); P[:, 2] = r.uniform(-45, 45, n); return P       # demo positions, any rotation
    ylo, yhi = (np.percentile(B[:, 3], [5, 95]) if kind == "new_position" else (-45, 45))                                 # new positions, rotations like the demos
    lo, hi = B[:, 1:3].min(0), B[:, 1:3].max(0); out = []                          # anywhere in the box the demos span, any yaw, clear of the bowl
    from twin.scene import BOWL
    while len(out) < n:
        q = r.uniform(lo, hi)
        if np.hypot(q[0] - BOWL["x"], q[1] - BOWL["y"]) > BOWL["rim_radius"] + .03: out.append([*q, r.uniform(ylo, yhi)])
    return np.array(out)

class Policy:
    def __init__(self, path, device):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.act.modeling_act import ACTPolicy
        self.t = torch; self.dev = device; c = PreTrainedConfig.from_pretrained(path); c.device = device; self.net = ACTPolicy.from_pretrained(path, config=c).to(device).eval(); self.pre, self.post = make_pre_post_processors(c, path, preprocessor_overrides={"device_processor": {"device": device}})
    def chunk(self, state, front, wrist):
        t = self.t; im = lambda a: t.from_numpy(a).permute(2, 0, 1)[None].float() / 255  # noqa: E731
        b = {"observation.state": t.from_numpy(state)[None], "observation.images.front": im(front), "observation.images.wrist": im(wrist)}
        with t.inference_mode(): return self.post(self.net.predict_action_chunk(self.pre(b)))[0].float().cpu().numpy()

def init(path, device, light, dr, ex):
    import torch; torch.set_num_threads(2)
    from twin.env import Twin
    W.update(pi=Policy(path, device), env=Twin(dr=dr, light=light, brick_friction=1.), ex=ex)

def episode(job):
    i, brick, keep, T = job; env, pi = W["env"], W["pi"]; env.rng = np.random.default_rng(1000 + i); x = env.reset(brick); q = []; tr = []; frames = []; done = 0
    for t in range(T):
        if not q: f, w = env.images(); q = list(pi.chunk(x, f, w)[:W["ex"]])
        if keep and t == 0: frames = [f, w]
        a = q.pop(0); x = env.step(a); tr.append(np.r_[env.d.qpos.copy(), a]); done = done or (t if env.success else 0)     # always full length: judged where the brick is at the END
    return dict(i=i, brick=np.round(brick, 4).tolist(), success=bool(env.success), lifted=bool(env.lift > .025), first_success_step=done or None, touched_after=bool(done and not env.success)), (np.array(tr, np.float32) if keep else None), frames

def wilson(k, n, z=1.96): p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return round(float(c - h), 3), round(float(c + h), 3)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("ckpt"); a.add_argument("name"); a.add_argument("--n", type=int, default=45); a.add_argument("--light", type=float, default=1.); a.add_argument("--dr", type=float, default=0.); a.add_argument("--positions", default="demo"); a.add_argument("--exec", type=int, default=100); a.add_argument("--workers", type=int, default=4); a.add_argument("--T", type=int, default=450); a.add_argument("--device", default="cpu"); a.add_argument("--keep", type=int, default=0); a = a.parse_args(); t0 = time.time()
    P = positions(a.positions, a.n); from pathlib import Path; Path("results/sim_eval").mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers, get_context("spawn"), init, (a.ckpt, a.device, a.light, a.dr, a.exec)) as ex: R = list(ex.map(episode, [(i, P[i], i < a.keep, a.T) for i in range(a.n)]))
    k = sum(r[0]["success"] for r in R); L = sum(r[0]["lifted"] for r in R); out = dict(where="SIMULATION (MuJoCo twin), not the real arm", checkpoint=a.ckpt, positions=a.positions, light=a.light, dr=a.dr, execute_steps=a.exec, max_steps=a.T, rule="at the last step the brick is inside the bowl and the gripper is not touching it", n=a.n, ever_success=sum(r[0]["first_success_step"] is not None for r in R), success=k, lifted=L, wilson95=wilson(k, a.n), episodes=[r[0] for r in R])
    json.dump(out, open(f"results/sim_eval/{a.name}.json", "w"), indent=1); [np.savez_compressed(f"results/sim_eval/{a.name}_{r[0]['i']}.npz", traj=r[1], front=r[2][0], wrist=r[2][1]) for r in R if r[1] is not None]
    print(f"[SIM] {a.name}: in bowl {k}/{a.n} {wilson(k, a.n)}, ever in bowl {out['ever_success']}/{a.n}, lifted {L}/{a.n}, {time.time() - t0:.0f}s")

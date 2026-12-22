"""Physics check: send each real demo's recorded commands, open loop, to the twin with the brick where it really was. Does the twin's brick also land in the bowl?

Usage: replay.py [friction] ; all demos run in parallel threads (MuJoCo releases the GIL).
"""
import copy, json, sys
from concurrent.futures import ThreadPoolExecutor
import mujoco, numpy as np
from twin import scene as s
from twin.real_data import episodes

def in_bowl(m, d): p = d.body("brick").xpos; return np.hypot(p[0] - s.BOWL["x"], p[1] - s.BOWL["y"]) < s.BOWL["rim_radius"] - .008 and p[2] < s.TABLE + s.BOWL["rim_height"] + .012

def run(m, A, S, brick, delay=None, hold=30, rec=None):
    d = mujoco.MjData(m); d.qpos[:6] = s.to_sim(S[0]); d.ctrl[:] = s.to_sim(A[0]); s.set_brick(m, d, *brick); mujoco.mj_forward(m, d); lag = (s.SYS["delay"] if delay is None else delay) * s.FPS; a = s.to_sim(A); lift = 0; err = []
    for t in range(len(A) + hold):
        if t < len(S): err.append(s.to_real(d.qpos[:6]) - S[t])
        for k in range(s.SUB): d.ctrl[:] = a[int(np.clip(np.floor(t + k / s.SUB - lag), 0, len(A) - 1))]; mujoco.mj_step(m, d)
        lift = max(lift, d.body("brick").xpos[2] - s.TABLE - s.BRICK / 2)
        if rec is not None: rec.append(d.qpos.copy())
    return dict(success=bool(in_bowl(m, d)), lift_mm=float(lift * 1000), rms=np.sqrt((np.array(err) ** 2).mean(0)).round(2).tolist(), end=(d.body("brick").xpos).round(3).tolist())

if __name__ == "__main__":
    E = episodes(); B = np.load("data/brick_start.npy"); ids = [e for e in range(50) if np.isfinite(B[e, 1])]; out = {}
    for mu in ([float(x) for x in sys.argv[1:]] or [.6, 1.]):
        m = s.build(brick_friction=mu)
        with ThreadPoolExecutor(9) as ex: R = list(ex.map(lambda e: run(copy.copy(m), *E[e], B[e, 1:4]), ids))
        ok = [r["success"] for r in R]; up = [r["lift_mm"] > 25 for r in R]; print(f"friction {mu}: lifted {sum(up)}/{len(R)}, in bowl {sum(ok)}/{len(R)}; joint rms deg {np.median([r['rms'] for r in R], 0)}"); print("  missed:", [(e, round(r["lift_mm"]), r["end"]) for e, r in zip(ids, R) if not r["success"]][:12]); out[mu] = dict(zip(map(str, ids), R))
    json.dump(out, open("results/replay.json", "w"), indent=1)

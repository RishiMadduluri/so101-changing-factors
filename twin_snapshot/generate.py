"""Simulated demos: Rishi's real demonstrations, bent to new brick poses with inverse kinematics, then run through the randomized twin. Failures are thrown away.

retarget(): in the approach and lift, the recorded gripper path is moved rigidly with the brick; far from the brick it fades back to the original path.
"""
import argparse, json, time
import mujoco, numpy as np
import calibrate as c
from twin import scene as s
from twin.real_data import episodes

E = episodes(); B = np.load("data/brick_start.npy"); GR = {x["ep"]: x["grasp"] for x in c.load()}; SRC = [e for e in GR if np.isfinite(B[e, 1])]
_ok = json.load(open("results/replay.json"))["1.0"]; SRC = [e for e in SRC if _ok.get(str(e), {}).get("success")]
km = s.build(); kd = mujoco.MjData(km); GB = km.body("gripper").id; GP = np.array([.012, 0., -.092])

def fk(q): kd.qpos[:5] = q[:5]; mujoco.mj_kinematics(km, kd); R = kd.xmat[GB].reshape(3, 3).copy(); return kd.xpos[GB] + R @ GP, R
def ik(q, P, R, it=12):
    """Five joints cannot reach every 6-D pose: position is matched exactly, orientation as well as possible."""
    q = q.copy(); J, K = np.zeros((3, km.nv)), np.zeros((3, km.nv))
    for _ in range(it):
        p, R0 = fk(q); mujoco.mj_comPos(km, kd); mujoco.mj_jac(km, kd, J, K, p, GB); D = R @ R0.T; w = .5 * np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]); r = np.r_[P - p, .03 * w]; A = np.r_[J[:, :5], .03 * K[:, :5]]
        q[:5] += np.clip(A.T @ np.linalg.solve(A @ A.T + 1e-7 * np.eye(6), r), -.2, .2)
        if np.linalg.norm(P - p) < 2e-4 and _ > 3: break
    return q, np.linalg.norm(P - fk(q)[0])

def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def retarget(e, brick, rng):
    A, S = E[e]; g = GR[e]; b0 = B[e, 1:4]; dy = (brick[2] - b0[2] + 45) % 90 - 45; a = np.deg2rad(dy); Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); o0, o1 = np.r_[b0[:2], 0], np.r_[brick[:2], 0]
    t = np.arange(len(A)); w = smooth((t - max(g - 75, 10)) / 50.) * (1 - smooth((t - g - 12) / 45.)); Q = np.array([s.to_sim(x) for x in A]); out = Q.copy(); worst = 0
    for i in t[w > 0]:
        P, R = fk(Q[i]); P1 = Rz @ (P - o0) + o1; f = a * w[i]; Rw = np.array([[np.cos(f), -np.sin(f), 0], [np.sin(f), np.cos(f), 0], [0, 0, 1]]); q, err = ik(Q[i] + (out[i - 1] - Q[i - 1] if i else 0), P + w[i] * (P1 - P), Rw @ R); out[i] = q; worst = max(worst, err * (w[i] > .95))
    X = s.to_real(out); X[:, 5] = A[:, 5]; k = max(rng.integers(0, 6), 0); return X[k:].astype(np.float32), worst

def sample(rng, margin=.02):
    lo, hi = B[SRC, 1:3].min(0) - margin, B[SRC, 1:3].max(0) + margin
    while True:
        q = rng.uniform(lo, hi)
        if np.hypot(q[0] - s.BOWL["x"], q[1] - s.BOWL["y"]) > s.BOWL["rim_radius"] + .032 and np.hypot(*q) < .36: break
    q = np.r_[q, rng.uniform(-40, 40)]; cost = [np.hypot(*(B[e, 1:3] - q[:2])) + .0006 * abs((B[e, 3] - q[2] + 45) % 90 - 45) for e in SRC]; return q, SRC[np.argsort(cost)[rng.integers(0, 6)]]

def make(env, rng, render=True):
    """One attempt -> dict of arrays, or None if the brick missed the bowl."""
    q, e = sample(rng); X, err = retarget(e, q, rng)
    if err > .006: return None
    x = env.reset(q, start=E[e][1][0] + rng.normal(0, .8, 6)); st, F, W, ok = [], [], [], 0
    for a in X:
        if render: f, w = env.images(); F.append(f); W.append(w)
        st.append(x); x = env.step(a)
    return dict(state=np.array(st), action=X, front=F, wrist=W, src=e, brick=q) if env.success else None

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--try", dest="n", type=int, default=60); a = a.parse_args(); from twin.env import Twin; env = Twin(dr=1., brick_friction=1.); rng = np.random.default_rng(0); t0 = time.time(); ok = 0
    for i in range(a.n): env.rng = np.random.default_rng(i); ok += make(env, rng, render=False) is not None
    print(f"kept {ok}/{a.n} attempts under full randomization, {(time.time() - t0) / a.n * 1000:.0f} ms each (physics only)")

"""Checkerboard-free camera calibration from the demos themselves.

While the gripper carries the block, forward kinematics gives the block's 3D position and the video its
2D position. Bundle adjustment over all 50 demos recovers the front camera (pose, focal length, distortion),
the joint zero offsets, the table height and the video delay. 10 demos are held out to score it.
"""
import json
import mujoco, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rn
from twin.real_data import episodes

GRIP = np.deg2rad(127.4) / 100
m = mujoco.MjModel.from_xml_path("assets/so101/so101.xml"); gid = m.body("gripper").id
bodies = []; b = gid
while b: bodies.append(b); b = m.body_parentid[b]
bodies = bodies[::-1]
Rfix = [Rn.from_quat(np.roll(m.body_quat[b], -1)).as_matrix() for b in bodies]; Tfix = [m.body_pos[b] for b in bodies]

def fk(q):
    """Vectorised gripper pose for joint angles q (n,5) rad -> R (n,3,3), t (n,3). All hinges are about local z."""
    n = len(q); R = np.tile(np.eye(3), (n, 1, 1)); t = np.zeros((n, 3)); j = 0
    for b, Rf, Tf in zip(bodies, Rfix, Tfix):
        t = t + R @ Tf; R = R @ Rf
        if m.body_jntnum[b]:
            c, s = np.cos(q[:, j]), np.sin(q[:, j]); Z = np.zeros((n, 3, 3)); Z[:, 0, 0] = c; Z[:, 0, 1] = -s; Z[:, 1, 0] = s; Z[:, 1, 1] = c; Z[:, 2, 2] = 1
            R = R @ Z; j += 1
    return R, t

def project(X, cam):
    Y = X @ Rn.from_rotvec(cam[:3]).as_matrix().T + cam[3:6]; x = Y[:, :2] / Y[:, 2:]; r2 = (x ** 2).sum(1, keepdims=True)
    return cam[6] * 1000 * x * (1 + cam[7] * r2) + np.array([320, 240])

def load():
    T = np.load("data/tracks_front.npz")["t"]; eps = episodes(); D = []; o = 0
    for e, (A, S) in enumerate(eps):
        t = T[o:o + len(S)]; o += len(S); p0 = np.nanmedian(t[:15, :2], 0); a0 = np.nanmedian(t[:15, 6])
        area = t[:, 6]; g = S[:, 5]; far = np.hypot(*(t[:, :2] - p0).T) > 15
        mv = next((i for i in range(30, len(S) - 8) if far[i:i + 8].all() and area[i] > .35 * a0), None)
        if mv is None: print("no carry", e); continue
        cl = max(i for i in range(mv) if g[i] > g[max(0, mv - 40):mv].min() + 1.5) + 1 if (g[max(0, mv - 60):mv] > g[mv] + 3).any() else mv - 8
        rel = next((i for i in range(mv, len(S)) if g[i] > np.median(g[mv:mv + 10]) + 4), len(S) - 1)
        idx = np.array([i for i in range(mv, rel - 2) if area[i] > .45 * a0], int)
        D.append(dict(ep=e, S=S, px=t[:, :2], rest=p0, grasp=min(cl, mv - 2), carry=idx, a0=a0))
    return D

def unpack(p): return dict(cam=p[:8], off=np.r_[0, p[8:12]], pg=p[12:15], z=p[15], lag=p[16])

def state_at(S, i, lag):
    x = np.clip(np.asarray(i) - lag, 0, len(S) - 1.001); k = x.astype(int); f = (x - k)[:, None]
    return S[k] * (1 - f) + S[k + 1] * f

def residual(p, D, split=False):
    P = unpack(p); rc, rr, rz = [], [], []
    for d in D:
        R, t = fk(np.deg2rad(state_at(d["S"], d["carry"], P["lag"])[:, :5] + P["off"])); X = R @ P["pg"] + t
        rc.append((project(X, P["cam"]) - d["px"][d["carry"]]))
        R, t = fk(np.deg2rad(d["S"][d["grasp"]][None, :5] + P["off"])); X = R @ P["pg"] + t
        rz.append((X[0, 2] - P["z"]) * 1000); X[:, 2] = P["z"]
        rr.append(project(X, P["cam"]) - d["rest"])
    rc, rr, rz = np.concatenate(rc), np.concatenate(rr), np.array(rz)
    if split: return rc, rr, rz
    return np.r_[rc.ravel() / 4, rr.ravel() / 4 * 3, rz / 4 * 2, (p[8:12]) / 4, p[7] * 5]

if __name__ == "__main__":
    D = load(); print(len(D), "demos,", sum(len(d["carry"]) for d in D), "carry frames"); test = [d for d in D if d["ep"] % 5 == 0]; tr = [d for d in D if d["ep"] % 5]
    best = None
    lo = np.r_[-np.full(3, 7.), -2 * np.ones(3), .40, -.35, -np.full(4, 6.), -.02, -.02, -.105, -.015, 0]
    hi = np.r_[np.full(3, 7.), 2 * np.ones(3), 1.1, .35, np.full(4, 6.), .025, .02, -.07, .035, 6]
    for f, C, rv in ((.45, (.431, -.196, .315), (1.911, 1.813, -.16)), (.55, (.483, -.186, .365), (1.86, 1.85, -.279)), (.65, (.519, -.205, .408), (1.843, 1.822, -.287))):
        R = Rn.from_rotvec(rv).as_matrix(); p = np.r_[rv, -R @ np.array(C), f, 0, 0, 0, 0, 0, 0, 0, -.09, .01, 2.]
        r = least_squares(residual, p, args=(tr,), loss="soft_l1", max_nfev=150, bounds=(lo, hi), x_scale="jac"); print(f, "cost", round(r.cost, 1), flush=True)
        if best is None or r.cost < best.cost: best = r
    r = best; P = unpack(r.x)
    out = {k: v.tolist() if hasattr(v, "tolist") else float(v) for k, v in P.items()}
    for n, E in (("train", tr), ("heldout", test)):
        rc, rr, rz = residual(r.x, E, True); out[n] = dict(carry_px_median=float(np.median(np.hypot(*rc.T))), rest_px_median=float(np.median(np.hypot(*rr.T))), grasp_height_sd_mm=float(rz.std()))
    R = Rn.from_rotvec(P["cam"][:3]).as_matrix(); out["cam_center"] = (-R.T @ P["cam"][3:6]).tolist(); out["fovy"] = float(np.rad2deg(2 * np.arctan(240 / P["cam"][6] / 1000)))
    json.dump(out, open("results/camera.json", "w"), indent=1); print(json.dumps(out, indent=1))

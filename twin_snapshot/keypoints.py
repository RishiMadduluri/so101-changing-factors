"""Front camera pose, focal length, joint zero offsets and video lag from points labelled by eye on 15 real frames."""
import json, itertools
import mujoco, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rn

m = mujoco.MjModel.from_xml_path("assets/so101/so101.xml"); d = mujoco.MjData(m); GRIP = np.deg2rad(127.4) / 100
K = np.load("data/keypoint_frames.npz"); win = K["win"]
# pixel labels {frame: (u, v)}
C1 = {0: (521, 131), 1: (300.5, 182), 2: (587, 137.5), 3: (530, 108), 4: (540, 165), 5: (323, 199.5), 6: (545, 152.5), 7: (562, 168), 8: (516, 134), 9: (338.5, 205.5), 10: (522, 177.5), 11: (535, 122), 12: (347, 202), 13: (304, 173), 14: (529, 115)}
C2 = {0: (488, 119), 1: (258, 142.5), 4: (510.7, 156), 5: (281, 154.5), 6: (515, 142), 8: (485, 122.5), 9: (293, 167.5), 10: (489, 164), 12: (305, 157), 13: (258, 128)}
TIP = {1: (187.5, 192), 2: (492, 234), 11: (444, 216), 12: (231, 209), 13: (187, 179), 14: (449, 199)}
G, J = m.body("gripper").id, m.body("moving_jaw_so101_v1").id   # the long finger the front camera sees is the moving jaw
def plate(sx, sy, face):
    """Corner of the camera-mount plate in the gripper frame; sy=+1 far end, -1 near end; face 0/1 = the two sides."""
    k = m.mesh("wrist_roll_follower_so101_camera_mount").id; V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]; mujoco.mj_kinematics(m, d)
    g = [i for i in range(m.ngeom) if m.geom_dataid[i] == k and m.geom_type[i] == 7][0]; Rg = d.xmat[G].reshape(3, 3); L = (V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - d.xpos[G]) @ Rg
    A = Rg.T @ d.geom_xmat[m.geom("wrist_camera_pcb").id].reshape(3, 3); Y = (L - [-.00101, .05958, -.04515]) @ A; sel = (np.abs(Y[:, 0] - sx * .0204) < 6e-4)
    y = Y[sel, 1].max() if sy > 0 else Y[sel, 1].min(); z = (Y[sel, 2].min(), Y[sel, 2].max())[face]; return A @ [sx * .0204, y, z] + [-.00101, .05958, -.04515]

def state(n, lag):
    x = np.clip(8 - lag, 0, 10.99); k = int(x); return win[n][k] * (1 - x + k) + win[n][k + 1] * (x - k)
def poses(p):
    out = {}
    for n in range(len(win)):
        s = state(n, p[11]); d.qpos[:5] = np.deg2rad(s[:5] + np.r_[0, p[7:11]]); d.qpos[5] = s[5] * GRIP - .1745; mujoco.mj_kinematics(m, d); out[n] = (d.xpos.copy(), d.xmat.reshape(-1, 3, 3).copy())
    return out
def proj(X, p):
    X = np.atleast_2d(X); Y = X @ Rn.from_rotvec(p[:3]).as_matrix().T + p[3:6]; x = Y[:, :2] / Y[:, 2:]
    return (1000 * p[6] * x * (1 + p[12] * (x ** 2).sum(1, keepdims=True)) + [320, 240]).squeeze()
def ray(uv, p, z):
    """Where the pixel's ray meets the horizontal plane at height z."""
    x = (np.atleast_2d(uv) - [320, 240]) / (1000 * p[6]); y = x.copy()
    for _ in range(6): y = x / (1 + p[12] * (y ** 2).sum(1, keepdims=True))
    R = Rn.from_rotvec(p[:3]).as_matrix(); C = -R.T @ p[3:6]; v = np.c_[y, np.ones(len(y))] @ R; return C + (z - C[2])[:, None] / v[:, 2:] * v if np.ndim(z) else C + (z - C[2]) / v[:, 2:] * v

TABLE = -.0024                                                                  # underside of the robot base
import calibrate as c, cv2
D = c.load(); QG = np.array([x["S"][x["grasp"], :5] for x in D]); REST = np.array([x["rest"] for x in D]); EPS = np.array([x["ep"] for x in D])
_h, _s, _v = cv2.split(cv2.cvtColor(cv2.imread("data/plate_front.png"), cv2.COLOR_BGR2HSV)); _m = (((_h <= 6) | (_h >= 172)) & (_s >= 170) & (_v >= 60)).astype(np.uint8); _m[:, 300:] = 0
RIM = cv2.convexHull(max(cv2.findContours(cv2.morphologyEx(_m, cv2.MORPH_CLOSE, np.ones((25, 25))), 0, 1)[0], key=cv2.contourArea))[:, 0].astype(float)
_e = cv2.fitEllipse(RIM.astype(np.float32)); _t = np.linspace(0, 2 * np.pi, 24, endpoint=False); _a = np.deg2rad(_e[2]); RIM = np.array(_e[0]) + np.c_[np.cos(_t) * _e[1][0] / 2, np.sin(_t) * _e[1][1] / 2] @ np.array([[np.cos(_a), np.sin(_a)], [-np.sin(_a), np.cos(_a)]])
BLOCK_TOP = [((388.6, 144.6), (424, 144.3)), ((396, 174.6), (431.8, 173.6))]     # front/back edges of the brick's 32 mm top face, demo 0

# p: 0-2 rotvec, 3-5 t, 6 f/1000, 7-10 offsets (deg), 11 lag (frames), 12 radial distortion, 13-14 bowl xy, 15 rim radius, 16 rim height, 17-19 where the brick sits in the gripper frame
def res(p, sets, prior=True, keep=None):
    T = poses(p); r = [proj(T[n][0][b] + T[n][1][b] @ X, p) - uv for (b, X), lab in sets for n, uv in lab.items()]
    if not prior: return np.array(r)
    k = slice(None) if keep is None else keep; R, t = c.fk(np.deg2rad(QG[k] + np.r_[0, p[7:11]])); X = R @ p[17:20] + t; tip = (R @ np.array([-.01, 0, -.104]) + t)[:, 2]; X[:, 2] = TABLE + .017
    rim = np.hypot(*(ray(RIM, p, TABLE + p[16])[:, :2] - p[13:15]).T) - p[15]; edge = [np.linalg.norm(np.subtract(*ray(e, p, TABLE + .032))) - .032 for e in BLOCK_TOP]
    return np.r_[np.ravel(r) / 2, (proj(X, p) - REST[k]).ravel() / 12, (tip - TABLE - .004) / .006 / 2, rim / .002, np.array(edge) / .001, p[7:11] / 3, (p[11] - 2.5), p[12] / .1, (p[16] - .045) / .01, (p[17:20] - [.005, 0, -.092]) / [.01, .008, .008]]

XS = np.r_[np.full(3, .05), np.full(3, .02), .05, np.full(4, 1), 1, .1, .05, .05, .02, .01, .01, .01, .01]
fit = lambda p, sets, keep=None: least_squares(res, p, args=(sets, True, keep), loss="soft_l1", f_scale=1.5, x_scale=XS, max_nfev=60)  # noqa: E731

if __name__ == "__main__":
    best = None; mm = lambda *a: np.array(a) / 1000  # noqa: E731
    for f0, face in itertools.product((.5, .65, .85), (0, 1)):
        p0 = np.r_[2.058, 1.781, -.189, .064, -.298, .662, f0, 0, 0, 0, 0, 2.5, 0, .25, -.225, .07, .045, .005, 0, -.092]
        base = [((G, plate(1, 1, face)), C1), ((G, plate(1, -1, face)), C2), ((J, mm(-8, -81.5, 18.5)), TIP)]; r = fit(p0, base); print("f0", f0, "face", face, "cost", round(r.cost, 1), "f", r.x[6].round(3), "offsets", r.x[7:11].round(1))
        if best is None or r.cost < best[0]: best = (r.cost, r, base)
    _, r, base = best; p = r.x; loo = []; near = lambda q, k: np.hypot(*(proj(grip(q, k), q) - REST[k]).T)  # noqa: E731
    def grip(q, k): R, t = c.fk(np.deg2rad(QG[k] + np.r_[0, q[7:11]])); X = R @ q[17:20] + t; X[:, 2] = TABLE + .017; return X
    for n in range(len(win)):
        tr = [(x, {k: v for k, v in lab.items() if k != n}) for x, lab in base]; te = [(x, {k: v for k, v in lab.items() if k == n}) for x, lab in base]; loo += list(np.hypot(*res(fit(p, tr).x, te, False).reshape(-1, 2).T))
    hold = EPS % 5 == 0; gl = near(fit(p, base, ~hold).x, hold)
    for (x, lab), nm in zip(base, ("mount corner 1", "mount corner 2", "jaw tip")): print(f"{nm:15s}", np.hypot(*res(p, [(x, lab)], False).reshape(-1, 2).T).round(1))
    cov = np.linalg.pinv(r.jac.T @ r.jac); sd = np.sqrt(np.diag(cov)); R = Rn.from_rotvec(p[:3]).as_matrix()
    out = dict(p=p.tolist(), center=(-R.T @ p[3:6]).tolist(), fovy=float(np.rad2deg(2 * np.arctan(.24 / p[6]))), f_px=1000 * p[6], f_px_sd=1000 * sd[6], k1=p[12], offsets_deg=[0, *p[7:11].tolist()], offsets_sd=[0, *sd[7:11].tolist()], lag_frames=p[11], lag_sd=sd[11],
               bowl=dict(x=p[13], y=p[14], rim_radius=p[15], rim_height=p[16], roundness_mm=float(np.abs(np.hypot(*(ray(RIM, p, TABLE + p[16])[:, :2] - p[13:15]).T) - p[15]).mean() * 1000)), grip_point=p[17:20].tolist(), table_z=TABLE,
               px_median=float(np.median(np.hypot(*res(p, base, False).reshape(-1, 2).T))), px_median_left_out=float(np.median(loo)), px_p90_left_out=float(np.percentile(loo, 90)), grasp_px_median_heldout_demos=float(np.median(gl)))
    np.save("data/rest_xy.npy", np.c_[EPS, ray(REST, p, TABLE + .017)[:, :2]]); json.dump(out, open("results/camera_kp.json", "w"), indent=1, default=float); print({k: (np.round(v, 3).tolist() if not isinstance(v, dict) else {a: round(float(b), 4) for a, b in v.items()}) for k, v in out.items()})

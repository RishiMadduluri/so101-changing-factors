"""How big is each shift, measured on what the cameras and the arm actually see? Policy-independent; writes results/shift.json.

Per rung, over the first 45 starts: distance to the nearest demo (mm), yaw gap to it (deg), mean front-image brightness (0-255), colour change (CIE76 delta E of the mean front image colour),
image change (mean absolute pixel difference, 0-255, both cameras), how far the brick moves in the front image (px), camera travel (mm) and fingertip displacement at the start (mm)."""
import json, sys
import cv2, numpy as np
from ladder.world import DEMO, GRIP_POINT, ROOT, World, nearest_demo_mm, s
from ladder.axes import AXES

def pixel(w):
    m, d = w.m, w.env.d; R = np.zeros(9); import mujoco; mujoco.mju_quat2Mat(R, m.cam_quat[w.cam]); p = R.reshape(3, 3).T @ (d.xpos[w.b] - m.cam_pos[w.cam]); f = 240 / np.tan(np.deg2rad(m.cam_fovy[w.cam]) / 2); return np.array([f * p[0] / -p[2], -f * p[1] / -p[2]])
lab = lambda im: cv2.cvtColor((im.reshape(-1, 3).mean(0) / 255).astype(np.float32)[None, None], cv2.COLOR_RGB2LAB)[0, 0]          # noqa: E731

if __name__ == "__main__":
    w = World(); n = int(sys.argv[1]) if len(sys.argv) > 1 else 45; out = {}
    def look(i, a, x): w.reset(i, a, x); f, h = w.images(); return f.astype(np.float32), h.astype(np.float32), pixel(w), w.m.cam_pos[w.cam].copy(), w.brick.copy(), w.env.d.xpos[w.gr] + w.env.d.xmat[w.gr].reshape(3, 3) @ GRIP_POINT
    for ax in AXES:
        rows = {x: [] for x in ax.rungs}
        for i in range(n):
            f0, h0, p0, c0, b0, t0 = look(i, None, None)
            for x in ax.rungs:
                f, h, p, c, b, tp = look(i, ax.key, x) if x != ax.rungs[0] else (f0, h0, p0, c0, b0, t0); dy = np.abs((DEMO[:, 2] - b[2] + 45) % 90 - 45); own = dy[i % len(DEMO)]
                rows[x].append([nearest_demo_mm(b), own, f.mean(), np.linalg.norm(lab(f) - lab(f0)), (np.abs(f - f0).mean() + np.abs(h - h0).mean()) / 2, np.hypot(*(p - p0)), np.linalg.norm(c - c0) * 1000, np.linalg.norm(tp - t0) * 1000])
        out[ax.key] = [dict(x=x, **{k: round(float(v), 3) for k, v in zip(("nearest_demo_mm", "yaw_gap_deg", "front_brightness", "delta_e", "image_change", "brick_px", "camera_mm", "fingertip_mm"), np.mean(r, 0))}) for x, r in rows.items()]; print(ax.key, out[ax.key][-1], flush=True)
    json.dump(dict(n=n, axes=out), open(ROOT / "results/shift.json", "w"), indent=1)

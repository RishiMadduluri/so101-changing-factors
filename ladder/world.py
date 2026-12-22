"""The calibrated twin with exactly one factor shifted. All paths inside the twin snapshot are relative, so importing this module changes directory to it."""
import copy, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "twin_snapshot"
os.chdir(SNAP)
sys.path[:0] = [str(SNAP), str(ROOT)]

import mujoco
import numpy as np
from twin import scene as s
from twin.env import START, Twin
from ladder.axes import AXIS

DEMO = np.load("data/brick_start.npy"); DEMO = DEMO[np.isfinite(DEMO[:, 1]), 1:4]      # x, y (m), yaw (deg) of the 45 measured demo placements
GRIP_POINT = np.array([.012, 0., -.092])                                             # between the fingertips, gripper frame
CLEAR = s.BOWL["rim_radius"] + .032                                                  # brick centre must stay this far from the bowl centre
REACH = .36                                                                          # same reach limit the twin's own data generator uses


def nearest_demo_mm(xy):
    return float(np.hypot(*(DEMO[:, :2] - np.asarray(xy)[:2]).T).min() * 1000)


def valid(xy):
    return np.hypot(xy[0] - s.BOWL["x"], xy[1] - s.BOWL["y"]) > CLEAR and .17 < np.hypot(*xy) < REACH and xy[1] < .12


def start(i):
    """Trial i of every cell: the same start for every policy, axis and rung. Four trials per demo placement (n = 180), each nudged by up to 3 mm and 3 degrees."""
    r = np.random.default_rng([20261221, i]); p = DEMO[i % len(DEMO)].copy()
    p[:2] += r.uniform(-.003, .003, 2); p[2] += r.uniform(-3, 3)
    ang = np.deg2rad(np.arange(0, 360, 5)); D = np.array([.005, .01, .015, .02, .03, .05]); best = (np.inf, 0.)
    for a in ang:                                                                    # direction that really leads away from all demos
        q = p[:2] + D[:, None] * [np.cos(a), np.sin(a)]
        if all(valid(x) for x in q):
            c = sum(max(d * 1000 - nearest_demo_mm(x), 0) for d, x in zip(D, q))
            best = min(best, (c, float(a)))
    assert np.isfinite(best[0]), i
    return dict(brick=p, away=best[1], sign=float(r.choice([-1, 1])), seed=int(r.integers(1 << 31)))


def blackbody(T):
    """Linear RGB of a blackbody at T kelvin (fit by T. Helland to the CIE tables), relative to 6500 K, scaled to keep Rec.709 luminance."""
    def f(T):
        t = T / 100
        r = 255. if t <= 66 else 329.698727446 * (t - 60) ** -.1332047592
        g = 99.4708025861 * np.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -.0755148492
        b = 255. if t >= 66 else 0. if t <= 19 else 138.5177312231 * np.log(t - 10) - 305.0447927307
        return (np.clip([r, g, b], 0, 255) / 255) ** 2.2
    c = f(T) / f(6500); return c / (c @ [.2126, .7152, .0722])


def quat(axis, a):
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), a); return q


class World:
    def __init__(self):
        self.env = Twin(brick_friction=1.); m = self.m = self.env.m; self.b = m.body("brick").id; self.g = m.geom("brick").id; self.cam = m.camera("front").id
        self.gr = m.body("gripper").id; self.poses = {}; self.dofs = m.joint("brick").dofadr[0] + np.arange(6)
        self.keep = {k: getattr(m, k).copy() for k in ("body_invweight0", "dof_invweight0", "body_subtreemass")}
        self.sky = m.texture("room").id; a = m.tex_adr[self.sky]; self.px = slice(a, a + m.tex_width[self.sky] * m.tex_height[self.sky] * m.tex_nchannel[self.sky]); self.sky0 = m.tex_data[self.px].copy(); self.tint = np.ones(3)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.cam_quat[self.cam]); look = -R.reshape(3, 3)[:, 2]; p = m.cam_pos[self.cam]
        self.aim = p + look * (s.TABLE - p[2]) / look[2]                               # where the front camera's axis meets the table
        self.reset(0); self.images(); self.images()                                    # a new renderer's first image is off by one grey level; draw it here so run order never matters

    def reset(self, i, axis=None, x=None):
        """Start trial i with `axis` set to `x`. Returns the joint reading the policy sees."""
        t = start(i); e, m = self.env, self.m; brick = t["brick"].copy(); self.offset = np.zeros(6); self.trial = t
        for k, v in self.keep.items(): getattr(m, k)[:] = v
        if axis == "position": brick[:2] += x / 100 * np.array([np.cos(t["away"]), np.sin(t["away"])])
        if axis == "rotation": brick[2] += t["sign"] * x
        e.light = x if axis == "light" else 1.; e.rng = np.random.default_rng(t["seed"]); self.brick = brick
        e.reset(brick, START + self.pose(i, brick) * x if axis == "start" else START)                                                               # restores every model parameter, then applies e.light
        if axis == "camera":
            q = quat([0, 0, 1], np.deg2rad(t["sign"] * x)); d = np.zeros(3); mujoco.mju_rotVecQuat(d, m.cam_pos[self.cam] - self.aim, q); o = np.zeros(4)
            mujoco.mju_mulQuat(o, q, m.cam_quat[self.cam].copy()); m.cam_pos[self.cam] = self.aim + d; m.cam_quat[self.cam] = o
        if axis == "colour":
            c = blackbody(x); m.light_diffuse[:] *= c; m.vis.headlight.ambient[:] *= c; m.vis.headlight.diffuse[:] *= c
        tint = np.full(3, float(x)) if axis == "light" else blackbody(x) if axis == "colour" else np.ones(3)
        if not np.allclose(tint, self.tint): self.paint(tint)
        if axis == "payload" and x:
            f = 1 + x / 1000 / m.body_mass[self.b]; m.body_mass[self.b] *= f; m.body_inertia[self.b] *= f
            m2 = copy.copy(m); mujoco.mj_setConst(m2, mujoco.MjData(m2))               # contact stiffness must be scaled to the new mass
            m.body_invweight0[self.b] = m2.body_invweight0[self.b]; m.dof_invweight0[self.dofs] = m2.dof_invweight0[self.dofs]; m.body_subtreemass[self.b] = m2.body_subtreemass[self.b]
        if axis == "friction":                                                       # the fingers' own friction wins every contact, so lowering only the brick's does nothing
            m.geom_friction[:, 0] = np.minimum(m.geom_friction[:, 0], x)
        if axis == "calibration": self.offset[1] = t["sign"] * x
        mujoco.mj_forward(m, e.d); self.far = np.inf
        return self.see()

    def pose(self, i, brick):
        """Direction (rms 1 over the five arm joints) in which trial i's start pose is moved: the first random draw that keeps the arm clear of table, bowl, brick and itself on every rung."""
        if i in self.poses: return self.poses[i]
        m, d = self.m, mujoco.MjData(self.m); r = np.random.default_rng([20261222, i]); s.set_brick(m, d, *brick)
        for _ in range(500):
            u = np.append(r.standard_normal(5), 0.); u /= np.sqrt((u[:5] ** 2).mean()); ok = True
            for x in AXIS["start"].rungs[1:]:
                d.qpos[:6] = s.to_sim(START + u * x); mujoco.mj_forward(m, d); tip = d.xpos[self.gr] + d.xmat[self.gr].reshape(3, 3) @ GRIP_POINT
                if tip[2] < s.TABLE + .02 or any({m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} != {0, self.b} for c in d.contact[:d.ncon]): ok = False; break
            if ok: self.poses[i] = u; return u
        raise RuntimeError(f"no clear start pose for trial {i}")

    def paint(self, tint):
        """The room background is a self-lit skybox in the twin: dim and tint it with the lights, or it would stay at full brightness."""
        if self.env.r is None: self.env.images()                                       # the renderer is created on first use
        self.m.tex_data[self.px] = np.clip(self.sky0.reshape(-1, 3) * tint, 0, 255).astype(np.uint8).ravel(); r = self.env.r
        if r._gl_context: r._gl_context.make_current()
        mujoco.mjr_uploadTexture(self.m, r._mjr_context, self.sky); self.tint = tint

    def see(self): return (self.env.state() + self.offset).astype(np.float32)

    def step(self, a):
        self.env.step(np.asarray(a, float) - self.offset); d = self.env.d
        tip = d.xpos[self.gr] + d.xmat[self.gr].reshape(3, 3) @ GRIP_POINT; self.far = min(self.far, float(np.linalg.norm(tip - d.xpos[self.b])))
        return self.see()

    def images(self): return self.env.images()

    def before(self):
        """What the policy would have seen one step (1/30 s) earlier: joints, front, wrist."""
        e = self.env; e.lag += 1; f, w = e.images(); e.lag -= 1
        return (s.to_real(e.hist[-2][:6]) + self.offset).astype(np.float32), f, w

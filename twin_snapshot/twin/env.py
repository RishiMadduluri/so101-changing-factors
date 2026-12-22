"""Closed-loop twin: 30 Hz joint targets in, joint state and two rendered camera images out, with the real system's delays."""
import cv2, mujoco, numpy as np
from . import scene as s

START = np.array([-6.8, -101.3, 94.3, 57.2, -2.1, 1.7])                          # mean start pose of the real demos

class Twin:
    def __init__(self, seed=0, dr=0., size=(480, 640), light=1., **kw):
        """dr: 0 = calibrated twin, 1 = full randomization of look, cameras, servos, friction and delay. light: scene brightness (0.35 = dim)."""
        self.rng = np.random.default_rng(seed); self.m = s.build(**kw); self.d = mujoco.MjData(self.m); self.dr, self.light, self.size = dr, light, size; self.r = None; self.opt = s.options()
        m = self.m; self.base = {k: getattr(m, k).copy() for k in ("cam_pos", "cam_quat", "cam_fovy", "light_pos", "light_diffuse", "light_ambient", "mat_rgba", "geom_friction", "body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm", "dof_damping", "dof_frictionloss", "light_dir")}; self.bank = np.random.default_rng(7).standard_normal((4, *size, 3), dtype=np.float32); self.head = (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy())
    def randomize(self):
        m, r, k = self.m, self.rng, self.dr
        for n, v in self.base.items(): getattr(m, n)[:] = v
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = self.head; self.delay = s.SYS["delay"]; self.lag = 3; self.gain = {"front": np.ones(3), "wrist": np.ones(3)}; self.gamma = {"front": 1., "wrist": 1.}; self.noise = 1.5; self.obs_noise = 0.
        if k:
            u = lambda a, n=None: r.uniform(-a * k, a * k, n)  # noqa: E731
            for c, dp, da in ((m.camera("front").id, .008, .02), (m.camera("wrist_cam").id, .005, .06)): m.cam_pos[c] += u(dp, 3); q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, (a := r.standard_normal(3)) / np.linalg.norm(a), u(da)); o = np.zeros(4); mujoco.mju_mulQuat(o, m.cam_quat[c].copy(), q); m.cam_quat[c] = o; m.cam_fovy[c] *= 1 + u(.04)
            L = np.exp(u(.35)); m.light_diffuse[:] *= L * (1 + u(.12, m.light_diffuse.shape)); m.light_pos[:] += u(.25, m.light_pos.shape); m.vis.headlight.ambient[:] *= np.exp(u(.3)); m.mat_rgba[:, :3] = np.clip(m.mat_rgba[:, :3] * (1 + u(.2, (m.nmat, 3))) + u(.015, (m.nmat, 3)), 0, 1)
            self.gain = {c: np.exp(u(.25)) * (1 + u(.08, 3)) for c in self.gain}; self.gamma = {c: np.exp(u(.25)) for c in self.gamma}; self.noise = r.uniform(0, 5); self.obs_noise = .3
            m.geom_friction[:, 0] *= np.exp(u(.35)); j = m.body("brick").id; f = np.exp(u(.4)); m.body_mass[j] *= f; m.body_inertia[j] *= f; g = np.exp(u(.15, 6)); m.actuator_gainprm[:, 0] *= g; m.actuator_biasprm[:, 1] *= g; m.dof_damping[:6] *= np.exp(u(.2, 6)); m.dof_frictionloss[:6] *= np.exp(u(.3, 6)); self.delay = max(0, self.delay + u(.02)); self.lag = int(np.clip(3 + np.round(u(1.4)), 1, 5))
        if self.light != 1: m.light_diffuse[:] *= self.light; m.vis.headlight.ambient[:] *= self.light; m.vis.headlight.diffuse[:] *= self.light
    def reset(self, brick, start=START):
        self.randomize(); m, d = self.m, self.d; mujoco.mj_resetData(m, d); d.qpos[:6] = s.to_sim(start); d.ctrl[:] = s.to_sim(start); s.set_brick(m, d, *brick); mujoco.mj_forward(m, d); self.hist = [d.qpos.copy()] * 8; self.cmd = [s.to_sim(start)] * 8; self.lift = 0.; self.t = 0; self.zb = d.body("brick").xpos[2]; return self.state()
    def state(self): return (s.to_real(self.d.qpos[:6]) + self.obs_noise * self.rng.standard_normal(6)).astype(np.float32)
    def step(self, action):
        m, d = self.m, self.d; self.cmd.append(s.to_sim(action)); lag = self.delay * s.FPS
        for k in range(s.SUB): d.ctrl[:] = self.cmd[len(self.cmd) - 1 + min(0, int(np.floor(k / s.SUB - lag)))]; mujoco.mj_step(m, d)
        self.cmd = self.cmd[-8:]; self.hist = self.hist[-7:] + [d.qpos.copy()]; self.lift = max(self.lift, d.body("brick").xpos[2] - self.zb); self.t += 1; return self.state()
    def images(self, clean=False):
        """Front and wrist RGB as the policy would see them now: the cameras show the arm `lag` frames ago."""
        if self.r is None: self.r = mujoco.Renderer(self.m, *self.size); self.dv = mujoco.MjData(self.m)
        v = self.dv; v.qpos[:] = self.hist[-1 - self.lag]; mujoco.mj_forward(self.m, v); out = []
        for cam, n in (("front", "front"), ("wrist_cam", "wrist")): self.r.update_scene(v, cam, self.opt[cam]); im = self.r.render(); out.append(im.copy() if clean else self.photo(im, n))
        return out
    def photo(self, im, n):
        """Camera response. The wrist camera sits in shadow and exposes much darker than the front one."""
        x = im.astype(np.float32) * (self.gain[n] * (1. if n == "wrist" else .93) / 255).astype(np.float32); np.clip(x, 0, 1, out=x); x = cv2.pow(x, self.gamma[n] * (1.25 if n == "wrist" else 1.03)); x = cv2.GaussianBlur(x, (0, 0), .7) * 255
        N = np.roll(self.bank[self.rng.integers(4)], self.rng.integers(0, 480), 0); return np.clip(x + N * np.float32(self.noise), 0, 255).astype(np.uint8)
    @property
    def held(self):
        """Is anything on the arm touching the brick?"""
        m, d = self.m, self.d; b = m.body("brick").id; arm = m.body("gripper").id
        return any({m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} in ({b, arm}, {b, m.body("moving_jaw_so101_v1").id}) for c in d.contact[:d.ncon])
    @property
    def success(self):
        """In the bowl and let go."""
        return self.inside and not self.held
    @property
    def inside(self): p = self.d.body("brick").xpos; b = s.BOWL; return bool(np.hypot(p[0] - b["x"], p[1] - b["y"]) < b["rim_radius"] - .008 and p[2] < s.TABLE + b["rim_height"] + .012)

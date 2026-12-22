"""The digital twin: calibrated SO-101, table, bowl, brick and both cameras, as one MuJoCo model."""
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FRONT = json.loads((ROOT / "results/camera_front.json").read_text())
_w = ROOT / "results/camera_wrist.json"; WRIST = json.loads(_w.read_text()) if _w.exists() else None
SYS = json.loads((ROOT / "results/sysid.json").read_text())
OFF = np.array(FRONT["offsets_deg"]); TABLE = FRONT["table_z"]; BOWL = FRONT["bowl"]; GRIP = np.deg2rad(127.4) / 100; BRICK = 0.032
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SUB, FPS = 10, 30; G0 = WRIST["gripper_offset_rad"] if WRIST else 0.


def to_sim(x):
    """LeRobot units (degrees, gripper 0-100) -> MuJoCo radians."""
    x = np.asarray(x, float); q = np.deg2rad(x + np.r_[OFF, 0]); q[..., 5] = x[..., 5] * GRIP - 0.1745 + G0; return q


def to_real(q):
    q = np.asarray(q, float); x = np.rad2deg(q) - np.r_[OFF, 0]; x[..., 5] = (q[..., 5] + 0.1745 - G0) / GRIP; return x


def lathe(profile, n=64):
    """Surface of revolution from (r, z) points -> vertices, faces."""
    P = np.array(profile); a = np.linspace(0, 2 * np.pi, n, endpoint=False); V = np.concatenate([np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)] for r, z in P]); F = []
    for i in range(len(P) - 1):
        for j in range(n):
            k = (j + 1) % n; A, B, C, D = i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j; F += [(A, B, C), (A, C, D)]
    return V, np.array(F)


def bowl_profile():
    """Outer wall up, over the rim, inner wall down. Rim radius/height are measured; the curve and wall are by eye."""
    R, H = BOWL["rim_radius"], BOWL["rim_height"]; t = np.linspace(0, 1, 9); foot = .031
    outer = [(foot - .003, 0.), (foot, 0.), (foot, .003)] + [(foot + (R - foot) * np.sin(u * np.pi / 2) ** .9, .003 + (H - .003) * (1 - np.cos(u * np.pi / 2)) ** .9) for u in t[1:]]
    inner = [(R - .0012, H + .0008), (R - .0026, H)] + [(foot - .004 + (R - .003 - foot + .004) * np.sin(u * np.pi / 2) ** .9, .006 + (H - .006) * (1 - np.cos(u * np.pi / 2)) ** .9) for u in t[::-1][1:]] + [(1e-4, .006)]
    return [(1e-4, 0.002)] + [(foot - .003, .002)] + outer + inner


def brick_mesh():
    """32 mm stack: three 4x4 plates with studs on +z (visual only; contact uses a plain cube)."""
    V, F = [], []; h = BRICK / 2
    def add(v, f): F.append(np.array(f) + sum(len(x) for x in V)); V.append(np.array(v))
    def box(a, b):
        a, b = np.array(a), np.array(b); v = [[(a, b)[i][0], (a, b)[j][1], (a, b)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        add(v, [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    top = h - .0017; d = (top + h) / 3
    for i in range(3): box((-h, -h, -h + i * d + (.0002 if i else 0)), (h, h, -h + (i + 1) * d - .0002))
    for x in (-1.5, -.5, .5, 1.5):
        for y in (-1.5, -.5, .5, 1.5):
            v, f = lathe([(1e-5, top), (.0024, top), (.0024, h - .0003), (.0021, h), (1e-5, h)], 14); add(v + [x * .008, y * .008, 0], f)
    return np.concatenate(V), np.concatenate(F)


def table_texture(size=1024):
    """Top-down table image rectified from the empty-scene front plate; the bowl and parts the camera cannot see are filled in."""
    import keypoints as k
    p = np.array(FRONT["p"]); x = np.linspace(-.10, .50, size); y = np.linspace(-.45, .15, size); X, Y = np.meshgrid(x, y, indexing="xy")
    uv = k.proj(np.c_[X.ravel(), Y.ravel(), np.full(X.size, TABLE)], p).reshape(size, size, 2).astype(np.float32); im = cv2.imread(str(ROOT / "data/plate_front.png"))
    T = cv2.remap(im, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); return T, (x[0], x[-1], y[0], y[-1]), uv


def add_mesh(spec, name, V, F):
    m = spec.add_mesh(name=name); m.uservert = V.astype(np.float32).ravel(); m.userface = F.astype(np.int32).ravel(); m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL; return m


def build(brick_mass=.018, brick_friction=.8, servo=True):
    s = mujoco.MjSpec.from_file(str(ROOT / "assets/so101/so101.xml")); s.compiler.meshdir = str(ROOT / "assets/so101/assets"); s.option.timestep = 1 / (FPS * SUB); G = mujoco.mjtGeom
    for mat in s.materials: mat.rgba = [.035, .035, .038, 1]; mat.specular = .35; mat.shininess = .35
    s.visual.global_.offwidth, s.visual.global_.offheight = 1920, 1080; s.visual.quality.shadowsize = 4096; s.visual.map.znear = .004; s.visual.headlight.ambient = [.42] * 3; s.visual.headlight.diffuse = [.12] * 3; s.visual.headlight.specular = [0] * 3
    w = s.worldbody
    s.add_texture(name="room", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.80, .81, .84], rgb2=[.62, .60, .58], width=64, height=384)
    for n in ("front", "wrist"):                                                # each camera sees its own table: glare depends on the viewpoint
        s.add_texture(name="table_" + n, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(ROOT / f"assets/table_{n}.png")); mt = s.add_material(name="table_" + n, specular=0. if n == "front" else .3, shininess=.5); mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "table_" + n
    red = s.add_material(name="red", rgba=[.72, .03, .035, 1], specular=.8, shininess=.85); green = s.add_material(name="green", rgba=[.05, .60, .43, 1], specular=.4, shininess=.5); del red, green
    w.add_geom(name="table", type=G.mjGEOM_BOX, size=[.60, .60, .02], pos=[.20, -.15, TABLE - .02], group=3, friction=[.6, .005, .0001])
    w.add_geom(name="table_front", type=G.mjGEOM_BOX, size=[.60, .60, .02], pos=[.20, -.15, TABLE - .02], material="table_front", group=0, contype=0, conaffinity=0, mass=0)
    # what only the wrist camera sees: the finite table top, a pale floor 0.72 m below it, the wooden side and a wall
    T = json.loads((ROOT / "results/table.json").read_text()); c, e, i = (np.array(T[k]) for k in ("corner", "edge", "inward")); a = np.arctan2(e[1], e[0]); qz = [np.cos(a / 2), 0, 0, np.sin(a / 2)]; mid = c + e * .75 + i * .45; look = dict(contype=0, conaffinity=0, mass=0, group=5)
    w.add_geom(name="table_wrist", type=G.mjGEOM_BOX, size=[.75, .45, .02], pos=[*mid, TABLE - .02], quat=qz, material="table_wrist", **look)
    w.add_geom(name="floor_wrist", type=G.mjGEOM_BOX, size=[1.6, 1.6, .01], pos=[*(c - e * .9), TABLE - .72], quat=qz, rgba=[.74, .75, .78, 1], **look); w.add_geom(name="wood_wrist", type=G.mjGEOM_BOX, size=[1.2, .8, .01], pos=[*(c + e * .9 - i * .86), TABLE - .45], quat=qz, rgba=[.42, .25, .14, 1], **look)
    w.add_light(name="key", pos=[.42, -.12, 1.1], dir=[-.12, 0, -1], diffuse=[.55, .53, .5], specular=[.4, .4, .4], castshadow=True, type=mujoco.mjtLightType.mjLIGHT_SPOT, cutoff=70, exponent=2)
    w.add_light(name="fill", pos=[-.3, -.5, 1.2], dir=[.4, .3, -1], diffuse=[.2, .2, .22], castshadow=False)
    b = w.add_body(name="bowl", pos=[BOWL["x"], BOWL["y"], TABLE]); prof = bowl_profile(); add_mesh(s, "bowl", *lathe(prof, 96)); b.add_geom(type=G.mjGEOM_MESH, meshname="bowl", material="red", contype=0, conaffinity=0, group=1, mass=.15)
    R, H = BOWL["rim_radius"], BOWL["rim_height"]; n = 20; wall = [(.031, .004), (.046, .013), (.057, .027), (R - .0012, H)]
    b.add_geom(name="bowl_floor", type=G.mjGEOM_CYLINDER, size=[.034, .003, 0], pos=[0, 0, .003], group=3, friction=[.35, .005, .0001])
    for (r0, z0), (r1, z1) in zip(wall[:-1], wall[1:]):                       # contact shape: rings of thin tilted boxes
        t = np.arctan2(z1 - z0, r1 - r0); L = np.hypot(r1 - r0, z1 - z0) / 2 + .001
        for a in np.arange(n) * 2 * np.pi / n:
            c = np.array([(r0 + r1) / 2 * np.cos(a), (r0 + r1) / 2 * np.sin(a), (z0 + z1) / 2]); q = np.zeros(4); q2 = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array([0, 0, 1.]), a); mujoco.mju_axisAngle2Quat(q2, np.array([0, 1., 0]), -t); o = np.zeros(4); mujoco.mju_mulQuat(o, q, q2)
            b.add_geom(type=G.mjGEOM_BOX, size=[L, (r1 * np.tan(np.pi / n)) + .0005, .0012], pos=c, quat=o, group=3, friction=[.35, .005, .0001])
    k = w.add_body(name="brick", pos=[.22, -.02, TABLE + BRICK / 2]); k.add_freejoint(name="brick"); add_mesh(s, "brick", *brick_mesh()); k.add_geom(type=G.mjGEOM_MESH, meshname="brick", material="green", contype=0, conaffinity=0, group=1, mass=0)
    k.add_geom(name="brick", type=G.mjGEOM_BOX, size=[BRICK / 2] * 3, mass=brick_mass, group=3, friction=[brick_friction, .005, .0001], condim=4)
    p = np.array(FRONT["p"]); M = np.zeros(9); rv = p[:3]; an = np.linalg.norm(rv); q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, rv / an, an); mujoco.mju_quat2Mat(M, q); RT = M.reshape(3, 3).T @ np.diag([1., -1, -1]); mujoco.mju_mat2Quat(q, RT.ravel())
    w.add_camera(name="front", pos=FRONT["center"], quat=q, fovy=FRONT["fovy"])
    m = s.compile()
    if WRIST: c = m.camera("wrist_cam").id; m.cam_pos[c] = WRIST["pos"]; m.cam_quat[c] = WRIST["quat"]; m.cam_fovy[c] = WRIST["fovy"]
    if servo: set_servo(m)
    return m


def set_servo(m, P=None):
    P = P or SYS; n = 5; m.actuator_gainprm[:n, 0] = P["kp"]; m.actuator_biasprm[:n, 1] = -np.array(P["kp"]); m.actuator_biasprm[:n, 2] = 0; f = np.array(P["force"]); m.actuator_forcerange[:n] = np.c_[-f, f]
    m.dof_damping[:n] = P["damping"]; m.dof_frictionloss[:n] = P["friction"]; m.dof_armature[:n] = P["armature"]; m.jnt_limited[:6] = 0; m.actuator_ctrllimited[:] = 0


def set_brick(m, d, x, y, yaw_deg, z=None):
    a = m.joint("brick").qposadr[0]; h = np.deg2rad(yaw_deg) / 2; d.qpos[a:a + 7] = [x, y, TABLE + BRICK / 2 if z is None else z, np.cos(h), 0, 0, np.sin(h)]; d.qvel[m.joint("brick").dofadr[0]:][:6] = 0


def options():
    """Which geoms each camera draws."""
    out = {}
    for cam, g in (("front", (0, 1, 2)), ("wrist_cam", (1, 2, 5))): o = mujoco.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[list(g)] = 1; out[cam] = o
    return out

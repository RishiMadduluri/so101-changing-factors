"""Simulated motion -> per-part world transforms Blender can load.  export.py demo <episode> | rollout <npz>   (run from the project root)"""
import sys; sys.path.insert(0, ".")
import json, mujoco, numpy as np
from scipy.spatial.transform import Rotation as Rn
from twin import scene as s
from twin.real_data import episodes
import replay as R
kind, arg = sys.argv[1:3]; m = s.build(brick_friction=1.); d = mujoco.MjData(m); B = np.load("data/brick_start.npy")
if kind == "demo": Q = []; r = R.run(m, *episodes()[int(arg)], B[int(arg), 1:4], rec=Q); Q = np.array(Q); assert r["success"], r
else: Q = np.load(arg)["traj"][:, :m.nq]
parts = []
for g in range(m.ngeom):
    if m.geom_type[g] == 7 and m.geom_group[g] in (1, 2):
        k = m.geom_dataid[g]; a, n = m.mesh_vertadr[k], m.mesh_vertnum[k]; f, fn = m.mesh_faceadr[k], m.mesh_facenum[k]; mat = m.mat(m.geom_matid[g]).name if m.geom_matid[g] >= 0 else ""
        parts.append(dict(name=f"{m.mesh(k).name}_{g}", mesh=m.mesh(k).name, mat=mat, v=m.mesh_vert[a:a + n].copy(), f=m.mesh_face[f:f + fn].copy(), g=g))
P = np.zeros((len(Q), len(parts), 3), np.float32); W = np.zeros((len(Q), len(parts), 4), np.float32)
for t, q in enumerate(Q):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    for i, p in enumerate(parts): P[t, i] = d.geom_xpos[p["g"]]; o = np.zeros(4); mujoco.mju_mat2Quat(o, d.geom_xmat[p["g"]]); W[t, i] = o
out = f"blender/{kind}_{arg.split('/')[-1].replace('.npz', '')}.npz"; F = s.FRONT; T = json.load(open("results/table.json"))
np.savez_compressed(out, pos=P, quat=W, names=[p["name"] for p in parts], mats=[p["mat"] for p in parts], table=s.TABLE, corner=T["corner"], edge=T["edge"], inward=T["inward"], cam=F["center"], camrv=F["p"][:3], fovy=F["fovy"], **{f"v{i}": p["v"] for i, p in enumerate(parts)}, **{f"f{i}": p["f"] for i, p in enumerate(parts)}); print(out, P.shape, sorted(set(p["mat"] for p in parts)))

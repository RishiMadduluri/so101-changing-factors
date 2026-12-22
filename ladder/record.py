"""Replay chosen rollouts and save their motion for Blender, plus every third front-camera image: python -m ladder.record <out.npz> policy:axis:x:i ...      (x = '-' for the unshifted twin)"""
import sys
import cv2, mujoco, numpy as np
from ladder.world import ROOT, World, s, start
from ladder.policies import POLICIES
from ladder.run import rollout

def parts(m):
    P = []
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] in (1, 2):
            k = m.geom_dataid[g]; a, n, f, c = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]; mt = m.mat(m.geom_matid[g]).name if m.geom_matid[g] >= 0 else ""
            P.append(dict(name=m.mesh(k).name, mat=mt, v=m.mesh_vert[a:a + n].copy(), f=m.mesh_face[f:f + c].copy(), g=g))
    return P

def glance(w):
    """Front-camera image for the video. Camera noise draws random numbers, so the state is put back and the rollout stays exactly the same."""
    b = w.env.rng.bit_generator; k = b.state; im = cv2.resize(w.images()[0], (320, 240), interpolation=cv2.INTER_AREA); b.state = k; return im

def record(w, pi, a, x, i, P, d):
    """One rollout -> (outcome, position and rotation of every part at every step, camera glances)."""
    Q, E = [], []; r = rollout(w, pi, i, a, x, lambda t, w: (Q.append(w.env.d.qpos.copy()), t % 3 == 0 and E.append(glance(w)))); pos = np.zeros((len(Q), len(P), 3), np.float32); qt = np.zeros((len(Q), len(P), 4), np.float32)
    for t, q in enumerate(Q):
        d.qpos[:] = q; mujoco.mj_kinematics(w.m, d)
        for n, e in enumerate(P): pos[t, n] = d.geom_xpos[e["g"]]; o = np.zeros(4); mujoco.mju_mat2Quat(o, d.geom_xmat[e["g"]]); qt[t, n] = o
    return r, pos, qt, np.array(E)


def save(f, w, P, clips):
    """clips: list of (tag, rollout result, pos, quat, eye)."""
    out = dict(names=[p["name"] for p in P], mats=[p["mat"] for p in P], table=s.TABLE, runs=[f"{c[0]}|{c[1]['success']}|{c[1]['stage']}" for c in clips]); f.parent.mkdir(exist_ok=True, parents=True)
    for i, p in enumerate(P): out[f"v{i}"], out[f"f{i}"] = p["v"], p["f"]
    for j, c in enumerate(clips): out[f"pos{j}"], out[f"quat{j}"], out[f"eye{j}"] = c[2:]
    np.savez(f, **out)


if __name__ == "__main__":
    w = World(); d = mujoco.MjData(w.m); P = parts(w.m); pi = {}; C = []
    for spec in sys.argv[2:]:
        p, a, x, i = spec.split(":"); pi[p] = pi.get(p) or POLICIES[p](); C.append((spec, *record(w, pi[p], *((None, None) if x == "-" else (a, float(x))), int(i), P, d))); print(spec, C[-1][1]["stage"], flush=True)
    save(ROOT / sys.argv[1], w, P, C)

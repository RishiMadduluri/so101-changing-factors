"""Picks and records the video's example rollouts: renders/clips.npz and renders/story.json.   python -m ladder.clips

Per axis: the first start (0, 1, 2, ...) where ACT succeeds unshifted and at the mild rung and fails at the strong one. They are illustrations picked for that pattern; the curves carry the evidence."""
import json
import mujoco
from ladder.axes import AXIS
from ladder.policies import POLICIES
from ladder.record import parts, record, save
from ladder.world import ROOT, World
SHOW = dict(position=(2, 5), camera=(3, 6), rotation=(2, 6), light=(2, 5), colour=(1, 6), payload=(3, 6), calibration=(3, 6))
LINE = dict(position="Move the brick", rotation="Turn the brick", camera="Move the camera", light="Dim the lights", colour="Warm the lights", payload="Hide weight in the brick", calibration="Knock a joint out of calibration", start="Start the arm somewhere else")

if __name__ == "__main__":
    w = World(); d = mujoco.MjData(w.m); P = parts(w.m); act, knn = POLICIES["act"](), POLICIES["knn"](); C, story, base = [], [], {}
    go = lambda n, pi, a, k, i: (f"{n}:{a}:{AXIS[a].rungs[k]:g}:{i}", *record(w, pi, *((a, AXIS[a].rungs[k]) if k else (None, None)), i, P, d))                    # noqa: E731
    def add(axis, clips, ks, who=None):
        story.append(dict(axis=axis, line=LINE[axis], panels=[dict(run=len(C) + j, rung=k, frames=f"renders/clips/{len(C) + j}", **({"who": who[j]} if who else {})) for j, k in enumerate(ks)])); C.extend(clips); print(axis, [(c[0], c[1]["stage"]) for c in clips], flush=True)
    for a, (m, h) in SHOW.items():
        for i in range(40):
            if i not in base: base[i] = go("act", act, a, 0, i)
            if not base[i][1]["success"]: continue
            hard = go("act", act, a, h, i)
            if hard[1]["success"]: continue
            mild = go("act", act, a, m, i)
            if mild[1]["success"]: add(a, [base[i], mild, hard], (0, m, h)); break
    for i in range(40):                                                              # same start, same shift, two policies
        if i not in base: base[i] = go("act", act, "start", 0, i)
        if not base[i][1]["success"]: continue
        x, y = go("act", act, "start", 4, i), go("knn", knn, "start", 4, i)
        if not x[1]["success"] and y[1]["success"]: add("start", [base[i], x, y], (0, 4, 4), ("ACT", "ACT", "Lookup")); break
    save(ROOT / "renders/clips.npz", w, P, C); (ROOT / "renders/story.json").write_text(json.dumps(dict(clips="renders/clips.npz", scenes=story), indent=1))

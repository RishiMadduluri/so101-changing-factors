"""Records the 56 rollouts of the hero shot: one start, ACT, every axis and rung -> renders/wall.npz   python -m ladder.wall 91
The start is the one of the 180 whose outcomes agree with the majority outcome on the most cells. Prints any replay that ends differently from the cluster's run."""
import sys
import mujoco
from ladder.axes import AXES
from ladder.policies import POLICIES
from ladder.record import parts, record, save
from ladder.stats import load
from ladder.world import ROOT, World
if __name__ == "__main__":
    i = int(sys.argv[1]); R = load(ROOT / "results/ladder"); w = World(); d = mujoco.MjData(w.m); P = parts(w.m); pi = POLICIES["act"](); go = lambda a, x: record(w, pi, a, x, i, P, d); base = go(None, None); C, odd = [], []  # noqa: E731
    for a in AXES:
        row = ""
        for k, x in enumerate(a.rungs):
            r = go(a.key, float(x)) if k else base; C.append((f"act:{a.key}:{x:g}:{i}", r[0], r[1], r[2], r[3][:1])); row += "S" if r[0]["success"] else "."
            if R["act", a.key if k else "base", float(x) if k else 0.][i]["success"] != r[0]["success"]: odd.append((a.key, x))
        print(f"{a.key:12} {row}", flush=True)
    print("replays that end differently from the cluster:", odd); save(ROOT / "renders/wall.npz", w, P, C)

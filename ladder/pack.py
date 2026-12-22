"""Rollouts as text: one line per cell, one letter per trial. `pack` prints a run folder; `unpack` turns such lines back into result files."""
import json, sys
from pathlib import Path
from ladder.stats import lines
S = dict(zip("SBDTM", ("success", "left the bowl or still held", "dropped on the way", "touched, not lifted", "missed the brick")))
L = {v: k for k, v in S.items()}
def pack(d):
    C = {}
    for f in sorted(Path(d).rglob("*.jsonl")):
        for r in lines(f): C.setdefault((r["policy"], r["axis"], r["x"]), {})[r["i"]] = L[r["stage"]]
    for k, v in sorted(C.items()): print("CELL", *k, min(v), "".join(v.get(i, "-") for i in range(min(v), max(v) + 1)))
def unpack(text):
    R = []
    for l in text.splitlines():
        if l.startswith("CELL "): _, p, a, x, i0, c = l.split(); R += [dict(policy=p, axis=a, x=float(x), i=int(i0) + j, success=k == "S", stage=S[k]) for j, k in enumerate(c) if k != "-"]
    return R
if __name__ == "__main__": pack(sys.argv[1])

"""Turns a `pack` log into result files: python -m ladder.unpack <log.txt> <results folder>. Refuses incomplete or conflicting cells."""
import json, sys
from collections import Counter
from pathlib import Path
from ladder.axes import AXES
from ladder.pack import unpack
if __name__ == "__main__":
    R = unpack(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); C = Counter((r["policy"], r["axis"], r["x"]) for r in R); P = sorted({r["policy"] for r in R}); want = {(p, "base", 0.) for p in P} | {(p, a.key, float(x)) for p in P for a in AXES for x in a.rungs[1:]}
    assert len({(r["policy"], r["axis"], r["x"], r["i"]) for r in R}) == len(R), "duplicates"; print(len(R), "rollouts;", "cells missing:", sorted(want - set(C)), "unexpected:", sorted(set(C) - want), "sizes:", Counter(C.values()))
    for p in P: (out / f"{p}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in R if r["policy"] == p))

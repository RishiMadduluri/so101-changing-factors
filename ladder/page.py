"""Builds site/index.html from results/ and the words in site/words.html.   python -m ladder.page [summary.json] [out.html]"""
import json, re, shutil, sys
from pathlib import Path
from ladder.axes import AXES
from ladder.figures import LOOK
from ladder.labels import label
ROOT = Path(__file__).resolve().parent.parent
M = dict(position=("nearest_demo_mm", "Brick center is {:.0f} mm from the nearest demo placement, on average."), rotation=("yaw_gap_deg", "Brick is turned {:.0f}° from its demo angle, on average."), camera=("camera_mm", "Camera has travelled {:.0f} mm, still aimed at the same spot."),
         light=("front_brightness", "Mean camera brightness is {:.0f} out of 255."), colour=("delta_e", "Average image color differs from the original by {:.0f} ΔE. About 2 is the smallest difference people notice."), start=("fingertip_mm", "Fingertips start {:.0f} mm from their usual place, on average."))


def measured(a, k, c):
    if a.key in M: return M[a.key][1].format(c["shift"][M[a.key][0]])
    return f"The brick weighs {18 + a.rungs[k]:.0f} g and looks the same." if a.key == "payload" else f"The shoulder joint reads {a.rungs[k]:g}° away from its true angle."


def main(src=ROOT / "results/summary.json", out=ROOT / "site/index.html"):
    S = json.loads(Path(src).read_text()); P = [p for p in [*LOOK, "oracle"] if p in S]; name = lambda p: LOOK[p] if p in LOOK else ("Scripted controller", "#a3a9b4")                                                    # noqa: E731
    D = dict(axes=[dict(key=a.key, name=a.name, rungs=[f"{v:g}" for v in a.rungs], labels=[label(a.key, v) for v in a.rungs], measured=[measured(a, k, c) for k, c in enumerate(S["act"]["axes"][a.key]["cells"])]) for a in AXES],
             policies=[dict(name=name(p)[0], color=name(p)[1], dash=p in ("dp_aug", "oracle"), n=S[p]["base"]["n"], axes={k: [{q: c[q] for q in ("k", "n", "rate", "lo", "hi")} for c in v["cells"]] for k, v in S[p]["axes"].items()}) for p in P])
    h = (ROOT / "site/template.html").read_text(); w = (ROOT / "site/words.html").read_text() if (ROOT / "site/words.html").exists() else ""
    for tag in ("LEAD", "FINDINGS", "METHOD", "LIMITS"): m = re.search(rf"<!--{tag}-->(.*?)(?=<!--|\Z)", w, re.S); h = h.replace(f"/*{tag}*/", m[1].strip() if m else "")
    Path(out).write_text(h.replace("/*DATA*/", json.dumps(D, separators=(",", ":"))))
    for f in ("ladder.png", "robustness.png", "stages_act.png", "repair.png"):
        if (ROOT / "figures" / f).exists(): shutil.copy(ROOT / "figures" / f, ROOT / "site" / f)


if __name__ == "__main__": main(*sys.argv[1:])

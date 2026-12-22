"""Every success rate as Markdown tables, written into README.md between its TABLE markers.   python -m ladder.table"""
import json, re
from pathlib import Path
from ladder.axes import AXES
from ladder.labels import label
ROOT = Path(__file__).resolve().parent.parent
NAMES = dict(act="ACT", dp_aug="Diffusion Policy", knn="Lookup", oracle="Scripted controller")


def main():
    S = json.loads((ROOT / "results/summary.json").read_text()); out = []
    for a in AXES:
        out += [f"**{a.name}**", "", "| Policy | " + " | ".join(label(a.key, x, short=True) for x in a.rungs) + " |", "|---" * 8 + "|"]
        for p, name in NAMES.items(): out.append(f"| {name} | " + " | ".join(f"{100 * c['rate']:.0f}% ({100 * c['lo']:.0f}–{100 * c['hi']:.0f})" for c in S[p]["axes"][a.key]["cells"]) + " |")
        out.append("")
    f = ROOT / "README.md"; f.write_text(re.sub(r"(<!--TABLE-->\n).*?(<!--/TABLE-->)", lambda m: m[1] + "\n" + "\n".join(out) + "\n" + m[2], f.read_text(), flags=re.S))


if __name__ == "__main__": main()

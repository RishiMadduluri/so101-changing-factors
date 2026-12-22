"""Figures from results/summary.json.   python -m ladder.figures [summary.json] [out folder]"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ladder.axes import AXES
ROOT = Path(__file__).resolve().parent.parent
INK, SOFT, GRID = "#16181d", "#6b7280", "#e6e8ec"
LOOK = dict(act=("ACT", "#257de0"), dp_real=("Diffusion Policy", "#f47230"), dp_aug=("Diffusion Policy, augmented", "#f47230"), knn=("Nearest-neighbour lookup", "#00b894"))   # colour follows the policy everywhere
CEIL = "Physics ceiling (told where the brick is)"
UNIT = dict(cm="cm", deg="°", x="× brightness", K="K", g="g", mu="friction")
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "savefig.dpi": 220, "savefig.facecolor": "white"})


def style(p):
    """Augmented Diffusion Policy is the same policy type, so it shares the hue and is told apart by dashes and hollow markers."""
    c = LOOK[p][1]; v = p == "dp_aug"; return dict(color=c, lw=2.2, ls=(0, (2.2, 1.2)) if v else "-", marker="o", ms=6.5, mfc="white" if v else c, mec=c if v else "white", mew=1.6 if v else 1.4)


def hero(S, out, tag=""):
    """Eight small charts, one per shift. Rungs are evenly spaced; the axis labels give the real setting."""
    P = [p for p in LOOK if p in S]; F, G = plt.subplots(2, 4, figsize=(15, 8.2), sharey=True); F.subplots_adjust(left=.05, right=.985, top=.785, bottom=.09, hspace=.52, wspace=.10)
    for a, ax in zip(AXES, G.flat):
        t = np.arange(len(a.rungs)); c = S.get("oracle", {}).get("axes", {}).get(a.key)
        if c: ax.plot(t, [100 * v["rate"] for v in c["cells"]], color="#a3a9b4", lw=1.6, ls=(0, (4, 3)), zorder=2)
        for p in P:
            c = S[p]["axes"].get(a.key)
            if not c: continue
            y, lo, hi = (np.array([100 * v[k] for v in c["cells"]]) for k in ("rate", "lo", "hi")); col = LOOK[p][1]
            ax.fill_between(t, lo, hi, color=col, alpha=.13, lw=0, zorder=1); ax.plot(t, y, zorder=3, **style(p))
        ax.set(ylim=(-3, 104), xlim=(-.25, len(t) - .75), yticks=(0, 25, 50, 75, 100)); ax.set_yticklabels(["0", "", "50", "", "100%"]); ax.set_xticks(t, [f"{v:g}" for v in a.rungs]); ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(length=0); ax.set_axisbelow(True)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.set_title(a.name, loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=22); ax.text(0, 1.045, f"{a.family}, {UNIT[a.unit]}", transform=ax.transAxes, fontsize=10, color=SOFT)
    H = [plt.Line2D([], [], label=LOOK[p][0], **style(p)) for p in P] + ([plt.Line2D([], [], color="#a3a9b4", lw=1.6, ls=(0, (4, 3)), label=CEIL)] if "oracle" in S else [])
    n = S[P[0]]["base"]["n"]; F.text(.05, .955, "How far can you push it before it breaks?", fontsize=23, fontweight="bold"); F.text(.05, .917, f"Block-in-bowl success as one thing changes at a time. {n} simulated attempts per point, 95% bands. Left edge of each chart = unchanged scene." + tag, fontsize=11.5, color=SOFT)
    F.legend(handles=H, loc="upper left", bbox_to_anchor=(.043, .912), ncol=5, frameon=False, fontsize=11.5, handlelength=2.2, columnspacing=2.2)
    for e in ("png", "svg"): F.savefig(Path(out) / f"ladder.{e}")
    plt.close(F)


if __name__ == "__main__":
    s, o = (sys.argv[1:] + [ROOT / "results/summary.json", ROOT / "figures"][len(sys.argv) - 1:])[:2]; hero(json.loads(Path(s).read_text()), o, "  FAKE DATA, LAYOUT TEST" if "fake" in str(s) else "")

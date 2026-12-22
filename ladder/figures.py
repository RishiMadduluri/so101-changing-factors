"""Figures from results/summary.json.   python -m ladder.figures [summary.json] [out folder]"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ladder.axes import AXES
ROOT = Path(__file__).resolve().parent.parent
INK, SOFT, GRID = "#16181d", "#6b7280", "#e6e8ec"
LOOK = dict(act=("ACT", "#257de0"), dp_real=("Diffusion Policy", "#f47230"), dp_aug=("Diffusion Policy (with image augmentation)", "#f47230"), knn=("Nearest-neighbor lookup", "#00b894"))   # colour follows the policy everywhere
CEIL = "Scripted controller (told where the brick is)"
UNIT = dict(cm="cm", deg="degrees", x="× brightness", K="kelvin", g="grams", mu="friction")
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


STAGE = (("success", "In the bowl", "#257de0"), ("left the bowl or still held", "Reached the bowl, not released in it", "#3d4350"), ("dropped on the way", "Dropped on the way", "#7b8290"), ("touched, not lifted", "Touched, not lifted", "#b4b9c3"), ("missed the brick", "Missed the brick", "#dfe2e7"))


def stages(S, out, p="act", tag=""):
    """How attempts end at each rung: successes at the bottom, then failures from latest to earliest."""
    F, G = plt.subplots(2, 4, figsize=(15, 8.2), sharey=True); F.subplots_adjust(left=.05, right=.985, top=.785, bottom=.07, hspace=.5, wspace=.10)
    for a, ax in zip(AXES, G.flat):
        c = S[p]["axes"].get(a.key)
        if not c: continue
        z = np.zeros(7)
        for k, _, col in STAGE: v = np.array([100 * r["stages"].get(k, 0) / r["n"] for r in c["cells"]]); ax.bar(range(7), v, bottom=z, color=col, width=.82, edgecolor="white", linewidth=1.2); z += v
        ax.set(ylim=(0, 101), yticks=(0, 50, 100)); ax.set_yticklabels(["0", "50", "100%"]); ax.set_xticks(range(7), [f"{v:g}" for v in a.rungs]); ax.tick_params(length=0)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(a.name, loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=22); ax.text(0, 1.045, UNIT[a.unit], transform=ax.transAxes, fontsize=10, color=SOFT)
    F.text(.05, .955, f"How {LOOK[p][0]} fails", fontsize=23, fontweight="bold"); F.text(.05, .917, f"Where each of {S[p]['base']['n']} simulated attempts ended, per setting." + tag, fontsize=11.5, color=SOFT)
    F.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n) for _, n, c in STAGE], loc="upper left", bbox_to_anchor=(.043, .912), ncol=5, frameon=False, fontsize=11.5, handlelength=1, handleheight=1, columnspacing=2)
    for e in ("png", "svg"): F.savefig(Path(out) / f"stages_{p}.{e}")
    plt.close(F)


def area(S, out, tag=""):
    """Share of its own unshifted success that each policy keeps, averaged over the shifted rungs."""
    P = [p for p in LOOK if p in S]; A = [a for a in AXES if a.key in S["act"]["axes"]]; A.sort(key=lambda a: S["act"]["axes"][a.key]["area"]); F, ax = plt.subplots(figsize=(11, 6.4)); F.subplots_adjust(left=.17, right=.97, top=.78, bottom=.09)
    for j, a in enumerate(A):
        for k, p in enumerate(P):
            c = S[p]["axes"].get(a.key)
            if c: y = j + (k - (len(P) - 1) / 2) * .2; ax.plot([100 * v for v in c["area_ci"]], [y, y], color=LOOK[p][1], lw=2, alpha=.45, solid_capstyle="round"); ax.plot(100 * c["area"], y, **{**style(p), "ls": "", "ms": 9})
    ax.set(yticks=range(len(A)), xlim=(0, 128), ylim=(-.6, len(A) - .4)); ax.set_yticklabels([a.name for a in A], fontsize=12.5, color=INK); ax.set_xticks([0, 25, 50, 75, 100, 125], ["0", "25", "50", "75", "100%", "125"]); ax.grid(axis="x", color=GRID, lw=.8); ax.tick_params(length=0); ax.invert_yaxis(); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    F.text(.02, .94, "How much success survives the shift", fontsize=21, fontweight="bold"); F.text(.02, .895, "Mean success over the six shifted settings, as a share of the policy's own unshifted success. Lines are 95% intervals." + tag, fontsize=11, color=SOFT)
    F.legend(handles=[plt.Line2D([], [], label=LOOK[p][0], **{**style(p), "ls": "", "ms": 9}) for p in P], loc="upper left", bbox_to_anchor=(.01, .885), ncol=4, frameon=False, fontsize=11.5, handletextpad=.3)
    for e in ("png", "svg"): F.savefig(Path(out) / f"robustness.{e}")
    plt.close(F)


if __name__ == "__main__":
    s, o = (sys.argv[1:] + [ROOT / "results/summary.json", ROOT / "figures"][len(sys.argv) - 1:])[:2]; S = json.loads(Path(s).read_text()); g = "  FAKE DATA, LAYOUT TEST" if "fake" in str(s) else ""; hero(S, o, g); area(S, o, g); [stages(S, o, p, g) for p in LOOK if p in S]

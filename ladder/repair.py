"""The three ACT retrainings: scores the prediction in docs/PREREGISTRATION.md "Changes" -> results/repair.json, and draws figures/repair.   python -m ladder.repair"""
import json
from pathlib import Path
import numpy as np
from ladder.axes import AXES
from ladder.stats import STARTS, band, cluster_boot, load
ROOT = Path(__file__).resolve().parent.parent
NAMES = dict(act="My checkpoint", act_seed2="Same recipe, new seed", act_aug="Standard image augmentation", act_light="Wide brightness and color augmentation")


def curves():
    R = {**load("results/ladder"), **load("results/repair")}; Y = {}; N = np.arange(180)
    for p in NAMES:
        for a in AXES:
            C = [R[p, "base", 0.]] + [R[p, a.key, float(x)] for x in a.rungs[1:]]; assert all(set(c) == set(range(180)) for c in C), (p, a.key); Y[p, a.key] = np.array([[c[i]["success"] for i in N] for c in C], float)
    return Y


def main():
    Y = curves(); N = np.arange(180); loss = lambda p, a, ix=N: Y[p, a][0, ix].mean() - Y[p, a][1:, ix].mean(); gap = lambda p, a, ix=N: np.abs(Y[p, a][:, ix].mean(1) - Y["act", a][:, ix].mean(1)).mean()      # noqa: E731
    out = dict(note="loss = unshifted success minus mean success over the six shifted settings. curve_change = mean absolute difference from my checkpoint's curve over all seven settings. The plan did not define either measure; both were fixed while scoring.",
               unshifted={p: band(Y[p, "light"][0], N) for p in NAMES},
               loss={p: {a: dict(points=round(100 * loss(p, a), 1), ci=[round(100 * v, 1) for v in cluster_boot(lambda ix: loss(p, a, ix), N)]) for a in ("light", "colour")} for p in NAMES},
               halves_loss={a: bool(loss("act_light", a) <= loss("act", a) / 2) for a in ("light", "colour")},
               curve_change={p: {a: round(100 * gap(p, a), 1) for a in ("position", "start")} for p in NAMES if p != "act"})
    out["no_more_than_seed"] = {f"{p} {a}": bool(gap(p, a) <= gap("act_seed2", a)) for p in ("act_aug", "act_light") for a in ("position", "start")}
    out["rates"] = {p: {a.key: [round(100 * float(v), 1) for v in Y[p, a.key].mean(1)] for a in AXES} for p in NAMES}
    (ROOT / "results/repair.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "rates"}, indent=1)); return out


def figure(d):
    """Four shifts, four trainings of the same policy. Same hue = same recipe; the new seed is dashed."""
    from ladder.figures import GRID, INK, SOFT, UNIT, plt
    L = dict(act=dict(color="#257de0"), act_seed2=dict(color="#257de0", ls=(0, (2.2, 1.2)), mfc="white", mec="#257de0"), act_aug=dict(color="#8a5a00"), act_light=dict(color="#e0439a")); S = [a for k in ("light", "colour", "position", "start") for a in AXES if a.key == k]
    F, G = plt.subplots(1, 4, figsize=(15, 5.3), sharey=True); F.subplots_adjust(left=.05, right=.985, top=.66, bottom=.09, wspace=.10); t = np.arange(7)
    for a, ax in zip(S, G):
        for p, k in L.items(): ax.plot(t, d["rates"][p][a.key], **{**dict(lw=2.2, marker="o", ms=6.5, mec="white", mew=1.4), **k})
        ax.set(ylim=(-3, 104), xlim=(-.25, 6.25), yticks=(0, 25, 50, 75, 100)); ax.set_yticklabels(["0", "", "50", "", "100%"]); ax.set_xticks(t, [f"{v:g}" for v in a.rungs]); ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(length=0); ax.set_axisbelow(True)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.set_title(a.name, loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=22); ax.text(0, 1.045, UNIT[a.unit], transform=ax.transAxes, fontsize=10, color=SOFT)
    F.text(.05, .92, "Train the same policy again and the curves change", fontsize=23, fontweight="bold"); F.text(.05, .86, "Block-in-bowl success for four ACT trainings on the same 50 demos. One training run each, 180 simulated attempts per point.", fontsize=11.5, color=SOFT)
    F.legend(handles=[plt.Line2D([], [], label=NAMES[p], **{**dict(lw=2.2, marker="o", ms=6.5, mec="white", mew=1.4), **k}) for p, k in L.items()], loc="upper left", bbox_to_anchor=(.043, .845), ncol=4, frameon=False, fontsize=11.5, handlelength=2.4, columnspacing=2.2)
    for e in ("png", "svg"): F.savefig(ROOT / f"figures/repair.{e}")
    plt.close(F)


if __name__ == "__main__": figure(main())

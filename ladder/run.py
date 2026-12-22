"""Run ladder cells in parallel and append one JSON line per rollout; finished rollouts are skipped, so it can be stopped and restarted.

python -m ladder.run --policies act knn oracle --axes all --n 90 --out results/ladder [--workers 4]
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from ladder.stats import lines

W = {}
STEPS, CHUNK = 450, 100


def rollout(world, pi, i, axis, x, record=None):
    """One 15 s episode, always full length. Success is judged at the last step: brick in the bowl and not touched by the gripper."""
    obs = world.reset(i, axis, x); pi.start(world); q = []; e = world.env; ever = False
    for t in range(STEPS):
        if not q: f, w = world.images(); q = list(pi(obs, f, w)[:CHUNK])
        obs = world.step(q.pop(0)); ever |= e.inside
        if record is not None: record(t, world)
    ok, lift = bool(e.success), bool(e.lift > .025)
    stage = "success" if ok else "left the bowl or still held" if ever else "dropped on the way" if lift else "touched, not lifted" if world.far < .03 else "missed the brick"
    from ladder.world import nearest_demo_mm
    return dict(success=ok, lifted=lift, stage=stage, closest_mm=round(world.far * 1000, 1), nearest_demo_mm=round(nearest_demo_mm(world.brick), 2), brick=[round(float(v), 4) for v in world.brick])


def init(names):
    import torch; torch.set_num_threads(1)
    from ladder.world import World
    from ladder.policies import POLICIES
    W.update(world=World(), pi={k: POLICIES[k]() for k in names})


def job(j):
    p, a, x, i = j; r = rollout(W["world"], W["pi"][p], i, a, x); return dict(policy=p, axis=a, x=x, i=i, **r)


def cells(policies, axes):
    from ladder.axes import AXES
    A = [a for a in AXES if axes == ["all"] or a.key in axes]
    return [(p, "base", 0, None) for p in policies] + [(p, a.key, x, None) for p in policies for a in A for x in a.rungs[1:]]


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--policies", nargs="+", default=["act", "knn", "oracle"]); a.add_argument("--axes", nargs="+", default=["all"]); a.add_argument("--n", type=int, default=90); a.add_argument("--first", type=int, default=0); a.add_argument("--out", default="results/ladder"); a.add_argument("--workers", type=int, default=4); a.add_argument("--values", type=float, nargs="*", help="pilot only: try these settings on the one given axis"); a = a.parse_args()
    os.nice(10); out = Path(__file__).resolve().parent.parent / a.out; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    C = [(p, a.axes[0], x, None) for p in a.policies for x in a.values] if a.values else cells(a.policies, a.axes); done = set()
    for f in out.glob("*.jsonl"): done |= {(r["policy"], r["axis"], r["x"], r["i"]) for r in lines(f)}
    J = [j for i in range(a.first, a.first + a.n) for p, ax, x, _ in C if (j := (p, ax, x, i)) not in done]; print(len(J), "rollouts to do", flush=True)
    files = {p: open(out / f"{p}.jsonl", "a", buffering=1) for p in a.policies}
    for f in files.values(): f.write("\n")                                          # closes a line cut off by a killed job
    with ProcessPoolExecutor(a.workers, get_context("spawn"), init, (a.policies,)) as ex:
        for k, fu in enumerate(as_completed([ex.submit(job, j) for j in J]), 1):
            r = fu.result(); files[r["policy"]].write(json.dumps(r) + "\n")
            if k % 500 == 0 or k == len(J): print(f"{k}/{len(J)} {time.time() - t0:.0f}s", flush=True)

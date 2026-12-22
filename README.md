# SO-101 Shift Ladder

How far can you push one thing before a robot policy breaks? This project takes an ACT policy trained on 50 real SO-101 demonstrations and tests it in a calibrated simulation while one factor changes at a time: brick position, brick rotation, camera angle, lighting, light colour, added payload, calibration error and start pose.

**Everything here is simulation.** No real-robot trials were run for this project.

**Status:** the main run is in progress. Results will be added here when it finishes.

## What is in here

| Path | What it is |
|---|---|
| `PREREGISTRATION.md` | Settings, tests and predictions, committed before the main run |
| `ladder/` | The shifts, the policies, the runner, the statistics and the figures |
| `blender/studio.py` | Studio renders of recorded rollouts for the video |
| `cluster/` | Slurm scripts (HPC3) for the rollouts and for Diffusion Policy training |
| `results/` | Every rollout outcome, the measured shift sizes and the summary |
| `site/` | The project page. Open `site/index.html` |
| `twin_snapshot/` | Pinned copy of the twin from my `so101-sim2real` project |

## Run it again

```bash
python -m ladder.run --policies act knn oracle --axes all --n 180 --out results/ladder
python -m ladder.measure 45
python -m ladder.analyze
python -m ladder.figures
python -m ladder.page
```

The lookup policy needs `python -m ladder.bank` first, which reads the recorded demos.

## Things that went wrong along the way

- **A shift that did nothing.** My first "slippery brick" axis had no effect, because MuJoCo was using the fingers' friction instead of the brick's. ACT's perfect score there made me look. With the bug fixed, the jaws still squeeze hard enough to hold the 18 g brick, so I replaced the axis with start pose.
- **Results that depended on run order.** The first image a new renderer draws was off by one brightness level, which was enough to change some rollouts. The runner now draws and discards an image first.

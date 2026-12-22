# SO-101 Shift Ladder

How far can you push one thing before a robot policy breaks? This project takes an ACT policy trained on 50 real SO-101 demonstrations and tests it in a calibrated simulation while one factor changes at a time: brick position, brick rotation, camera angle, lighting, light color, added payload, calibration error and start pose.

**Everything here is simulation.** No real-robot trials were run for this project.

![Success curves for all eight shifts](figures/ladder.png)

## Results

26,460 simulated attempts: 180 for each of 49 settings, for ACT, a nearest-neighbor lookup policy, and a scripted controller that is told where the brick is (the physics ceiling). Shifts where success first falls to half of the policy's own unshifted rate:

| Shift | ACT (85% unshifted) | Lookup (57% unshifted) |
|---|---|---|
| Brick position | 1.1 cm | 2.1 cm |
| Brick rotation | 35° | never, up to 45° |
| Camera angle | 23° | 32° |
| Lighting | 0.44 × brightness | never, down to 0.2 × |
| Light color | 3100 K | never, down to 1700 K |
| Added payload | 520 g | 910 g |
| Calibration error | 8.7° | 11.4° |
| Start pose | 8.4° per joint | never, up to 30° |

- **All four pre-registered predictions failed** (`results/predictions.json`). Geometry shifts wear ACT down gradually; dimming is the sudden one.
- **Diffusion Policy scored 0/180 unshifted**, so it has no curve. `ladder/why_dp.py` looks at why.
- **A blind control scored 8/180**, so the lookup policy's score comes from what it sees.

Payload and calibration also defeat the scripted controller at the far end, so part of those two curves is the arm's limit and not the policy's.

## What is in here

| Path | What it is |
|---|---|
| `PREREGISTRATION.md` | Settings, tests and predictions, committed before the main run |
| `ladder/` | The shifts, the policies, the runner, the statistics and the figures |
| `blender/` | Renders of recorded rollouts for the video |
| `cluster/` | Slurm scripts (HPC3) for the rollouts and for Diffusion Policy training |
| `results/` | Every rollout outcome, the measured shift sizes and the summary |
| `site/` | The project page. Open `site/index.html` |
| `video/` | The demo video (68 seconds) |
| `twin_snapshot/` | Pinned copy of the twin from my `so101-sim2real` project |

## Run it again

```bash
python -m ladder.run --policies act knn oracle --axes all --n 180 --out results/ladder
python -m ladder.measure 45
python -m ladder.analyze
python -m ladder.predictions
python -m ladder.figures
python -m ladder.page
```

The lookup policy needs `python -m ladder.bank` first, which reads the recorded demos.

## Things that went wrong along the way

- **A shift that did nothing.** My first "slippery brick" axis had no effect, because MuJoCo was using the fingers' friction instead of the brick's. ACT's perfect score there made me look. With the bug fixed, the jaws still squeeze hard enough to hold the 18 g brick, so I replaced the axis with start pose.
- **A crash in the physics ceiling.** The scripted controller failed on demos exactly 300 steps long and could reuse an old pose. I fixed it and reran all of its attempts.
- **Results that depended on run order.** The first image a new renderer draws was off by one brightness level, which was enough to change some rollouts. The runner now draws and discards an image first.

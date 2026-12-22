# SO-101 Shift Ladder

How far can you push one thing before a robot policy breaks? This project takes an ACT policy trained on 50 real SO-101 demonstrations and tests it in a calibrated simulation while one factor changes at a time: brick position, brick rotation, camera angle, lighting, light color, added payload, calibration error and start pose.

**Everything here is simulation.** No real-robot trials were run for this project.

![Success curves for all eight shifts](figures/ladder.png)

## Results

180 simulated attempts for each of 49 settings, for ACT, Diffusion Policy trained with image augmentation, a nearest-neighbor lookup policy, and a scripted controller that is told where the brick is. That is 35,280 attempts, plus 26,460 for the retrainings below. Shifts where success first falls to half of the policy's own unshifted rate:

| Shift | ACT (85% unshifted) | Diffusion Policy (92%) | Lookup (57%) |
|---|---|---|---|
| Brick position | 1.1 cm | 2.3 cm | 2.1 cm |
| Brick rotation | 35° | 33° | never, up to 45° |
| Camera angle | 23° | 22° | 32° |
| Lighting | 0.44 × brightness | never, down to 0.2 × | never, down to 0.2 × |
| Light color | 3100 K | never, down to 1700 K | never, down to 1700 K |
| Added payload | 520 g | 950 g | 910 g |
| Calibration error | 8.7° | 12.2° | 11.4° |
| Start pose | 8.4° per joint | never, up to 30° | never, up to 30° |

- **Diffusion Policy only works here with image augmentation.** Trained plainly, like the ACT checkpoint, it scored 0/180 unshifted (`ladder/why_dp.py` looks at why). With augmentation it scored 165/180. So this is not a pure comparison of policy types.
- **All four pre-registered predictions failed** (`results/predictions.json`). They compare ACT with the lookup policy. ACT wears down gradually under geometry shifts; dimming is its sudden one.
- **A blind control scored 8/180**, so the lookup policy's score comes from what it sees.

### Training the same ACT again

![Four ACT trainings under four shifts](figures/repair.png)

- **The same recipe with a new seed scores 59/180 (33%) unshifted, against 153/180 (85%) for my checkpoint.** The main curves describe one trained policy, not ACT in general. The 95% bands cover luck in the attempts, not luck in training.
- **Wide brightness and color augmentation fixed most of the lighting failure:** 68% against 8% at 0.35 × light, and 79% against 21% at 1700 K. It starts lower, at 72%, and still falls to 44% when the brick moves 1 cm. This is one training run, so some of the difference could be luck.
- **The prediction for this experiment partly failed** (`results/repair.json`). The augmented version lost less than half as much under dim and warm light, as predicted. But the new-seed run passes that test too, only because it starts so low. The claim that no version changes the position or start-pose curves more than the new seed does failed on one of four checks.

Payload and calibration also wear down the scripted controller, so those two curves are partly about the arm and not only the policy. It is not a true upper limit, though: Diffusion Policy beats it at 400 to 850 g.

## What is in here

| Path | What it is |
|---|---|
| [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | Settings, tests and predictions, committed before the main run |
| `ladder/` | The shifts, the policies, the runner, the statistics and the figures |
| `blender/` | Renders of recorded rollouts for the video |
| `cluster/` | Slurm scripts (HPC3) for the rollouts and for Diffusion Policy training |
| `results/` | Every rollout outcome, the measured shift sizes and the summary |
| `site/` | The project page. Open `site/index.html` |
| `video/` | The demo video |
| `twin_snapshot/` | Pinned copy of the twin from my `so101-sim2real` project. Its origin is in [`docs/TWIN_SNAPSHOT.md`](docs/TWIN_SNAPSHOT.md) |

## Run it again

```bash
python -m ladder.run --policies act knn oracle --axes all --n 180 --out results/ladder
python -m ladder.measure 45
python -m ladder.analyze
python -m ladder.predictions
python -m ladder.repair
python -m ladder.figures
python -m ladder.page
```

The lookup policy needs `python -m ladder.bank` first, which reads the recorded demos.

## Things that went wrong along the way

- **A shift that did nothing.** My first "slippery brick" axis had no effect, because MuJoCo was using the fingers' friction instead of the brick's. ACT's perfect score there made me look. With the bug fixed, the jaws still squeeze hard enough to hold the 18 g brick, so I replaced the axis with start pose.
- **A crash in the scripted controller.** The scripted controller failed on demos exactly 300 steps long and could reuse an old pose. I fixed it and reran all of its attempts.
- **Results that depended on run order.** The first image a new renderer draws was off by one brightness level, which was enough to change some rollouts. The runner now draws and discards an image first.

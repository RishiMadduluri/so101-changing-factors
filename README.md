# SO-101 Changing Factors

**How far can you push one thing before a robot policy breaks?**

![An SO-101 arm attempting the same task under eight kinds of change, each pushed further from left to right](video/intro.gif)

**[Watch the full video (75 seconds)](video/so101-changing-factors.mp4)**

I took an ACT policy trained on 50 real SO-101 demonstrations and tested it in a calibrated simulation, changing one thing at a time. **Everything here is simulation.** No real-robot trials were run for this project.

## Main takeaways

- **One centimeter is a lot for ACT.** Move the brick 1 cm from its trained spot and success falls from 85% to 46%.
- **Diffusion Policy is much tougher, but only with image augmentation.** It drops from 92% to 86% at 1 cm and still works 92% of the time at 35% light, where ACT gets 8%. Trained without augmentation, it scored 0 out of 180.
- **A lot depends on the training run.** The same ACT recipe with a new random seed scored 33% unshifted, not 85%. These curves describe one trained policy, not ACT in general.
- **Color training fixed most of the lighting failure, but not the position one.** An ACT version trained with wide brightness and color changes got 68% at 35% light, against 8%. It still fell to 44% when the brick moved 1 cm.
- **All four predictions I wrote down before the main run were wrong.**

![Success curves for all eight shifts](figures/ladder.png)

## Results in detail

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

### Each shift, up close

Clips show ACT unless labeled, at 3x speed. They are examples picked to show a success and a failure; the curves use all 180 attempts.

<details>
<summary><b>Show the eight clips</b></summary>

**Brick position**

![Brick position: three attempts and the success curves](video/clips/position.gif)

**Brick rotation**

![Brick rotation: three attempts and the success curves](video/clips/rotation.gif)

**Camera angle**

![Camera angle: three attempts and the success curves](video/clips/camera.gif)

**Lighting**

![Lighting: three attempts and the success curves](video/clips/light.gif)

**Light color**

![Light color: three attempts and the success curves](video/clips/colour.gif)

**Added payload**

![Added payload: three attempts and the success curves](video/clips/payload.gif)

**Calibration error**

![Calibration error: three attempts and the success curves](video/clips/calibration.gif)

**Start pose**

![Start pose: three attempts and the success curves](video/clips/start.gif)

</details>

<details>
<summary><b>What the front camera sees at every setting</b></summary>

![Front camera view at all seven settings of each shift](figures/camera_views.jpg)

Added payload and calibration error look the same in the starting picture.

</details>

<details>
<summary><b>Every success rate, with 95% bands</b></summary>

<!--TABLE-->

**Brick position**

| Policy | 0 cm | 0.5 cm | 1 cm | 1.5 cm | 2 cm | 3 cm | 5 cm |
|---|---|---|---|---|---|---|---|
| ACT | 85% (73–92) | 69% (57–79) | 46% (35–56) | 23% (14–34) | 11% (6–19) | 7% (3–17) | 2% (0–9) |
| Diffusion Policy | 92% (81–97) | 86% (74–93) | 86% (74–93) | 78% (67–86) | 57% (45–69) | 17% (10–28) | 8% (4–17) |
| Lookup | 57% (44–69) | 51% (39–64) | 46% (33–59) | 43% (31–55) | 30% (21–42) | 8% (4–16) | 1% (0–3) |
| Scripted controller | 97% (92–99) | 99% (97–100) | 100% (98–100) | 98% (95–99) | 97% (92–99) | 96% (90–98) | 88% (80–94) |

**Brick rotation**

| Policy | 0° | 8° | 15° | 22° | 30° | 38° | 45° |
|---|---|---|---|---|---|---|---|
| ACT | 85% (73–92) | 81% (69–89) | 71% (59–81) | 63% (51–74) | 53% (41–65) | 37% (27–48) | 29% (20–41) |
| Diffusion Policy | 92% (81–97) | 91% (82–96) | 84% (74–91) | 71% (61–79) | 54% (44–64) | 34% (26–43) | 33% (25–42) |
| Lookup | 57% (44–69) | 51% (39–63) | 48% (36–61) | 44% (33–56) | 41% (31–52) | 44% (33–57) | 48% (35–61) |
| Scripted controller | 97% (92–99) | 98% (95–99) | 99% (96–100) | 99% (97–100) | 97% (91–99) | 92% (85–96) | 94% (87–97) |

**Camera angle**

| Policy | 0° | 3° | 6° | 12° | 18° | 25° | 35° |
|---|---|---|---|---|---|---|---|
| ACT | 85% (73–92) | 69% (57–79) | 57% (47–67) | 61% (50–71) | 57% (45–67) | 35% (26–45) | 10% (6–16) |
| Diffusion Policy | 92% (81–97) | 94% (86–98) | 93% (84–97) | 91% (83–96) | 76% (65–85) | 29% (20–40) | 13% (7–21) |
| Lookup | 57% (44–69) | 60% (47–72) | 61% (48–73) | 59% (46–71) | 54% (42–65) | 40% (31–50) | 24% (17–32) |
| Scripted controller | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) |

**Lighting**

| Policy | 100% | 85% | 70% | 60% | 50% | 35% | 20% |
|---|---|---|---|---|---|---|---|
| ACT | 85% (73–92) | 85% (73–92) | 87% (77–93) | 83% (72–91) | 69% (58–78) | 8% (4–14) | 1% (0–3) |
| Diffusion Policy | 92% (81–97) | 92% (82–96) | 94% (85–98) | 94% (85–98) | 93% (84–97) | 92% (82–96) | 78% (67–87) |
| Lookup | 57% (44–69) | 57% (44–69) | 54% (42–67) | 58% (45–70) | 53% (40–66) | 56% (42–69) | 55% (41–68) |
| Scripted controller | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) |

**Light color**

| Policy | 6500 K | 5000 K | 4000 K | 3200 K | 2600 K | 2100 K | 1700 K |
|---|---|---|---|---|---|---|---|
| ACT | 85% (73–92) | 77% (64–86) | 64% (52–75) | 44% (33–56) | 26% (17–36) | 20% (13–30) | 21% (14–31) |
| Diffusion Policy | 92% (81–97) | 91% (80–96) | 93% (83–97) | 86% (75–93) | 86% (75–93) | 86% (75–93) | 89% (79–94) |
| Lookup | 57% (44–69) | 61% (49–72) | 61% (47–72) | 66% (52–77) | 66% (53–77) | 65% (53–76) | 62% (49–73) |
| Scripted controller | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) | 97% (92–99) |

**Added payload**

| Policy | 0 g | 200 g | 400 g | 550 g | 700 g | 850 g | 1000 g |
|---|---|---|---|---|---|---|---|
| ACT | 85% (73–92) | 76% (65–84) | 60% (49–70) | 38% (29–48) | 28% (21–37) | 16% (10–23) | 7% (4–12) |
| Diffusion Policy | 92% (81–97) | 97% (89–99) | 87% (77–93) | 76% (64–85) | 66% (54–76) | 58% (47–68) | 40% (31–49) |
| Lookup | 57% (44–69) | 61% (49–72) | 56% (42–68) | 46% (35–58) | 39% (29–51) | 33% (23–44) | 22% (15–31) |
| Scripted controller | 97% (92–99) | 97% (94–99) | 74% (63–84) | 62% (50–73) | 49% (39–59) | 39% (30–49) | 35% (26–45) |

**Calibration error**

| Policy | 0° | 2° | 4° | 6° | 9° | 12° | 16° |
|---|---|---|---|---|---|---|---|
| ACT | 85% (73–92) | 83% (70–91) | 79% (68–87) | 68% (57–77) | 40% (31–49) | 26% (19–35) | 16% (11–24) |
| Diffusion Policy | 92% (81–97) | 92% (82–96) | 92% (82–96) | 76% (67–83) | 48% (39–56) | 47% (38–55) | 24% (17–34) |
| Lookup | 57% (44–69) | 58% (45–70) | 61% (48–72) | 61% (48–72) | 41% (31–52) | 26% (18–35) | 6% (2–13) |
| Scripted controller | 97% (92–99) | 97% (93–99) | 97% (91–99) | 92% (84–96) | 69% (60–77) | 42% (33–52) | 27% (19–37) |

**Start pose**

| Policy | 0° | 3° | 6° | 10° | 15° | 20° | 30° |
|---|---|---|---|---|---|---|---|
| ACT | 85% (73–92) | 74% (64–83) | 53% (45–61) | 35% (27–43) | 26% (18–34) | 19% (14–27) | 21% (15–29) |
| Diffusion Policy | 92% (81–97) | 92% (82–96) | 92% (82–96) | 94% (86–98) | 92% (82–96) | 93% (84–97) | 82% (74–88) |
| Lookup | 57% (44–69) | 61% (49–72) | 56% (44–67) | 59% (47–70) | 60% (48–71) | 58% (46–69) | 57% (47–67) |
| Scripted controller | 97% (92–99) | 97% (92–99) | 96% (92–98) | 96% (92–98) | 97% (92–99) | 96% (91–98) | 96% (91–98) |

<!--/TABLE-->

</details>

### How attempts fail

![How ACT attempts end at each setting](figures/stages_act.png)

The same chart for [Diffusion Policy](figures/stages_dp_aug.png) and the [lookup policy](figures/stages_knn.png), and a [summary of how far each policy can be pushed](figures/robustness.png).

### Training the same ACT again

![Four ACT trainings under four shifts](figures/repair.png)

- **The same recipe with a new seed scores 59/180 (33%) unshifted, against 153/180 (85%) for my checkpoint.** The main curves describe one trained policy, not ACT in general. The 95% bands cover luck in the attempts, not luck in training.
- **Wide brightness and color augmentation fixed most of the lighting failure:** 68% against 8% at 0.35 × light, and 79% against 21% at 1700 K. It starts lower, at 72%, and still falls to 44% when the brick moves 1 cm. This is one training run, so some of the difference could be luck.
- **The prediction for this experiment partly failed** (`results/repair.json`). The augmented version lost less than half as much under dim and warm light, as predicted. But the new-seed run passes that test too, only because it starts so low. The claim that no version changes the position or start-pose curves more than the new seed does failed on one of four checks.

Payload and calibration also wear down the scripted controller, so those two curves are partly about the arm and not only the policy. It is not a true upper limit, though: Diffusion Policy beats it at 400 to 850 g.

## How it was measured

- **The twin:** a simulated copy of my SO-101 from an earlier project, with the same cameras, table and delays, fitted to recordings of the real robot.
- **Same starts for everyone:** each policy gets the same 180 starting positions at every setting.
- **Success:** after the full 15 seconds, the brick is in the bowl and the gripper has let go.
- **The video:** every motion is a recorded simulated attempt, rendered in Blender. The opening shot replays one starting position whose results look most like the average. It was rerun on a laptop, and 8 of its 56 tiles ended differently from the run behind the charts.

## What this does not show

- The real arm could break earlier or later than the simulated one.
- The simulated camera does not adjust its exposure like a real webcam, so the lighting curve is probably harsher than real life. Warm light also darkens the picture by up to a quarter.
- The simulated motors do not overheat or sag, so the payload curve is only about the simulation.

## What is in here

| Path | What it is |
|---|---|
| [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | Settings, tests and predictions, committed before the main run |
| `ladder/` | The shifts, the policies, the runner, the statistics and the figures |
| `blender/` | Renders of recorded rollouts for the video |
| `cluster/` | Slurm scripts (HPC3) for the rollouts and for Diffusion Policy training |
| `results/` | Every rollout outcome, the measured shift sizes and the summary |
| `figures/` | The charts, as PNG and SVG |
| `video/` | The full video and the clips on this page |
| `twin_snapshot/` | Pinned copy of the twin from my `so101-sim2real` project. Its origin is in [`docs/TWIN_SNAPSHOT.md`](docs/TWIN_SNAPSHOT.md) |

## Run it again

```bash
python -m ladder.run --policies act knn oracle --axes all --n 180 --out results/ladder
python -m ladder.measure 45
python -m ladder.analyze
python -m ladder.predictions
python -m ladder.repair
python -m ladder.figures
python -m ladder.table
```

The lookup policy needs `python -m ladder.bank` first, which reads the recorded demos.

## Things that went wrong along the way

- **A shift that did nothing.** My first "slippery brick" axis had no effect, because MuJoCo was using the fingers' friction instead of the brick's. ACT's perfect score there made me look. With the bug fixed, the jaws still squeeze hard enough to hold the 18 g brick, so I replaced the axis with start pose.
- **A crash in the scripted controller.** The scripted controller failed on demos exactly 300 steps long and could reuse an old pose. I fixed it and reran all of its attempts.
- **Results that depended on run order.** The first image a new renderer draws was off by one brightness level, which was enough to change some rollouts. The runner now draws and discards an image first.

---

All visuals and parts of the code were made with the help of Claude.

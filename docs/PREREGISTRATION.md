# Pre-registration: SO-101 Shift Ladder (simulation)

Written after a small pilot and committed before the main run. Anything done differently later is listed under "Changes" at the bottom.

## Question

My ACT policy was trained on 50 real demonstrations. In a calibrated simulation of the same arm, how far can one factor be pushed before block-in-bowl success falls, and does a different kind of policy trained on the same demos fail in the same places?

## Ladder

Each rung changes one factor and leaves everything else as it was.

| Axis | Family | Unit | Rungs (first = unshifted) | What changes |
|---|---|---|---|---|
| Brick position | geometry | cm | 0, 0.5, 1, 1.5, 2, 3, 5 | brick moved away from every demo placement |
| Brick rotation | geometry | deg | 0, 8, 15, 22, 30, 38, 45 | brick yawed in place; 45 is the most a square brick can turn |
| Camera angle | geometry | deg | 0, 3, 6, 12, 18, 25, 35 | front camera orbits the scene, still aimed at the same spot |
| Lighting | appearance | x | 1, 0.85, 0.7, 0.6, 0.5, 0.35, 0.2 | all lights scaled together, fixed camera exposure |
| Light colour | appearance | K | 6500, 5000, 4000, 3200, 2600, 2100, 1700 | lights tinted along the blackbody curve (the image also darkens by up to a quarter at the warm end) |
| Added payload | physics | g | 0, 200, 400, 550, 700, 850, 1000 | hidden mass inside an identical-looking 18 g brick |
| Calibration error | embodiment | deg | 0, 2, 4, 6, 9, 12, 16 | shoulder-lift encoder offset, in readings and commands |
| Start pose | embodiment | deg | 0, 3, 6, 10, 15, 20, 30 | arm starts away from the usual pose, typical offset per joint |

Light colour is analysed in mired (one million divided by kelvin), where equal steps look about equally different. Every rung also gets a shift measured from the simulator or the camera image: distance to the nearest demo, angle to the nearest demo's angle, mean image brightness, colour difference, brick movement in pixels, camera travel, or how far the fingertips start from their usual place.

## Policies

1. **ACT**: my checkpoint, trained on the 50 real demos. Never trained on simulation.
2. **Nearest-neighbour lookup**: replays an average of the 5 most similar demos. No training. Its image features were picked from two candidates on pilot starts.
3. **Diffusion Policy**: two runs on the same 50 demos, one without image augmentation (like ACT) and one with. They run on the ladder if training finishes in time, whatever their scores are.
4. **Physics ceiling**: a scripted controller that is told where the brick is. It is not a competitor. It shows whether a rung is still physically possible.

## Trials

- 180 attempts per policy and rung: 4 on each of the 45 measured demo placements, each nudged by up to 3 mm and 3 degrees.
- Trial i has the same start, shift direction and random seed for every policy and rung, so comparisons are paired.
- Every attempt runs the full 15 s. **Success** means that at the last step the brick is in the bowl and the gripper is not touching it.
- Failures are sorted by code into: missed the brick, touched but not lifted, dropped on the way, left the bowl or still held.
- No attempt is dropped. If a job crashes, its missing trials are rerun with the same seeds.

## Analysis

- Success rate with a 95% Wilson interval, widened when attempts on the same placement tend to agree.
- **Half-success point**: the shift where success first falls to half of the policy's own unshifted rate, with straight lines between rungs. Interval from resampling whole placements. If success never halves, I say so.
- **Robustness area**: mean success over the shifted rungs, divided by unshifted success.
- **Cliff**: the largest drop between neighbouring rungs.
- Each shifted rung is compared with the unshifted scene by a paired sign-flip test on the 45 placements, with Holm correction over the 48 rungs of each policy.

## Predictions

- **H1.** For ACT, the geometry axes (position, rotation, camera) have a cliff of at least 30 points. The appearance axes (lighting, light colour) fall more gently, with no cliff that large.
- **H2.** ACT and the lookup policy break in the same places: their half-success points are within one rung of each other on at least 6 of 8 axes.
- **H3.** ACT stays within 15 points of its unshifted rate when the brick is up to 1 cm from the demos, and is below 30% at the furthest position.
- **H4.** Added payload hurts ACT less than each of the three geometry axes, measured by robustness area.

## What I already knew

The pilot used starts 1000 and up, which are not in the main run. It had about 11 to 24 attempts per rung and was used to set the rung ranges. It already suggested that ACT fails under dim light and at large offsets, that heavy payloads and large calibration errors break it, and that the lookup policy succeeds about 80% of the time unshifted. It also showed ACT falling sharply when the start pose changes while the lookup policy barely moved, so any main-run claim about start pose confirms something I had seen, and it counts against H2. **So H1's claim about lighting, and the second half of H3, were not blind predictions.** H1 is kept as I first wrote it, from the literature, even though the pilot points against its lighting half. H4 was also written after seeing pilot payload results.

**One axis was tried and removed.** A slippery brick (friction from 1.0 down to 0.015) did not stop ACT. My first version of it had no effect because of a bug. After the fix, contact friction really dropped, but the simulated jaws squeeze with roughly 25 N each and the brick weighs 0.18 N, so it was still held. The axis cannot separate policies in this twin, so I replaced it with start pose.

An earlier project (so101-sim2real) tested the same ACT policy in the same twin at one setting each of position, rotation and lighting. Its dim-light test left the room background at full brightness. Here the background dims too, so the numbers will differ.

## Limits known in advance

Everything is simulation. The ladder measures how policies respond to shifts inside one twin, not on the real arm. The real camera adjusts its exposure and the simulated one does not, so the lighting axis is probably harsher than reality. There is one training run per learned policy, so differences between policies may partly be luck of the seed.

## Changes

**Dec 22, after seeing the ACT and lookup curves.**

- The physics ceiling crashed on starts whose closest demo is exactly 300 steps long, and could hold a pose left over from another trial. It was fixed and rerun in full. The crash also stopped three jobs, so their missing ACT and lookup attempts were rerun with the same seeds.
- Added a **blind control** that replays the most typical demo without looking, unshifted only. It checks that the lookup policy really uses the cameras.
- **Diffusion Policy never succeeds in the twin: 0/180 unshifted**, so it has no curve to degrade. Its 48 shifted settings were stopped part-way, although the plan said to run them. The augmented version is tested unshifted first and gets a ladder only if it succeeds there.
- Checked on pilot starts why it fails (`ladder/why_dp.py`): through the same code it reproduces real demo frames closely, but on simulated images it plans to stay at rest, and returns to rest even when pushed into its approach. This points to the simulated images, but does not prove it.
- Added a **repair experiment**, which is exploratory: three new ACT trainings with my original recipe and one change each (a different seed; LeRobot's standard image augmentation; wide brightness and colour augmentation). Prediction, written before any of them finished training: wide augmentation at least halves the loss under dim and warm light, and no version changes the position or start-pose curves by more than the seed run does.

**Dec 22, 6:50 am, after the repair runs finished.**

- **The augmented Diffusion Policy succeeds unshifted: 162/180.** Under the rule above it gets the full ladder: same settings, same 180 starts, same seeds. Its runs were submitted a few minutes before this note was committed, and none of their results had been looked at. It was trained with LeRobot's standard image augmentation and the ACT checkpoint was not, so it is not a pure comparison of policy types.
- The three ACT retrainings are complete, 180 attempts at every setting. The seed run, which was meant as a control, scores 59/180 unshifted against 153/180 for my checkpoint. The main ACT curves therefore describe one trained checkpoint, not ACT in general, and the results say so.

**Dec 22, 8:00 am, after the augmented Diffusion Policy ladder finished.**

- Correction: the augmented Diffusion Policy scored **165/180** unshifted, not the 162 written above, which was a counting mistake. Two repeats of the unshifted setting gave the same outcome on every trial.
- The "physics ceiling" is not a true ceiling for added payload: Diffusion Policy beats it at 400 to 850 g. The figures and text now call it a scripted controller.

# Naive binning versus FAST across control frequencies

**Question:** If two autoregressive policies differ only in how actions are tokenized, does naive per-timestep binning degrade at high control frequency while FAST does not? This is the paper's core training claim, which the codec round trips elsewhere in this repository do not test.

There are two families of tasks. The pick-and-place tasks came first. On them, success turned out to hinge on one precisely timed gripper event rather than on the quality of the planned motion ([log](../../../docs/experiment-log/frequency-sweep.md)). The [tracing tasks](#tracing-tasks) were built afterwards to test the paper's mechanism directly: smooth actions, success that depends on the whole trajectory, and no gripper.

## Setup

- **Simulator** ([`sim.py`](../../frequency_sweep/sim.py)): a vectorized NumPy pick-and-place task with a point gripper, a cube and a goal on a table. The dynamics are in continuous time, so the control frequency only changes the step size, and a 1 s chunk describes the same motion at 10 Hz and 100 Hz. Actions are an xyz velocity (limited to 0.25 m/s) and a gripper open/close command. Observations are state values only (no images).
- **Task variants** (`--task`):

  | | easy (default) | hard | obstacle |
  | --- | --- | --- | --- |
  | Grasp tolerance (xy and z) | 1.5 cm | 0.5 cm | 0.5 cm |
  | Goal tolerance | 2 cm | 0.7 cm | 0.7 cm |
  | Carry | straight to the goal | through 2 random waypoints (1.5 cm radius), then the goal | around a pillar to the goal |
  | Execution per 1 s plan | 0.5 s, then replan | the full 1 s plan | the full 1 s plan |
  | Episode limit | 8 s | 12 s | 12 s |
  | Demo noise (maximum) | 0.05 m/s | 0.015 m/s | 0.015 m/s |
  | Default FAST scale | 10 | 20 | 20 |
  | Observations | 10 | 15 (adds waypoints and progress) | 12 (adds the pillar's xy) |

  The hard variant targets the conditions under which the paper expects naive binning to fail: precision, motion that changes direction within a chunk, and no replanning to correct a bad plan.

  The obstacle variant keeps hard's precision and execution, but swaps the waypoints for a collision constraint, so a plan that cuts a corner fails the episode instead of only slowing it. The pillar is a cylinder 3 cm in radius and 14 cm tall, below the start height and above the carry height. It sits 40–60% of the way from cube to goal (which are at least 18 cm apart), shifted 1.2–2.5 cm sideways so that one way around is clearly shorter and the demos do not mix left and right detours. Layouts with the pillar within 8 cm of the gripper's start are redrawn. A collision is the gripper (1 cm radius) or the carried cube touching the pillar below its top; it fails the episode, and runs report the collision rate.

  The easy task's demos and evaluation states are unchanged from the first sweep.
- **Expert and demos:** a scripted state-feedback expert (approach, descend, grasp, lift, carry, place, retreat) succeeds on all evaluation states at every frequency on all three tasks. It takes about 3.5 s per episode on the easy task, 5.8 s on the hard one and 5.5 s on the obstacle one. On the obstacle task, the expert heads for the tangent point of a safety circle around the pillar, 1 cm beyond the collision distance, whenever its straight path crosses that circle, and then follows the circle. Without this rule it collides in every episode; with it, it keeps about 1 cm of clearance and never collides on 200 evaluation states. Demos add Ornstein–Uhlenbeck velocity noise (time constant 0.3 s, defined in continuous time) and record the clean expert action at the visited state, so the policy sees recoveries. Failed demos are dropped: about 10% on the easy task, 5% on the hard one and 4% on the obstacle one. Demos depend only on the task, `--data-seed` and the frequency, so every codec and training seed shares them.
- **Codecs** ([`action_codecs.py`](../../frequency_sweep/action_codecs.py)): all map each action dimension to [−1, 1] with the 1st and 99th training percentiles (the full range on the tracing tasks).
  - Naive: 256 bins per dimension per timestep, time-major, clipped to that range (as in RT-2 and OpenVLA).
  - FAST: an orthonormal DCT over time, rounding at the task's scale, coefficient-major ordering, then character-level BPE (vocabulary 1,024) fitted on the training chunks, like the paper's per-dataset FAST. It is not clipped. This reimplements FAST and does not use the released FAST+ tokenizer.
  - DCT-only (`--codec dct`): FAST without BPE, one token per rounded coefficient (vocabulary = the training range of coefficient values), so every chunk has exactly H×D tokens. It separates the benefit of decorrelating the chunk from the benefit of compressing it, and it cannot produce a wrong-length output.
  - `--fast-scale-reference-hz R` (label `fast-const`) uses scale × √(R / Hz). Orthonormal DCT coefficients grow with √H, so this keeps the coefficient magnitudes, and roughly the token count, constant across frequencies at the cost of coarser rounding at high frequency.
- **Policy** ([`policy.py`](../../frequency_sweep/policy.py)): a decoder-only transformer (default 6 layers, width 256, 5.2M parameters with the naive vocabulary and 5.6M with FAST's) with the normalized state as a 4-embedding prefix. It predicts one 1 s chunk with greedy decoding. Naive decoding produces exactly H×4 tokens. FAST decoding (`--fast-decoding`) has two modes:
  - `lenient` (default): decoding stops at the end-of-sequence token. A sequence that does not decode to H×4 coefficients is padded with zero coefficients or truncated, executed anyway, and counted as invalid.
  - `constrained` (label `fast-constrained`): a token is allowed only if the coefficients still missing after it can be covered exactly by the vocabulary's token lengths within the remaining token budget, and the end-of-sequence token only at exactly H×D coefficients, so every output decodes. The budget rule was added for the tracing tasks: without it, an undertrained model at 100 Hz kept choosing short tokens, ran out of budget and failed to decode 98–100% of plans. The hard-task runs used the earlier rule, which only masked overshooting tokens; trained models then produced at most 0.13% invalid plans, so the rule rarely mattered. This follows the constrained decoder in [`experiments/spline/decoding.py`](../../spline/decoding.py). Its UTF-8 byte tracking is unnecessary here because this BPE works on whole characters.
- **Training and evaluation** ([`train_eval.py`](../../frequency_sweep/train_eval.py)): 2,000 attempted demos, split 90/10 by episode. Training chunks start 10 times per demo second, with a random phase per episode, so every frequency has the same number of training chunks. All codecs get the same number of gradient steps and batch size (default 15,000 × 64), with AdamW, warmup and cosine decay, and fp16 on GPU. Closed-loop evaluation uses 100 fixed initial states (seed 10,000) that are disjoint from the demos and identical across runs.
- **Learning curves** (`--curve-steps`, default 1,000, 2,000, 4,000 and 8,000): at each checkpoint, offline plan error on 200 held-out states and a 32-episode closed-loop evaluation, plus the final full evaluation. Each point also records the number of tokens processed so far, a compute measure that does not depend on GPU sharing. Checkpoint time is excluded from training time. The paper's effect is expected to be clearest early in training, so these curves matter as much as the final numbers.
- **Plan error:** success can saturate while plans still differ in quality, so each run also reports two measures in normalized action units. Velocity is reported as mean squared error and the gripper as sign agreement.
  - *Offline plan error:* greedy plans on 500 evenly spaced held-out demo states, against the recorded expert chunks.
  - *Closed-loop plan error:* at every replan of an unfinished episode, the policy's plan against the noise-free expert plan from the same state, over the full chunk and over the executed part.

## Tracing tasks

The tracing tasks ([`trace_sim.py`](../../frequency_sweep/trace_sim.py)) remove the confounders found on pick-and-place: saturated, piecewise-constant expert velocities, a binary gripper whose timing decides success, and success that depends on a single event.

- **Task:** a point end effector in the plane follows a moving reference point along a random smooth curve for 6 s. The curve is a uniform cubic B-spline in time, with knots every 0.4 s and control points from a mean-reverting random walk. Its speed averages 0.14 m/s and peaks at about 0.5 m/s, below the 0.8 m/s limit, so the expert never saturates. Actions are a 2D velocity.
- **Observation (15 values):** the phase within the current spline segment and the next 7 control points relative to the end effector, enough to define any 1 s chunk ahead. `trace-obstacle` adds the pillar's position relative to the end effector (17 values), and `trace-gates` adds the positions of its 4 pillars (23 values).
- **Expert:** the reference's exact displacement over the next step divided by the step time, plus proportional feedback (gain 5 /s). It tracks with zero error at every frequency. Demos add Ornstein–Uhlenbeck velocity noise (up to 0.03 m/s) and record the clean action, as on pick-and-place, and run one extra second so that every chunk contains expert actions. At most 0.6% of demos are dropped.
- **Success:** staying within 2 cm of the moving reference for the whole episode. On `trace-obstacle`, a pillar 2 cm in radius sits 1 cm inside the curve's sharpest turn between 1 s and 5.5 s, at the point where the velocity turns fastest, so lagging or cutting that corner hits it. Curves with no turn that leaves 1 cm of clearance everywhere are redrawn. On `trace-gates`, two gates test precision on both sides of the path: each is a pair of pillars (2 cm radius) flanking the curve at one of its two sharpest turns, at least 1.2 s apart, leaving a 14 mm passage (7 mm on each side of the reference). Curves where no such pair keeps 7 mm from the whole path are redrawn. The noise-free expert passes every gate; 5.5% of noisy demos collide and are dropped. The main metric is the **mean tracking error** (distance to the moving reference), which needs no threshold and cannot saturate. Success, tube violations and collisions are also reported.
- **Execution:** replanning every 0.5 s with 1 s chunks, as on the easy task.
- **Codec settings:** both tracing tasks normalize over the full training range. With the 1st–99th percentile range, naive bins clip the fastest moments and fail 6% (`trace`) and 16% (`trace-obstacle`) of episodes even on the expert's own plans. FAST and DCT-only use scale 40, which keeps their codec-only tracking error below 1 mm.

## Checks

**Oracle (codec only):** the noise-free expert's plans are encoded, decoded and executed with each task's chunk and execution length on 100 evaluation states. Any failure is caused by the codec, not by learning.

| Task | Codec | 10 Hz | 25 Hz | 50 Hz | 100 Hz |
| --- | --- | ---: | ---: | ---: | ---: |
| easy | naive | 100% | 100% | 100% | 100% |
| easy | FAST, scale 10 | 100% | 100% | 100% | 100% |
| easy | FAST, constant (10 × √(10/Hz)) | 100% | 100% | 100% | 100% |
| hard | naive | 100% | 100% | 100% | 99% |
| hard | FAST, scale 10 | 89% | 100% | 100% | 92% |
| hard | FAST, constant (10 × √(10/Hz)) | 89% | 89% | 64% | 31% |
| hard | FAST, scale 20 (200 states) | 100% | 100% | 100% | 99.5% |
| obstacle (200 states) | naive | 100% | 100% | 100% | 100% |
| obstacle (200 states) | FAST, scale 10 | 94.5% | 100% | 100% | 100% |
| obstacle (200 states) | FAST, scale 20 | 100% | 100% | 100% | 100% |

No oracle run on the obstacle task collided. On the hard task, rounding at scale 10 alone fails some full 1 s plans, so the hard and obstacle tasks default to scale 20. On obstacle demos, FAST at scale 20 used 15.8, 33.4, 56.3 and 94.1 tokens per chunk at 10, 25, 50 and 100 Hz. Constant-length FAST is suitable for the easy task only. FAST at scale 20 used 15.9, 32.7, 55.6 and 96.9 tokens per chunk at 10, 25, 50 and 100 Hz on hard demos, against naive's 40, 100, 200 and 400.

On the tracing tasks, [`oracle.py`](../../frequency_sweep/oracle.py) runs the same check on 200 evaluation states (100 on `trace-gates`, not run at 25 Hz). Every codec succeeds on all of them at every frequency, with no collisions:

| Task | Codec | Tokens per chunk (10 / 25 / 50 / 100 Hz) | Tracking error, mm (10 / 25 / 50 / 100 Hz) |
| --- | --- | --- | --- |
| trace | naive | 20 / 50 / 100 / 200 | 0.21 / 0.14 / 0.10 / 0.07 |
| trace | DCT-only | 20 / 50 / 100 / 200 | 0.67 / 0.43 / 0.31 / 0.22 |
| trace | FAST | 9.2 / 11.6 / 13.9 / 16.6 | 0.67 / 0.43 / 0.31 / 0.22 |
| trace-obstacle | naive | 20 / 50 / 100 / 200 | 0.23 / 0.14 / 0.11 / 0.08 |
| trace-obstacle | DCT-only | 20 / 50 / 100 / 200 | 0.70 / 0.45 / 0.32 / 0.23 |
| trace-obstacle | FAST | 8.9 / 11.3 / 13.5 / 16.4 | 0.70 / 0.45 / 0.32 / 0.23 |
| trace-gates | naive | 20 / – / 100 / 200 | 0.23 / – / 0.11 / 0.08 |
| trace-gates | DCT-only | 20 / – / 100 / 200 | 0.70 / – / 0.30 / 0.24 |
| trace-gates | FAST | 9.0 / – / 13.9 / 15.8 | 0.70 / – / 0.30 / 0.24 |

FAST compresses a 1 s chunk 2–12× more than naive, and the ratio grows with frequency. Its codec floor is 0.2–0.7 mm, against 0.1–0.2 mm for naive, both far below the 2 cm tube and the 1 cm pillar clearance. For example: `python experiments/frequency_sweep/oracle.py --task trace-obstacle`.

**Learning check (`trace-obstacle`, 10 Hz, seed 1, default model, 3,000 steps with 200 warmup steps, 100 evaluation states, on an M5 Pro GPU):**

| Codec | Tracking error at 750 / 1,500 / 3,000 steps (mm) | Success at 3,000 steps | Collisions | Wrong-length decodes |
| --- | --- | ---: | ---: | ---: |
| naive | 7.1 / 4.2 / 3.1 | 85% | 3% | 0% |
| FAST (lenient) | 18.8 / 10.2 / 7.6 | 48% | 12% | 30% |

Both codecs learn, so the pipeline works. At 10 Hz a naive chunk is only 20 tokens, the regime where the paper expects naive binning to do well. These short runs check the pipeline; they are not results. The checkpoints at 750 and 1,500 steps used 32 episodes.

**Learning check (easy, 10 Hz, seed 1, default model, 6,000 of the default 15,000 steps, on an M5 Pro GPU):** naive succeeded on 100 of 100 evaluation states and FAST on 90 of 100. FAST produced a wrong-length sequence for 10.3% of chunks. This single short run checks that the pipeline learns; it is not a result.

Results are recorded in the [frequency sweep log](../../../docs/experiment-log/frequency-sweep.md).

## Run

The scripts need NumPy, PyTorch, `tokenizers`, Matplotlib and Pillow. Locally they run in the existing `.venv-spline` environment; GPU images on Kaggle and SSP Cloud include them. From the repository root:

```sh
.venv-spline/bin/python experiments/frequency_sweep/train_eval.py --task hard --hz 25 --codec fast --steps 60 --demos 60 --eval-episodes 6 --plan-eval-chunks 40 --d-model 64 --layers 2
```

This CPU smoke test finishes in under a minute. On Apple silicon, `--device mps` uses the GPU, but at about 12,000 tokens per second it is too slow for a sweep. Each run writes `metrics.json`, `model.pt` and `rollouts.npz` (traces of the first 8 evaluation episodes) to `outputs/frequency-sweep/<task->label-<hz>hz-seed<seed>/` (the easy task has no prefix), which is Git-ignored.

### Gates pilot and sweep on a GPU

The pilot runs naive, DCT-only and constrained FAST at 50 and 100 Hz, seed 1, for 5,000 steps (about an hour on one GPU):

```sh
for variant in "naive" "dct" "fast --fast-decoding constrained"; do
  name=$(echo "$variant" | tr ' ' '_')
  nohup bash -c "for hz in 50 100; do python experiments/frequency_sweep/train_eval.py --task trace-gates --hz \$hz --codec $variant --seed 1 --steps 5000 --curve-steps 1000,2000,3000,4000 --output-dir outputs/gates-pilot || exit 1; done" > "gates-pilot-$name.log" 2>&1 &
done
```

Its pass criterion, fixed before running: at 100 Hz, constrained FAST's mean tracking error is at most naive's divided by 1.5. The full sweep runs four variants (adding lenient FAST, the paper's decoding) at 10, 25, 50 and 100 Hz with the default 15,000 steps and seeds 1–3, about 6–7 hours on one T4. Run it from the repository root:

```sh
for variant in "naive" "dct" "fast --fast-decoding constrained" "fast"; do
  name=$(echo "$variant" | tr ' ' '_')
  PYTHONUNBUFFERED=1 nohup bash -c "for seed in 1 2 3; do for hz in 10 25 50 100; do python experiments/frequency_sweep/train_eval.py --task trace-gates --hz \$hz --codec $variant --seed \$seed --output-dir outputs/gates-sweep || exit 1; done; done" > "gates-sweep-$name.log" 2>&1 &
done
```

In our sweep, a 100 Hz DCT-only run failed with a CUDA out-of-memory error while another job held 13.7 of the T4's 14.7 GB, so avoid running two 200-token runs (naive or DCT-only at 100 Hz) at once. If a run fails, rerun only the missing ones: a run is complete when its `metrics.json` exists.

### Tracing sweep on a GPU

Seed 1, four codec variants sharing one GPU, each looping over four frequencies:

```sh
for variant in "naive" "dct" "fast" "fast --fast-decoding constrained"; do
  name=$(echo "$variant" | tr ' ' '_')
  nohup bash -c "for hz in 10 25 50 100; do python experiments/frequency_sweep/train_eval.py --task trace-obstacle --hz \$hz --codec $variant --seed 1 || exit 1; done" > "trace-obstacle-$name-seed1.log" 2>&1 &
done
```

Constrained FAST is included because, unlike on pick-and-place, wrong-length outputs are likely to matter here. With two action dimensions in coefficient-major order, one missing coefficient swaps the x and y coefficients after it. In the tracing learning check above, lenient FAST still produced wrong-length outputs for 30% of plans after 3,000 steps. Use `--task trace` for the version without the pillar. Naive and DCT-only at 100 Hz generate 200 tokens per chunk, so they dominate the run time. FAST runs are much shorter. Adding `200` to the frequency list extends the sweep to 400 tokens per naive chunk, the length at which the spline experiment shows naive falling behind even after full training.

### Pick-and-place sweep on a GPU

On an SSP Cloud T4 the default model trained at about 237,000 tokens per second; one seed of the easy sweep (both codecs, four frequencies) took about an hour with the two codecs sharing the GPU. The hard task's episodes are longer and its FAST chunks are longer at scale 20, so expect somewhat more.

Hard task, seed 1, three codec variants sharing one GPU:

```sh
for variant in "naive" "fast" "fast --fast-decoding constrained"; do
  name=$(echo "$variant" | tr ' ' '_')
  nohup bash -c "for hz in 10 25 50 100; do python experiments/frequency_sweep/train_eval.py --task hard --hz \$hz --codec $variant --seed 1 || exit 1; done" > "hard-$name-seed1.log" 2>&1 &
done
```

The obstacle task uses the same loop with `--task obstacle` and `obstacle-` log names. Run it after the hard loop or on a second GPU; six jobs on one GPU would each slow down.

Optional easy-task FAST variants, which reuse the finished easy naive and FAST runs for comparison:

```sh
for variant in "--fast-decoding constrained" "--fast-scale-reference-hz 10"; do
  for hz in 10 25 50 100; do
    python experiments/frequency_sweep/train_eval.py --task easy --hz "$hz" --codec fast $variant --seed 1 || break 2
  done
done
```

Copy `outputs/frequency-sweep/` back, then summarize:

```sh
.venv-spline/bin/python experiments/frequency_sweep/summarize.py --gifs
```

This writes `summary.md`, with one row per task, codec variant and frequency: success across seeds, collision rate, tracking error, tokens per chunk, invalid decodes, offline and closed-loop plan error, gripper agreement, validation negative log-likelihood per chunk, planning time and training time. It also writes:

- `success_vs_frequency.png`: success, tracking error, offline plan error and tokens per chunk for each task.
- `learning_curves.png`: offline plan error and closed-loop quality (tracking error, or success on pick-and-place) against training steps, for each task and frequency.
- `trace_paths.png`: every codec's path on the same tracing episode, overlaid on the reference curve and the pillar.
- With `--gifs`, `episode0.gif` for each run: a top-down view with the path so far and, on the tracing tasks, the 2 cm tube around the moving reference.

Runs from before a measure was added show "–" in its column.

## Limits

These are toy, state-based tasks with scripted experts, chosen so that frequency is an exact control. It does not test vision, language or real robots. Both codecs use equal gradient steps, so naive receives more token-level supervision but also uses more compute per step. Hyperparameters are shared and not tuned per codec. FAST's scale differs by task, chosen from the oracle check rather than from learning results. Per-token losses are not comparable across vocabularies, so compare losses per chunk. On the tracing tasks, the codec settings (full-range normalization, scale 40) were chosen from the oracle check so that every codec can represent the expert's plans. The pillar's clearance and the tube width set how often episodes fail, so compare the threshold-free tracking error first.

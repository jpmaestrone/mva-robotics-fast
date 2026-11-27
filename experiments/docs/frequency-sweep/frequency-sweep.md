# Naive binning versus FAST across control frequencies

**Question:** If two autoregressive policies differ only in how actions are tokenized, does naive per-timestep binning degrade at high control frequency while FAST does not? This is the paper's core training claim, which the codec round trips elsewhere in this repository do not test.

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
- **Codecs** ([`action_codecs.py`](../../frequency_sweep/action_codecs.py)): both map each action dimension to [−1, 1] with the 1st and 99th training percentiles.
  - Naive: 256 bins per dimension per timestep, time-major, clipped to that range (as in RT-2 and OpenVLA).
  - FAST: an orthonormal DCT over time, rounding at the task's scale, coefficient-major ordering, then character-level BPE (vocabulary 1,024) fitted on the training chunks, like the paper's per-dataset FAST. It is not clipped. This reimplements FAST and does not use the released FAST+ tokenizer.
  - `--fast-scale-reference-hz R` (label `fast-const`) uses scale × √(R / Hz). Orthonormal DCT coefficients grow with √H, so this keeps the coefficient magnitudes, and roughly the token count, constant across frequencies at the cost of coarser rounding at high frequency.
- **Policy** ([`policy.py`](../../frequency_sweep/policy.py)): a decoder-only transformer (default 6 layers, width 256, 5.2M parameters with the naive vocabulary and 5.6M with FAST's) with the normalized state as a 4-embedding prefix. It predicts one 1 s chunk with greedy decoding. Naive decoding produces exactly H×4 tokens. FAST decoding (`--fast-decoding`) has two modes:
  - `lenient` (default): decoding stops at the end-of-sequence token. A sequence that does not decode to H×4 coefficients is padded with zero coefficients or truncated, executed anyway, and counted as invalid.
  - `constrained` (label `fast-constrained`): tokens that would overshoot H×4 coefficients are masked, and the end-of-sequence token is allowed only at exactly H×4, so every output decodes. This follows the constrained decoder in [`experiments/spline/decoding.py`](../../spline/decoding.py). Its UTF-8 byte tracking is unnecessary here because this BPE works on whole characters.
- **Training and evaluation** ([`train_eval.py`](../../frequency_sweep/train_eval.py)): 2,000 attempted demos, split 90/10 by episode. Training chunks start 10 times per demo second, with a random phase per episode, so every frequency has the same number of training chunks. Both codecs get the same number of gradient steps and batch size (default 15,000 × 64), with AdamW, warmup and cosine decay, and fp16 on GPU. Closed-loop evaluation uses 100 fixed initial states (seed 10,000) that are disjoint from the demos and identical across runs.
- **Plan error:** success can saturate while plans still differ in quality, so each run also reports two measures in normalized action units. Velocity is reported as mean squared error and the gripper as sign agreement.
  - *Offline plan error:* greedy plans on 500 evenly spaced held-out demo states, against the recorded expert chunks.
  - *Closed-loop plan error:* at every replan of an unfinished episode, the policy's plan against the noise-free expert plan from the same state, over the full chunk and over the executed part.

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

**Learning check (easy, 10 Hz, seed 1, default model, 6,000 of the default 15,000 steps, on an M5 Pro GPU):** naive succeeded on 100 of 100 evaluation states and FAST on 90 of 100. FAST produced a wrong-length sequence for 10.3% of chunks. This single short run checks that the pipeline learns; it is not a result.

Results are recorded in the [frequency sweep log](../../../docs/experiment-log/frequency-sweep.md).

## Run

The scripts need NumPy, PyTorch, `tokenizers`, Matplotlib and Pillow. Locally they run in the existing `.venv-spline` environment; GPU images on Kaggle and SSP Cloud include them. From the repository root:

```sh
.venv-spline/bin/python experiments/frequency_sweep/train_eval.py --task hard --hz 25 --codec fast --steps 60 --demos 60 --eval-episodes 6 --plan-eval-chunks 40 --d-model 64 --layers 2
```

This CPU smoke test finishes in under a minute. On Apple silicon, `--device mps` uses the GPU, but at about 12,000 tokens per second it is too slow for a sweep. Each run writes `metrics.json`, `model.pt` and `rollouts.npz` (traces of the first 8 evaluation episodes) to `outputs/frequency-sweep/<task->label-<hz>hz-seed<seed>/` (the easy task has no prefix), which is Git-ignored.

### Sweep on a GPU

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

This writes `summary.md`, with one row per task, codec variant and frequency: success across seeds, collision rate, tokens per chunk, invalid decodes, offline and closed-loop plan error, gripper agreement, validation negative log-likelihood per chunk, planning time and training time. It also writes `success_vs_frequency.png`, with success, offline plan error and tokens per chunk for each task, and `episode0.gif` for each run, a top-down view with the gripper's path so far. Runs from before the plan-error measures show "–" in those columns.

## Limits

This is a toy, state-based task with a scripted expert, chosen so that frequency is an exact control. It does not test vision, language or real robots. Both codecs use equal gradient steps, so naive receives more token-level supervision but also uses more compute per step. Hyperparameters are shared and not tuned per codec. FAST's scale differs by task, chosen from the oracle check rather than from learning results. Per-token losses are not comparable across vocabularies, so compare losses per chunk.

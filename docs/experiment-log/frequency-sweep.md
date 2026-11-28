# Frequency sweep experiment log

## 27 Nov 2026 — Easy task, seed 1

**Question:** On the easy pick-and-place task, does a token policy trained with naive per-timestep bins lose closed-loop success at higher control frequencies, while one trained with FAST does not?

**Setup:** The [frequency-sweep guide](../../experiments/docs/frequency-sweep/frequency-sweep.md) describes the setup. These runs use the easy task, training seed 1, data seed 0, the default model and 15,000 steps, FAST at scale 10 with lenient decoding, and 100 evaluation states. All eight runs trained on one SSP Cloud GPU, with the naive and FAST loops sharing it. The expert succeeded on all 100 evaluation states at every frequency. The plan-error measures were added afterwards, so these runs do not report them.

| Hz | Codec | Success | Tokens per chunk | Wrong-length decodes | Validation NLL per chunk (nats) | Planning time per replan, 100 episodes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | naive | 98% | 40 | 0% | 86.8 | 0.65 s |
| 10 | FAST | 99% | 13.9 | 1.3% | 31.6 | 0.31 s |
| 25 | naive | 100% | 100 | 0% | 108.2 | 3.92 s |
| 25 | FAST | 85% | 28.5 | 21.7% | 58.7 | 1.34 s |
| 50 | naive | 100% | 200 | 0% | 132.5 | 15.26 s |
| 50 | FAST | 97% | 47.1 | 26.6% | 97.2 | 3.36 s |
| 100 | naive | 100% | 400 | 0% | 168.4 | 31.23 s |
| 100 | FAST | 99% | 77.3 | 56.1% | 170.6 | 14.70 s |

**Result:** Naive bins did not degrade up to 100 Hz on this task. FAST matched them except for 85% at 25 Hz, a single seed. FAST's wrong-length outputs rose from 1.3% to 56.1% with frequency but rarely caused failures. Lenient decoding pads or truncates coefficients, and with coefficient-major ordering a truncated sequence still decodes to a smooth, roughly correct motion. FAST used 2.9–5.2× fewer tokens per chunk and planned 2.1–4.5× faster.

Naive's validation loss per token fell from 2.12 at 10 Hz to 0.42 at 100 Hz, while its loss per chunk rose from 86.8 to 168.4 nats. In the training data, 47% of naive tokens repeat the previous timestep's token at 10 Hz and 71% at 100 Hz. The redundancy the paper describes is present, but on this task it did not reduce closed-loop success.

**Limits:** One seed, so differences of a few episodes are within noise. Replanning every 0.5 s from the true state corrects imperfect plans, and the 1.5–2 cm tolerances are forgiving. At 10 Hz, naive's final training loss (0.72 per token) is far below its validation loss (2.12), which suggests overfitting. Training times are not comparable between codecs because the two loops shared a GPU. Outputs are Git-ignored under `outputs/frequency-sweep/`.

**Next:** The hard task (tighter tolerances, waypoints, full 1 s execution), plan-error measures and constrained FAST decoding were added to test conditions under which the paper expects naive binning to fail.

## 27 Nov 2026 — Hard task, seed 1

**Question:** On the hard task (0.5 cm grasp and 0.7 cm goal tolerances, two waypoints), does naive binning lose to FAST as control frequency rises?

**Setup:** Hard task defaults from the [guide](../../experiments/docs/frequency-sweep/frequency-sweep.md): training seed 1, data seed 0, the default model, 15,000 steps, FAST at scale 20, and 100 evaluation states. Three variants: naive, FAST with lenient decoding, and FAST with constrained decoding. The runs used one SSP Cloud T4, with the three variants sharing it. There were two evaluation settings:

- **Full execution** (the task default): each 1 s plan is executed in full before replanning.
- **Replanning** (`--execute-seconds 0.5 --output-dir outputs/frequency-sweep-replan`): the first 0.5 s of each plan is executed, then the policy replans.

The training does not depend on the execution length, so both settings trained the same models. The offline plan errors match to three decimals, but the models were retrained because the script has no evaluate-only mode.

### Full execution

| Hz | Success: naive / FAST / FAST constrained | Offline plan NMSE: naive / FAST / FAST constrained | FAST lenient wrong-length decodes |
| ---: | --- | --- | ---: |
| 10 | 9% / 17% / 17% | 0.094 / 0.061 / 0.062 | 6.6% |
| 25 | 4% / 7% / 6% | 0.095 / 0.059 / 0.060 | 56.5% |
| 50 | 0% / 1% / 1% | 0.131 / 0.078 / 0.079 | 81.5% |
| 100 | 1% / 0% / 0% | 0.142 / 0.075 / 0.077 | 94.5% |

Success was below 20% everywhere, too close to zero to compare the codecs. FAST's offline plan error was 35–47% lower than naive's at every frequency. Naive's grew by 51% from 10 to 100 Hz and FAST's by 22%.

### Replanning every 0.5 s

| Hz | Success: naive / FAST / FAST constrained | Closed-loop plan NMSE: naive / FAST / FAST constrained | FAST lenient wrong-length decodes | Validation NLL per chunk: naive / FAST | FAST tokens per chunk |
| ---: | --- | --- | ---: | --- | ---: |
| 10 | 34% / 39% / 37% | 0.123 / 0.099 / 0.106 | 6.4% | 50.5 / 31.4 | 15.8 |
| 25 | 46% / 20% / 22% | 0.162 / 0.146 / 0.143 | 50.3% | 68.3 / 64.4 | 32.9 |
| 50 | 15% / 1% / 3% | 0.206 / 0.221 / 0.222 | 83.2% | 86.0 / 110.6 | 56.0 |
| 100 | 10% / 1% / 1% | 0.229 / 0.168 / 0.171 | 93.4% | 108.2 / 191.8 | 96.8 |

**Result:** With replanning, the codecs tied at 10 Hz, and naive won at 25, 50 and 100 Hz, the reverse of the paper's claim. Constrained decoding removed wrong-length outputs (at most 0.13%) without changing success, so wrong lengths do not explain the gap. FAST's plans had a lower average velocity error offline at every frequency, and in its own rollouts at every frequency except 50 Hz, yet it succeeded less often. Offline gripper agreement was also no worse for FAST (0.91–0.93 against naive's 0.88–0.92). At 50 and 100 Hz, FAST's validation NLL per chunk was higher than naive's (110.6 against 86.0, and 191.8 against 108.2). This hints that at high frequency FAST's token sequences were harder to learn, but the two encodings do not carry identical information, so the comparison is approximate.

**Failure stages** (the 8 traced episodes per run with replanning; a grasp is detected when the cube moves with the gripper):

| Run | Succeeded | Never grasped | Grasped, then missed a waypoint or the goal |
| --- | ---: | ---: | ---: |
| naive 10 Hz | 3 | 0 | 5 |
| FAST 10 Hz | 3 | 0 | 5 |
| naive 50 Hz | 0 | 5 | 3 |
| FAST 50 Hz | 0 | 8 | 0 |
| naive 100 Hz | 0 | 7 | 1 |
| FAST 100 Hz | 0 | 7 | 1 |

At high frequency both codecs mostly failed at the grasp, but differently. Naive reached the cube's height (1–2 mm off) but closed 5–8 mm off sideways, outside the 5 mm tolerance. It then reopened and retried 2–4 times per episode. FAST often passed through the grasp zone with the gripper open, but closed off target, usually 5–10 mm too high. At 50 Hz it then never reopened (0 reopens in 8 episodes), and it lifted to about 10–12 cm with an empty gripper. At 100 Hz it reopened in some episodes but did not grasp. Constrained FAST behaved the same. The gripper command is a step, which a DCT spreads over all coefficients, so small coefficient errors shift when it closes. Velocity plan error ignores the gripper, and gripper agreement averages over the whole chunk, so neither measure captures this timing.

**Limits:** One training seed. The stage breakdown covers only 8 of 100 episodes per run. The explanations (a timing error from the DCT of a step command, and the missing retry) fit the traces but were not tested directly. The policy observes the grasped flag, so why FAST does not retry after a miss is unexplained. Hyperparameters were not tuned per codec, and FAST's scale was chosen from the oracle check. Outputs are Git-ignored under `outputs/frequency-sweep/` (full execution) and `outputs/frequency-sweep-replan/` (replanning).

**Next:** A gripper-timing measure (predicted against expert close time). A second training seed. A variant that encodes the gripper outside the DCT, to test whether the step command causes FAST's grasp failures. The obstacle task was not run, because its full 1 s execution would hit the same floor; if it is run, use `--execute-seconds 0.5`.

## 28 Nov 2026 — Tracing tasks: pilots

**Question:** Pick-and-place success hinged on a binary gripper and on single events, which hid any effect of the tokenizer. On the [tracing tasks](../../experiments/docs/frequency-sweep/frequency-sweep.md#tracing-tasks), where success depends on the shape of every chunk, does naive binning lose to FAST as control frequency rises?

**Pass criterion, fixed before running:** at 100 Hz, constrained FAST's mean tracking error is at most naive's divided by 1.5.

**Setup:** Seed 1, data seed 0, the default model, 5,000 steps with learning-curve checkpoints at 1,000–4,000 steps, 100 evaluation states. Each codec reproduces the expert's plans with at most 0.7 mm tracking error and no failures (oracle check in the guide). One SSP Cloud T4, shared by three jobs.

| Task | Hz | naive | DCT-only | FAST constrained | FAST lenient |
| --- | ---: | --- | --- | --- | --- |
| `trace-obstacle` | 50 | 8% / 8.99 mm | – | 83% / 4.04 mm | 83% / 3.96 mm |
| `trace-obstacle` | 100 | 0% / 16.89 mm | – | 76% / 4.36 mm | 76% / 4.36 mm |
| `trace-gates` | 50 | 12% / 7.88 mm | 63% / 4.09 mm | 84% / 3.59 mm | – |
| `trace-gates` | 100 | 0% / 14.49 mm | 50% / 5.00 mm | 83% / 3.95 mm | – |

Each cell is success rate / mean tracking error.

**Result:** Both pilots passed: at 100 Hz, FAST's tracking error was 3.9× lower than naive's on `trace-obstacle` and 3.7× lower on `trace-gates`. FAST used 14–17 tokens per chunk against naive's 100–200, and trained in about half the wall-clock time. Lenient and constrained FAST tracked equally well, even though lenient produced 22–33% wrong-length plans; both share the same trained model. These are single-seed, short-training checks; the sweep below replaces them.

## 28 Nov 2026 — Gates task: full sweep, seeds 1–3

**Question:** Does the pilot result hold with full training and three seeds, across 10–100 Hz, and how much of FAST's advantage comes from the DCT alone?

**Setup:** `trace-gates` (two gates of paired pillars at the curve's sharpest turns, a 14 mm passage), training seeds 1–3, data seed 0, the default model and 15,000 steps, scale 40, 100 evaluation states per run, 48 runs. Four variants: naive, DCT-only, FAST with constrained decoding and FAST with lenient decoding. All variants use the same demos (1,884 kept, 118,720 training chunks), batch size, learning rate and number of steps; at 100 Hz naive and DCT-only process about 9× more tokens per step than FAST (12,864 against 1,442). One SSP Cloud T4, shared by four jobs. One DCT-only job ran out of GPU memory at seed 2, 100 Hz; its five missing runs were rerun with the GPU free.

| Hz | naive | DCT-only | FAST constrained | FAST lenient | naive ÷ FAST tracking error, per seed |
| ---: | --- | --- | --- | --- | --- |
| 10 | 84% / 2.91 mm | 99% / 1.76 mm | 99% / 2.49 mm | 99% / 2.49 mm | 1.13–1.20 |
| 25 | 84% / 2.69 mm | 94% / 1.74 mm | 98% / 1.88 mm | 98% / 1.88 mm | 1.38–1.45 |
| 50 | 50% / 4.99 mm | 89% / 2.27 mm | 99% / 1.94 mm | 99% / 1.94 mm | 2.47–2.68 |
| 100 | 3% / 9.82 mm | 87% / 2.37 mm | 98% / 1.99 mm | 98% / 2.01 mm | 4.53–5.27 |

Each cell is mean success rate / mean tracking error over three seeds. Tracking errors differ by at most 0.6 mm between seeds. Collision rates at 100 Hz: naive 70%, DCT-only 3%, FAST 1%. FAST used 8.4, 10.8, 13.0 and 15.3 tokens per chunk, against 20, 50, 100 and 200 for naive and DCT-only.

**Result:** The pre-registered criterion holds on every seed, and the gap grows with frequency: naive's tracking error is 1.2× FAST's at 10 Hz and 4.5–5.3× at 100 Hz. Naive's success falls from 84% to 3%, while FAST stays at 98–99% and 1.9–2.5 mm at every frequency. More training does not close the gap: at 100 Hz naive's error was 13.2, 10.8 and 9.8 mm at 4,000, 8,000 and 15,000 steps. FAST reached 3.2 mm after 11.5M training tokens, while naive was at 9.8 mm after 193M. Naive's plans were about 4× worse than FAST's on held-out demo states (offline NMSE 0.019 against 0.0047) but about 100× worse in its own rollouts (0.021 against 0.0002), so its errors compound once it drifts off the demonstrated states. In the training data, 43% of naive tokens repeat the previous timestep's token at 100 Hz.

Most of the gain over naive comes from the DCT. DCT-only, which keeps one token per coefficient, is the most accurate codec at 10–25 Hz (1.76 mm against FAST's 2.49 mm at 10 Hz). Its success falls from 99% to 87% as chunks grow from 20 to 200 tokens, while FAST's does not; at 100 Hz FAST's tracking error is 1.14–1.27× lower. BPE thus adds stability at long sequence lengths and 10–13× shorter sequences. At 100 Hz, FAST trained 3.6× faster (about 21 against 41–50 minutes per run) and planned about 25× faster per replan (0.8 s against 20 s, 100 episodes); these timings come from a shared GPU. With full training, lenient FAST produced at most 4.5% wrong-length plans, and it matched constrained FAST within 0.05 mm.

In the 8 traced episodes per run, FAST failed 4 of 96, all on the same evaluation curve, where the path turns tightly next to two overlapping pillars; it grazed a pillar while staying within the tube. Naive failed 36 of 96 and DCT-only 12 of 96. Naive's failing paths are jagged, with overshoots and square corners; DCT-only's are smooth except for an occasional chunk that cuts straight across a bend.

**Limits:** One toy task with state observations and a scripted expert. Hyperparameters are shared and were not tuned per codec; equal steps give naive and DCT-only more compute than FAST, not less. FAST's scale and full-range normalization were chosen from the oracle check, before training. Timings come from a GPU shared by four jobs. The traced-episode counts cover 8 of 100 episodes per run, and learning-curve checkpoints use 32 episodes; one FAST checkpoint (seed 1, 4,000 steps, 100 Hz) averaged 30.5 mm because of a few runaway episodes, and recovered by 8,000 steps. The explanation for FAST's lower accuracy than DCT-only at 10 Hz (fewer, denser tokens) was not tested. Outputs are Git-ignored under `outputs/gates-sweep/` on the SSP Cloud service.

**Next:** Longer sequences (200–400 Hz, or 2–4 s chunks), to test whether DCT-only keeps degrading while FAST stays flat, which would isolate what BPE adds.

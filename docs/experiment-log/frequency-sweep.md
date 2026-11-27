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

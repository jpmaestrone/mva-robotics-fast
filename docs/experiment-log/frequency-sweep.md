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

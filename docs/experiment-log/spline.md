# Spline prediction experiment log

Setup, protocol and commands are in the [spline guide](../../experiments/docs/spline/spline.md). Unlike the ALOHA, LIBERO and SmolVLA codec studies, these runs **train** a small autoregressive model on each tokenization, testing the paper's prediction claim (Sections III–IV, Fig. 3) rather than reconstruction alone. Outputs are Git-ignored under `outputs/spline*/`; a copy of every output, including the figures, is on the [`results/spline-grid`](https://github.com/jpmaestrone/mva-robotics-fast/tree/results/spline-grid/outputs) branch.

## Summary

A 0.9M-parameter transformer predicts a 1-D cubic spline from its four control points, sampled at T = 25–800 steps, with three tokenizers: 256 bins per step, DCT coefficients without BPE, and FAST (DCT + BPE). Median test MSE (lower is better):

| T | Tokens: bins / DCT / FAST | Same steps (10,000): bins / DCT / FAST | Same compute and updates: bins / DCT / FAST | Time per chunk: bins / FAST |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 25 / 25 / 6 | **5.5e-5** / 5.9e-4 / 6.8e-4 | **5.8e-5** / 6.0e-4 / 6.8e-4 | 16 / 5 ms |
| 200 | 200 / 200 / 8 | **1.5e-4** / 1.7e-4 / 1.8e-4 | 4.4e-3 / 3.8e-4 / **1.8e-4** | 128 / 7 ms |
| 400 | 400 / 400 / 10 | 2.5e-4 / **1.1e-4** / 1.3e-4 | 3.4e-2 / 1.2e-3 / **1.3e-4** | 259 / 8 ms |
| 800 | 800 / 800 / 13 | 3.3e-4 / **9.6e-5** / 1.0e-4 | 9.8e-2 / 3.2e-2 / **1.0e-4** | 534 / 10 ms |

1. **The paper's Fig. 3 trend holds:** at equal steps, per-step bins get worse as T rises and the DCT tokenizers get better; they cross between T = 200 and 400.
2. **BPE buys efficiency, not accuracy.** At equal steps FAST is within 15% of DCT without BPE, with 4–60× fewer tokens.
3. **At equal compute, only FAST learns at T ≥ 200.** With FAST's budget, bins and DCT-only need 16–44× more compute to match it. Giving them as many updates (smaller batch) helps, but they stay 2–950× worse, and the gap grows with T.
4. **FAST is 55× faster per chunk at T = 800**, and 60× faster to train.
5. **FAST's weakness is a failure tail:** 0.2–4% of chunks decode to the wrong length or, rarely, to a huge spike (a gap in the official decoder). Repairing the output at decode time removes most of it.

Key figures: [equal steps](https://github.com/jpmaestrone/mva-robotics-fast/blob/results/spline-grid/outputs/spline/prediction_mse.png) · [error vs compute](https://github.com/jpmaestrone/mva-robotics-fast/blob/results/spline-grid/outputs/spline-compute/error_vs_compute.png) · [examples at equal compute and updates](https://github.com/jpmaestrone/mva-robotics-fast/blob/results/spline-grid/outputs/spline-compute/examples_equal_updates.png) · [inference speed](https://github.com/jpmaestrone/mva-robotics-fast/blob/results/spline-grid/outputs/spline-latency/inference_speed.png). Limits: one synthetic 1-D task, one small model, no per-tokenizer tuning, one seed at T = 400 and 800 for the 10,000-step baselines. The dated entries below give the details.

## 27 Nov 2026 — 2,000-step pilot

**Question:** Does a small autoregressive transformer trained on 256-bin per-step tokens degrade as the sampling rate rises, while DCT-based tokens do not?

**Setup:** T = 25, 200 and 800; model seed 0; 2,000 steps at batch size 64 for every tokenizer; 1,000 test splines. FAST uses a 1,024-token BPE vocabulary fitted on the training splines, scale 10.

| T | Naive bins | DCT, no BPE | FAST | FAST, decodable only | FAST decode failures |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 1.07e-3 | 2.41e-3 | 2.02e-2 | 3.76e-3 | 5.8% |
| 200 | 1.39e-2 | 2.71e-3 | 7.29e-2 | 6.16e-3 | 19.5% |
| 800 | 3.55e-2 | 5.69e-3 | 1.10e-1 | 9.09e-3 | 32.7% |

Values are test MSE against the true spline. Naive-bin error grew 33× from T = 25 to 800, and 80% of its generated tokens at T = 800 repeated the previous token (76% in the ground-truth token sequences). Its example predictions hold a value and then lag the target in small steps. DCT without BPE stayed within about 2.4× across rates. FAST sequences are 6–13 tokens long; failed decodes return all zeros, as in the official processor, and dominate its mean error.

**Limitation found:** the diagnostics below show that all three tokenizers were undertrained at 2,000 steps, so these numbers are not used for conclusions. Outputs: `outputs/spline-pilot-2k/`.

## 27 Nov 2026 — Training-budget diagnostics

**Question:** Are FAST's decode failures caused by undertraining, and is the 2,000-step budget enough for the other tokenizers?

| Run | 2,000 steps | 10,000 steps | 20,000 steps | Codec-only MSE |
| --- | ---: | ---: | ---: | ---: |
| Naive, T = 25 | 1.07e-3 | 8.74e-5 | — | 1.2e-5 |
| DCT, no BPE, T = 25 | 2.41e-3 | 7.34e-4 | — | 5.5e-4 |
| FAST, T = 200 | 7.22e-2 (18.9% failed) | 5.69e-3 (1.2% failed) | 6.58e-3 (1.7% failed) | 1.3e-4 |

With 10,000 steps, FAST's error on decodable sequences at T = 200 was 5.1e-4 and its median 1.8e-4. Failures at 10,000 steps were 8 sequences with too few coefficients and 4 with too many; at 2,000 steps, 144 and 45. A byte-level failure occurred once in 1,000 at 20,000 steps.

**Why FAST can fail where the others cannot.** Bins and DCT-only always generate exactly T tokens. FAST tokens cover a variable number of coefficients, so the model must also get the total count exactly right; any error makes the whole chunk undecodable. A second, rarer route is specific to the official design: coefficients are shifted by the training minimum (−140 here; −354 in released FAST+) and stored as Unicode characters, so zero becomes `chr(140)`, a two-byte UTF-8 character, and a byte-level BPE token can contain half a character. In the official processor both failures silently return an all-zero chunk after printing an error.

**Decision:** use 10,000 steps for every tokenizer and rate. Because naive and DCT-only training at T = 800 takes 3–4 hours per run on the M5, the grid uses three seeds for T ≤ 200 and one for T = 400 and 800. Report FAST's mean together with its failure rate, median and decodable-only error. Outputs: `outputs/spline-diagnostics/`.

## 28 Nov 2026 — 10,000-step grid

**Setup:** as in the guide; 10,000 steps for every run; three model seeds for T = 25–200 and one for T = 400 and 800 (42 runs, about 12 hours on the M5). The same 1,000 test splines are used throughout. Because a few FAST chunks decode to zeros or to huge values (below), the mean is dominated by rare outliers; we report the **median** per-spline MSE for typical predictions and the share of **gross failures** (per-spline MSE > 0.05, a visibly wrong curve) for the tail. Values are averaged over seeds.

| T | Tokens (bins, DCT / FAST) | Median MSE: bins | DCT, no BPE | FAST | Gross failures: bins | DCT, no BPE | FAST | FAST decode failures |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 25 / 5.9 | **5.5e-5** | 5.9e-4 | 6.8e-4 | 0.0% | 0.0% | 0.2% | 0.2% |
| 50 | 50 / 5.7 | **1.0e-4** | 4.1e-4 | 4.3e-4 | 0.1% | 0.0% | 0.5% | 0.5% |
| 100 | 100 / 7.4 | **1.4e-4** | 2.5e-4 | 2.8e-4 | 0.0% | 0.0% | 0.6% | 0.6% |
| 200 | 200 / 8.2 | **1.5e-4** | 1.7e-4 | 1.8e-4 | 0.0% | 0.1% | 1.3% | 1.4% |
| 400 | 400 / 10.1 | 2.5e-4 | **1.1e-4** | 1.3e-4 | 0.2% | 0.6% | 2.4% | 2.5% |
| 800 | 800 / 13.4 | 3.3e-4 | **9.6e-5** | 1.0e-4 | 0.1% | 0.8% | 4.1% | 3.9% |

**Typical error (median).** Per-step binning gets worse as the rate rises (6× from T = 25 to 800), while both DCT tokenizers get better and track their codec-only floor, which itself falls with T because most coefficients are exactly zero. The curves cross between T = 200 and 400. The paper's qualitative trend (Fig. 3) therefore holds for typical predictions, though far less dramatically: with enough training, our naive model did not collapse to copying. Its generated repeat rate matched the ground-truth tokens (0.76 vs. 0.76 at T = 800), and its high-rate errors look like small staircases and overshoot at peaks rather than flat lines. The collapse seen in the 2,000-step pilot was partly undertraining. At low rates, binning wins because the DCT's rounding at scale 10 costs more than per-step bins (codec floors 5.5e-4 vs. 1.2e-5 at T = 25).

**FAST ≈ DCT without BPE on typical predictions,** with 6–60× fewer tokens: its median is within 15% of DCT-only at every rate. BPE did not make typical predictions more accurate here; its benefit is sequence length (and therefore training and inference cost).

**Tail failures grow with rate for FAST.** Gross failures rose from 0.2% to 4.1%, almost all of them decode failures: the predicted tokens expanded to the wrong number of coefficients (too few or too many, e.g. 17 and 19 of 1,000 at T = 800) or contained a partial UTF-8 character. Binning cannot fail to decode and had ≤ 0.2% gross failures. DCT-only also showed a small tail at high rates (0.8% at T = 800), consistent with one wrong low-frequency coefficient shifting the whole curve.

**A silent failure in the official decoding scheme.** When a predicted sequence contains a partial two-byte character but still decodes to the right number of characters, the Unicode replacement character U+FFFD is read as a coefficient: at T = 100, whose training minimum is −99, that is 65,533 − 99 = 65,434, or about 6,543 after dividing by the scale. The offset is the training minimum, so it differs with T. Nothing raises an error, and the decoded chunk has an enormous spike: per-spline MSE reached 8.6e5 (T = 100, seed 1) and 5.4e4 (T = 800). This happened in 3 of 42,000 test predictions but sets the mean (e.g. FAST mean MSE 2.9e2 at T = 100). Our FAST mirrors the official `decode`, which has no check for U+FFFD, so a FAST-trained policy could output such a chunk unless the caller validates it. 78 of the 1,024 BPE tokens at T = 100 decode to a partial character on their own.

**Limitations.** One synthetic 1-D task, one model size and one training budget; one seed at T = 400 and 800; no hyperparameter tuning per tokenizer. The paper does not specify its model or budget, so this is a qualitative replication of Fig. 3, not a reproduction. Only greedy decoding was tested. Repair and constrained decoding were tested afterwards on retrained models; see the next entry.

[Plot](../../outputs/spline/prediction_mse.png) · [Examples](../../outputs/spline/examples.png) · [Summary table](../../outputs/spline/summary.md) · run log `outputs/spline/grid.log` (all Git-ignored).

## 28 Nov 2026 — FAST decode policies

**Question:** How much of FAST's mean error comes from malformed outputs rather than poor predictions, and can decoding remove it?

This keeps the grid's equal-steps training (10,000 steps) and changes only decoding. It is separate from the compute-matched sweep, which changes the training budget and is recorded on its own.

**Setup:** after the grid finished, every FAST configuration was retrained with `--save-model` into `outputs/spline-decoding/`: T = 25–800 with seeds 0–2. Seeds 1 and 2 at T = 400 and 800 are new. Each saved model was scored on the same 1,000 test splines under three policies ([decoding.py](../../experiments/spline/decoding.py), [decode_eval.py](../../experiments/spline/decode_eval.py)):

- *Official:* an invalid sequence becomes all zeros, as in the released processor.
- *Repair:* the same greedy output. Drop broken bytes and characters outside the coefficient alphabet, then pad missing high-frequency coefficients with zero or truncate extra ones.
- *Constrained:* greedy decoding masked so the output must decode to exactly T coefficients from the alphabet. EOS is allowed only at T.

Checks: the mask admitted all 1,000 true test sequences at T = 25 and 200. Repair matched the official decode on every valid sequence. Every reloaded model reproduced the official MSE saved by its training run. MPS training is not bitwise deterministic, so these models are not identical to the grid's FAST runs. The retrains ran from 23:53 to 01:33, overlapping the compute-matched sweep on the same GPU. That inflates the sweep's wall-clock times for that period but not its step, position or FLOP counts.

| T | Official mean | Repair mean | Constrained mean | Median (all policies) | Invalid, official | Invalid, constrained | Naive mean (grid) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 1.2e-3 | 8.7e-4 | 8.8e-4 | 6.8e-4 | 0.1% | 0.0% | 7.9e-5 |
| 50 | 3.6e-3 | 6.2e-4 | 1.4e-3 | 4.3e-4 | 0.7% | 0.0% | 2.7e-4 |
| 100 | 5.7e+2 | 1.5e-3 | 9.5e-4 | 2.8e-4 | 0.5% | 0.0% | 2.2e-4 |
| 200 | 5.9e-3 | 1.1e-3 | 1.1e-3 | 1.8e-4 | 1.4% | 0.1% | 3.9e-4 |
| 400 | 7.7e-3 | 1.1e-3 | 8.6e-4 | 1.3e-4 | 2.0% | 0.2% | 1.3e-3 |
| 800 | 1.4e-2 | 1.0e-3 | 1.5e-3 | 1.0e-4 | 3.9% | 0.1% | 8.4e-4 |

Values are means over three seeds. The naive column is from the grid and has one seed at T = 400 and 800. Constrained decoding's remaining failures, 10 of 18,000 predictions, reached the model's position limit (twice the longest training sequence plus one) and were then repaired.

- **Malformed outputs explain most of FAST's mean error.** Repair lowered the mean 1.4–14× at every T except T = 100, where it removed the U+FFFD spike, and left the medians unchanged. At T = 400 and 800, repaired FAST had a mean close to naive's and a median 2–3× lower.
- **The U+FFFD failure recurred in the retrained T = 100 seed 1 model.** Two predictions decoded as valid with values near 1,850. Repair drops the replacement character and constrained decoding never produces it. The released FAST+ processor at revision `ec4d7aa` has the same gap: its `decode` converts characters with `ord` and checks only the shape.
- **Repair usually beat constrained decoding.** On the 106 predictions where the two differed, repair had lower error 94 times, with median MSE 7.1e-4 against 6.2e-3. One possible reason: zero padding only removes fine detail, while forcing a sequence to continue makes the model emit coefficients outside its training distribution. We have not tested this.

Exploratory: 18 models on a toy 1-D task, greedy decoding only. Outputs: `outputs/spline-decoding/` (Git-ignored); `queue.log` has every run. To reproduce one configuration, follow the `decode_eval.py` docstring. `experiments/spline/run_decoding_after_grid.sh <PID>` waits for that process to exit and then runs all of them.

## 28 Nov 2026 — Compute-matched runs

**Question:** the 10,000-step grid matched optimizer steps, so at T = 800 the bin and DCT-only models processed about 44× more sequence positions than FAST. Does FAST do better when every tokenizer gets the same training compute?

**Setup:** [compute_sweep.py](../../experiments/spline/compute_sweep.py) trains each tokenizer with `train.py --token-budget` at 0.1, 0.3 and 1 times the positions FAST uses in 10,000 steps (batch 64 × steps × (5 + mean tokens)), for T = 25, 200, 400 and 800, seeds 0–2. All else is as in the grid. FAST at 1× and the 10,000-step baselines are the grid runs; all three have one seed at T = 400 and 800. 96 new runs, all completed (T = 400 was added afterwards with `--timesteps 400`). [plot_compute.py](../../experiments/spline/plot_compute.py) writes `error_vs_compute.png`, `examples_equal_compute.png` (seed-0 predictions on four test splines at 1×) and `summary.md`. Wall-clock times are inflated where the sweep shared the GPU with the decode-policy retrains; positions and FLOPs are not.

Median test MSE, mean over seeds (gross failures, MSE > 0.05, in brackets):

| T | Budget | Bins steps | Bins | DCT-only | FAST steps | FAST |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 0.3× | 1,089 | 7.2e-4 (0.2%) | 2.7e-3 (2.7%) | 3,000 | 1.0e-3 (1.8%) |
| 25 | 1× | 3,630 | 1.5e-4 (0.0%) | 6.5e-4 (0.1%) | 10,000 | 6.8e-4 (0.2%) |
| 200 | 0.3× | 192 | 4.3e-1 (95%) | 2.9e-1 (97%) | 3,000 | 3.5e-4 (7.1%) |
| 200 | 1× | 642 | 1.2e-1 (74%) | 2.8e-1 (97%) | 10,000 | 1.8e-4 (1.3%) |
| 400 | 0.3× | 112 | 3.7e-1 (97%) | 2.9e-1 (97%) | 3,000 | 3.7e-4 (9.4%) |
| 400 | 1× | 374 | 3.4e-1 (92%) | 2.9e-1 (97%) | 10,000 | 1.3e-4 (2.4%) |
| 800 | 0.3× | 69 | 6.8e-1 (99%) | 2.9e-1 (97%) | 3,000 | 5.9e-4 (15%) |
| 800 | 1× | 228 | 4.5e-1 (96%) | 2.9e-1 (97%) | 10,000 | 1.0e-4 (4.1%) |

At 0.1× every tokenizer at T ≥ 200 fails (median ≥ 0.14).

- **At T ≥ 200, FAST wins by orders of magnitude at equal compute.** With FAST's budget, the bin and DCT-only models have not left the "predict roughly zero" regime (median ≈ 0.3, the variance of the targets). FAST at 0.3× already has a median 300–800× lower than the better baseline at 1×. The baselines reach FAST's median only with the grid's full 10,000 steps: about 16×, 27× and 44× more positions at T = 200, 400 and 800, or 19×, 40× and 87× more estimated FLOPs.
- **At T = 25 there is no advantage.** FAST compresses 25 coefficients to about 6 tokens, but bins still have the lowest error at every budget, and DCT-only matches FAST at 1×.
- **FAST keeps a failure tail.** At T = 800 and 1×, 4.1% of FAST's predictions are gross failures, against about 97% for the baselines at the same budget. The decode-policy entry above shows that repair removes most of this tail.

**Caveat:** at a fixed budget and batch size, a longer sequence means fewer optimizer steps, so the baselines get 228 updates at T = 800 against FAST's 10,000. That is how sequence length costs compute in practice, but this sweep does not separate "fewer tokens to learn" from "more updates for the same compute". The equal-updates control below tests this.

This supports the paper's efficiency argument (Sec. VI-D) on the toy task. It does not show that BPE improves accuracy when compute is unlimited. Exploratory: 1-D splines, a 0.9M-parameter model, greedy decoding. Outputs: `outputs/spline-compute/` (Git-ignored), with `sweep.log` and `sweep-T400.log`.

## 28 Nov 2026 — Equal-updates control

**Question:** at equal compute and batch size 64, the bin and DCT-only models got far fewer optimizer updates than FAST (228 against 10,000 at T = 800). Is FAST's advantage only a matter of update count?

**Setup:** `compute_sweep.py --equal-updates` trains bins and DCT-only at FAST's 10,000-step budget in positions, with the batch shrunk so they take about as many steps as FAST: batch 23, 4, 2 and 1 (10,100, 10,300, 12,000 and 14,600 steps) at T = 25, 200, 400 and 800, seeds 0–2. Learning rate and schedule are unchanged (3e-4, warmup + cosine). 24 runs, all completed; outputs in `outputs/spline-equal-updates/`. They appear as stars in `error_vs_compute.png`.

Median test MSE, mean over seeds (gross failures in brackets). FAST is the grid run at the same budget (one seed at T = 400 and 800):

| T | Batch | Bins, equal updates | DCT-only, equal updates | FAST | Bins / FAST | DCT-only / FAST |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 23 | 5.8e-5 (0.0%) | 6.0e-4 (0.1%) | 6.8e-4 (0.2%) | 0.09× | 0.9× |
| 200 | 4 | 4.4e-3 (1.0%) | 3.8e-4 (0.3%) | 1.8e-4 (1.3%) | 24× | 2.1× |
| 400 | 2 | 3.4e-2 (35%) | 1.2e-3 (4.2%) | 1.3e-4 (2.4%) | 250× | 9× |
| 800 | 1 | 9.8e-2 (75%) | 3.2e-2 (33%) | 1.0e-4 (4.1%) | 950× | 310× |

- **Update count explains a large part of the equal-compute gap, but not all of it.** More updates moved the baselines from about 0.3 (nothing learned) to 4e-4–1e-1. At T = 25 they match their 10,000-step batch-64 results, so there batch 23 costs nothing.
- **The remaining gap grows with T.** With the same compute and about the same number of updates, DCT-only is 2× worse than FAST at T = 200 and 310× worse at T = 800; bins are 24× and 950× worse. Each long-sequence update sees only one or two examples, so the gradient is much noisier than FAST's batch of 64.
- **DCT-only beats bins at every T ≥ 200 here**, as in the grid's high-rate results, so the DCT itself helps once the model sees enough updates.

**Caveat:** this control trades the update gap for a batch-size gap; the learning rate was not retuned for batch 1–4, which could favour or hurt the baselines. Neither control alone isolates sequence length, but both point the same way: at the same compute, the 800-token tokenizers cannot catch up with FAST's 13-token sequences.

## 28 Nov 2026 — Inference speed

**Setup:** [latency.py](../../experiments/spline/latency.py) times greedy generation of one chunk at batch size 1 with the KV cache on the M5 (MPS), median of 10 repeats after 2 warm-ups, with nothing else on the GPU. Each model generates as many tokens as the trained grid model did on average (T for bins and DCT-only; FAST's mean plus EOS). Latency does not depend on the weights, so freshly initialized models of the grid's size are timed. Training times are the grid's logged wall-clock times, averaged over seeds.

| T | Tokens: bins / DCT-only / FAST | Latency per chunk: bins / DCT-only / FAST | Training, 10,000 steps: bins / DCT-only / FAST |
| ---: | ---: | ---: | ---: |
| 25 | 25 / 25 / 7 | 16 / 17 / 5.3 ms | 2.9 / 2.7 / 2.3 min |
| 100 | 100 / 100 / 8 | 64 / 64 / 5.9 ms | 9.0 / 9.1 / 2.3 min |
| 200 | 200 / 200 / 9 | 128 / 128 / 6.5 ms | 23 / 22 / 2.6 min |
| 400 | 400 / 400 / 11 | 259 / 260 / 7.8 ms | 62 / 57 / 2.6 min |
| 800 | 800 / 800 / 14 | 534 / 535 / 9.7 ms | 188 / 190 / 3.1 min |

- **Latency grows linearly with the number of tokens.** Bins and DCT-only take about 0.67 ms per token; FAST's token count grows only from 7 to 14, so it stays under 10 ms. At T = 800 FAST is 55× faster per chunk.
- **Training time follows the same pattern**, with attention's quadratic cost on top: 60× at T = 800.
- For a robot, a 535 ms chunk cannot be replanned faster than about twice per second, whereas 10 ms fits a 50 Hz control loop. This is the practical side of the paper's efficiency argument.

Single machine, small model, batch 1; absolute times depend on hardware. Outputs: `outputs/spline-latency/` (Git-ignored).

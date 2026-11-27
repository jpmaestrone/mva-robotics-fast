# Spline prediction experiment log

Setup, protocol and commands are in the [spline guide](../../experiments/docs/spline/spline.md). Unlike the ALOHA, LIBERO and SmolVLA codec studies, these runs **train** a small autoregressive model on each tokenization, testing the paper's prediction claim (Sections III–IV, Fig. 3) rather than reconstruction alone. Outputs are Git-ignored under `outputs/spline*/`.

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

**A silent failure in the official decoding scheme.** When a predicted sequence contains a partial two-byte character but still decodes to the right number of characters, the Unicode replacement character U+FFFD is read as a coefficient: 65,533 − 140 = 65,393, i.e. about 6,539 after dividing by the scale. Nothing raises an error, and the decoded chunk has an enormous spike: per-spline MSE reached 8.6e5 (T = 100, seed 1) and 5.4e4 (T = 800). This happened in 3 of 42,000 test predictions but sets the mean (e.g. FAST mean MSE 2.9e2 at T = 100). Our FAST mirrors the official `decode`, which has no check for U+FFFD, so a FAST-trained policy could output such a chunk unless the caller validates it. 78 of the 1,024 BPE tokens at T = 100 decode to a partial character on their own.

**Limitations.** One synthetic 1-D task, one model size and one training budget; one seed at T = 400 and 800; no hyperparameter tuning per tokenizer. The paper does not specify its model or budget, so this is a qualitative replication of Fig. 3, not a reproduction. Only greedy decoding was tested; constrained decoding that rules out invalid sequences was not.

[Plot](../../outputs/spline/prediction_mse.png) · [Examples](../../outputs/spline/examples.png) · [Summary table](../../outputs/spline/summary.md) · run log `outputs/spline/grid.log` (all Git-ignored).

# FAST poster session preparation

3 December 2026 · [Poster](../poster/poster.pdf) · [Experiment overview](../experiments/docs/overview.md) · [Paper, arXiv v1](https://arxiv.org/html/2501.09747v1)

## The story in one minute

A vision-language-action policy must turn observations and instructions into continuous robot actions. An autoregressive policy instead predicts discrete tokens, so the action representation shapes what it has to learn. At high control rates, one token per action dimension and time step gives long sequences with many similar neighbors. The FAST paper proposes transforming a whole action chunk into frequencies, quantizing the coefficients, and using BPE to compress their recurring patterns. The goal is to make autoregressive action learning more effective, while retaining the details needed for control.

We explored that idea at several levels. In synthetic splines and a closed-loop gates task, frequency-space representations helped at high sampling rates; the DCT-only ablation shows that the transform itself matters. On simulated ALOHA demonstrations and SmolVLA predictions, we measured compression and reconstruction, not task success. Finally, we inserted codecs after a fixed LIBERO policy and observed their effects in matched rollouts. The limitations and the hard pick-and-place counterexample show why compression, prediction accuracy, and control success must be evaluated separately.

## A 15–20 minute visit

Aim for a 5–7 minute walkthrough and leave the rest for discussion; adapt if the examiner interrupts. Both presenters should be able to explain every section.

1. **Problem and pipeline (1–2 min):** action chunks, high-rate redundancy, DCT → quantization → BPE → autoregressive prediction → inverse decoding. Distinguish lossy quantization from lossless BPE on quantized coefficients.
2. **Learning and control (2–3 min):** explain spline controls, the 100 Hz gates comparison and DCT-only ablation. Mention that hard pick-and-place favored bins, with grasp timing a hypothesis.
3. **Robot actions and execution (2 min):** describe held-out ALOHA reconstruction, SO100 prediction reconstruction and the fixed-policy LIBERO intervention. Show one matched LIBERO case if useful.
4. **Discussion:** why rate-distortion, critical events, closed-loop feedback, token budgets and baselines matter; outline a follow-up that tests a specific mechanism.

## Numbers and what they mean

| Study | Result to remember | Scope and qualification |
| --- | --- | --- |
| Gates at 100 Hz | Bins: 9.82 mm, 3%, 200 tokens; DCT-only: 2.37 mm, 87%, 200 tokens; FAST: 1.99 mm, 98%, 15.3 tokens. | Mean across three training seeds and 100 fixed evaluation states per run. Simplified state-based simulation, same updates and shared hyperparameters. FAST uses constrained decoding. |
| Splines | At 800 samples, equal-update median MSE is 3.3e-4 for bins, 9.6e-5 DCT-only, 1.0e-4 FAST; FAST uses 13.4 vs 800 tokens. | One seed at 400 and 800 in this grid. At matched token positions, the poster example gives baselines 228 updates versus 10,000 for FAST. FAST decoding failed on 3.9% of 800-sample predictions. |
| Hard pick-and-place | At 100 Hz with replanning, bins succeeded 10% and FAST 1%. | One seed; low success overall. Gripper timing is a hypothesis from a small trace sample, not a demonstrated cause. |
| ALOHA insertion | FAST+: 37.22 tokens, normalized MSE 0.000393; stride-25 bins: 42, 0.004942; full-rate bins: 700, 0.000316. | 50 chunks from five held-out episodes; offline reconstruction. Different vocabularies and unequal budgets. FAST+ pretraining overlap is unknown. |
| SO100 | Fine-tuned SmolVLA prediction reconstruction: FAST+ MSE 0.003047 vs 0.004074 for bins; estimated 283.1 vs 288 bits/chunk. | 30 chunks from ten held-out episodes, one fine-tuning seed. Bounds were explored on the same predictions; offline reconstruction does not establish robot success. |
| LIBERO | Bounded original 7/8; FAST+ 8/8; full-rate bins 8/8. | Two tasks, eight matched settings, one fixed PulseVLA checkpoint; no FAST-only or bins-only successes. Too little evidence for a success improvement. On 97 identical bounded chunks FAST+ used 35.81 vs 70 tokens, but MSE was 1.215e-5 vs 4.882e-6 for bins. |

## Questions to practice

**What exactly is FAST?** Normalize externally, take a temporal DCT for each action dimension, multiply by a scale and round, order coefficients by frequency with dimensions interleaved, and compress the resulting sequence with BPE. Decode in reverse, supplying the intended horizon and dimension. A model trained with FAST predicts these tokens autoregressively; FAST itself is a tokenizer, not a complete policy.

**Why a DCT?** Smooth action chunks tend to concentrate energy in a few low frequencies; many high-frequency coefficients then round to zero. A DCT is invertible before quantization and gives a compact, coarse-to-fine representation. It is an inductive bias, not a guarantee: discontinuous gripper commands and contacts can require important high-frequency detail.

**What is lossy?** Rounding DCT coefficients, plus any external clipping, changes the signal. BPE is lossless with respect to the rounded coefficient stream. A learned model can also predict incorrect or malformed token sequences, which is a separate error source from codec reconstruction.

**What does the scale do?** Higher scale generally preserves more coefficient precision but generates more varied coefficients and often more tokens. Compare a rate–distortion curve, not a single setting. Normalize consistently and fit bounds on training data to avoid leakage.

**FAST versus FAST+?** FAST describes the method, with a BPE vocabulary fitted for a dataset in the paper and our learning experiments. FAST+ is the released cross-robot vocabulary used as-is in our ALOHA, SO100 and LIBERO codec comparisons. Its pretraining may include related data; don't claim ALOHA is a previously unseen embodiment or that overlap is ruled out.

**What makes a comparison fair?** State the target, clipping and normalization, chunk horizon, token vocabulary, distortion, held-out split and training or inference budget. Equal tokens, equal bits, equal optimizer updates, equal processed token positions and equal wall-clock time answer different questions. Our matched-position spline figure uses many fewer updates for the longer sequences; a smaller-batch control partly addresses that but adds batch-size and learning-rate confounds.

**Are fewer tokens automatically fewer bits or faster control?** No. A 2,048-entry vocabulary needs 11 fixed-width bits per token versus 8 for 256 entries; practical storage also has overhead. Runtime depends on model, implementation, hardware, parallelism and the entire control loop. The paper's measured autoregressive inference is slower than its diffusion comparator even though training can be faster; don't transfer toy-model latency to a real robot.

**Why might DCT-only perform well without BPE?** The transformed prediction problem changes even if the sequence remains long. In gates, DCT-only accounts for most of the tracking gain at 100 Hz; adding BPE makes the sequence far shorter and improves the reported success from 87% to 98%. These results do not isolate every mechanism or prove universal gains.

**Why might low MSE not imply success?** MSE averages over time and dimensions. A brief gripper transition, collision or contact error can determine the task, while feedback can correct other errors. Our hard pick-and-place comparison is a concrete boundary case. Measure gripper timing, peak errors, contact and closed-loop success, not only mean reconstruction error.

**Why does LIBERO not reproduce the paper's policy training?** We keep PulseVLA fixed and round-trip its predictions through a codec after prediction, then execute ten actions before replanning. The paper trains autoregressive policies on FAST tokens. Our test probes execution sensitivity to reconstruction, not FAST's effect on learning. Matched initial conditions do not force later observations and predicted actions to remain identical.

**What about invalid outputs?** A generated BPE sequence may decode to the wrong number of coefficients, or in a rare observed case to a huge coefficient without a shape error. Validate alphabet, shape, magnitude and action limits; compare constrained decoding and repair. Report failure rates as well as median error. Our toy spline results are not a measured real-robot safety rate.

**What is the next experiment?** Test the hard-task timing hypothesis: keep matched data, architecture and training budget; encode continuous arm actions with FAST but use a separate event-aware gripper representation, compare against FAST and bins across multiple training seeds, and measure close-time error and grasp success. Tune fairly and include codec-only oracle checks. More broadly, evaluate multiple tasks and policies, real closed-loop timing, and robustness to out-of-range actions.

## Review checklist

- Paper: Sections III–V and Fig. 3 for action chunks, the high-rate argument and FAST; Table I and Sections VI-B–D for token counts, policy results and ablations; VI-E–F for inference/training trade-offs; Appendix B/Fig. 12 for rate–distortion. Ask what each plot measures and which baseline and budget it uses.
- Poster: explain both spline figures separately, all three gates rows, the hard-task exception, the origin of the paper versus ALOHA columns, and why LIBERO and SO100 are different kinds of evidence.
- Logs: [gates](experiment-log/frequency-sweep.md), [splines](experiment-log/spline.md), [ALOHA](experiment-log/aloha.md), [LIBERO](experiment-log/libero.md), [SmolVLA](experiment-log/smolvla.md). Check the displayed example against the corresponding run before the session.
- Rehearse once together with interruptions, then each presenter gives the one-minute story alone. Practice explaining DCT and rate–distortion without equations, and interpreting a graph under questioning.
- Scan the printed QR on a phone outside the owner's account; verify access and playback. Have the key GIFs and figures downloaded on a laptop as an offline backup. Label examples by task, codec, outcome and what they do—and do not—show.

## Materials for the poster QR folder

The printed gates QR points to [this Drive folder](https://drive.google.com/drive/folders/1yl5Rir3cpcvFZR75wtDBjbCsWiHP6tHe?usp=sharing). Keep the existing gates and spline material. Add a short visitor-facing index and the following selected items rather than a large collection of unlabeled runs:

1. **LIBERO matched Spatial example:** the three GIFs under `outputs/libero-codec-rollouts/eval/libero_spatial/task-00/`, in `baseline/state-03-seed-3/rollout.gif`, `fast-scale-80/state-03-seed-3/rollout.gif`, and `bins/state-03-seed-3/rollout.gif`. Original reaches the 280-action cap; FAST+ succeeds at 172 and bins at 77. The fixed policy replans every ten actions; all use shared clipping. One setting is illustrative, not a success-rate comparison.
2. **ALOHA insertion reconstruction:** `poster/assets/aloha-right-gripper.svg` and `poster/assets/aloha-rate-distortion.svg`. Label these as offline demonstrations and codec reconstructions; no ALOHA policy was evaluated in this comparison.
3. **SO100 reconstruction:** `poster/assets/so100-paired-episodes.svg`, with the 283 vs 288 estimated bits and 25% MSE reduction. These are reconstructions of the fine-tuned policy's predicted actions, not a robot rollout.
4. **Optional technical backup:** the poster PDF, a one-page results and caveats index, and the SO100 out-of-range comparison in the [log](experiment-log/smolvla.md#preserving-actions-outside-the-training-range). Avoid publishing an unlabeled dataset clip as if it were the result of a policy experiment.

The `outputs/` rollout GIFs are local, Git-ignored artifacts. Confirm they play and upload them to the Drive folder before inviting visitors to scan; a local file link will not work for them.

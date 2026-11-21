# Experiment log

Keep one short entry per run or change of setup: date, question, data and split, settings, result, and limitation. Link code and raw results rather than duplicating them. Record failed or inconclusive attempts too.

## 21 Nov 2026 — Paired LIBERO FAST+ action round trips

**Question:** What happens when a pretrained policy's actions are reconstructed with FAST+ before execution? On LIBERO-Object task 0, compare baseline and FAST+ using fixed initial states 0–4 and seed 1. PulseVLA predicts 50 actions; we encode the first 10 at FAST+ scale 10 and replan every 10. Actions use the nominal `[-1, 1]` control range as an identity scale, without clipping. This is a postprocessing experiment, not a FAST-trained policy.

| Initial state | Baseline | FAST+ | FAST+ executed-action MSE |
| --- | --- | --- | ---: |
| 0 | failure, 280 steps | success, 261 steps | 0.000446 |
| 1 | success, 145 steps | success, 145 steps | 0.000386 |
| 2 | success, 149 steps | success, 145 steps | 0.000383 |
| 3 | success, 145 steps | success, 142 steps | 0.000359 |
| 4 | success, 142 steps | success, 165 steps | 0.000380 |

For each pair, the first ten predicted actions matched exactly. FAST+ quantized coefficients were verified before decoding on every chunk. Per-run MSE compares the executed values with predictions from that same run; token counts include the full final chunk even if the episode ends early. Some predictions exceeded the nominal action range; the results record their count, and the simulator's controller applies its own limits. Subsequent policy observations and predictions can diverge across modes. Five states from one task and seed do not establish an effect on success, and this custom evaluation differs from the policy's published benchmark.

**Reproduce:** See the [policy guide](../experiments/docs/libero/libero-policy.md). The [notebook](../experiments/libero/libero.ipynb) displays each pair; GIFs, predictions, executed actions, and metrics are Git-ignored under `outputs/libero-paired/`.

## 21 Nov 2026 — LIBERO policy baseline

**Question:** Can our local policy adapter drive a LIBERO task? On LIBERO-Object task 0, PulseVLA-LIBERO used seed 1 and fixed initial states 0, 1, and 2. State 0 failed after 280 actions; states 1 and 2 succeeded after 145 and 149 actions. This is a three-episode integration check, not a reliable success rate or a FAST experiment.

**Input check:** On 20 synthetic observations, our two camera tensors matched the pinned LeRobot [image preprocessing](https://github.com/huggingface/lerobot/blob/d1b1c5c8cff5e1f637495e1667a1d6c7c5258f3b/src/lerobot/envs/utils.py) and [LIBERO processor](https://github.com/huggingface/lerobot/blob/d1b1c5c8cff5e1f637495e1667a1d6c7c5258f3b/src/lerobot/processor/env_processor.py) exactly; state tensors matched within absolute tolerance 1e-6 and relative tolerance 1e-5. This checks preprocessing on synthetic inputs, not full evaluation equivalence.

**Reproduce:** See the [policy guide](../experiments/docs/libero/libero-policy.md). Per-run GIFs, actions, and JSON are Git-ignored under `outputs/libero-policy/`; the [notebook](../experiments/libero/libero.ipynb) displays them. The community policy and macOS setup differ from the published reference evaluation.

## 21 Nov 2026 — DCT coefficients with and without BPE

**Question:** How much does BPE shorten quantized DCT sequences, and does it change reconstruction?

**Data:** [LeRobot simulated ALOHA cube transfer, human demonstrations](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human), revision `6a43d500f101255823a9d2b9dc244eeb01a2cd31`. Train: episodes 0–39 (320 nonoverlapping one-second chunks). Validation: episodes 40–44 (40 chunks). Test episodes 45–49 were not used here, although they were previously evaluated in the [codec report](../results/aloha-codec-report.md). This is not an untouched test set for future experiments.

**Setup:** Fit per-dimension 1st/99th percentiles on train; map to [-1, 1] and clip. Apply an orthonormal temporal DCT, multiply coefficients by 10, and round. Train a 1024-token BPE vocabulary only on training chunks, using the official processor at revision `ec4d7aa71691cac0b8bed6942be45684db2110f4`. Compare one token per quantized coefficient with the BPE sequence. MSE is against the original normalized values before clipping, so it includes clipping error. Code: [bpe_ablation.py](../experiments/aloha/bpe_ablation.py).

**Result:** 92.30% of validation coefficients were zero. BPE reduced 700 coefficients to 48.4 tokens per chunk on average. All 40 sequences decoded to exactly the original quantized coefficients; both representations therefore have identical reconstruction, with MSE 0.001246. BPE fitting took approximately 0.10 s on this machine, excluding imports and data loading.

| Validation episode | Mean BPE tokens | MSE | Values outside [-1, 1] |
| --- | ---: | ---: | ---: |
| 40 | 48.38 | 0.000783 | 126 |
| 41 | 46.25 | 0.000207 | 214 |
| 42 | 52.00 | 0.000163 | 40 |
| 43 | 49.00 | 0.000315 | 64 |
| 44 | 46.38 | 0.004762 | 397 |

This measures codec compression, not policy performance or inference speed. Token counts alone do not measure bits or model runtime. The sample has only five validation episodes; clipping is substantial and episode 44 dominates mean MSE. FAST+ was trained on a mixture containing ALOHA, but whether it included these exact demonstrations is unknown.

**Reproduce:** Follow the [BPE guide](../experiments/docs/aloha/aloha-bpe.md). The [local run JSON](../outputs/bpe-ablation-validation/results.json) is Git-ignored; it records chunk metrics, quantiles, data and source hashes, package versions, and settings.

**Next:** Compare the same protocol on an additional dataset. Choose a new evaluation set before making a final generalization claim.

## 21 Nov 2026 — Scale option check

To check that changing a setting refits BPE and runs end to end, repeated the validation experiment with scale 8 and the same 1024-token vocabulary. It produced 51.98 mean tokens and normalized MSE 0.001287; all 40 coefficient round trips passed. This is a single exploratory configuration, not a rate–distortion sweep. Output: `/tmp/fast-bpe-scale8-20261121.json` (temporary).

## 21 Nov 2026 — Validation rate–distortion and error analysis

**Setup:** Same train and validation episodes, normalization, and clipping as above. Fit a dataset-specific BPE vocabulary of 1024 tokens for each DCT scale (3, 5, 8, 10, 15, 20). Compare against 256-bin interpolation at strides 1, 2, 4, 8, 12, 16, 25, and 49, always including the last frame. This is an exploratory validation sweep, inspired by paper Figure 12; these configurations were chosen after earlier validation results were seen.

**Result:** At scale 10, FAST averaged 48.4 tokens and MSE 0.001246. Stride-25 binning used 42 tokens and MSE 0.007436; stride-16 used 70 tokens and MSE 0.003318. Token budgets and vocabularies differ. Full-rate binning achieved MSE 0.001108 at 700 tokens. Scale 8 produced more tokens than scale 10, despite more zeros; each scale has a separately learned vocabulary, so token count need not vary monotonically.

Clipping alone has validation MSE 0.001103. It is a reference, not a value to subtract from reconstruction error. Mean FAST gripper MAE at scale 10 is 0.00746 left and 0.00983 right. The worst chunk, selected after inspecting validation (episode 44, frame 250), has FAST MSE 0.01267 and clipping-reference MSE 0.01281; the plotted largest-error dimension lies outside the normalization range. This example does not establish how FAST handles abrupt gripper transitions in general.

[Rate–distortion plot](../outputs/aloha-analysis-validation-v2/rate_distortion.png) · [Histogram and per-episode errors](../outputs/aloha-analysis-validation-v2/validation_details.png) · [Worst chunk](../outputs/aloha-analysis-validation-v2/worst_chunk.png) · [Metrics and provenance](../outputs/aloha-analysis-validation-v2/results.json). Outputs are local and Git-ignored; follow the [sweep guide](../experiments/docs/aloha/aloha-rate-distortion.md) to regenerate them. Comparisons describe only five validation episodes and do not establish policy success or inference speed.

# Experiment log

Keep one short entry per run or change of setup: date, question, data and split, settings, result, and limitation. Link code and raw results rather than duplicating them. Record failed or inconclusive attempts too.

## 21 Nov 2026 — DCT coefficients with and without BPE

**Question:** How much does BPE shorten quantized DCT sequences, and does it change reconstruction?

**Data:** [LeRobot simulated ALOHA cube transfer, human demonstrations](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human), revision `6a43d500f101255823a9d2b9dc244eeb01a2cd31`. Train: episodes 0–39 (320 nonoverlapping one-second chunks). Validation: episodes 40–44 (40 chunks). Test episodes 45–49 were not used here, although they were previously evaluated in the [codec report](../results/aloha-codec-report.md). This is not an untouched test set for future experiments.

**Setup:** Fit per-dimension 1st/99th percentiles on train; map to [-1, 1] and clip. Apply an orthonormal temporal DCT, multiply coefficients by 10, and round. Train a 1024-token BPE vocabulary only on training chunks, using the official processor at revision `ec4d7aa71691cac0b8bed6942be45684db2110f4`. Compare one token per quantized coefficient with the BPE sequence. MSE is against the original normalized values before clipping, so it includes clipping error. Code: [bpe_ablation.py](../experiments/bpe_ablation.py).

**Result:** 92.30% of validation coefficients were zero. BPE reduced 700 coefficients to 48.4 tokens per chunk on average. All 40 sequences decoded to exactly the original quantized coefficients; both representations therefore have identical reconstruction, with MSE 0.001246. BPE fitting took approximately 0.10 s on this machine, excluding imports and data loading.

| Validation episode | Mean BPE tokens | MSE | Values outside [-1, 1] |
| --- | ---: | ---: | ---: |
| 40 | 48.38 | 0.000783 | 126 |
| 41 | 46.25 | 0.000207 | 214 |
| 42 | 52.00 | 0.000163 | 40 |
| 43 | 49.00 | 0.000315 | 64 |
| 44 | 46.38 | 0.004762 | 397 |

This measures codec compression, not policy performance or inference speed. Token counts alone do not measure bits or model runtime. The sample has only five validation episodes; clipping is substantial and episode 44 dominates mean MSE. FAST+ was trained on a mixture containing ALOHA, but whether it included these exact demonstrations is unknown.

**Reproduce:** Follow the [experiment guide](../experiments/README.md). The [local run JSON](../outputs/bpe-ablation-validation/results.json) is Git-ignored; it records chunk metrics, quantiles, data and source hashes, package versions, and settings.

**Next:** Plot per-episode token counts and gripper errors; then predefine a DCT-scale sweep on validation and assess abrupt transitions. Choose a new evaluation set before making a final generalization claim.

## 21 Nov 2026 — Scale option check

To check that changing a setting refits BPE and runs end to end, repeated the validation experiment with scale 8 and the same 1024-token vocabulary. It produced 51.98 mean tokens and normalized MSE 0.001287; all 40 coefficient round trips passed. This is a single exploratory configuration, not a rate–distortion sweep. Output: `/tmp/fast-bpe-scale8-20261121.json` (temporary).

# ALOHA experiment log

## 21 Nov 2026 — DCT coefficients with and without BPE

**Question:** How much does BPE shorten quantized DCT sequences, and does it change reconstruction?

**Data:** [LeRobot simulated ALOHA cube transfer, human demonstrations](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human), revision `6a43d500f101255823a9d2b9dc244eeb01a2cd31`. Train: episodes 0–39 (320 nonoverlapping one-second chunks). Validation: episodes 40–44 (40 chunks). Test episodes 45–49 were not used here, although they were previously evaluated in the [codec report](../../results/aloha-codec-report.md). This is not an untouched test set for future experiments.

**Setup:** Fit per-dimension 1st/99th percentiles on train; map to [-1, 1] and clip. Apply an orthonormal temporal DCT, multiply coefficients by 10, and round. Train a 1024-token BPE vocabulary only on training chunks, using the official processor at revision `ec4d7aa71691cac0b8bed6942be45684db2110f4`. Compare one token per quantized coefficient with the BPE sequence. MSE is against the original normalized values before clipping, so it includes clipping error. Code: [bpe_ablation.py](../../experiments/aloha/bpe_ablation.py).

**Result:** 92.30% of validation coefficients were zero. BPE reduced 700 coefficients to 48.4 tokens per chunk on average. All 40 sequences decoded to exactly the original quantized coefficients; both representations therefore have identical reconstruction, with MSE 0.001246. BPE fitting took approximately 0.10 s on this machine, excluding imports and data loading.

| Validation episode | Mean BPE tokens | MSE | Values outside [-1, 1] |
| --- | ---: | ---: | ---: |
| 40 | 48.38 | 0.000783 | 126 |
| 41 | 46.25 | 0.000207 | 214 |
| 42 | 52.00 | 0.000163 | 40 |
| 43 | 49.00 | 0.000315 | 64 |
| 44 | 46.38 | 0.004762 | 397 |

This measures codec compression, not policy performance or inference speed. Token counts alone do not measure bits or model runtime. The sample has only five validation episodes; clipping is substantial and episode 44 dominates mean MSE. FAST+ was trained on a mixture containing ALOHA, but whether it included these exact demonstrations is unknown.

**Reproduce:** Follow the [BPE guide](../../experiments/docs/aloha/aloha-bpe.md). The [local run JSON](../../outputs/bpe-ablation-validation/results.json) is Git-ignored; it records chunk metrics, quantiles, data and source hashes, package versions, and settings.

**Next:** Compare the same protocol on an additional dataset. Choose a new evaluation set before making a final generalization claim.

## 21 Nov 2026 — Scale option check

To check that changing a setting refits BPE and runs end to end, repeated the validation experiment with scale 8 and the same 1024-token vocabulary. It produced 51.98 mean tokens and normalized MSE 0.001287; all 40 coefficient round trips passed. This is a single exploratory configuration, not a rate–distortion sweep. Output: `/tmp/fast-bpe-scale8-20261121.json` (temporary).

## 21 Nov 2026 — Validation rate–distortion and error analysis

**Setup:** Same train and validation episodes, normalization, and clipping as above. Fit a dataset-specific BPE vocabulary of 1024 tokens for each DCT scale (3, 5, 8, 10, 15, 20). Compare against 256-bin interpolation at strides 1, 2, 4, 8, 12, 16, 25, and 49, always including the last frame. This is an exploratory validation sweep, inspired by paper Figure 12; these configurations were chosen after earlier validation results were seen.

**Result:** At scale 10, FAST averaged 48.4 tokens and MSE 0.001246. Stride-25 binning used 42 tokens and MSE 0.007436; stride-16 used 70 tokens and MSE 0.003318. Token budgets and vocabularies differ. Full-rate binning achieved MSE 0.001108 at 700 tokens. Scale 8 produced more tokens than scale 10, despite more zeros; each scale has a separately learned vocabulary, so token count need not vary monotonically.

Clipping alone has validation MSE 0.001103. It is a reference, not a value to subtract from reconstruction error. Mean FAST gripper MAE at scale 10 is 0.00746 left and 0.00983 right. The worst chunk, selected after inspecting validation (episode 44, frame 250), has FAST MSE 0.01267 and clipping-reference MSE 0.01281; the plotted largest-error dimension lies outside the normalization range. This example does not establish how FAST handles abrupt gripper transitions in general.

[Rate–distortion plot](../../outputs/aloha-analysis-validation-v2/rate_distortion.png) · [Histogram and per-episode errors](../../outputs/aloha-analysis-validation-v2/validation_details.png) · [Worst chunk](../../outputs/aloha-analysis-validation-v2/worst_chunk.png) · [Metrics and provenance](../../outputs/aloha-analysis-validation-v2/results.json). Outputs are local and Git-ignored; follow the [sweep guide](../../experiments/docs/aloha/aloha-rate-distortion.md) to regenerate them. Comparisons describe only five validation episodes and do not establish policy success or inference speed.

## 24 Nov 2026 — Simulated insertion validation

**Data.** LeRobot human demonstrations at pinned revisions [insertion `cc571a3c661df81b566dbfde3d5c1e85fcdf7884`](https://huggingface.co/datasets/lerobot/aloha_sim_insertion_human/tree/cc571a3c661df81b566dbfde3d5c1e85fcdf7884) and [cube transfer `6a43d500f101255823a9d2b9dc244eeb01a2cd31`](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/tree/6a43d500f101255823a9d2b9dc244eeb01a2cd31). Insertion has 50 episodes of 500 frames across four action shards, with contiguous global indices 0–24,999 and episode boundaries at shard edges. Cube transfer has 50 episodes of 400 frames across three shards. Both store 14 float32 action values per frame at 50 Hz. Motor metadata places the left and right grippers at zero-based indices 6 and 13. Frame indices start at 0 per episode, timestamps follow the 50 Hz cadence, and terminal flags mark the final frame.

**Protocol.** Before measuring codec performance, fixed episodes 0–39 for training, 40–44 for validation, and 45–49 for test on each task. Fitted per-dimension 1st/99th percentiles separately on each training split. The CPU run used nonoverlapping 50-frame chunks starting at frame 0 of each validation episode, giving 50 insertion chunks and 40 cube chunks. The insertion test shard was checked using boundary columns only. Used the released 2,048-token FAST+ vocabulary at scale 10 with processor revision `ec4d7aa71691cac0b8bed6942be45684db2110f4` and fitted no new vocabulary. The 256-bin baselines sample at strides 1, 2, 4, 8, and 12, include the last frame, and interpolate between samples. Both codecs receive inputs clipped to [-1, 1]. Reconstruction errors use the original pre-clipping normalized values.

| Codec | Mean tokens, insertion / cube | Normalized MSE, insertion / cube | Left gripper MAE, insertion / cube | Right gripper MAE, insertion / cube |
| --- | ---: | ---: | ---: | ---: |
| FAST+ | 40.38 / 47.50 | 0.001208 / 0.001246 | 0.00599 / 0.00746 | 0.00719 / 0.00983 |
| Bins, stride 1 | 700 / 700 | 0.001131 / 0.001108 | 0.00148 / 0.00280 | 0.00180 / 0.00318 |
| Bins, stride 2 | 364 / 364 | 0.001133 / 0.001131 | 0.00181 / 0.00333 | 0.00210 / 0.00388 |
| Bins, stride 4 | 196 / 196 | 0.001149 / 0.001169 | 0.00297 / 0.00474 | 0.00298 / 0.00601 |
| Bins, stride 8 | 112 / 112 | 0.001305 / 0.001493 | 0.00725 / 0.01116 | 0.00738 / 0.01413 |
| Bins, stride 12 | 84 / 84 | 0.001713 / 0.002181 | 0.01336 / 0.01568 | 0.01223 / 0.02982 |

Clipping affected 3.23% of insertion values (1,131 of 35,000) and 3.00% of cube values (841 of 28,000). Clipping-only MSE was 0.001126 and 0.001103, respectively. Insertion episode 43 accounted for 90.0% of the insertion clipping-only squared error, and cube-transfer episode 44 accounted for 83.7% of the cube-transfer total. Left/right gripper clipping fractions were 0.16%/0.00% for insertion and 3.55%/6.50% for cube transfer.

FAST+ passed the coefficient round-trip check for every chunk. The default cube-transfer smoke check passed on the first chunk of each validation episode, and the full cube validation reproduced all previously saved per-chunk metrics exactly.

Each validation sample covers five episodes. Separate training quantiles make the normalized errors relative to each task's action ranges. Stride 12 was the closest tested bin baseline by mean tokens for both tasks, with an unequal token budget and a different vocabulary size. Token counts alone do not measure bit rate or runtime. FAST+ may have seen ALOHA data during pretraining, and overlap with these demonstrations is unknown. This comparison measures offline compression and reconstruction. The insertion test split is reserved for later work, and policy success was outside the experiment.

**Reproduce.** Use the download and run commands in the [codec guide](../../experiments/docs/aloha/aloha-codecs.md#simulated-insertion-validation). Local outputs are Git-ignored. [Insertion validation](../../outputs/aloha-insertion-comparison-2026-11-24/insertion/validation.json) · [Cube validation](../../outputs/aloha-insertion-comparison-2026-11-24/cube-transfer/validation.json) · [Cube smoke](../../outputs/aloha-insertion-comparison-2026-11-24/cube-smoke/validation.json).

## 25 Nov 2026 — Closer token-budget validation

Added 256-bin strides 16 and 25 to the pinned CPU validation runs using `--include-coarser-bins`. Both tasks used the same training quantiles, released FAST+ at scale 10, and the same 50 insertion and 40 cube chunks from episodes 40–44 as the first run. The earlier per-chunk codec metrics reproduced exactly. The default five-chunk cube smoke check also reproduced its earlier metrics.

| Task | Codec | Mean tokens | Normalized MSE | Left gripper MAE | Right gripper MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| Insertion | FAST+ | 40.38 | 0.001208 | 0.00599 | 0.00719 |
| Insertion | Bins, stride 16 | 70 | 0.002449 | 0.01944 | 0.01806 |
| Insertion | Bins, stride 25 | 42 | 0.005474 | 0.04258 | 0.03563 |
| Cube transfer | FAST+ | 47.50 | 0.001246 | 0.00746 | 0.00983 |
| Cube transfer | Bins, stride 16 | 70 | 0.003318 | 0.02376 | 0.03759 |
| Cube transfer | Bins, stride 25 | 42 | 0.007436 | 0.04729 | 0.07031 |

| Task | Episode | Clipping-only MSE | FAST+ MSE | Stride-16 MSE | Stride-25 MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Insertion | 40 | 0.000062 | 0.000172 | 0.001047 | 0.003803 |
| Insertion | 41 | 0.000097 | 0.000192 | 0.001349 | 0.005362 |
| Insertion | 42 | 0.000368 | 0.000482 | 0.002269 | 0.004308 |
| Insertion | 43 | 0.005063 | 0.005041 | 0.006690 | 0.010473 |
| Insertion | 44 | 0.000038 | 0.000152 | 0.000892 | 0.003426 |
| Cube transfer | 40 | 0.000654 | 0.000783 | 0.002969 | 0.006358 |
| Cube transfer | 41 | 0.000062 | 0.000207 | 0.002053 | 0.006048 |
| Cube transfer | 42 | 0.000006 | 0.000163 | 0.002675 | 0.007650 |
| Cube transfer | 43 | 0.000176 | 0.000315 | 0.002872 | 0.006891 |
| Cube transfer | 44 | 0.004616 | 0.004762 | 0.006020 | 0.010231 |

Stride 25 was closest to the FAST+ mean token count on both tasks. FAST+ had lower normalized MSE and lower MAE for each gripper than both new baselines in all ten validation episodes. This held in the episodes that dominated clipping error and in the other validation episodes. The clipping-only MSE is a reference for each episode. FAST+ can reconstruct values outside the clipped range, which helps explain why its MSE can fall slightly below that reference, as in insertion episode 43.

The comparison uses five episodes per task, separately fitted quantiles, and different vocabulary sizes. At stride 25 the token counts are close and still differ, with insertion FAST+ averaging 1.62 fewer tokens and cube FAST+ averaging 5.50 more. Insertion test episodes 45–49 remain reserved for a final offline run.

**Reproduce.** Follow the [closer token-budget commands](../../experiments/docs/aloha/aloha-codecs.md#closer-token-budget-validation). The local JSON files include per-episode gripper errors for all methods. [Insertion validation](../../outputs/aloha-insertion-comparison-2026-11-25/insertion/validation.json) · [Cube validation](../../outputs/aloha-insertion-comparison-2026-11-25/cube-transfer/validation.json) · [Cube smoke](../../outputs/aloha-insertion-comparison-2026-11-25/cube-smoke/validation.json).

## 25 Nov 2026 — Held-out insertion evaluation

Fixed the codecs and metrics in the [run guide](../../experiments/docs/aloha/aloha-codecs.md#held-out-insertion-evaluation) before decoding the test actions. The updated script reproduced all 50 validation chunks and selected stride 25. The CPU test then evaluated 50 nonoverlapping 50-frame chunks in episodes 45–49 once, with the same pinned insertion dataset, checkpoint, clipping, and quantiles fitted on episodes 0–39.

| Codec | Mean tokens per chunk | Normalized MSE | Left gripper MAE | Right gripper MAE |
| --- | ---: | ---: | ---: | ---: |
| FAST+ at scale 10 | 37.22 | 0.000393 | 0.00518 | 0.00787 |
| 256-bin, stride 25 | 42 | 0.004942 | 0.04275 | 0.03735 |
| 256-bin, full rate | 700 | 0.000316 | 0.00160 | 0.00197 |

Clipping affected 1.80% of normalized values (630 of 35,000). Clipping-only MSE was 0.000311. The per-episode table shows mean tokens, normalized MSE, and left/right gripper MAE for each codec. MSE uses the pre-clipping normalized actions as the reference.

| Episode | Clipping-only MSE | FAST+ tokens; MSE; gripper MAE | Stride-25 tokens; MSE; gripper MAE | Full-rate tokens; MSE; gripper MAE |
| --- | ---: | --- | --- | --- |
| 45 | 0.000000 | 35.00; 0.000098; 0.00543 / 0.00944 | 42; 0.004616; 0.04566 / 0.03814 | 700; 0.000005; 0.00191 / 0.00239 |
| 46 | 0.000174 | 37.50; 0.000254; 0.00624 / 0.00878 | 42; 0.003939; 0.04001 / 0.03510 | 700; 0.000179; 0.00085 / 0.00153 |
| 47 | 0.000996 | 34.70; 0.001047; 0.00579 / 0.00558 | 42; 0.004991; 0.05053 / 0.03319 | 700; 0.001001; 0.00154 / 0.00183 |
| 48 | 0.000308 | 40.80; 0.000395; 0.00448 / 0.00868 | 42; 0.006053; 0.03982 / 0.04377 | 700; 0.000313; 0.00080 / 0.00203 |
| 49 | 0.000075 | 38.10; 0.000173; 0.00393 / 0.00689 | 42; 0.005111; 0.03772 / 0.03652 | 700; 0.000080; 0.00290 / 0.00208 |

FAST+ had about 92% lower normalized MSE than stride-25 binning overall, and lower MSE and both gripper errors in every test episode. Full-rate binning gave the lowest errors at 700 tokens per chunk. Cube-transfer validation showed the same ordering for these three codecs. That comparison is descriptive because each task uses separately fitted quantiles and the cube results are from validation. The insertion test covers five episodes and uses unequal token budgets and vocabularies. FAST+ pretraining overlap with the held-out demonstrations is unknown. These results describe offline reconstruction and compression only.

**Outputs.** The [test JSON](../../outputs/aloha-insertion-held-out/test.json) links to the matching [validation JSON](../../outputs/aloha-insertion-held-out/validation.json) by SHA-256. The [per-chunk plot](../../outputs/aloha-insertion-held-out/rate_distortion.png) and [first-chunk trajectories](../../outputs/aloha-insertion-held-out/trajectories.png) are local and Git-ignored.

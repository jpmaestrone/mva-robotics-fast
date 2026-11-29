# SmolVLA experiment log

## 21 Nov 2026 — SSP Cloud training smoke test

**Question:** Can the SSP Cloud GPU service load SmolVLA and complete training updates on a public dataset?

**Setup:** LeRobot 0.7.0, Python 3.13.15, and PyTorch 2.15.0+cu132 on a Tesla T4 (15,360 MiB reported VRAM). Starting from `lerobot/smolvla_base`, run ten fine-tuning updates on `lerobot/svla_so100_pickplace` with batch size 1. The vision encoder was frozen, with expert-only training and state projection enabled. TorchCodec could not load FFmpeg, so LeRobot used PyAV.

**Result and limitations:** All ten updates completed; no checkpoint was saved. This checks the environment and training path only; it does not evaluate a policy or FAST. The service work directory is ephemeral.

**Provenance:** After the run, the Hub reported current revisions `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` for `lerobot/smolvla_base`, `4cde9d208e19519c36917aa170fffc7e381aa0ad` for its SmolVLM backbone, and `728583b5eaf9e739a7f119e2def466fa1d552402` for the dataset. These were queried after the run and not verified against the cached snapshots.

## 26 Nov 2026 — Kaggle training smoke test and SO100 codec pilot

LeRobot 0.7.0 ran ten updates with batch size 1 and PyAV on one of Kaggle's two Tesla T4s (15,360 MiB each). The environment used Python 3.13.16 and PyTorch 2.11.0+cu130. The run saved a checkpoint at `smolvla-smoke-20261126-121247/checkpoints/000010/pretrained_model/` under `/kaggle/working`. Step 1 took 25.6 seconds, including 23.1 seconds of data loading. Steps 2–10 took 0.34–0.37 seconds each.

The base checkpoint and its bundled processors produced a separate export from frame 30 of SO100 episodes 45–49 with seed 42. Each chunk contains the first 30 predicted steps at 30 Hz across six action dimensions. The export records the model, backbone, and dataset revisions listed above and the per-action 1st and 99th percentiles from episodes 0–44. The local input was `data/kaggle_data/smolvla-so100-chunks.npz` (SHA-256 `26caff42993558662f1916ed3d25b9efe11501115e9e72abe60a189aaefb9a99`).

On CPU, we mapped the two quantiles to −1 and 1, clipped both codecs' inputs to that interval, and compared FAST+ at scale 10 with 256 equally spaced levels at every step, including both endpoints. The FAST+ processor source matched the repository's checksum. Its decoded BPE coefficients matched the rounded DCT coefficients for every chunk.

| Codec | Mean tokens per chunk | MSE against clipped input | MSE against original normalized prediction |
| --- | ---: | ---: | ---: |
| FAST+ | 12.4 | 0.00012072 | 0.613504 |
| Full-rate 256 bins | 180 | 0.000002764 | 0.616753 |

Clipping alone gave an MSE of 0.616751 and affected 385 of 900 values (42.8%). It affected all 150 wrist-flex and all 150 wrist-roll values, plus 85 gripper values. The base predictions ranged from −0.064 to 1.412 for wrist flex and from 0.731 to 4.102 for wrist roll. The corresponding SO100 quantile intervals were [21.006, 88.594] and [58.711, 120.322]. Treat these compression numbers as a diagnostic because clipping flattened both wrist dimensions.

### Re-export with SO100 statistics

We fitted the state and action means and standard deviations on episodes 0–44 and passed them to the base model's observation normalizer and action unnormalizer. Both exports match on the episode IDs, frame, seed, model and dataset revisions, and codec quantiles. The new input was `data/kaggle_data/smolvla-so100-chunks-so100-stats.npz` (SHA-256 `cdc78705d28514bdf5d191de0567bde2a214d4918f638139912f3b0e3d76f335`).

Clipping dropped to 0 of 900 values. Wrist-flex predictions ranged from 73.79 to 85.73 and wrist-roll predictions from 85.84 to 100.13, within the training quantiles. The same CPU evaluation and coefficient round-trip checks passed on the new export.

| Codec | Mean tokens per chunk | Normalized MSE | Normalized gripper MSE |
| --- | ---: | ---: | ---: |
| FAST+ (scale 10) | 24.2 | 0.00049661 | 0.00052958 |
| Full-rate 256 bins | 180 | 0.000005197 | 0.000005384 |

FAST+ used 31, 24, 22, 24, and 20 tokens on episodes 45–49. This pilot measures offline reconstruction on five predicted chunks. The two codecs use unequal token budgets and vocabularies, and no task success was measured.

### Comparison at a similar token count

The same five SO100 chunks were compared with a third baseline. It quantizes frames 0, 10, 20, and 29, then linearly interpolates each action dimension between those frames. That costs 24 tokens with a vocabulary of 256. FAST+ averaged 24.2 tokens with a vocabulary of 2,048. See the [CPU run command](../../experiments/docs/README.md#smolvla-on-so100).

| Episode | FAST+ tokens | FAST+ MSE | 24-token binning MSE | FAST+ gripper MSE | 24-token binning gripper MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 45 | 31 | 0.000596 | 0.002679 | 0.000976 | 0.001721 |
| 46 | 24 | 0.000551 | 0.001475 | 0.000758 | 0.000941 |
| 47 | 22 | 0.000410 | 0.001360 | 0.000170 | 0.000112 |
| 48 | 24 | 0.000350 | 0.000820 | 0.000155 | 0.000118 |
| 49 | 20 | 0.000576 | 0.001656 | 0.000589 | 0.000679 |
| **Mean** | **24.2** | **0.000497** | **0.001598** | **0.000530** | **0.000714** |

FAST+ reduced mean normalized MSE by 69% and had lower MSE on all five chunks. It had lower gripper MSE on three of the five. Stride 10 was chosen using the pilot's FAST+ token counts, so this comparison is exploratory. Similar mean token counts still imply different fixed-width bit budgets because the vocabularies differ.

### Additional frames from the same episodes

We froze the codec settings and exported 30-step chunks from frames 30, 120, and 210 of each of episodes 45–49. The frame-30 predictions matched the initial pilot exactly. Both exports used the same policy and dataset revisions, seed, and codec quantiles. The input was `data/kaggle_data/smolvla-so100-chunks-expanded.npz` (SHA-256 `85d290bfa0cbe3cda7cccf46d2adf95c29ee4321f9d708baaccb2a78b6359f57`). None of its 2,700 values clipped.

The table covers the ten new chunks at frames 120 and 210. Each episode contributes two chunks.

| Codec | Mean tokens per chunk | Normalized MSE | Normalized gripper MSE |
| --- | ---: | ---: | ---: |
| FAST+ (scale 10) | 30.6 | 0.0005673 | 0.0007516 |
| 24-token binning | 24 | 0.003628 | 0.009900 |
| Full-rate 256 bins | 180 | 0.000005376 | 0.000005320 |

FAST+ had lower overall and gripper MSE than 24-token binning on all ten new chunks and in each episode's two-chunk average. Its average token count was higher at both new frames. The added frames extend coverage within the same five episodes, and the codecs use different token and bit budgets.

### Fine-tuning on episodes 0–34

The Kaggle run completed 500 steps at batch size 4 on one Tesla T4 in about 10 minutes 33 seconds. Both policies used state and action statistics fitted on episodes 0–34 and predicted 30 actions at frames 30, 120, and 210 of each episode from 35 to 44. The model, backbone, dataset, and seed match between the paired exports. The artifacts are under `data/kaggle_data/smolvla-so100-finetune-500steps/`. The base export SHA-256 is `8de66069e6cce6dc99b0ff3dfa4afed79d8d0771022bf23130ce4fd70b601e85` and the fine-tuned export SHA-256 is `8fd02b0dc03dd2d712f912f766c670cadae10e670e4da87d308fca7447f10bf5`.

Against the recorded actions, normalized MSE fell from 0.16203 to 0.04791 after fine-tuning. Gripper MSE fell from 0.46959 to 0.15803. Recomputing the metrics from the saved predictions and reference actions matched the Kaggle report. Both errors were lower in all ten episode averages.

For the codec comparison, 42-token binning encodes frames 0, 5, 10, 15, 20, 25, and 29. It costs 336 estimated fixed-width bits. FAST+ uses 11 bits per token under the same estimate. MSE in the table is against each policy's own uncompressed output.

| Policy | Codec | Mean estimated bits | Normalized MSE | MSE against clipped input |
| --- | --- | ---: | ---: | ---: |
| Base | FAST+ | 342.5 | 0.002696 | 0.000562 |
| Base | 42-token binning | 336 | 0.004159 | 0.001974 |
| Fine-tuned | FAST+ | 315.7 | 0.005535 | 0.000613 |
| Fine-tuned | 42-token binning | 336 | 0.006405 | 0.001364 |

Clipping affected 183 of 5,400 base values, 667 fine-tuned values, and 363 recorded values. Clipping alone contributed 0.002163 MSE for the base model and 0.005022 for the fine-tuned model. FAST+ had lower overall codec MSE than 42-token binning on 27 of 30 base chunks and 28 of 30 fine-tuned chunks. This is one training run and an offline comparison against demonstrations.

### Clipping bounds fitted on training actions

The pinned SO100 action Parquet at revision `728583b5eaf9e739a7f119e2def466fa1d552402` matched the export's original quantiles exactly using 13,641 rows from training episodes 0–34. The Parquet SHA-256 was `e74b2786f24bc5bb8d9e6b82f5f16cc4ae921fcaf42cabdcb9bf939ca78767e1`. We compared four per-joint percentile intervals on the same 30 predictions per policy. All errors use the original 1st–99th percentile scale, so widening the coding bounds does not change the units of the reported MSE.

| Policy | Training percentiles | Clipped values of 5,400 | FAST+ bits | FAST+ MSE | Binning bits | Binning MSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Base | 1–99 | 183 | 342.5 | 0.002696 | 336 | 0.004159 |
| Base | 0.5–99.5 | 171 | 334.0 | 0.002414 | 336 | 0.003844 |
| Base | 0.1–99.9 | 147 | 313.9 | 0.001968 | 336 | 0.003335 |
| Base | 0–100 | 126 | 309.5 | 0.001562 | 288 | 0.003431 |
| Fine-tuned | 1–99 | 667 | 315.7 | 0.005535 | 336 | 0.006405 |
| Fine-tuned | 0.5–99.5 | 657 | 306.2 | 0.004865 | 288 | 0.006005 |
| Fine-tuned | 0.1–99.9 | 619 | 287.5 | 0.003812 | 288 | 0.004904 |
| Fine-tuned | 0–100 | 589 | 283.1 | 0.003047 | 288 | 0.004074 |

Bits are fixed-width estimates. For each row, the binning baseline is the closest mean bit count among 192, 240, 288, and 336 bits. The full training range gave the lowest overall FAST+ MSE in this sweep, while fine-tuned FAST+ gripper MSE rose from 0.000805 to 0.000913. The full range still clips 273 recorded action values, all on wrist roll. It clips 259 fine-tuned wrist-roll values and 330 values across shoulder lift, elbow flex, and gripper. The same evaluation predictions were used throughout, so these results describe sensitivity to the bounds.

### Preserving actions outside the training range

We kept the training min–max bounds and the same 30 predictions per policy. The side stream stores a one-byte count and three bytes per out-of-range value: its flattened index and its normalized value as float16. The decoder restores those values after reconstructing the clipped chunk. FAST+ core size includes a one-byte token count and padding for packing 11-bit token IDs into bytes. Binning uses fixed frame schedules matched to the mean FAST+ budgets, so no frame indices are sent for those schedules.

| Policy | Codec | Mean total bits | Normalized MSE | Gripper MSE |
| --- | --- | ---: | ---: | ---: |
| Base | FAST+ with clipping | 321.3 | 0.001562 | 0.000800 |
| Base | FAST+ with side stream | 430.1 | 0.000666 | 0.000800 |
| Base | Binning with clipping, near 430 bits | 432 | 0.002349 | 0.005094 |
| Base | Binning with the same side stream | 444.8 | 0.001903 | 0.006771 |
| Fine-tuned | FAST+ with clipping | 295.2 | 0.003047 | 0.000913 |
| Fine-tuned | FAST+ with side stream | 774.4 | 0.000692 | 0.000702 |
| Fine-tuned | Binning with clipping, near 774 bits | 768 | 0.003006 | 0.001680 |
| Fine-tuned | Binning with the same side stream | 767.2 | 0.001635 | 0.003870 |

The fine-tuned side stream reduced FAST+ overall MSE by 77% and gripper MSE by 23%, while adding 479.2 bits per chunk on average. With the same side stream, FAST+ gave lower overall and gripper MSE in all ten episode averages than binning. Grouping consecutive values from each joint into runs with two-byte headers would reduce the fine-tuned side stream to an estimated 369.1 bits, for 664.3 bits total. That estimate still charges 16 bits per stored value. We measured reconstruction with the per-value format and estimated the grouped format's size.

After the poster, test grouped encoding for out-of-range actions and repeat fine-tuning with a second seed.

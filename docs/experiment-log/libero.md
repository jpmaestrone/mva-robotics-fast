# LIBERO experiment log

## 29 Nov 2026 — FAST+ scale 80 and full-rate bins with shared clipping

**Setup.** On Spatial task 0 (bowl onto plate) and Goal task 0 (open middle drawer), cross initial states 3 and 4 with seeds 3 and 4. Each setting uses bounded original actions, FAST+ scale 80 with the released vocabulary, and full-rate 256-bin reconstruction. The fixed PulseVLA-LIBERO checkpoint predicts 50 actions. The adapter uses the first ten before replanning. All three arms clip denormalized predictions and reconstructed commands to `[-1, 1]`. Across the 24 evaluation episodes, the post-settling state and first raw predicted chunk matched within every setting.

| Task | Bounded original | FAST+ scale 80 | Full-rate 256 bins |
| --- | ---: | ---: | ---: |
| Spatial | 3/4 | 4/4 | 4/4 |
| Goal | 4/4 | 4/4 | 4/4 |
| Total | 7/8 | 8/8 | 8/8 |

There were zero FAST+-only and zero bins-only successes in the evaluation. On Spatial state 3, seed 3, the bounded-original run reached its 280-action cap. FAST+ and bins completed the task after 172 and 77 actions. The order reversed on Spatial state 4, seed 3, where FAST+ took 81 actions and bins took 213. The success counts describe eight settings across two tasks and one policy, which leaves broader differences in reliability unresolved.

**Same-input reconstruction.** On 97 complete chunks from the bounded-original trajectories, FAST+ averaged **35.81 tokens per chunk** at MSE **1.215 × 10⁻⁵**. Bins used **70 tokens per chunk** at MSE **4.882 × 10⁻⁶**. Before coding, 486 of 6,790 raw values were clipped. With shared clipping, scale 80 used 49% fewer tokens and incurred 2.49 times the bin MSE. The vocabularies have 2,048 and 256 entries, respectively. Both codecs preserved gripper command sign on all these chunks and on their own evaluation trajectories. Per-episode codec MSE uses each episode’s own predictions, which can diverge after the first chunk.

**Pilot and artifacts.** Six pilot episodes on state 5, seed 5 passed the protocol checks and were excluded from the evaluation counts. On the pilot Goal task, bins succeeded at step 264 and the other arms reached the 300-action cap. On the local CPU, the pilot took 2 min 31 s and the evaluation and offline comparison took 7 min 11 s. The ignored `outputs/libero-codec-rollouts/` directory contains the manifest, separate summaries, commands and predictions, and terminal-frame comparisons for the discordant pilot and evaluation settings. [Reproduction guide](../../experiments/docs/libero/libero-policy.md#shared-clipping-comparison)

## 21 Nov 2026 — Spatial and Goal paired rollouts

**Setup:** Compare baseline and FAST+ scale 10 on LIBERO-Spatial task 0 (bowl onto plate) and LIBERO-Goal task 0 (open middle drawer). Each task uses fixed initial states 0–2 and seeds 1–2, for six pairs; limits are 280 actions for Spatial and 300 for Goal. Both modes start with the same initial state and seed; the policy is not FAST-trained.

| Suite | Baseline successes | FAST+ successes |
| --- | ---: | ---: |
| Spatial | 5/6 | 6/6 |
| Goal | 6/6 | 6/6 |

All pairs had identical initial predicted chunks. Action shapes, saved MSEs, and outputs were verified. The only differing outcome was Spatial state 2, seed 2: baseline failed after 280 steps, FAST+ succeeded after 100. Visual inspection of the final frames shows the FAST+ bowl on the plate, whereas the baseline had not placed it on the plate. In the FAST+ run, action MSE was 0.000523, maximum absolute error was 0.1064 in motion dimension 2, and gripper sign changes occurred at zero-based action indices 35, 54, and 65. The gripper sign did not differ between predicted and reconstructed actions in that run. These observations do not establish which action differences caused the divergent outcomes.

**Offline bin comparison:** On 124 complete ten-step chunks from these FAST+ trajectories, full-rate 256-bin reconstruction had mean MSE 0.0000168 and used 70 tokens per chunk. FAST+ at scale 80 had mean MSE 0.0000131 and 35.24 tokens per chunk; scale 80 was selected using the previously inspected Object actions below, not tuned on these chunks. This is an approximate aggregate error match, not equality per chunk, and scale 80 was not used in the closed-loop rollouts. Binning clips inputs while FAST+ does not; 684 of 8,680 input values exceeded the nominal range. Vocabularies differ, and token counts are not bits or inference time. Mean MSE for released scale 10 was 0.000446; the nine-sample bin variant was 0.000593.

**Limits and reproduce:** Twelve pairs from two tasks and one policy are exploratory, not evidence of improved success or generalization. Reproduction commands are in the [policy guide](../../experiments/docs/libero/libero-policy.md); [the notebook](../../experiments/libero/libero-multi-task.ipynb) shows videos and action differences. Saved rollouts and aggregate codec metrics are Git-ignored under `outputs/libero-varied/` and `outputs/libero-varied-codecs.json`.

## 21 Nov 2026 — Offline 256-bin calibration on Object actions

On 166 complete ten-step chunks saved from the 12 previously explored Object FAST+ rollouts, FAST+ reconstruction MSE at the released scale 10 averaged 0.000394; 256-bin encoding of all ten steps averaged 0.0000123, while encoding nine evenly spaced steps and interpolating the omitted step averaged 0.001520. After exploring scales on these same actions, scale 80 produced FAST+ MSE 0.0000120 and 33.10 tokens per chunk on average, compared with 70 full-rate bin tokens. The bin codecs clip to `[-1, 1]`, and the MSE includes clipping; FAST+ does not clip. This compares reconstructions of the same actions offline, not policy outcomes, and the token vocabularies differ. Scale 80 was selected on previously inspected data, so this is exploratory calibration, not a held-out result.

Reproduce with the [policy guide](../../experiments/docs/libero/libero-policy.md); the aggregate output is Git-ignored at `outputs/libero-varied-bin-calibration.json`.

## 21 Nov 2026 — LIBERO Object tasks and seeds

**Question:** Does the paired FAST+ result look similar across other objects and policy seeds? Repeat the same baseline and FAST+ procedure on LIBERO-Object tasks 0–2, initial states 0–1, and seeds 1–2: 12 pairs. These tasks use different objects in the same pick-and-place setting.

| Task | Object | Baseline successes | FAST+ successes |
| --- | --- | ---: | ---: |
| 0 | Alphabet soup | 3/4 | 4/4 |
| 1 | Cream cheese | 4/4 | 4/4 |
| 2 | Salad dressing | 4/4 | 4/4 |

The only differing outcome was task 0, initial state 0, seed 1: baseline failed at 280 steps and FAST+ succeeded at 261. That condition and task 0, state 1, seed 1 were already examined in the earlier experiment below; they are repeated conditions, not independent new evidence. The other ten pairs are new combinations. Initial predicted chunks matched exactly within every pair; saved action shapes and MSEs were checked. Per-run FAST+ action MSE ranged from 0.000362 to 0.000446.

These 12 exploratory pairs share two initial states per task, use one policy and a single manipulation setting, and include previously inspected conditions. They cannot establish an improvement or generalization across manipulation skills. FAST+ is applied after prediction; the policy was not trained with FAST. See the [setup and commands](../../experiments/docs/libero/libero-policy.md) and [multi-task notebook](../../experiments/libero/libero-multi-task.ipynb). GIFs, actions, and per-run metrics are Git-ignored under `outputs/libero-multitask/`.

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

**Reproduce:** See the [policy guide](../../experiments/docs/libero/libero-policy.md). The [notebook](../../experiments/libero/libero-single-task.ipynb) displays each pair; GIFs, predictions, executed actions, and metrics are Git-ignored under `outputs/libero-paired/`.

## 21 Nov 2026 — LIBERO policy baseline

**Question:** Can our local policy adapter drive a LIBERO task? On LIBERO-Object task 0, PulseVLA-LIBERO used seed 1 and fixed initial states 0, 1, and 2. State 0 failed after 280 actions; states 1 and 2 succeeded after 145 and 149 actions. This is a three-episode integration check, not a reliable success rate or a FAST experiment.

**Input check:** On 20 synthetic observations, our two camera tensors matched the pinned LeRobot [image preprocessing](https://github.com/huggingface/lerobot/blob/d1b1c5c8cff5e1f637495e1667a1d6c7c5258f3b/src/lerobot/envs/utils.py) and [LIBERO processor](https://github.com/huggingface/lerobot/blob/d1b1c5c8cff5e1f637495e1667a1d6c7c5258f3b/src/lerobot/processor/env_processor.py) exactly; state tensors matched within absolute tolerance 1e-6 and relative tolerance 1e-5. This checks preprocessing on synthetic inputs, not full evaluation equivalence.

**Reproduce:** See the [policy guide](../../experiments/docs/libero/libero-policy.md). Per-run GIFs, actions, and JSON are Git-ignored under `outputs/libero-policy/`; the [notebook](../../experiments/libero/libero-single-task.ipynb) displays them. The community policy and macOS setup differ from the published reference evaluation.


# LIBERO experiment log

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


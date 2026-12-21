# FAST poster: experiment guide

Juan Pedro Maestrone and Pedro Pertusso · MVA Robotics · 3 December 2026

We study how representing chunks of robot actions as tokens affects learning, reconstruction and control. FAST transforms actions into frequencies, rounds the coefficients and compresses their recurring patterns. [Paper](https://arxiv.org/abs/2501.09747v1) · [Project code and experiment notes](https://github.com/jpmaestrone/mva-robotics-fast)

## Gates and splines

The gates animations show learned policies tracing a path through narrow passages in a simplified state-based simulator. At 100 Hz, the mean tracking error was 9.82 mm with per-step bins, 2.37 mm with DCT-only tokens and 1.99 mm with FAST. The success rates were 3%, 87% and 98%, respectively, averaged over three training seeds and 100 fixed evaluation states per run. DCT-only reveals that much of the gain is associated with the frequency representation.

The spline animations show a model predicting a curve from four values. Our experiments compare representations at different sampling rates, using both equal-update and matched-training-token budgets. These are synthetic learning experiments, not robot demonstrations.

## LIBERO: executing reconstructed actions

The three Spatial videos show the same initial setting: a fixed PulseVLA policy tries to place a bowl on a plate. The bounded-original run reaches its 280-action limit; FAST+ succeeds after 172 actions and full-rate bins after 77. All use the same clipping bounds. The policy predicts actions first; the codec reconstructs them before execution, and the policy replans every ten actions.

This example illustrates how to read the comparison. It does not show that compression improves success. Across eight matched settings on two tasks, bounded original succeeded in 7/8, FAST+ in 8/8 and bins in 8/8. This is too small to establish a success gain.

## ALOHA: reconstructing demonstrations

The gripper and rate–distortion plots compare offline reconstructions of simulated ALOHA insertion demonstrations. On 50 held-out one-second chunks, FAST+ used 37.2 tokens per chunk and had normalized MSE 0.000393; stride-25 bins used 42 tokens and had MSE 0.004942. Full-rate bins had lower MSE, 0.000316, using 700 tokens. The vocabularies differ, so token counts are not a matched bit budget. This is not a policy-success experiment.

## SmolVLA on SO100: reconstructing predictions

The paired-episode plot compares reconstructions of actions predicted by a fine-tuned SmolVLA policy. On 30 chunks from ten held-out episodes, FAST+ had 25% lower normalized MSE than the selected bin baseline at approximately 283 versus 288 estimated bits per chunk. Bounds were explored on the same predictions. This is an offline codec comparison, not a robot rollout or a measurement of task success.

For setup, results and limitations, see the [experiment overview](https://github.com/jpmaestrone/mva-robotics-fast/blob/main/experiments/docs/overview.md).

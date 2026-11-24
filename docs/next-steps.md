# Next steps

A working note for the next experiment. Update it as plans change; completed results belong in the [experiment log](experiment-log/README.md).

## Poster and report

- Prepare the poster for 3 December 2026: agree on the required format, create a template (HTML is an option), and select a small set of figures and claims supported by the experiment log. Leave time to rehearse.
- Prepare the report due 18 December 2026 alongside the experiments: capture the question, protocol, results, limitations, and reproducibility details as they develop. Decide on the report format, location, and versioning; confirm the length and submission requirements.

## Codecs comparison in LIBERO

Choose new initial states and seeds for the existing Spatial and Goal tasks before running. Compare paired rollouts with:

1. Original policy actions.
2. FAST+ at the released scale 10.
3. FAST+ at the exploratory scale 80.
4. Full-rate 256-bin encoding.

Use the same task, initial state, and seed for each condition. Record success, executed-action error, token counts, clipping, and videos. Check whether the offline reconstruction errors remain comparable; the bin codec clips to `[-1, 1]`, while the current FAST+ path does not. Review pairs with different outcomes and report the small sample and unequal vocabularies.

Scale 80 was selected on previously inspected Object actions. The current scale-80 and bin comparison is offline; neither has been tested in paired policy rollouts. These experiments compress a pretrained policy's actions during execution, not policies trained with different tokenizers. See the [LIBERO log](experiment-log/libero.md) and [setup guide](../experiments/docs/libero/libero-policy.md).

## ALOHA insertion comparison

Completed the CPU-only comparison on the pinned LeRobot insertion and cube-transfer demonstrations. Released FAST+ at scale 10 averaged 40.38 tokens per insertion chunk and 47.50 per cube chunk, with normalized MSE of 0.001208 and 0.001246, respectively. The cube smoke check passed, and the full cube validation reproduced the previous per-chunk results. Insertion episodes 45–49 remain reserved for test. See the [ALOHA log](experiment-log/aloha.md#24-nov-2026--simulated-insertion-validation) and [run guide](../experiments/docs/aloha/aloha-codecs.md#simulated-insertion-validation).

The follow-up validation added bin strides 16 and 25. Stride 25 used 42 tokens per chunk, the closest tested baseline on both tasks. FAST+ had lower normalized MSE and left and right gripper MAE than both new baselines in every validation episode. See the [follow-up results](experiment-log/aloha.md#25-nov-2026--closer-token-budget-validation).

1. Before opening the insertion test split, fix the final codec settings and reporting metrics using the validation results. Use stride 25 as the candidate close-token baseline alongside released FAST+ at scale 10 and full-rate 256-bin encoding. Keep normalization and any new vocabulary fitting on episodes 0–39.
2. Enable insertion testing with the existing validation provenance check and run the fixed settings once on episodes 45–49 for the final offline comparison. Report token counts, normalized MSE, clipping-only MSE, and separate left and right gripper MAE by episode. Record the five-episode sample and the difference in vocabulary sizes and token budgets. Use the existing cube-transfer validation as context, since its test episodes were already inspected.

## Optional: SmolVLA on SSP Cloud

A ten-step GPU training smoke test succeeded; see the [SmolVLA log](experiment-log/smolvla.md). For a FAST-related extension, save predicted action chunks for a few SO100 observations and compare FAST+ and binning on the same predictions, using train-only normalization. Pin model and dataset revisions and record clipping, reconstruction errors, and token counts. This requires an adapter; it would be an offline codec comparison, not a FAST-trained policy or a task-success evaluation. The existing LIBERO rollouts already test FAST+ postprocessing with a different policy.

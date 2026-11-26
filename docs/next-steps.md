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

Extend the cube-transfer codec comparison to LeRobot's simulated ALOHA insertion demonstrations:

1. Inspect and pin the dataset revision, metadata, and action files. Check episode and frame boundaries before adapting the existing loader.
2. Define episode splits; fit normalization and any BPE vocabulary on training episodes only. Use one-second chunks within episodes, consistent with cube transfer where appropriate.
3. Run a small validation experiment and compare token counts, reconstruction errors, clipping, and gripper errors with cube transfer. Check that the original cube-transfer path still works.
4. Record the data revision, splits, settings, results, limitations, and reproduction commands in the existing experiment documentation.

See the [ALOHA log](experiment-log/aloha.md) and [codec report](../results/aloha-codec-report.md) for the existing comparison. The spline prediction pilot is separate work and remains in a Git stash.

## Optional: SmolVLA and FAST+ on SO100

The [SmolVLA pilot](experiment-log/smolvla.md#comparison-at-a-similar-token-count) compares FAST+ with full-rate and 24-token binning on five predicted chunks. Freeze FAST+ scale 10 and the binning settings before exporting more SO100 predictions. Choose observation frames in advance and keep any new evaluation episodes out of the normalization fit. Report clipping, token counts, normalized MSE, and gripper MSE by episode. If the expanded run uses additional frames from the same five episodes, report it as an extension of the pilot.

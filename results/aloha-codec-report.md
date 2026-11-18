# ALOHA action-codec comparison

On five held-out simulated ALOHA episodes, FAST+ used about **15 times fewer tokens** than full-rate binning, with higher reconstruction error. Stride-12 binning used more tokens than FAST+ and had higher error, but the two token budgets are not matched.

| Method | Mean tokens per chunk | Normalized MSE | Normalized MAE | Max absolute error |
| --- | ---: | ---: | ---: | ---: |
| FAST+ | 46.8 | 0.000639 | 0.01025 | 0.393 |
| 256-bin, every frame | 700 | 0.000520 | 0.00384 | 0.397 |
| 256-bin, stride 12 | 84 | 0.001428 | 0.01295 | 0.605 |

The test contains 40 one-second chunks, eight from each episode. Errors are measured against the original normalized actions, including loss from clipping. Stride 12 was selected on validation as the closest of the tested baseline settings to FAST+'s mean token count.

| Test episode | FAST+ MSE | Full-rate binning MSE | Stride-12 binning MSE |
| --- | ---: | ---: | ---: |
| 45 | 0.000337 | 0.000221 | 0.000913 |
| 46 | 0.000135 | 0.000005 | 0.001257 |
| 47 | 0.000157 | 0.000015 | 0.001034 |
| 48 | 0.002421 | 0.002354 | 0.003168 |
| 49 | 0.000147 | 0.000005 | 0.000766 |

Clipping mattered: **404 of 28,000** test values lay outside the training normalization interval, including **305 in episode 48**. Comparing the original normalized values with their clipped versions gives an MSE of **0.000515** before either codec is applied. This is a reference, not a quantity to subtract from codec MSE.

FAST+'s normalized MAE was **0.0071** for the left gripper and **0.0095** for the right; stride-12 binning's was **0.0173** and **0.0258**. FAST+'s highest per-dimension MAE was **0.0206** for the right waist. Its worst chunk was episode 48, starting at frame 150 (MSE **0.0111**); a median-error chunk was episode 45, starting at frame 150 (MSE **0.000151**). These examples were selected after inspecting the test results and are descriptive.

The [token-count and error plot](../outputs/aloha-codec-test/rate_distortion.png) shows the three test settings, not a complete rate–distortion curve. The [trajectory plot](../outputs/aloha-codec-test/trajectories.png) shows the first test chunk, not necessarily a typical one. Full per-chunk and per-dimension metrics are in the [test results](../outputs/aloha-codec-test/test.json); the [validation results](../outputs/aloha-codec-validation/validation.json) record the stride selection. These outputs are local and Git-ignored.

This is a reconstruction experiment on five simulated episodes, using different tokenizer vocabularies. It does not measure prediction, robot task success, runtime, or training efficiency. It is inspired by the paper's Table I, which used different data and dataset-specific FAST, rather than an exact reproduction.

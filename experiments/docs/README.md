# Experiment guides

Start with the [ALOHA setup](aloha/aloha-setup.md), then choose an experiment:

- [FAST+ versus binning](aloha/aloha-codecs.md)
- [BPE ablation](aloha/aloha-bpe.md)
- [Compression–accuracy sweep](aloha/aloha-rate-distortion.md)

Results and limitations are in the [experiment log](../../docs/experiment-log/README.md).

The [ALOHA notebook](../aloha/aloha.ipynb) provides an interactive view of saved results.

### SmolVLA on SO100

With the Python environment and pinned FAST+ files from the [ALOHA setup](aloha/aloha-setup.md), run the codec pilot on CPU from the repository root. Place the Kaggle export with SO100 statistics under `data/kaggle_data/`.

```sh
mkdir -p outputs
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-aloha/bin/python -m experiments.smolvla.compare_action_codecs \
  data/kaggle_data/smolvla-so100-chunks-so100-stats.npz \
  > outputs/smolvla-so100-pilot.json
```

The report includes clipping counts, the export and processor checksums, and per-chunk token counts and errors against both the original and clipped predictions. The subsampled baselines encode every fifth or tenth frame plus the final frame with 256 levels per action dimension, then linearly interpolate. Those baselines use 42 and 24 tokens per chunk. See the [SmolVLA log](../../docs/experiment-log/smolvla.md#comparison-at-a-similar-token-count) for the pilot results.

For the [SmolVLA notebook](../smolvla/smolvla.ipynb), run the same command with `data/kaggle_data/smolvla-so100-chunks-expanded.npz` as input and redirect the report to `outputs/smolvla-so100-expanded.json`. Register the kernel as described in [ALOHA setup](aloha/aloha-setup.md#notebook-optional), then open the notebook:

```sh
.venv-aloha/bin/python -m jupyterlab experiments/smolvla/smolvla.ipynb
```

Run all cells with **Python (MVA FAST ALOHA)** to display the plots and save the PNGs in `outputs/`.

### LIBERO

For simulation, see the [LIBERO setup](libero/libero-setup.md), [policy rollout](libero/libero-policy.md), and notebooks for [single-task](../libero/libero-single-task.ipynb) and [multi-task](../libero/libero-multi-task.ipynb) results.

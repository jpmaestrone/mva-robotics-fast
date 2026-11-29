# Experiment guides

For the five experiment families, main results, and candidate poster figures, see the [experiment overview](overview.md).

Start with the [ALOHA setup](aloha/aloha-setup.md), then choose an experiment:

- [FAST+ versus binning](aloha/aloha-codecs.md)
- [BPE ablation](aloha/aloha-bpe.md)
- [Compression–accuracy sweep](aloha/aloha-rate-distortion.md)
- [Spline prediction (paper Fig. 3)](spline/spline.md), which trains small predictors and needs its own environment
- [Naive binning versus FAST across control frequencies](frequency-sweep/frequency-sweep.md), which trains token policies and evaluates them in a small simulator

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

#### Clipping analysis

Use the action Parquet from the pinned dataset revision. The runner checks that episodes 0–34 reproduce the export's original bounds before refitting. The reported MSE stays in the original normalization units. This sweep generates all eight reports for the notebook.

```bash
mkdir -p data/svla_so100_pickplace/data/chunk-000 outputs/smolvla-so100-clipping
curl -fsSL 'https://huggingface.co/datasets/lerobot/svla_so100_pickplace/resolve/728583b5eaf9e739a7f119e2def466fa1d552402/data/chunk-000/file-000.parquet' \
  -o data/svla_so100_pickplace/data/chunk-000/file-000.parquet

for policy in base fine-tuned; do
  for bounds in '1 99' '0.5 99.5' '0.1 99.9' '0 100'; do
    read -r lower upper <<< "$bounds"
    HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      .venv-aloha/bin/python -m experiments.smolvla.compare_action_codecs \
      "data/kaggle_data/smolvla-so100-finetune-500steps/$policy-chunks.npz" \
      --training-actions data/svla_so100_pickplace/data/chunk-000/file-000.parquet \
      --quantiles "$lower" "$upper" > "outputs/smolvla-so100-clipping/$policy-$lower-$upper.json"
  done
done
```

The notebook's poster section uses `fine-tuned-0-100.json` from this sweep and exports `outputs/smolvla-so100-poster.svg` and `outputs/smolvla-so100-poster.png`. The caption is in the cell below the figure.

#### Out-of-range actions

Generate the notebook's out-of-range report with the same action Parquet and the training min–max bounds:

```sh
mkdir -p outputs/smolvla-so100-overflow
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-aloha/bin/python -m experiments.smolvla.compare_action_codecs \
  data/kaggle_data/smolvla-so100-finetune-500steps/fine-tuned-chunks.npz \
  --training-actions data/svla_so100_pickplace/data/chunk-000/file-000.parquet \
  --quantiles 0 100 --preserve-clipped > outputs/smolvla-so100-overflow/fine-tuned.json
```

The JSON's `overflow` section gives overall and per-episode MSE, counts the side stream and core payload, and reports the estimated cost of grouping consecutive values within each joint.

### LIBERO

For simulation, see the [LIBERO setup](libero/libero-setup.md), [policy rollout](libero/libero-policy.md), and notebooks for [single-task](../libero/libero-single-task.ipynb) and [multi-task](../libero/libero-multi-task.ipynb) results.

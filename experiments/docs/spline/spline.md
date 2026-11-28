# Spline prediction (paper Fig. 3)

This experiment trains a small autoregressive transformer to predict a cubic spline from four control points, with three action tokenizers and sampling rates from 25 to 800 steps. It tests the paper's central claim (Sections III–IV): with per-step binning, consecutive tokens become nearly identical as the rate increases, so next-token training learns to copy, whereas DCT-based tokens keep each token informative. Unlike the codec experiments, this measures **prediction** by a learned model, not just reconstruction.

## Setup

From the repository root, with `uv` and Python 3.12 available:

```sh
UV_CACHE_DIR=/tmp/fast-uv-cache uv venv .venv-spline --python 3.12
UV_CACHE_DIR=/tmp/fast-uv-cache uv pip install --python .venv-spline/bin/python numpy scipy torch tokenizers matplotlib
```

Tested with Python 3.12.16, PyTorch 2.15.0, NumPy 2.5.5, SciPy 1.18.1, tokenizers 0.23.3 and Matplotlib 3.11.2 on an Apple M5 (MPS). No data download or FAST+ checkpoint is needed.

## Protocol

- **Data** ([data.py](../../spline/data.py)): control values uniform in [−1, 1] at times 0, ⅓, ⅔, 1; the target is the cubic interpolant sampled at T evenly spaced times on [0, 1]. One fixed seed draws 20,000 train, 1,000 validation and 1,000 test functions, shared across all rates, tokenizers and model seeds.
- **Tokenizers** ([tokenizers.py](../../spline/tokenizers.py)), all fitted on training targets only:
  - `naive`: 256 uniform bins between the training min and max, one token per step.
  - `dct`: orthonormal DCT, ×10, round; one token per coefficient (FAST without BPE).
  - `fast`: the same coefficients compressed by byte-level BPE (vocabulary 1,024, `min_frequency=2`), mirroring the official `UniversalActionProcessor.fit` at revision `ec4d7aa7`. An invalid predicted sequence decodes to zeros, like the official processor; we count these failures.
- **Model** ([model.py](../../spline/model.py)): pre-LayerNorm decoder-only transformer, width 128, depth 4, 4 heads (~0.9M parameters, slightly more for larger vocabularies). The four control values are continuous prefix embeddings, followed by BOS and the action tokens.
- **Training** ([train.py](../../spline/train.py)): same steps (10,000; a 2,000-step pilot left every tokenizer undertrained), batch size (64), AdamW (lr 3e-4, betas 0.9/0.95, weight decay 0.01), warmup + cosine schedule and gradient clipping for every tokenizer and rate.
- **Evaluation:** greedy decoding on the 1,000 test functions (KV cache). Fixed-length tokenizers generate exactly T tokens; FAST stops at EOS. Metrics: MSE between the decoded prediction and the true spline (primary), the codec-only round-trip MSE, invalid-decode rate, teacher-forced token accuracy and NLL, how often generated tokens repeat the previous one, and the fraction of nearly flat predictions (the paper's "copy the first action" failure).

The spline has one action dimension, so frequency-first and time-first ordering are identical here.

## Run

The grid uses three seeds for T ≤ 200 and one seed for T = 400 and 800, to fit the compute budget. The sweep skips runs that already have `metrics.json`; `caffeinate -i` keeps macOS awake while it runs.

```sh
caffeinate -i sh -c '.venv-spline/bin/python -m experiments.spline.sweep --timesteps 25 50 100 200 --seeds 0 1 2 && .venv-spline/bin/python -m experiments.spline.sweep --timesteps 400 800 --seeds 0' > outputs/spline/grid.log 2>&1
```

Check progress with `grep "test mse" outputs/spline/grid.log`. The 2,000-step pilot used `--timesteps 25 200 800 --seeds 0 -- --steps 2000`.

```sh
MPLCONFIGDIR=/tmp/fast-matplotlib-cache .venv-spline/bin/python -m experiments.spline.plot
```

A single run: `.venv-spline/bin/python -m experiments.spline.train --tokenizer fast --timesteps 200 --seed 0`. Outputs go to `outputs/spline/<tokenizer>-T<rate>-seed<seed>/metrics.json` (Git-ignored); the plot script writes `prediction_mse.png`, `examples.png` and `summary.md` there. On the M5, 800-token sequences take about 1.1 s (naive) to 1.5 s (DCT-only) per training step, so those two runs take 3–4 hours each at 10,000 steps; every FAST run takes a few minutes. The whole grid takes about 12 hours.

### Compute-matched runs

The grid matches optimizer steps, which gives the 800-token tokenizers about 40× more compute than FAST at T = 800. [compute_sweep.py](../../spline/compute_sweep.py) instead gives every tokenizer the same budget in sequence positions (batch × steps × (5 + mean tokens)), at 0.1, 0.3 and 1 times what FAST uses in 10,000 steps, for T = 25, 200, 400 and 800 and seeds 0–2, via `train.py --token-budget`. FAST at the full budget reuses the grid run. Counting positions ignores attention's quadratic cost, which favours the long sequences, so the comparison is conservative for FAST; the summary table also reports estimated FLOPs.

```sh
caffeinate -i .venv-spline/bin/python -m experiments.spline.compute_sweep > outputs/spline-compute/sweep.log 2>&1
```

```sh
MPLCONFIGDIR=/tmp/fast-matplotlib-cache .venv-spline/bin/python -m experiments.spline.plot_compute
```

The plot script combines these runs with the 10,000-step grid and writes `error_vs_compute.png`, `examples_equal_compute.png` (test-spline predictions at FAST's budget), `examples_equal_updates.png` (the same with the equal-updates runs, once they exist) and `summary.md` to `outputs/spline-compute/`.

At a fixed budget and batch size, longer sequences also mean fewer optimizer updates. `--equal-updates` trains bins and DCT-only at FAST's budget with a smaller batch (23, 4, 2 and 1 at T = 25, 200, 400 and 800), so they take 10,000–14,600 steps like FAST. Outputs go to `outputs/spline-equal-updates/`; `plot_compute` draws them as stars when that folder exists. The 24 runs take about 2 hours on the M5.

```sh
caffeinate -i .venv-spline/bin/python -m experiments.spline.compute_sweep --equal-updates > outputs/spline-equal-updates/sweep.log 2>&1
```

### Inference speed

[latency.py](../../spline/latency.py) times the generation of one chunk at batch size 1 with the KV cache, generating as many tokens as the trained grid model did on average. Latency does not depend on the trained weights, so it uses freshly initialized models of the same size. It also plots the grid's logged training times. Run it while nothing else uses the GPU; it takes about 2 minutes and writes `inference_speed.png`, `summary.md` and `latency.json` to `outputs/spline-latency/`.

```sh
MPLCONFIGDIR=/tmp/fast-matplotlib-cache .venv-spline/bin/python -m experiments.spline.latency
```

### FAST decode policies

This is separate from the compute-matched runs. It keeps the grid's 10,000-step setup and changes only how a trained FAST model's output is decoded. [decoding.py](../../spline/decoding.py) adds two policies next to the official one, which turns an invalid sequence into all zeros. *Repair* drops broken bytes and pads or truncates to T coefficients. *Constrained* masks greedy decoding so the output must decode to exactly T coefficients. Neither file is imported by `train.py` or `sweep.py`.

Retrain one FAST configuration with the saved model, then score it under all three policies. This writes `decoding.json` next to the model:

```sh
.venv-spline/bin/python -m experiments.spline.train --tokenizer fast --timesteps 200 --seed 0 --save-model --output-root outputs/spline-decoding
.venv-spline/bin/python -m experiments.spline.decode_eval outputs/spline-decoding/fast-T200-seed0
```

`sh experiments/spline/run_decoding_after_grid.sh <PID>` waits for the given process, such as a running grid, to exit, then runs every T from 25 to 800 with seeds 0–2. All 18 runs take about 1.5 hours on the M5. Outputs are in `outputs/spline-decoding/` (Git-ignored).

Results and limitations are in the [experiment log](../../../docs/experiment-log/spline.md).

# Next experiment: FAST+ on held-out ALOHA actions

## Tokenizer smoke test

The deterministic [smoke test](smoke_fast.py) uses the official FAST+ processor at revision `ec4d7aa71691cac0b8bed6942be45684db2110f4`. Its source was inspected before using `trust_remote_code=True`; the script checks the reviewed source hash before loading. From the repository root, with `uv` and Python 3.14:

```sh
UV_CACHE_DIR=/tmp/fast-uv-cache uv venv /tmp/fast-smoke-venv --python "$(command -v python3)"
UV_CACHE_DIR=/tmp/fast-uv-cache uv pip install --python /tmp/fast-smoke-venv/bin/python 'transformers==4.57.1' 'scipy==1.16.3' 'numpy==2.3.4'
HF_HOME=/tmp/fast-hf-cache /tmp/fast-smoke-venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="physical-intelligence/fast", revision="ec4d7aa71691cac0b8bed6942be45684db2110f4", allow_patterns=["processing_action_tokenizer.py", "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"], local_dir="/tmp/fast-official-checkpoint")'
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /tmp/fast-smoke-venv/bin/python experiments/smoke_fast.py --model-dir /tmp/fast-official-checkpoint
```

Verified on an arm64 Mac with Python 3.14.6: two 50×14 chunks decoded to the same shape, with 84 and 74 tokens; MSE was 0.000255 and 0.000233. This is a synthetic round-trip check, not a dataset result. No PyTorch or CUDA is needed.

## Scope and verified data

Our proposed minimum experiment is an offline action-codec comparison, not a full VLA or an exact reproduction of a paper experiment. Use [LeRobot's simulated ALOHA transfer-cube human dataset](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human) pinned to revision `6a43d500f101255823a9d2b9dc244eeb01a2cd31`. We checked its `meta/info.json`: LeRobot v3, 50 episodes, 20,000 frames, 50 Hz, `action` as 14 `float32` values, and `episode_index`/`frame_index` fields. Three `data/chunk-000/file-*.parquet` files are 1,043,784, 1,031,127, and 186,569 bytes (2,261,480 bytes total). Download these and the metadata only; the video files are unnecessary. The public dataset card still displays v2 paths, so rely on the pinned v3 metadata and inspect actual Parquet columns before writing the loader. Dataset results have not yet been recorded here.

## Protocol

1. Load actions and episode/frame indices; sort within episodes and reject missing/duplicate frames. Use episodes 0–39 for training, 40–44 for validation, and 45–49 for test. Form nonoverlapping 50-frame (one-second) chunks **within** each episode. Never let a chunk cross an episode boundary.
2. Fit per-action-dimension 1st and 99th percentiles on **training actions only**; affine-map those quantiles to `[-1, 1]`. Apply the same map to all splits. Record how many validation/test values lie outside that interval, then clip **both** tokenizer inputs identically to `[-1, 1]`. Compute primary normalized error against the original, pre-clipping normalized actions so clipping loss is counted; keep raw-space error as a secondary metric, including the gripper dimensions.
3. Compare official, frozen [FAST+](https://huggingface.co/physical-intelligence/fast/tree/ec4d7aa71691cac0b8bed6942be45684db2110f4) at its released scale 10 with a 256-uniform-bin **per dimension, per timestep** baseline using the same normalized data. Native binning takes 50×14 = 700 tokens/chunk; FAST+ has variable length. Decode each method to the original 50×14 array. For a token-budget comparison, subsample baseline timesteps at preset rates and interpolate between decoded time samples. Subsampling changes the temporal resolution available to the baseline; state that trade-off explicitly. Select any rate or hyperparameter on validation, then evaluate test once. State whether comparison is at matched error, matched token count, or native settings; do not call 256-bin-only versus FAST+ a matched-rate test. These token counts use different vocabularies and do not by themselves measure autoregressive runtime or policy quality.
4. Plot test-set token count against normalized reconstruction MSE and MAE. Report mean, median, and 90th-percentile tokens; MSE/MAE and maximum absolute error per chunk and per dimension; and representative original/reconstructed trajectories. Aggregate uncertainty over **episodes** (five test episodes), not overlapping chunks. Save exact dataset SHA, tokenizer SHA, split, quantiles, and code revision with results.

## Optional original analysis (after the minimum comparison)

For each held-out chunk, compute the fraction of its DCT energy in coefficients above one-quarter of the Nyquist frequency. Split chunks at the median of that fraction (set using validation, not test). Compare the FAST+/binning rate–distortion gap between low- and high-frequency groups, and check errors on the two grippers separately. The hypothesis is that sharp transitions reduce FAST's compression advantage, but this is an experiment, not a finding.

## Prediction check and fallback

The paper's small synthetic example asks a transformer to predict a cubic spline through four input points, varying target sampling from 25 to 800 steps without changing the underlying function. Only after the codec comparison and poster essentials are secure, consider a small predictor at a few rates with the same train/test functions, model capacity, optimizer, training steps, and evaluation seeds for FAST tokens versus per-step bins. Report prediction MSE and token count separately from reconstruction MSE. This would test a learning effect but still not robot task success; call it a Fig. 3 reproduction only if the setup is adequately matched. It is reasonable to defer this to the report or omit it if quiz and other coursework compete for time. If ALOHA loading or access blocks progress, perform the codec comparison on fixed-seed smooth and discontinuous synthetic chunks; clearly label it a fallback rather than a robot-data result.

## What the results cannot show

FAST+'s training mixture includes ALOHA (paper Appendix A), so this dataset does not establish unseen-robot generalization. Compression and reconstruction alone do not demonstrate better action prediction, robot task success, or the paper's large-scale VLA training-speed result. Full VLA training is outside this proposal's scope.

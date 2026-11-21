# Running the ALOHA experiments

Run commands from the repository root. The [experiment log](../docs/experiment-log.md) records setups and results; the [codec report](../results/aloha-codec-report.md) covers the earlier FAST+ comparison.

## One-time setup

Install `uv` and use Python 3.14. Create the environment if it does not already exist; the cache and environment live in `/tmp` and may need to be recreated after a restart.

```sh
UV_CACHE_DIR=/tmp/fast-uv-cache uv venv /tmp/fast-smoke-venv --python "$(command -v python3)"
UV_CACHE_DIR=/tmp/fast-uv-cache uv pip install --python /tmp/fast-smoke-venv/bin/python 'numpy==2.3.4' 'scipy==1.16.3' 'pyarrow==26.0.1' 'transformers==4.57.1' 'tokenizers==0.22.2' 'matplotlib==3.11.2'
HF_HOME=/tmp/fast-hf-cache /tmp/fast-smoke-venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="lerobot/aloha_sim_transfer_cube_human", repo_type="dataset", revision="6a43d500f101255823a9d2b9dc244eeb01a2cd31", allow_patterns=["data/chunk-000/*.parquet"], local_dir="data/aloha_sim_transfer_cube_human")'
HF_HOME=/tmp/fast-hf-cache /tmp/fast-smoke-venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="physical-intelligence/fast", revision="ec4d7aa71691cac0b8bed6942be45684db2110f4", allow_patterns=["processing_action_tokenizer.py", "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"], local_dir="/tmp/fast-official-checkpoint")'
```

Only the action shards are downloaded; videos are unnecessary. The processor source is checked against a reviewed hash before execution. Data and generated outputs are Git-ignored.

## Run and change the BPE experiment

```sh
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /tmp/fast-smoke-venv/bin/python experiments/bpe_ablation.py --output outputs/bpe-ablation/my-run.json
```

The default is DCT scale 10 and BPE vocabulary size 1024. To try another setting, add `--scale 8` or `--vocab-size 512` and choose a **new** output path; the script refuses to overwrite a run. Use `--help` for other paths. Each JSON records the settings, source and data hashes, dependencies, quantiles, and per-chunk measurements. Record the question, change, outcome, and limitations in the [experiment log](../docs/experiment-log.md).

Train episodes are 0–39, validation 40–44, and test 45–49. Normalization is fitted on train only. The earlier comparison already inspected the test episodes, so they are no longer an untouched final evaluation set. A different scale requires a newly fitted BPE vocabulary; the script does this automatically. Use the same episode split and normalization when comparing settings.

## Run the ALOHA analysis

The validation sweep fits dataset-specific FAST at scales 3, 5, 8, 10, 15, and 20 and compares it with binning at eight sampling strides. It writes metrics, a rate–distortion plot, a token histogram, per-episode errors, and the worst reconstructed chunk. It requires a new output directory on every run:

```sh
MPLCONFIGDIR=/tmp/fast-matplotlib-cache HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /tmp/fast-smoke-venv/bin/python experiments/aloha_analysis.py --output-dir outputs/aloha-analysis-my-run
```

## Earlier comparison and smoke test

The [codec script](compare_aloha_codecs.py) compares FAST+ against per-frame and subsampled bins. Run `python experiments/compare_aloha_codecs.py --help` in an environment with the dependencies above plus Matplotlib for its validation and test options. Its test run requires a matching validation JSON. The [smoke test](smoke_fast.py) checks a synthetic FAST+ round trip:

```sh
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /tmp/fast-smoke-venv/bin/python experiments/smoke_fast.py --model-dir /tmp/fast-official-checkpoint
```

The exploratory spline pilot is separate work; its FAST predictions frequently failed to decode, so it does not yet establish a prediction advantage.

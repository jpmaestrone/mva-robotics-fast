# ALOHA setup

Run commands from the repository root. Install `uv` and use Python 3.14. Create the environment if it does not already exist; the cache and environment are in `/tmp` and may need to be recreated after a restart.

```sh
UV_CACHE_DIR=/tmp/fast-uv-cache uv venv /tmp/fast-smoke-venv --python "$(command -v python3)"
UV_CACHE_DIR=/tmp/fast-uv-cache uv pip install --python /tmp/fast-smoke-venv/bin/python 'numpy==2.3.4' 'scipy==1.16.3' 'pyarrow==26.0.1' 'transformers==4.57.1' 'tokenizers==0.22.2' 'matplotlib==3.11.2'
HF_HOME=/tmp/fast-hf-cache /tmp/fast-smoke-venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="lerobot/aloha_sim_transfer_cube_human", repo_type="dataset", revision="6a43d500f101255823a9d2b9dc244eeb01a2cd31", allow_patterns=["data/chunk-000/*.parquet"], local_dir="data/aloha_sim_transfer_cube_human")'
HF_HOME=/tmp/fast-hf-cache /tmp/fast-smoke-venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="physical-intelligence/fast", revision="ec4d7aa71691cac0b8bed6942be45684db2110f4", allow_patterns=["processing_action_tokenizer.py", "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"], local_dir="/tmp/fast-official-checkpoint")'
```

Only action shards are downloaded; videos are unnecessary. The processor source is checked against a reviewed hash before execution. The [smoke test](../smoke_fast.py) checks a synthetic FAST+ round trip:

```sh
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /tmp/fast-smoke-venv/bin/python experiments/smoke_fast.py --model-dir /tmp/fast-official-checkpoint
```

Train episodes are 0–39, validation 40–44, and test 45–49. Normalization is fitted on train only. The earlier comparison already inspected the test episodes, so they are no longer an untouched final evaluation set.

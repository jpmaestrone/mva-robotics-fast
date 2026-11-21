# ALOHA setup

Run commands from the repository root. Install `uv` and use Python 3.14. Create the project environment if it does not already exist. The environment persists across restarts and is Git-ignored; `/tmp` caches and the processor checkpoint may need to be downloaded again.

```sh
UV_CACHE_DIR=/tmp/fast-uv-cache uv venv .venv-aloha --python "$(command -v python3)"
UV_CACHE_DIR=/tmp/fast-uv-cache uv pip install --python .venv-aloha/bin/python 'numpy==2.3.4' 'scipy==1.16.3' 'pyarrow==26.0.1' 'transformers==4.57.1' 'tokenizers==0.22.2' 'matplotlib==3.11.2' 'jupyterlab==4.6.6' 'ipykernel==7.4.0'
HF_HOME=/tmp/fast-hf-cache .venv-aloha/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="lerobot/aloha_sim_transfer_cube_human", repo_type="dataset", revision="6a43d500f101255823a9d2b9dc244eeb01a2cd31", allow_patterns=["data/chunk-000/*.parquet", "meta/info.json"], local_dir="data/aloha_sim_transfer_cube_human")'
HF_HOME=/tmp/fast-hf-cache .venv-aloha/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="physical-intelligence/fast", revision="ec4d7aa71691cac0b8bed6942be45684db2110f4", allow_patterns=["processing_action_tokenizer.py", "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"], local_dir="/tmp/fast-official-checkpoint")'
```

Only action shards and metadata are downloaded; videos are unnecessary. The processor source is checked against a reviewed hash before execution. The [smoke test](../../aloha/smoke_fast.py) checks a synthetic FAST+ round trip:

```sh
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-aloha/bin/python experiments/aloha/smoke_fast.py --model-dir /tmp/fast-official-checkpoint
```

Train episodes are 0–39, validation 40–44, and test 45–49. Normalization is fitted on train only. The earlier comparison already inspected the test episodes, so they are no longer an untouched final evaluation set.

## Notebook (optional)

Register the named kernel for your user account, then launch JupyterLab from the repository root:

```sh
.venv-aloha/bin/python -m ipykernel install --user --name mva-fast-aloha --display-name 'Python (MVA FAST ALOHA)'
.venv-aloha/bin/jupyter lab experiments/aloha/aloha.ipynb
```

Run the [codec comparison](aloha-codecs.md) and [sweep](aloha-rate-distortion.md) first to generate the saved results the notebook reads. Select **Python (MVA FAST ALOHA)** in JupyterLab. If you move the repository or recreate the environment elsewhere, register the kernel again so its Python path is updated.

# LIBERO policy rollout on a Mac

This exploratory rollout uses the community [PulseVLA-LIBERO](https://huggingface.co/verapulse/pulsevla-libero-0.5b) policy, not a FAST-trained policy. It runs one LIBERO-Object task on the CPU and saves a GIF and result. Tested on an Apple M5 Pro with Python 3.10.20; this custom integration is not the policy authors' benchmark evaluation.

First complete the [simulator setup](libero-setup.md), then from the repository root:

```sh
UV_CACHE_DIR=/tmp/fast-uv-cache uv venv .venv-libero-policy --python 3.10
UV_CACHE_DIR=/tmp/fast-uv-cache uv pip install --python .venv-libero-policy/bin/python \
  'numpy==1.26.4' 'mujoco==3.2.3' 'robosuite==1.4.1' \
  'bddl==1.0.1' 'easydict==1.9' 'cloudpickle==2.1.0' \
  'gym==0.25.2' 'torch==2.11.0' 'pyyaml==6.0.2' \
  'imageio==2.35.1' 'matplotlib==3.8.4' 'future==0.18.2' \
  'safetensors==0.7.0' 'tokenizers==0.22.2' 'huggingface-hub==1.33.0'
HF_HOME=/tmp/fast-hf-cache .venv-libero-policy/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="verapulse/pulsevla-libero-0.5b", revision="f85a37fbd3fe724c3067d4bd0a6a531ca5b3a1c4", allow_patterns=["*.py", "*.json", "smolvla/**", "*.safetensors"], local_dir="models/pulsevla-libero")'
```

The checkpoint is about 2.1 GB. Run an episode:

```sh
LIBERO_CONFIG_PATH="$PWD/data/libero-config" PYTHONPATH="$PWD/data/libero:$PWD/models/pulsevla-libero" \
  .venv-libero-policy/bin/python experiments/libero/rollout_policy.py
```

The script uses task 0, initial state 0, seed 1, and up to 280 actions, replanning every ten. Add `--initial-state 1` or `--initial-state 2` to try other fixed states; `--max-steps 20` makes a shorter check. Each state and seed has its own directory under `outputs/libero-policy/`, with a GIF, executed actions, and result JSON. Repeating the same state and seed replaces its files.

Open the [LIBERO notebook](../../libero/libero.ipynb) to inspect saved episodes and actions. It uses the existing [ALOHA notebook environment](../aloha/aloha-setup.md); run the policy separately using the command above. A few attempts are not a success-rate estimate. The custom adapter and macOS dependencies differ from the policy's published evaluation, so its reported benchmark numbers do not validate this setup.

# LIBERO policy rollout on a Mac

This exploratory rollout uses the community [PulseVLA-LIBERO](https://huggingface.co/verapulse/pulsevla-libero-0.5b) policy, not a FAST-trained policy. It runs LIBERO-Object tasks on the CPU and saves a GIF and result. Tested on an Apple M5 Pro with Python 3.10.20; this custom integration is not the policy authors' benchmark evaluation.

First complete the [simulator setup](libero-setup.md), then from the repository root:

```sh
UV_CACHE_DIR=/tmp/fast-uv-cache uv venv .venv-libero-policy --python 3.10
UV_CACHE_DIR=/tmp/fast-uv-cache uv pip install --python .venv-libero-policy/bin/python \
  'numpy==1.26.4' 'mujoco==3.2.3' 'robosuite==1.4.1' \
  'bddl==1.0.1' 'easydict==1.9' 'cloudpickle==2.1.0' \
  'gym==0.25.2' 'torch==2.11.0' 'pyyaml==6.0.2' \
  'imageio==2.35.1' 'matplotlib==3.8.4' 'future==0.18.2' \
  'safetensors==0.7.0' 'tokenizers==0.22.2' 'huggingface-hub==0.36.2' \
  'transformers==4.57.1'
HF_HOME=/tmp/fast-hf-cache .venv-libero-policy/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="verapulse/pulsevla-libero-0.5b", revision="f85a37fbd3fe724c3067d4bd0a6a531ca5b3a1c4", allow_patterns=["*.py", "*.json", "smolvla/**", "*.safetensors"], local_dir="models/pulsevla-libero")'
HF_HOME=/tmp/fast-hf-cache .venv-libero-policy/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="physical-intelligence/fast", revision="ec4d7aa71691cac0b8bed6942be45684db2110f4", allow_patterns=["processing_action_tokenizer.py", "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"], local_dir="/tmp/fast-official-checkpoint")'
```

The checkpoint is about 2.1 GB. Run an episode:

```sh
LIBERO_CONFIG_PATH="$PWD/data/libero-config" PYTHONPATH="$PWD/data/libero:$PWD/models/pulsevla-libero" \
  .venv-libero-policy/bin/python experiments/libero/rollout_policy.py
```

The script defaults to LIBERO-Object task 0, initial state 0, seed 1, and up to 280 actions, replanning every ten. To compare baseline and FAST+ on states 0–4:

```sh
for initial_state in 0 1 2 3 4; do
  for codec in baseline fast; do
    HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LIBERO_CONFIG_PATH="$PWD/data/libero-config" PYTHONPATH="$PWD/data/libero:$PWD/models/pulsevla-libero" \
      .venv-libero-policy/bin/python experiments/libero/rollout_policy.py --codec "$codec" --initial-state "$initial_state"
  done
done
```

`--max-steps 20` makes a shorter check. Each task, mode, state, and seed has its own directory under `outputs/libero-paired/`, with a GIF, predicted and executed actions, and result JSON. Repeating the same settings replaces its files. Older outputs remain in their original directories.

To repeat the comparison on tasks 0–2, initial states 0–1, and seeds 1–2, use a separate output directory:

```sh
for task_id in 0 1 2; do
  for seed in 1 2; do
    for initial_state in 0 1; do
      for codec in baseline fast; do
        HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        LIBERO_CONFIG_PATH="$PWD/data/libero-config" PYTHONPATH="$PWD/data/libero:$PWD/models/pulsevla-libero" \
          .venv-libero-policy/bin/python experiments/libero/rollout_policy.py --task-id "$task_id" --seed "$seed" --initial-state "$initial_state" --codec "$codec" --output-dir outputs/libero-multitask || break 4
      done
    done
  done
done
```

These three LIBERO-Object tasks use different objects in the same pick-and-place setting. [Inspect the multi-task results](../../libero/libero-multi-task.ipynb) in the notebook; incomplete pairs are marked. To inspect new default-output runs, change its `output_dir` to `root / 'outputs/libero-paired'`. The other [LIBERO notebook](../../libero/libero-single-task.ipynb) reads the earlier single-task runs.

The policy predicts 50 actions and executes the first ten before replanning. FAST+ compresses those ten after policy denormalization, using the action space's nominal `[-1, 1]` range as a fixed identity scale. Values outside that range are **not clipped** by this experiment and are counted in the result; neither are decoded values clipped by the experiment. The simulator's controller applies its own limits. Token counts cover full ten-step chunks, including any unused tail when an episode finishes mid-chunk. MSE and maximum error compare only executed actions with the original predictions in that same run. Both modes receive the same state and seed, but their closed-loop trajectories can diverge.

Open the [LIBERO notebook](../../libero/libero-single-task.ipynb) to inspect saved episodes and actions. It uses the existing [ALOHA notebook environment](../aloha/aloha-setup.md); run the policy separately using the command above. A few attempts are not a success-rate estimate. The custom adapter and macOS dependencies differ from the policy's published evaluation, so its reported benchmark numbers do not validate this setup.

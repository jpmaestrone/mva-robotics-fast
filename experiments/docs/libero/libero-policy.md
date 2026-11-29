# LIBERO policy rollout on a Mac

This exploratory rollout uses the community [PulseVLA-LIBERO](https://huggingface.co/verapulse/pulsevla-libero-0.5b) policy, not a FAST-trained policy. It runs LIBERO-Object, Spatial, or Goal tasks on the CPU and saves a GIF and result. Tested on an Apple M5 Pro with Python 3.10.20; this custom integration is not the policy authors' benchmark evaluation.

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
HF_HOME=/tmp/fast-hf-cache .venv-libero-policy/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="physical-intelligence/fast", revision="ec4d7aa71691cac0b8bed6942be45684db2110f4", allow_patterns=["processing_action_tokenizer.py", "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"], local_dir="models/fast-official-checkpoint")'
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
      .venv-libero-policy/bin/python experiments/libero/rollout_policy.py --codec "$codec" --initial-state "$initial_state" \
        --fast-model-dir models/fast-official-checkpoint
  done
done
```

`--max-steps 20` makes a shorter check. Each suite, task, mode, state, and seed has its own directory under `outputs/libero-paired/`, with a GIF, predicted and executed actions, and result JSON. Repeating the same settings replaces its files. Older outputs remain in their original directories.

To repeat the comparison on tasks 0–2, initial states 0–1, and seeds 1–2, use a separate output directory:

```sh
for task_id in 0 1 2; do
  for seed in 1 2; do
    for initial_state in 0 1; do
      for codec in baseline fast; do
        HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        LIBERO_CONFIG_PATH="$PWD/data/libero-config" PYTHONPATH="$PWD/data/libero:$PWD/models/pulsevla-libero" \
        .venv-libero-policy/bin/python experiments/libero/rollout_policy.py --task-id "$task_id" --seed "$seed" --initial-state "$initial_state" --codec "$codec" \
          --fast-model-dir models/fast-official-checkpoint --output-dir outputs/libero-multitask || break 4
      done
    done
  done
done
```

These three LIBERO-Object tasks use different objects in the same pick-and-place setting. To run the bowl task from Spatial and the drawer task from Goal, on states 0–2 and seeds 1–2:

```sh
for suite in libero_spatial libero_goal; do
  for seed in 1 2; do
    for initial_state in 0 1 2; do
      for codec in baseline fast; do
        HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        LIBERO_CONFIG_PATH="$PWD/data/libero-config" PYTHONPATH="$PWD/data/libero:$PWD/models/pulsevla-libero" \
        .venv-libero-policy/bin/python experiments/libero/rollout_policy.py --suite "$suite" --seed "$seed" --initial-state "$initial_state" --codec "$codec" \
          --fast-model-dir models/fast-official-checkpoint --output-dir outputs/libero-varied || break 4
      done
    done
  done
done
```

Task 0 is the default; `--task-id` selects another. The default episode limits are 280 actions for Object and Spatial, and 300 for Goal. [Inspect the multi-task results](../../libero/libero-multi-task.ipynb) in the notebook; it reads `outputs/libero-multitask/` and `outputs/libero-varied/` and marks incomplete pairs. The other [LIBERO notebook](../../libero/libero-single-task.ipynb) reads earlier single-task runs.

The policy predicts 50 actions and executes the first ten before replanning. In these scale-10 runs, FAST+ compresses those ten after policy denormalization at identity scale. The script counts out-of-range values and leaves clipping to the simulator. Token counts cover full ten-step chunks, including any unused tail when an episode finishes mid-chunk. MSE and maximum error compare commands sent to the simulator with the raw predictions from that run. Both modes receive the same state and seed, and their closed-loop trajectories can diverge.

To compare reconstruction on the same complete chunks with full-rate 256-bin encoding and an evenly spaced nine-step variant, run:

```sh
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-libero-policy/bin/python experiments/libero/compare_action_codecs.py --input-dir outputs/libero-multitask \
    --fast-model-dir models/fast-official-checkpoint --fast-scale 80 --output outputs/libero-varied-bin-calibration.json
```

The bin codecs clip inputs to `[-1, 1]`, and their MSE includes clipping. The nine-step variant interpolates the omitted step. Scale 80 was selected on these Object actions to approach the full-rate bin MSE. The trajectories used for this offline comparison came from the released scale-10 rollouts. Token counts use different vocabularies and do not measure bits or inference time.

For the Spatial and Goal chunks, use the same command with `--input-dir outputs/libero-varied --output outputs/libero-varied-codecs.json`.

## Shared-clipping comparison

Run the six-episode pilot followed by the 24-episode evaluation:

```sh
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
LIBERO_CONFIG_PATH="$PWD/data/libero-config" PYTHONPATH="$PWD/data/libero:$PWD/models/pulsevla-libero" \
  .venv-libero-policy/bin/python experiments/libero/run_codec_rollouts.py
```

Use a terminal session with macOS graphics access. If the checkout moved, regenerate the existing local simulator config from the current checkout with `LIBERO_CONFIG_PATH="$PWD/data/libero-config" PYTHONPATH="$PWD/data/libero" .venv-libero-policy/bin/python -c 'from libero.libero import set_libero_default_path; set_libero_default_path()'`. With `--output-dir`, a rerun can keep an earlier output tree intact.

The pilot uses state 5 and seed 5 on Spatial task 0 and Goal task 0. Evaluation crosses states 3 and 4 with seeds 3 and 4 on both tasks. Each setting uses bounded original actions, FAST+ scale 80 with the released vocabulary, and full-rate 256-bin reconstruction. All three arms clip denormalized predictions and reconstructed commands to `[-1, 1]`. The runner verifies that starts and first raw chunks match, artifacts are complete, and commands satisfy the protocol before counting outcomes. Pilot episodes are kept out of the evaluation.

The runner saves the manifest, separate pilot and evaluation summaries, and episode arrays, GIFs and logs in `outputs/libero-codec-rollouts/`. In the episode JSON, `action_mse` uses the raw prediction and `codec_action_mse` uses the bounded codec input. Clip counts cover the action prefix sent to the simulator. The evaluation also writes `eval/same-input-codecs.json`, which compares both codecs on the same complete bounded chunks from the original-action trajectories.

## Inspect saved rollouts in Jupyter

From the repository root, use the [ALOHA notebook environment](../aloha/aloha-setup.md) to start JupyterLab:

```sh
.venv-aloha/bin/python -m ipykernel install --sys-prefix --name mva-fast-aloha --display-name 'Python (MVA FAST ALOHA)'
JUPYTER_PREFER_ENV_PATH=1 .venv-aloha/bin/python -m jupyterlab \
  experiments/libero/libero-multi-task.ipynb
```

Select **Python (MVA FAST ALOHA)** and run all cells. The [multi-task notebook](../../libero/libero-multi-task.ipynb) shows the shared-clipping evaluation first, with a separate pilot summary, a matched-run viewer, action and error traces, and the same-input reconstruction comparison. Its default view shows the Spatial state 3, seed 3 terminal frames. Change the selection or set `show_gifs = True` in that cell to watch the rollouts. The earlier scale-10 pairs appear below.

Open the [single-task notebook](../../libero/libero-single-task.ipynb) from the JupyterLab file browser to inspect the earlier Object task 0 baseline episodes and scale-10 pairs. Both notebooks read Git-ignored files from `outputs/`. On a fresh checkout, copy the saved outputs or use the commands above to generate them.

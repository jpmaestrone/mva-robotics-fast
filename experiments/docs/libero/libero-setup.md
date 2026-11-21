# LIBERO simulator smoke test

This runs one LIBERO-10 task for ten no-op steps and saves a camera frame. It uses no policy or robot. Tested on Apple M5 Pro, macOS 26.6.2, and Python 3.10.20; this is an exploratory macOS setup, not the authors' supported policy workflow.

From the repository root, with Git, `uv`, and Python 3.10 available:

```sh
mkdir -p data
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git data/libero
git -C data/libero checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
UV_CACHE_DIR=/tmp/fast-uv-cache uv venv .venv-libero --python 3.10
UV_CACHE_DIR=/tmp/fast-uv-cache uv pip install --python .venv-libero/bin/python \
  'numpy==1.26.4' 'mujoco==3.2.3' 'robosuite==1.4.1' \
  'bddl==1.0.1' 'easydict==1.9' 'cloudpickle==2.1.0' \
  'gym==0.25.2' 'torch==2.2.2' 'pyyaml==6.0.2' \
  'imageio==2.35.1' 'matplotlib==3.8.4' 'future==0.18.2'
```

Run from the repository root:

```sh
LIBERO_CONFIG_PATH="$PWD/data/libero-config" PYTHONPATH="$PWD/data/libero" \
  .venv-libero/bin/python experiments/libero/smoke_libero.py
```

On first run, answer `n` to the dataset-location prompt. A warning about the missing datasets directory is expected: demonstrations are not needed. The frame is saved to `outputs/libero-smoke/frame.png`. macOS graphics access is required; a restricted sandbox can prevent rendering. The source, environment, configuration, and output are Git-ignored.

For policy rollouts, see [openpi's LIBERO example](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md). Its documented workflow targets Linux with an NVIDIA GPU; this smoke test does not run or evaluate a policy.

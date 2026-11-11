# FAST — MVA Robotics

Course project by Juan Pedro Maestrone and Pedro Pertusso, based on
paper #29: [FAST: Efficient Action Tokenization for Vision-Language-Action
Models](https://arxiv.org/abs/2501.09747).

**Poster session:** 3 December 2026.

## Initial project question

How does FAST's representation of robot action sequences compare with
simple per-timestep binning as action frequency increases?

We plan to reproduce a focused part of the paper, evaluate token
count and reconstruction quality, and, if feasible, compare action
prediction using a small model. The precise scope will be discussed
with the course teachers on 12 November.

## Project files

- `references/`: source links and local paper copy.
- `docs/`: reading notes and a one-page project plan.
- `src/`: our implementations.
- `experiments/`: scripts and experiment configurations.
- `results/`: small reproducible tables and figures.

## Verified local setup (11 November 2026)

On this Apple Silicon Mac, `uname -m` returned `arm64`, macOS is 26.6.2, Python is 3.14.6, and `/opt/homebrew/bin/tectonic` is installed. No CUDA or PyTorch was used. The official FAST+ processor at Hugging Face revision `ec4d7aa71691cac0b8bed6942be45684db2110f4` was inspected before executing its remote code. Its `processing_action_tokenizer.py` SHA-256 is `6f021ca1f4c1b194ab6fa399d80baf3d642eadb17efb8f73301e4ac401522c20`; the smoke script checks this hash before loading it.

The following commands reproduce the **small synthetic tokenizer smoke test**. They install packages and the five tokenizer files to `/tmp`; no robot dataset, model weights, or training run is needed. Run from this repository root. The first two steps need internet access; the last is offline.

```sh
UV_CACHE_DIR=/tmp/fast-uv-cache uv venv /tmp/fast-smoke-venv --python /opt/homebrew/bin/python3
UV_CACHE_DIR=/tmp/fast-uv-cache uv pip install --python /tmp/fast-smoke-venv/bin/python 'transformers==4.57.1' 'scipy==1.16.3' 'numpy==2.3.4'
HF_HOME=/tmp/fast-hf-cache /tmp/fast-smoke-venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="physical-intelligence/fast", revision="ec4d7aa71691cac0b8bed6942be45684db2110f4", allow_patterns=["processing_action_tokenizer.py", "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"], local_dir="/tmp/fast-official-checkpoint")'
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /tmp/fast-smoke-venv/bin/python experiments/smoke_fast.py --model-dir /tmp/fast-official-checkpoint
```

We read the [official source](https://huggingface.co/physical-intelligence/fast/blob/ec4d7aa71691cac0b8bed6942be45684db2110f4/processing_action_tokenizer.py) and its config first: it performs a SciPy DCT/IDCT, rounds coefficients, and encodes/decodes them with the packaged BPE tokenizer. The `trust_remote_code=True` call executes that source from the pinned local snapshot; review the source again if the revision changes. Transformers prints an informational warning that no neural-network backend is installed; none is needed for this tokenizer.

Observed output from the deterministic 2×50×14 smooth chunks: decoded shape `2×50×14`; token counts `[84, 74]` versus 700 per-timestep-bin tokens per chunk; per-chunk normalized MSE `[0.00025543, 0.00023305]`; maximum absolute error `0.06298`. These are synthetic smoke-test values, not paper reproduction results. The test checks shapes, integer token sequences, finite decoding, and an MSE sanity threshold.

Compile the teacher proposal with `tectonic -X compile docs/project-plan.tex --outdir docs` (first run may fetch TeX resources). On this machine, the final rebuild used `tectonic -X compile --only-cached docs/project-plan.tex --outdir docs`. The resulting `docs/project-plan.pdf` was checked to be one A4 page and visually inspected. See `docs/reading-notes.md` for the paper summary and `experiments/README.md` for the next measured experiment.

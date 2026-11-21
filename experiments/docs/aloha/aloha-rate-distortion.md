# ALOHA compression–accuracy sweep

After [setup](aloha-setup.md), run from the repository root:

```sh
MPLCONFIGDIR=/tmp/fast-matplotlib-cache HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-aloha/bin/python experiments/aloha/aloha_analysis.py --output-dir outputs/aloha-analysis-my-run
```

The validation sweep fits dataset-specific FAST at scales 3, 5, 8, 10, 15, and 20, comparing it with binning at eight sampling strides. It writes metrics, a rate–distortion plot, a token histogram, per-episode errors, and the worst reconstructed chunk. Choose a new output directory for each run.

See the [experiment log](../../../docs/experiment-log/aloha.md) for results and limitations.

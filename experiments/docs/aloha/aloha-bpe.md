# ALOHA BPE ablation

After [setup](aloha-setup.md), run from the repository root:

```sh
HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-aloha/bin/python experiments/aloha/bpe_ablation.py --output outputs/bpe-ablation/my-run.json
```

The default is DCT scale 10 and BPE vocabulary size 1024. To try another setting, add `--scale 8` or `--vocab-size 512` and choose a **new** output path; the script refuses to overwrite a run. A different scale refits BPE automatically. Use `--help` for other paths.

The JSON records settings, source and data hashes, dependencies, quantiles, and chunk measurements. Record the question, change, outcome, and limitations in the [experiment log](../../../docs/experiment-log/aloha.md).

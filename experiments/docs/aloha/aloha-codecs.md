# ALOHA FAST+ versus binning

The [codec script](../../aloha/compare_aloha_codecs.py) compares FAST+ against per-frame and subsampled bins. After [setup](aloha-setup.md), run from the repository root:

```sh
MPLCONFIGDIR=/tmp/fast-matplotlib-cache HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --split validation --output-dir outputs/aloha-codec-validation
MPLCONFIGDIR=/tmp/fast-matplotlib-cache HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --split test --validation-results outputs/aloha-codec-validation/validation.json --output-dir outputs/aloha-codec-test
```

The test run requires matching validation provenance. The script overwrites existing output files, so choose different output directories to preserve previous runs. The notebook reads `outputs/aloha-codec-test/test.json` by default.

See the [codec report](../../../results/aloha-codec-report.md) for the protocol, results, and limitations.

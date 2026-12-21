# MVA Robotics report

The report follows the single-column ICML adaptation supplied in `references/mva-robotics-template`. Its source is split by section. The course style and bibliography files are included so it can also be compiled independently of the original template directory.

## Build

From the repository root:

```sh
cd docs/report
tectonic report.tex
```

Open `report.pdf` and check that it is within the strict eight-page limit, including references and the LLM declaration. The course expects five pages and allows extra space when needed. The T1 font encoding in `report.tex` allows Tectonic to use the Times fonts selected by the template.

## Evidence and figures

- Spline prediction: `outputs/spline/`, `outputs/spline-compute/`, `outputs/spline-equal-updates/` and `outputs/spline-latency/`. The 800-sample fixed-position baseline runs each used 228 optimizer updates at batch size 64. The follow-up used 14,618 at batch size 1. The decoding follow-up is documented in [the spline experiment log](../experiment-log/spline.md).
- Gates: the 48 tracked `results/frequency-sweep/outputs/gates-sweep/*/metrics.json` files. Training seeds share the same demonstrations within each frequency, but training chunk counts vary. The earlier overview's 118,720 chunks refer to 100 Hz.

  | Hz | Demonstrations retained | Training chunks |
  | ---: | ---: | ---: |
  | 10 | 1,862 | 117,320 |
  | 25 | 1,847 | 145,400 |
  | 50 | 1,867 | 117,600 |
  | 100 | 1,884 | 118,720 |

  At 25 Hz, rounding the chunk stride to two frames gives 12.5 chunk starts per second instead of the nominal ten. The hard pick-and-place results come from [the frequency sweep log](../experiment-log/frequency-sweep.md).
- ALOHA: `outputs/aloha-codec-test/test.json`, `outputs/aloha-insertion-held-out/test.json` and `outputs/bpe-ablation-validation/results.json`.
- SO100: `outputs/smolvla-so100-clipping/fine-tuned-0-100.json` and `outputs/smolvla-so100-overflow/fine-tuned.json`.
- LIBERO: `outputs/libero-codec-rollouts/eval/summary.json` and `same-input-codecs.json` from the same directory.

Most figures reuse the final poster vector artwork, exported with `rsvg-convert -f pdf1.5`. The gate illustration sits beside the results table, which reports the tracking errors and success rates across all frequencies. The LIBERO panel takes the last frame of each saved GIF for Spatial task 0, state 3, seed 3 in `outputs/libero-codec-rollouts/eval/libero_spatial/task-00/`. See the [poster figure sources](../../poster/README.md) for additional provenance.

The ALOHA comparison uses a shared legend and two panels of equal height. It plots saved episode means and reconstructs the first insertion test chunk from the pinned data and tokenizer, checking its token counts and MSE against the saved results. Regenerate it from the repository root with the existing ALOHA environment and local data and model checkpoint.

```sh
MPLCONFIGDIR=/tmp/fast-matplotlib-cache HF_HOME=/tmp/fast-hf-cache \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-aloha/bin/python -m docs.report.plot_aloha
```

The original experiments and their run instructions are linked from the [experiment overview](../../experiments/docs/overview.md). Some outputs are Git-ignored. The report uses the saved results without retraining the policies.

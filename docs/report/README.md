# When does FAST help with robot actions?

Juan Pedro Maestrone and Pedro Pertusso · MVA Robotics · December 2026

**[Read the report (PDF)](report.pdf)** · [Research poster](../../poster/poster.pdf) · [Experiment overview](../../experiments/docs/overview.md)

Our seven-page report studies how action tokenization affects trajectory prediction, compression and closed-loop control. It follows the MVA Robotics course template.

## Report files

| Path | Contents |
| --- | --- |
| [report.tex](report.tex) | Main LaTeX document, including the abstract and LLM-use declaration |
| [sections/](sections/) | Introduction, problem statement, methodology, results and conclusion |
| [figures/](figures/) | Report figures and the ALOHA figure-generation script |
| [references.bib](references.bib) | Bibliography |
| [template/](template/) | Course template and its LaTeX style dependencies |

## Build the report

Install [Tectonic](https://tectonic-typesetting.github.io/), then run from the repository root:

```sh
cd docs/report
tectonic -Z search-path=template report.tex
```

In VS Code, open [report.tex](report.tex) with the LaTeX Workshop extension and run **Build LaTeX project**. The file's magic comments select Tectonic and add the `template/` directory to its search path automatically. Tectonic must be on your editor's `PATH`.

The included template and figure files are sufficient to compile the PDF. The course expects a five-page report, with a strict maximum of eight pages, including references and the LLM-use declaration.

## Experiment sources

For experiment settings and run instructions, see the [experiment overview](../../experiments/docs/overview.md) and [experiment logs](../experiment-log/README.md). The following saved outputs support the results reported here. Paths beginning with `outputs/` refer to local experiment artifacts.

| Study | Results and provenance |
| --- | --- |
| Spline prediction | [Experiment log](../experiment-log/spline.md) · `outputs/spline/`, `outputs/spline-compute/`, `outputs/spline-equal-updates/`, `outputs/spline-latency/` |
| Gates and pick-and-place | [Experiment log](../experiment-log/frequency-sweep.md) · [48 gates runs](../../results/frequency-sweep/outputs/gates-sweep/) |
| ALOHA | [Experiment log](../experiment-log/aloha.md) · `outputs/aloha-codec-test/test.json`, `outputs/aloha-insertion-held-out/test.json`, `outputs/bpe-ablation-validation/results.json` |
| SmolVLA on SO100 | [Experiment log](../experiment-log/smolvla.md) · `outputs/smolvla-so100-clipping/fine-tuned-0-100.json`, `outputs/smolvla-so100-overflow/fine-tuned.json` |
| LIBERO | [Experiment log](../experiment-log/libero.md) · `outputs/libero-codec-rollouts/eval/summary.json`, `same-input-codecs.json` |

The gates training set is shared by the codecs within each control frequency. Its size varies across frequencies, as shown by the saved run metrics.

| Control frequency (Hz) | Demonstrations | Training chunks |
| ---: | ---: | ---: |
| 10 | 1,862 | 117,320 |
| 25 | 1,847 | 145,400 |
| 50 | 1,867 | 117,600 |
| 100 | 1,884 | 118,720 |

At 25 Hz, the stride is rounded to two frames, which gives 12.5 chunk starts per second instead of the nominal ten.

## Figures

Most figures use the [poster artwork](../../poster/README.md#figure-sources), converted to vector PDFs with `rsvg-convert -f pdf1.5`. The LIBERO panel uses the final frames from the three matched Spatial rollouts at state 3, seed 3.

The [ALOHA figure script](figures/plot_aloha.py) recreates the first held-out insertion chunk and checks its MSE and token counts against the saved test results. To regenerate that figure, run the following command from the repository root with the ALOHA environment, dataset and FAST+ checkpoint available locally.

```sh
MPLCONFIGDIR=/tmp/fast-matplotlib-cache HF_HOME=/tmp/fast-hf-cache \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-aloha/bin/python -m docs.report.figures.plot_aloha
```

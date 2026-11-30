# When does FAST help with robot actions?

Juan Pedro Maestrone and Pedro Pertusso · MVA Robotics · 3 December 2026

[Download the A1 portrait PDF](poster.pdf) · [Watch the 100 Hz gates rollouts](https://drive.google.com/drive/folders/1yl5Rir3cpcvFZR75wtDBjbCsWiHP6tHe?usp=sharing)

[![A1 research poster on FAST action tokenization](poster-preview.png)](poster.pdf)

Open [index.html](index.html) in Chromium. The text and tables are in the HTML, layout is in [poster.css](poster.css), and the figures are in [assets/](assets/).

## Export

Use Node.js with Playwright, Chromium, and Poppler (`pdfinfo` and `pdftoppm`) on your PATH. If you already have Playwright in a shared runtime, point `NODE_PATH` to its `node_modules` directory. Use `POSTER_CHROMIUM` for an installed Chrome or Chromium executable.

```sh
# From the repository root, if Playwright and its browser are missing:
npm install --prefix poster --no-save --package-lock=false playwright
cd poster && npx playwright install chromium
cd ..

node poster/render.mjs
```

The script checks that the PDF is one A1 portrait page (594 × 841 mm) and writes it with a 2,400 px preview to `outputs/poster/`. To refresh the copies linked above, run this from the repository root after checking the new export.

```sh
cp outputs/poster/poster.pdf outputs/poster/poster-preview.png poster/
```

## Figure sources

- **Control-frequency sweep.** The diagram shows the scripted expert on one evaluation state. The 100 Hz table summarizes the learned policies across three training seeds and 100 fixed evaluation states per run, with constrained decoding for FAST. [Frequency sweep log](../docs/experiment-log/frequency-sweep.md#28-nov-2026--gates-task-full-sweep-seeds-13)
- **Spline prediction.** The traces are from the same held-out curve at 25 and 800 samples, using matched training-token positions within each rate and seed 0. The separate median MSE sweep uses 10,000 updates per codec, with one seed at 400 and 800 samples. [Archived predictions](https://github.com/jpmaestrone/mva-robotics-fast/blob/9ce04ab838ad3ba08dd80bd79a1cc54f9160dc82/outputs/spline-compute/examples_equal_compute.png) · [Spline experiment log](../docs/experiment-log/spline.md)
- **ALOHA.** The four published rows use dataset-fitted FAST. The cube-transfer and insertion rows use the released FAST+ tokenizer on separate held-out episodes 45–49. [FAST Table I](https://arxiv.org/html/2501.09747v1#S6.SS2) · [Cube-transfer results](../results/aloha-codec-report.md) · [Insertion test](../docs/experiment-log/aloha.md#25-nov-2026--held-out-insertion-evaluation)
- **LIBERO.** The terminal frames show the matched Spatial task 0 rollout at state 3, seed 3. Success counts come from eight shared-clipping settings across Spatial and Goal, using a fixed PulseVLA checkpoint. [Shared-clipping follow-up](../docs/experiment-log/libero.md#29-nov-2026--fast-scale-80-and-full-rate-bins-with-shared-clipping)
- **SmolVLA on SO100.** The plot compares offline reconstructions of the fine-tuned policy's predictions from ten held-out episodes, using training min–max coding bounds. [SmolVLA experiment log](../docs/experiment-log/smolvla.md#clipping-bounds-fitted-on-training-actions)

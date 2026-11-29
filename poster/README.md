# MVA Robotics poster

Open [index.html](index.html) in Chromium to view the poster. Edit the text and method diagram in the HTML and the print layout in [poster.css](poster.css). The poster uses the finished figures in [assets/](assets/) for both viewing and export.

The poster is set to A1 portrait (594 × 841 mm), as specified for size in the [course project instructions](https://jcarpent.github.io/teaching/papers/). To change formats, edit `@page` and the matching `--paper` width in the CSS. The layout scales with the paper width. Inspect the export after changing the format.

## Export

Use Node.js with Playwright, Chromium, and Poppler (`pdfinfo` and `pdftoppm`) on your PATH. If you already have Playwright in a shared runtime, point `NODE_PATH` to its `node_modules` directory. Use `POSTER_CHROMIUM` for an installed Chrome or Chromium executable.

```sh
# From the repository root, if Playwright and its browser are missing:
npm install --prefix poster --no-save --package-lock=false playwright
cd poster && npx playwright install chromium
cd ..

node poster/render.mjs
```

The script checks that the PDF is one page at the configured print size and generates a 2,400 px preview. It writes both to `outputs/poster/`, a Git-ignored directory created by the export. The original export used Chrome 158 and Avenir Next.

## Figure sources

- **Control-frequency sweep.** Tracking error by control rate uses means across three training seeds from the full gates sweep. The chart shows the constrained FAST variant. See the [frequency sweep log](../docs/experiment-log/frequency-sweep.md#28-nov-2026--gates-task-full-sweep-seeds-13).
- **Spline prediction.** The chart shows median test MSE at 10,000 updates across sampling rates. At 400 and 800 samples the grid has one seed per codec. See the [spline log](../docs/experiment-log/spline.md#28-nov-2026--10000-step-grid).
- **ALOHA insertion.** The main chart shows episode and pooled means from the held-out insertion test. The inset shows the right gripper in episode 45, starting at frame 0. Normalization was fitted on episodes 0–39. See the [ALOHA experiment log](../docs/experiment-log/aloha.md#25-nov-2026--held-out-insertion-evaluation).
- **LIBERO.** The montage and 24-pair table show the earlier scale-10 experiment. The montage uses Spatial task 0, state 2, seed 2. The shared-clipping summary covers eight fresh matched settings across Spatial and Goal and excludes the six pilot episodes. See the [scale-10 results](../docs/experiment-log/libero.md#21-nov-2026--spatial-and-goal-paired-rollouts) and [shared-clipping follow-up](../docs/experiment-log/libero.md#29-nov-2026--fast-scale-80-and-full-rate-bins-with-shared-clipping).
- **SmolVLA on SO100.** The paired figure uses predictions from ten held-out episodes with training min–max coding bounds. See the [SmolVLA experiment log](../docs/experiment-log/smolvla.md#clipping-bounds-fitted-on-training-actions) and the [overflow comparison](../docs/experiment-log/smolvla.md#preserving-actions-outside-the-training-range).
- The method diagram adapts [Pertsch et al., Figure 4](https://arxiv.org/html/2501.09747v1#S5) and adds the ALOHA baseline path.

## Regenerate figures (optional)

Run `python poster/make_figures.py --learning-only` from the repository root with Matplotlib and Pillow to rebuild the spline and gates charts from the tracked logs. Run the script without that option to refresh the robot figures as well. Those figures use the original Git-ignored experiment outputs under `outputs/`.

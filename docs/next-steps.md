# Next steps

The remaining work for the poster and report. Completed results are in the [experiment log](experiment-log/README.md).

## Poster · 3 December 2026

- Review the latest A1 export together at print scale, then print the approved PDF. [Poster source and export instructions](../poster/README.md)
- Rehearse the presentation. Lead with the gates and spline results, then explain what the ALOHA and SO100 reconstruction tests and the paired LIBERO rollouts measure. Keep the SO100 out-of-range figure handy for questions. [Experiment overview](../experiments/docs/overview.md) · [SO100 overflow comparison](experiment-log/smolvla.md#preserving-actions-outside-the-training-range)

## Report · 18 December 2026

- Agree on the outline and divide the writing for the 5–8 page report. Use the course LaTeX template when available. Start from the experiment overview and link to the run guides for reproducibility details. [Course instructions](https://jcarpent.github.io/teaching/papers/) · [Experiment overview](../experiments/docs/overview.md)
- Use spline and gates to explain the learning results. Include the DCT-only ablation and discuss the spline decode failures and the limits of the gates simulation. Use held-out ALOHA and paired SO100 for reconstruction, with tokens per chunk for ALOHA and estimated bits per chunk for SO100. [Spline log](experiment-log/spline.md) · [Frequency sweep log](experiment-log/frequency-sweep.md) · [ALOHA results](experiment-log/aloha.md#25-nov-2026--held-out-insertion-evaluation) · [SO100 results](experiment-log/smolvla.md#clipping-bounds-fitted-on-training-actions)
- For LIBERO, report success counts across the eight fresh shared-clipping settings and reconstruction MSE and token counts on the 97 identical bounded chunks. Use the three Spatial terminal frames to illustrate the setting where the bounded-original run reached the step cap. State the scope of two tasks and one fixed checkpoint, and keep the pilot separate. [LIBERO follow-up](experiment-log/libero.md#29-nov-2026--fast-scale-80-and-full-rate-bins-with-shared-clipping)

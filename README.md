# FAST — MVA Robotics

Juan Pedro Maestrone and Pedro Pertusso · Poster: 3 December 2026

Course project on paper #29, [FAST: Efficient Action Tokenization for Vision-Language-Action Models](https://arxiv.org/abs/2501.09747).

**Proposed question:** On held-out 50 Hz robot actions, how many tokens does FAST+ save over per-timestep binning at comparable reconstruction error? Our first evaluation concerns action compression, not robot task success or a reproduction of the paper's policy experiments.

- [One-page proposal](docs/project-plan.pdf)
- [Paper notes](docs/reading-notes.md)
- [Experiment plan and smoke test setup](experiments/README.md)

Build the proposal with `tectonic -X compile docs/project-plan.tex --outdir docs`.

## Course discussion and open points

An automatic transcript of a recent class discussion is evidence with transcription errors, not an official specification. It clearly points to a 3 December poster session, a subsequent written report, and an evaluation that values explaining the paper, practical work where feasible, critical judgment, and candid discussion of what we understood and did not understand. The instructor says the report should explain how LLMs helped guide the project. The poster and report both appear to be evaluated; questions at the poster are meant to probe understanding. The report appears to summarize and extend the poster work in light of feedback.

The transcript says presenting for **"like 10 minutes"**, so we will rehearse for roughly that length, but verify the actual format. A report due near the end of December is suggested, not confirmed. The quiz/exam passage is especially noisy: a figure resembling **35%**, a possible **26 November** date, and references to practicals, covered class topics, and responsible robotics all need confirmation. We will reserve study time without treating those details as settled.

Ask the instructors:

1. Is a careful FAST+ codec comparison on public actions sufficient practical work, or is a prediction-learning experiment expected?
2. What are the poster format, speaking time, and language; the report deadline and length; and the requested form of LLM-use disclosure?
3. What are the quiz date, assessment weight, and scope, including practicals and responsible robotics?

For poster practice, each teammate should be able to explain the full FAST pipeline, why the paper tests both prediction and policy success, why our FAST+ setup differs from Table I, one concrete failure case, and a point we still do not understand. Use the answers to refine the report after poster feedback.

## LLM-use record

For each use that influences the work, record the date, task, contribution retained, how we checked it, and any unresolved doubt. This supports an accurate report disclosure; it does not replace reading the paper, running the experiments, or explaining the results ourselves.

| Date | Task and LLM contribution retained | Checks and remaining limits |
| --- | --- | --- |
| 12 Nov 2026 | Codex reviewed the existing repository, automatic class transcript, FAST paper, and official processor; revised the project scope and documentation. | Table I and Appendix B were checked against the paper. Teammate review and instructor confirmation remain pending. No dataset experiment or policy training was run in this pass. |

# FAST experiment overview

Our project asks when frequency-space action tokenization helps with reconstruction, learning, and control. Pertsch et al. argue that adjacent per-step bin tokens become redundant at high sampling rates. FAST applies a temporal discrete cosine transform (DCT), rounds the coefficients, and compresses their frequency-first sequence with byte-pair encoding (BPE). **FAST** here means a vocabulary fitted on the experiment's training data. **FAST+** is the authors' released cross-robot tokenizer, used as-is in our main ALOHA, LIBERO, and SO100 comparisons. [FAST paper, Sections IV–VI](https://arxiv.org/html/2501.09747v1#S4) · [Paper notes](../../docs/reading-notes.md)

## Learning from action tokens

### Spline prediction

We rebuilt the paper's Figure 3 task with a roughly 0.9M-parameter autoregressive Transformer. From four control values it predicts a 1D cubic curve sampled at 25–800 points. The same 20,000 training, 1,000 validation, and 1,000 test curves are used across rates. We trained from scratch on an Apple M5 with 256 per-step bins, one token per rounded DCT coefficient, or DCT plus a fitted 1,024-token BPE vocabulary. The code includes data generation, tokenizers, training, compute and update controls, decoding tests, and a latency benchmark. [Run guide](spline/spline.md) · [Code](../spline/) · [Results log](../../docs/experiment-log/spline.md)

| Samples per curve | Tokens per curve, bins / DCT-only / FAST | Median prediction MSE at 10,000 updates, bins / DCT-only / FAST |
| ---: | ---: | ---: |
| 25 | 25 / 25 / 5.9 | 5.5 × 10⁻⁵ / 5.9 × 10⁻⁴ / 6.8 × 10⁻⁴ |
| 400 | 400 / 400 / 10.1 | 2.5 × 10⁻⁴ / 1.1 × 10⁻⁴ / 1.3 × 10⁻⁴ |
| 800 | 800 / 800 / 13.4 | 3.3 × 10⁻⁴ / 9.6 × 10⁻⁵ / 1.0 × 10⁻⁴ |

Binning wins at low rates. Both DCT variants win at high rates, with similar median error to each other. Matching processed token positions still favored FAST at high rates, including when smaller baseline batches gave them roughly as many optimizer updates. Batch size and learning-rate tuning limit that comparison. At 800 samples, greedy generation took about 10 ms for FAST and 534 ms for bins on the M5 at batch size one. FAST also had a 3.9% decode failure rate there, and the equal-step grid had one seed at each of the two highest rates. Repair and constrained decoding reduced the error from malformed outputs. [Prediction MSE figure](https://github.com/jpmaestrone/mva-robotics-fast/blob/results/spline-grid/outputs/spline/prediction_mse.png) · [Compute comparison](https://github.com/jpmaestrone/mva-robotics-fast/blob/results/spline-grid/outputs/spline-compute/error_vs_compute.png)

### Control-frequency sweep

We took the high-frequency learning question into closed loop with NumPy pick-and-place and planar-tracing simulators. A state-conditioned Transformer (about 5–6M parameters) learns to generate one-second plans from scripted demonstrations. The full gates sweep used 118,720 training chunks, 15,000 updates per run, three training seeds, and 100 fixed evaluation states per run on an SSP Cloud T4. We compared per-step bins, DCT-only, and a locally fitted FAST with lenient and constrained decoding. The expert still passed every evaluation after a codec round trip at 10, 50, and 100 Hz, with sub-millimetre tracking error. [Run guide](frequency-sweep/frequency-sweep.md) · [Simulators, training and plots](../frequency_sweep/) · [Results log](../../docs/experiment-log/frequency-sweep.md)

Each cell gives mean tracking error and success over three seeds. FAST uses constrained decoding in this table.

| Control rate | Per-step bins | DCT-only | FAST |
| ---: | ---: | ---: | ---: |
| 10 Hz | 2.91 mm / 84% | 1.76 mm / 99% | 2.49 mm / 99% |
| 25 Hz | 2.69 mm / 84% | 1.74 mm / 94% | 1.88 mm / 98% |
| 50 Hz | 4.99 mm / 50% | 2.27 mm / 89% | 1.94 mm / 99% |
| 100 Hz | 9.82 mm / 3% | 2.37 mm / 87% | 1.99 mm / 98% |

At 100 Hz the DCT accounts for most of the tracking gain, while BPE brings the sequence down from 200 to about 15 tokens. Lenient and constrained FAST gave similar final tracking. In the earlier pick-and-place runs, per-step bins stayed near ceiling on the easy task and succeeded more often on the hard task at 25–100 Hz with replanning. Rollout traces suggested a role for grasp timing. These are simplified state-based policies trained for the same number of updates on sequences of different lengths. [Gates sweep and pick-and-place runs](../../docs/experiment-log/frequency-sweep.md)

## Reconstruction of robot actions

### ALOHA demonstrations

We used LeRobot human demonstrations from simulated ALOHA cube transfer and insertion, with 14 action dimensions at 50 Hz. The CPU codec runner fits normalization on training episodes, chooses the bin stride on validation, and evaluates held-out insertion in 50 one-second chunks from five episodes. This extends the paper's rate–distortion analysis in Figure 12. The cube-transfer studies also sweep rounding scales and isolate BPE. On that validation set, a fitted BPE reduced 700 coefficients to 48.4 tokens on average while preserving the quantized coefficients exactly. [Comparison guide](aloha/aloha-codecs.md) · [Code and notebook](../aloha/) · [BPE guide](aloha/aloha-bpe.md) · [Rate–distortion guide](aloha/aloha-rate-distortion.md) · [Results log](../../docs/experiment-log/aloha.md)

| Held-out insertion codec | Mean tokens per chunk | Normalized reconstruction MSE |
| --- | ---: | ---: |
| Released FAST+ | 37.2 | 0.000393 |
| Stride-25 bins | 42 | 0.004942 |
| Full-rate bins | 700 | 0.000316 |

FAST+ reduced error by 92% against stride-25 bins and full-rate bins gave the lowest error. These are token counts with unequal vocabulary sizes. MSE includes clipping and overlap with FAST+ pretraining is unknown. [Episode-level chart](../../poster/assets/aloha-rate-distortion.svg) · [Gripper trace](../../poster/assets/aloha-right-gripper.svg)

### SmolVLA predictions on SO100

Starting from LeRobot's SmolVLA base checkpoint, we fine-tuned for 500 steps on episodes 0–34 of SO100 pick-and-place on a Kaggle T4. We exported base and fine-tuned predictions for 30 one-second chunks from ten held-out episodes. Fine-tuning reduced normalized prediction MSE against the recorded actions from 0.162 to 0.048. [Fine-tuning results](../../docs/experiment-log/smolvla.md#fine-tuning-on-episodes-034)

The codec tools and notebook compare reconstructions of each policy's own predictions, sweep clipping bounds, and test a side stream for out-of-range values. On the fine-tuned predictions with training min–max bounds, FAST+ had **25% lower normalized reconstruction MSE** at **283 vs. 288 estimated bits per chunk**. Those fixed-width estimates account for different vocabulary sizes. The bounds were explored on the same predictions, and a single fine-tuning seed limits the result. The overflow variant trades extra packed bits for lower error. [Run guide](README.md#smolvla-on-so100) · [Code](../smolvla/) · [Results log](../../docs/experiment-log/smolvla.md) · [Paired episode plot](../../poster/assets/so100-paired.svg)

## Executing reconstructed actions with LIBERO

We connected the community PulseVLA-LIBERO 0.5B checkpoint to the simulator and ran it locally on CPU. This complements the paper's LIBERO training experiments by holding the policy fixed and applying FAST+ at scale 10 to each ten-step chunk before execution. Pairs share task, initial state, and seed. Uncompressed / FAST+ success counts were **5/6 vs. 6/6** on Spatial, **6/6 vs. 6/6** on Goal, and **11/12 vs. 12/12** on Object. These exploratory runs use one policy and include two Object conditions from the pilot. The rollout adapter saves predicted and executed actions, results and GIFs. [Run guide](libero/libero-policy.md) · [Code and notebooks](../libero/) · [Results log](../../docs/experiment-log/libero.md) · [Example original frame](../../poster/assets/libero-baseline-last.png) · [Paired FAST+ frame](../../poster/assets/libero-fast-last.png)

We chose scale 80 on earlier Object actions. In an offline comparison on 124 Spatial and Goal chunks, scale-80 FAST+ used **35.2 vs. 70 tokens per chunk** at MSE **1.31 × 10⁻⁵ vs. 1.68 × 10⁻⁵** against full-rate bins. In that comparison, binning clipped to its coding range and FAST+ used the original inputs. [Earlier offline LIBERO results](../../docs/experiment-log/libero.md#21-nov-2026--spatial-and-goal-paired-rollouts)

The follow-up ran all three conditions in closed loop with the same PulseVLA checkpoint and clipping bounds. Across eight fresh matched settings on Spatial and Goal, bounded original actions succeeded in **7/8**, FAST+ scale 80 in **8/8**, and full-rate 256-bin reconstruction in **8/8**. The six pilot episodes were separate. These counts describe two tasks and one checkpoint. [Shared-clipping results](../../docs/experiment-log/libero.md#29-nov-2026--fast-scale-80-and-full-rate-bins-with-shared-clipping) · [Matched rollout notebook](../libero/libero-multi-task.ipynb)

On 97 identical bounded chunks from the control rollouts, FAST+ used **35.81 vs. 70 tokens per chunk** at MSE **1.215 × 10⁻⁵ vs. 4.882 × 10⁻⁶**. Under shared clipping, FAST+ used about half as many tokens and had **2.49×** the binning MSE. The codecs use different vocabularies (2,048 and 256 entries). Bit rate and inference latency require separate measurements. [Same-input comparison](../../docs/experiment-log/libero.md#29-nov-2026--fast-scale-80-and-full-rate-bins-with-shared-clipping)

## Poster and report

The [A1 research poster](../../poster/README.md) leads with the **100 Hz gates comparison** and recorded **spline predictions** at matched training-token budgets. The ALOHA table extends FAST Table I with held-out cube-transfer and insertion results. LIBERO shows matched terminal frames and success counts under shared clipping, and the paired SO100 plot compares reconstruction at a similar estimated bit budget.

For the 5–8 page report, start with the paper's argument and the codec diagram. Use the spline and gates results to discuss learning, including the DCT-only ablations, decoding failures, and the pick-and-place boundary case. Then use ALOHA, SO100, and LIBERO to discuss what survives compression and what happens during execution. Keep sampling rate, token or bit budget, normalization, and the unit of evaluation in each caption. The gates summary here uses the logged results. Its raw runs are stored on SSP Cloud, and the guide gives the commands for rebuilding the plots from those runs. [Course instructions](https://jcarpent.github.io/teaching/papers/) · [Gates plotting instructions](frequency-sweep/frequency-sweep.md#run)

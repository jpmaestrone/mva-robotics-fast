# Naive binning versus FAST across control frequencies

**Question:** If two autoregressive policies differ only in how actions are tokenized, does naive per-timestep binning degrade at high control frequency while FAST does not? This is the paper's core training claim, which the codec round trips elsewhere in this repository do not test.

## Setup

- **Simulator** ([`sim.py`](../../frequency_sweep/sim.py)): a vectorized NumPy pick-and-place task with a point gripper, a cube and a goal on a table. The dynamics are in continuous time, so the control frequency only changes the step size, and a 1 s chunk describes the same motion at 10 Hz and 100 Hz. Actions are an xyz velocity (limited to 0.25 m/s) and a gripper open/close command. Observations are 10 state values (no images).
- **Expert and demos:** a scripted state-feedback expert (approach, descend, grasp, lift, carry, place, retreat) takes about 3.5 s per episode and succeeds on all evaluation states at every frequency. Demos add Ornstein–Uhlenbeck velocity noise (time constant 0.3 s, defined in continuous time) and record the clean expert action at the visited state, so the policy sees recoveries. Failed demos are dropped. Demos depend only on `--data-seed` and the frequency, so both codecs and all training seeds share them.
- **Codecs** ([`action_codecs.py`](../../frequency_sweep/action_codecs.py)): both map each action dimension to [−1, 1] with the 1st and 99th training percentiles.
  - Naive: 256 bins per dimension per timestep, time-major, clipped to that range (as in RT-2 and OpenVLA).
  - FAST: an orthonormal DCT over time, rounding at scale 10, coefficient-major ordering, then BPE (vocabulary 1,024) fitted on the training chunks, like the paper's per-dataset FAST. It is not clipped. This reimplements FAST and does not use the released FAST+ tokenizer.
- **Policy** ([`policy.py`](../../frequency_sweep/policy.py)): a decoder-only transformer (default 6 layers, width 256, 5.2M parameters with the naive vocabulary and 5.6M with FAST's) with the normalized state as a 4-embedding prefix. It predicts one 1 s chunk with greedy decoding and executes the first 0.5 s before replanning. Naive decoding produces exactly H×4 tokens. FAST decoding stops at the end-of-sequence token; a sequence that does not decode to H×4 coefficients is padded or truncated and counted as invalid.
- **Training and evaluation** ([`train_eval.py`](../../frequency_sweep/train_eval.py)): 2,000 attempted demos (about 90% survive), split 90/10 by episode. Training chunks start 10 times per demo second, with a random phase per episode, so every frequency has the same number of training chunks (about 70,000). Both codecs get the same number of gradient steps and batch size (default 15,000 × 64), with AdamW, warmup and cosine decay, and fp16 on GPU. Evaluation uses 100 fixed initial states (seed 10,000) that are disjoint from the demos and identical across runs, with an 8 s limit.

**Oracle check:** executing codec-reconstructed expert plans with the same 1 s chunk and 0.5 s execution succeeded on 50 of 50 evaluation states at 10, 50 and 100 Hz for both codecs. Codec error alone does not prevent success, so failures in the sweep come from the learned policy.

**Learning check (10 Hz, seed 1, default model, 6,000 of the default 15,000 steps, on an M5 Pro GPU):** naive succeeded on 100 of 100 evaluation states and FAST on 90 of 100. FAST produced a wrong-length sequence for 10.3% of chunks. The validation negative log-likelihood per chunk was 62.9 nats for naive and 36.6 for FAST. Training took 28 minutes for naive and 16 for FAST. This single short run checks that the pipeline learns; it is not a result.

## Data at each frequency

Measured on 100 demos with data seed 0:

| Hz | Naive tokens per chunk | FAST tokens per chunk (mean, max) | Naive tokens equal to previous timestep |
| ---: | ---: | ---: | ---: |
| 10 | 40 | 14.2, 25 | 0.47 |
| 100 | 400 | 77.8, 163 | 0.71 |

FAST's token count still grows with frequency at a fixed scale because orthonormal DCT coefficients scale with √H. `--fast-scale` changes this.

## Run

The scripts need NumPy, PyTorch, `tokenizers`, Matplotlib and Pillow. Locally they run in the existing `.venv-spline` environment. Kaggle GPU images include them. From the repository root:

```sh
.venv-spline/bin/python experiments/frequency_sweep/train_eval.py --hz 10 --codec naive --steps 200 --demos 40 --eval-episodes 8 --d-model 64 --layers 2
```

This CPU smoke test finishes in under a minute. On Apple silicon, `--device mps` uses the GPU: the default model trained at about 12,000 tokens per second on an M5 Pro, which is too slow for the full sweep. Each run writes `metrics.json`, `model.pt` and `rollouts.npz` (traces of the first 8 evaluation episodes) to `outputs/frequency-sweep/<codec>-<hz>hz-seed<seed>/`, which is Git-ignored.

### Full sweep on a T4

Copy `experiments/frequency_sweep/` to the GPU machine. On Kaggle, upload it as a dataset or clone the repository, then run from the folder that contains `experiments/`. Start with seed 1 for all frequencies, check the result, then add seeds 2 and 3:

```sh
for seed in 1; do
  for hz in 10 25 50 100; do
    for codec in fast naive; do
      python experiments/frequency_sweep/train_eval.py --hz "$hz" --codec "$codec" --seed "$seed" || break 3
    done
  done
done
```

With two T4s, run two loops at once with `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`, for example one per codec. Each run prints training throughput every 250 steps. Use the first runs to check the time estimates before you start the remaining seeds. Copy `outputs/frequency-sweep/` back, then summarize:

```sh
.venv-spline/bin/python experiments/frequency_sweep/summarize.py --gifs
```

This writes `summary.md` (success rate across seeds, tokens per chunk, invalid decodes, validation negative log-likelihood per chunk, naive repeat fraction and training time), `success_vs_frequency.png`, and `episode0.gif` for each run.

## Limits

This is a toy, state-based task with a scripted expert, chosen so that frequency is an exact control. It does not test vision, language or real robots. Both codecs use equal gradient steps, so naive receives more token-level supervision but also uses more compute per step. Hyperparameters are shared and not tuned per codec. Per-token losses are not comparable across vocabularies, so compare losses per chunk. Record results and limitations in the [experiment log](../../../docs/experiment-log/README.md) once runs complete.

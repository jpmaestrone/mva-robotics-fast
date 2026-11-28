"""Compute-matched spline runs: give every tokenizer the same training compute as FAST.

The 10,000-step grid matched optimizer steps, so a DCT-only model at T = 800 processed about
40x more sequence positions than FAST. Here the budget is measured in sequence positions
(prefix + BOS + action tokens, per example, times batch size and steps). For each rate T the
reference budget is what FAST uses in 10,000 steps:

    reference(T) = 10,000 x 64 x (5 + mean FAST tokens per training spline at T)

Each tokenizer is trained at fractions of that reference with `train.py --token-budget`; FAST at
fraction 1 is the existing grid run. Positions ignore attention's quadratic cost, which favours
the long-sequence tokenizers, so this comparison is conservative for FAST.

At a fixed budget and batch size, long sequences also get fewer optimizer updates (228 against
FAST's 10,000 at T = 800). `--equal-updates` separates the two: bins and DCT-only get the reference
budget with the batch size shrunk so they take about 10,000 steps, like FAST
(batch = round(reference / (10,000 x (5 + T))), at least 1).

    .venv-spline/bin/python -m experiments.spline.compute_sweep
    .venv-spline/bin/python -m experiments.spline.compute_sweep --equal-updates
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from .data import make_splits
from .model import N_PREFIX
from .tokenizers import FAST

REFERENCE_STEPS, BATCH = 10_000, 64


def reference_budget(timesteps: int) -> float:
    train = make_splits(timesteps)["train"].targets
    tokenizer = FAST(train)
    mean_length = np.mean([len(tokenizer.encode(x)) for x in train])
    return float(REFERENCE_STEPS * BATCH * (N_PREFIX + 1 + mean_length))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timesteps", nargs="+", type=int, default=[25, 200, 400, 800])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.3, 1.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--equal-updates", action="store_true",
                        help="bins and DCT-only at the reference budget with about 10,000 steps (smaller batch)")
    args = parser.parse_args()
    if args.output_root is None:
        args.output_root = Path("outputs/spline-equal-updates" if args.equal_updates else "outputs/spline-compute")

    budgets = {T: reference_budget(T) for T in args.timesteps}
    for T, budget in budgets.items():
        print(f"T={T}: reference budget {budget:.4g} positions", flush=True)
    if args.equal_updates:
        for T in sorted(args.timesteps):
            batch = max(1, round(budgets[T] / (REFERENCE_STEPS * (N_PREFIX + 1 + T))))
            for tok in ("dct", "naive"):
                for seed in args.seeds:
                    name = f"{tok}-T{T}-seed{seed}-budget1-batch{batch}"
                    if (args.output_root / name / "metrics.json").exists():
                        print(f"skip {name}", flush=True)
                        continue
                    subprocess.run([sys.executable, "-m", "experiments.spline.train", "--tokenizer", tok,
                                    "--timesteps", str(T), "--seed", str(seed), "--token-budget", repr(budgets[T]),
                                    "--batch-size", str(batch), "--output-root", str(args.output_root),
                                    "--run-name", name], check=True)
        return
    # Cheapest first: FAST, then the long-sequence tokenizers; small budgets before large ones.
    runs = [(tok, T, f, seed) for tok in ("fast", "dct", "naive") for f in sorted(args.fractions)
            for T in sorted(args.timesteps) for seed in args.seeds
            if not (tok == "fast" and f == 1.0)]  # FAST at the reference budget is the grid run
    for tok, T, fraction, seed in runs:
        name = f"{tok}-T{T}-seed{seed}-budget{fraction:g}"
        if (args.output_root / name / "metrics.json").exists():
            print(f"skip {name}", flush=True)
            continue
        subprocess.run([sys.executable, "-m", "experiments.spline.train", "--tokenizer", tok,
                        "--timesteps", str(T), "--seed", str(seed), "--token-budget", repr(fraction * budgets[T]),
                        "--output-root", str(args.output_root), "--run-name", name], check=True)


if __name__ == "__main__":
    main()

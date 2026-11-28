"""Run the spline grid sequentially, skipping runs whose metrics.json already exists.

    .venv-spline/bin/python -m experiments.spline.sweep --timesteps 25 200 800 --seeds 0
Extra arguments after `--` are passed to every training run (e.g. `-- --steps 3000`).
Runs are ordered cheapest first so partial sweeps are still useful.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizers", nargs="+", default=["naive", "dct", "fast"])
    parser.add_argument("--timesteps", nargs="+", type=int, default=[25, 50, 100, 200, 400, 800])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output-root", type=Path, default=Path("outputs/spline"))
    args, extra = parser.parse_known_args()
    extra = [a for a in extra if a != "--"]

    runs = [(seed, timesteps, tok) for seed in args.seeds for timesteps in sorted(args.timesteps) for tok in args.tokenizers]
    for seed, timesteps, tok in runs:
        if (args.output_root / f"{tok}-T{timesteps}-seed{seed}" / "metrics.json").exists():
            print(f"skip {tok}-T{timesteps}-seed{seed}", flush=True)
            continue
        command = [sys.executable, "-m", "experiments.spline.train", "--tokenizer", tok, "--timesteps", str(timesteps),
                   "--seed", str(seed), "--output-root", str(args.output_root), *extra]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

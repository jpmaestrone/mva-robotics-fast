"""Plot prediction error against training compute for the compute-matched spline runs.

Combines `outputs/spline-compute` (runs trained with --token-budget) with the 10,000-step grid
in `outputs/spline`. Compute is nominal sequence positions, steps x batch x (5 + mean tokens),
computed the same way for every run; FLOPs (which also count attention) are reported in the table.
Runs from `compute_sweep.py --equal-updates` (same budget, smaller batch, about 10,000 steps) are
drawn as stars at the 1x budget when `outputs/spline-equal-updates` exists.

    MPLCONFIGDIR=/tmp/fast-matplotlib-cache .venv-spline/bin/python -m experiments.spline.plot_compute
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from .model import N_PREFIX
from .plot import GROSS, STYLE


def nominal(result):
    config = result["config"]
    length = N_PREFIX + 1 + result["tokenizer"]["mean_length"]
    positions = config["steps"] * config["batch_size"] * length
    non_embedding = 12 * config["depth"] * config["dim"] ** 2
    flops = 3 * config["steps"] * config["batch_size"] * (2 * non_embedding * length + 4 * config["depth"] * length ** 2 * config["dim"])
    return positions, flops


def load(roots, timesteps):
    runs = defaultdict(list)  # (tokenizer, T, steps) -> results over seeds
    for root in roots:
        for path in sorted(Path(root).glob("*/metrics.json")):
            result = json.loads(path.read_text())
            config = result["config"]
            if config["timesteps"] in timesteps and config["seed"] in (0, 1, 2):
                runs[(config["tokenizer"], config["timesteps"], config["steps"])].append(result)
    return runs


def summarize(results):
    errors = [np.asarray(r["test"]["per_example_mse"]) for r in results]
    positions, flops = nominal(results[0])
    return {"positions": positions, "flops": flops, "steps": results[0]["config"]["steps"], "seeds": len(results),
            "batch": results[0]["config"]["batch_size"],
            "median": [float(np.median(e)) for e in errors], "gross": [float((e > GROSS).mean()) for e in errors],
            "train_seconds": float(np.mean([r["train_seconds"] for r in results]))}


def plot_examples(runs, timesteps, path, title, n_examples=4):
    """Test-spline predictions with every tokenizer at FAST's 10,000-step budget (seed 0), one row per T."""
    fig, axes = plt.subplots(len(timesteps), n_examples, figsize=(3 * n_examples + 2.4, 2.2 * len(timesteps)), squeeze=False)
    for row, T in enumerate(sorted(timesteps)):
        reference = [r for r in runs.get(("fast", T, 10_000), []) if r["config"]["seed"] == 0]
        if not reference:
            continue
        budget = nominal(reference[0])[0]
        times = np.linspace(0, 1, T)
        for tok, (label, color) in STYLE.items():
            candidates = [(abs(np.log(nominal(rs[0])[0] / budget)), rs) for (t, T2, _), rs in runs.items() if t == tok and T2 == T]
            if not candidates:
                continue
            _, results = min(candidates, key=lambda c: c[0])
            result = next((r for r in results if r["config"]["seed"] == 0), results[0])
            examples = result["examples"]
            for col in range(n_examples):
                ax = axes[row, col]
                if tok == "naive":
                    ax.plot(times, examples["target"][col], color="black", lw=2.5, alpha=0.3, label="target")
                    ax.scatter(np.linspace(0, 1, 4), examples["points"][col], color="black", s=12, zorder=3)
                ax.plot(times, examples["prediction"][col], color=color, lw=1.2,
                        label=f"{label}, batch {result['config']['batch_size']}, {result['config']['steps']:,} steps")
        axes[row, 0].set_ylabel(f"T = {T}")
        axes[row, -1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
        for ax in axes[row]:
            ax.set_xticks([])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+", default=["outputs/spline-compute", "outputs/spline"])
    parser.add_argument("--timesteps", nargs="+", type=int, default=[25, 200, 400, 800])
    parser.add_argument("--equal-updates-root", type=Path, default=Path("outputs/spline-equal-updates"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/spline-compute"))
    args = parser.parse_args()
    runs = load(args.roots, args.timesteps)
    points = defaultdict(list)
    for (tok, T, _), results in runs.items():
        points[(tok, T)].append(summarize(results))
    update_runs = load([args.equal_updates_root], args.timesteps) if args.equal_updates_root.exists() else {}
    updates = {(tok, T): summarize(results) for (tok, T, _), results in update_runs.items()}

    fig, axes = plt.subplots(1, len(args.timesteps), figsize=(4.6 * len(args.timesteps), 3.8), squeeze=False)
    lines = ["| T | Tokenizer | Batch | Steps | Seeds | Positions | FLOPs (est.) | Median MSE | Gross failures | Train time |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    row = lambda T, label, p: (f"| {T} | {label} | {p['batch']} | {p['steps']} | {p['seeds']} | {p['positions']:.2e} | "
                               f"{p['flops']:.2e} | {np.mean(p['median']):.2e} | {np.mean(p['gross']):.1%} | "
                               f"{p['train_seconds']:.0f} s |")
    for ax, T in zip(axes[0], sorted(args.timesteps)):
        for tok, (label, color) in STYLE.items():
            series = sorted(points.get((tok, T), []), key=lambda p: p["positions"])
            if not series:
                continue
            x = [p["positions"] for p in series]
            ax.plot(x, [np.mean(p["median"]) for p in series], "-o", color=color, label=label)
            for p in series:
                ax.scatter([p["positions"]] * len(p["median"]), p["median"], color=color, alpha=0.35, s=12)
                lines.append(row(T, label, p))
            if (tok, T) in updates:
                p = updates[(tok, T)]
                ax.scatter([p["positions"]], [np.mean(p["median"])], marker="*", s=140, color=color,
                           edgecolor="black", linewidth=0.6, zorder=4)
                ax.scatter([p["positions"]] * len(p["median"]), p["median"], marker="*", color=color, alpha=0.35, s=30)
                lines.append(row(T, label + " (equal updates)", p))
        fast = [p for p in points.get(("fast", T), []) if p["steps"] == 10_000]
        if fast:
            ax.axvline(fast[0]["positions"], color="grey", ls=":", lw=1)
        ax.set(xscale="log", yscale="log", title=f"T = {T}", xlabel="Training compute (sequence positions)")
        ax.grid(alpha=0.3, which="both")
    axes[0, 0].set_ylabel("Median test MSE")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if updates:
        handles.append(plt.Line2D([], [], marker="*", ls="", color="grey", markeredgecolor="black", markersize=10))
        labels.append("same budget, smaller batch,\n~10,000 steps like FAST")
    axes[0, 0].legend(handles, labels, frameon=False, fontsize=8)
    fig.suptitle("Error versus training compute (dotted: FAST's 10,000-step budget)", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.output_dir / "error_vs_compute.png", dpi=200)
    plt.close(fig)
    plot_examples(runs, args.timesteps, args.output_dir / "examples_equal_compute.png",
                  "Test-spline predictions at equal compute (FAST's 10,000-step budget, seed 0)")
    if update_runs:
        fast = {key: results for key, results in runs.items() if key[0] == "fast" and key[2] == 10_000}
        plot_examples(update_runs | fast, args.timesteps, args.output_dir / "examples_equal_updates.png",
                      "Test-spline predictions at equal compute and about equal updates (smaller batch for bins and DCT, seed 0)")
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

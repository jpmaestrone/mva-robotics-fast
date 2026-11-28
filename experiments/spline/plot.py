"""Summarize spline runs: Fig. 3-style plot, example predictions and a Markdown table.

    .venv-spline/bin/python -m experiments.spline.plot --output-root outputs/spline
Writes prediction_mse.png, examples.png and summary.md next to the runs.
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

STYLE = {"naive": ("256-bin per step", "#d1495b"), "dct": ("DCT, no BPE", "#edae49"), "fast": ("FAST (DCT + BPE)", "#00798c")}


def load_runs(root):
    runs = defaultdict(dict)  # (tokenizer, T) -> seed -> metrics
    for path in sorted(root.glob("*/metrics.json")):
        result = json.loads(path.read_text())
        config = result["config"]
        runs[(config["tokenizer"], config["timesteps"])][config["seed"]] = result
    return runs


GROSS = 0.05  # per-example MSE above this counts as a gross failure (curve visibly wrong)


def stat(result, kind):
    errors = np.asarray(result["test"]["per_example_mse"])
    return {"median": np.median(errors), "p90": np.percentile(errors, 90), "gross": (errors > GROSS).mean()}[kind]


def plot_mse(runs, path):
    """Median error (typical prediction), gross-failure rate (tail) and sequence length versus rate.
    The mean is not plotted: a handful of undecodable or byte-corrupted FAST chunks dominate it."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for tok, (label, color) in STYLE.items():
        keys = sorted(T for t, T in runs if t == tok)
        if not keys:
            continue
        for ax, kind in ((axes[0], "median"), (axes[1], "gross")):
            per_seed = [[stat(r, kind) for r in runs[(tok, T)].values()] for T in keys]
            ax.plot(keys, [np.mean(v) for v in per_seed], "-o", color=color, label=label)
            for T, values in zip(keys, per_seed):
                ax.scatter([T] * len(values), values, color=color, alpha=0.35, s=12)
        axes[0].plot(keys, [np.mean([r["codec_mse"] for r in runs[(tok, T)].values()]) for T in keys],
                     "--", color=color, alpha=0.6, lw=1)
        axes[2].plot(keys, [np.mean([r["tokenizer"]["mean_length"] for r in runs[(tok, T)].values()]) for T in keys],
                     "-o", color=color, label=label)
    axes[0].set(yscale="log", ylabel="Median test MSE", title="Typical prediction error\n(dashed: codec round trip only)")
    axes[1].set(ylabel="Fraction of test splines", title=f"Gross failures (MSE > {GROSS})")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axes[2].set(yscale="log", ylabel="Tokens per sequence", title="Sequence length")
    for ax in axes:
        ax.set(xscale="log", xlabel="Timesteps per sequence")
        ax.set_xticks(sorted({T for _, T in runs}), labels=sorted({T for _, T in runs}))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].text(0.03, 0.97, "Bins and DCT-only overlap (T tokens)", transform=axes[2].transAxes, va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_examples(runs, path, n_examples=3):
    rates = sorted({T for _, T in runs})
    fig, axes = plt.subplots(n_examples, len(rates), figsize=(3 * len(rates), 2.2 * n_examples), squeeze=False)
    for col, T in enumerate(rates):
        for row in range(n_examples):
            ax = axes[row, col]
            target_drawn = False
            for tok, (label, color) in STYLE.items():
                if (tok, T) not in runs:
                    continue
                result = runs[(tok, T)][min(runs[(tok, T)])]
                examples = result["examples"]
                times = np.linspace(0, 1, T)
                if not target_drawn:
                    ax.plot(times, examples["target"][row], color="black", lw=2.5, alpha=0.3, label="target")
                    ax.scatter(np.linspace(0, 1, 4), examples["points"][row], color="black", s=12, zorder=3)
                    target_drawn = True
                ax.plot(times, examples["prediction"][row], color=color, lw=1.2, label=label)
            if row == 0:
                ax.set_title(f"T = {T}")
            ax.set_xticks([])
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_summary(runs, path):
    lines = ["| Tokenizer | T | Seeds | Tokens | Vocab | Median MSE | 90th pct MSE | Gross failures | Mean MSE | Codec MSE | Invalid decodes | Copy rate (gen / target) | TF accuracy |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for tok in STYLE:
        for T in sorted(T for t, T in runs if t == tok):
            rs = list(runs[(tok, T)].values())
            mse = [r["test"]["mse"] for r in rs]
            mean = lambda f: np.mean([f(r) for r in rs])
            lines.append(
                f"| {STYLE[tok][0]} | {T} | {len(rs)} | {mean(lambda r: r['tokenizer']['mean_length']):.1f} | "
                f"{rs[0]['tokenizer']['vocab_size']} | {mean(lambda r: stat(r, 'median')):.2e} | {mean(lambda r: stat(r, 'p90')):.1e} | "
                f"{mean(lambda r: stat(r, 'gross')):.1%} | {np.mean(mse):.1e} | "
                f"{mean(lambda r: r['codec_mse']):.1e} | {mean(lambda r: r['test']['invalid_rate']):.1%} | "
                f"{mean(lambda r: r['test']['generated_copy_rate']):.2f} / {mean(lambda r: r['target_copy_rate']):.2f} | "
                f"{mean(lambda r: r['test']['teacher_forced_accuracy']):.3f} |")
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/spline"))
    args = parser.parse_args()
    runs = load_runs(args.output_root)
    if not runs:
        raise SystemExit(f"No runs under {args.output_root}")
    plot_mse(runs, args.output_root / "prediction_mse.png")
    plot_examples(runs, args.output_root / "examples.png")
    write_summary(runs, args.output_root / "summary.md")


if __name__ == "__main__":
    main()

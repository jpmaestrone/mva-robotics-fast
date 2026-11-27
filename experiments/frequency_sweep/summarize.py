"""Summarize sweep runs: a table, a success-vs-frequency plot, and optional rollout GIFs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sim


def load_runs(root):
    runs = []
    for path in sorted(root.glob("*/metrics.json")):
        metrics = json.loads(path.read_text())
        config, data, evaluation = metrics["config"], metrics["data"], metrics["evaluation"]
        runs.append({"dir": path.parent, "codec": config["codec"], "hz": config["hz"], "seed": config["seed"],
                     "success": evaluation["success_rate"], "invalid": evaluation["invalid_decode_fraction"],
                     "tokens": data["mean_tokens_per_chunk"], "val_loss_token": metrics["training"]["log"][-1].get("val_loss_per_token"),
                     "val_loss_chunk": metrics["training"]["log"][-1].get("val_loss_per_chunk"),
                     "repeat": data["naive_repeat_previous_timestep_fraction"], "train_minutes": metrics["training"]["seconds"] / 60})
    return runs


def table(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[(run["hz"], run["codec"])].append(run)
    lines = ["| Hz | Codec | Seeds | Success (mean ± sd) | Tokens/chunk | Invalid decodes | Val NLL/chunk (nats) | Naive repeat fraction | Train min/run |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (hz, codec), group in sorted(groups.items()):
        success = np.array([r["success"] for r in group])
        lines.append(f"| {hz} | {codec} | {len(group)} | {success.mean():.2f} ± {success.std():.2f} | {np.mean([r['tokens'] for r in group]):.1f} | "
                     f"{np.mean([r['invalid'] for r in group]):.3f} | {np.mean([r['val_loss_chunk'] for r in group]):.2f} | "
                     f"{group[0]['repeat']:.2f} | {np.mean([r['train_minutes'] for r in group]):.1f} |")
    return "\n".join(lines), groups


def plot(groups, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for codec, color in (("naive", "#c0392b"), ("fast", "#2471a3")):
        keys = sorted(hz for hz, c in groups if c == codec)
        if not keys:
            continue
        success = [[r["success"] for r in groups[(hz, codec)]] for hz in keys]
        tokens = [np.mean([r["tokens"] for r in groups[(hz, codec)]]) for hz in keys]
        axes[0].errorbar(keys, [np.mean(s) for s in success], yerr=[np.std(s) for s in success], marker="o", color=color, label=codec, capsize=3)
        for hz, values in zip(keys, success):
            axes[0].scatter([hz] * len(values), values, color=color, alpha=0.35, s=12)
        axes[1].plot(keys, tokens, marker="o", color=color, label=codec)
    axes[0].set(xscale="log", xlabel="Control frequency (Hz)", ylabel="Closed-loop success rate", ylim=(-0.05, 1.05))
    axes[1].set(xscale="log", yscale="log", xlabel="Control frequency (Hz)", ylabel="Tokens per 1 s chunk")
    for ax in axes:
        ax.legend(frameon=False)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def render_gif(run_dir, path, episode=0, fps=20):
    """Top-down view of one saved evaluation episode (gripper, cube, goal)."""
    from PIL import Image

    data = np.load(run_dir / "rollouts.npz")
    trace, hz = data["trace"][:, episode], int(data["hz"])
    stride = max(1, hz // fps)
    frames = []
    for row in trace[::stride]:
        ee, aperture, cube, goal = row[0:3], row[3], row[4:7], row[7:9]
        fig, ax = plt.subplots(figsize=(3, 3), dpi=80)
        ax.add_patch(plt.Circle(goal, sim.SUCCESS_XY, color="#2ecc71", alpha=0.4))
        ax.add_patch(plt.Rectangle(cube[:2] - sim.CUBE_HALF, 2 * sim.CUBE_HALF, 2 * sim.CUBE_HALF, color="#e67e22"))
        ax.scatter(*ee[:2], s=40 + 400 * ee[2], marker="o", facecolors="none", edgecolors="k", linewidths=1 + 2 * (1 - aperture))
        ax.set(xlim=(-0.22, 0.22), ylim=(-0.22, 0.22), xticks=[], yticks=[], aspect="equal",
               title=f"{run_dir.name}  ep {episode}", )
        ax.title.set_fontsize(7)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=1000 // fps, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/frequency-sweep"))
    parser.add_argument("--gifs", action="store_true", help="render episode 0 of every run")
    args = parser.parse_args()
    runs = load_runs(args.input_dir)
    if not runs:
        raise SystemExit(f"No metrics.json under {args.input_dir}")
    text, groups = table(runs)
    print(text)
    (args.input_dir / "summary.md").write_text(text + "\n")
    plot(groups, args.input_dir / "success_vs_frequency.png")
    if args.gifs:
        for run in runs:
            render_gif(run["dir"], run["dir"] / "episode0.gif")
    print(f"Wrote {args.input_dir / 'summary.md'} and {args.input_dir / 'success_vs_frequency.png'}")


if __name__ == "__main__":
    main()

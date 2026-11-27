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
        offline = evaluation.get("offline_plan_error", {})
        runs.append({"dir": path.parent, "task": config.get("task", "easy"), "codec": metrics.get("label", config["codec"]),
                     "hz": config["hz"], "seed": config["seed"],
                     "success": evaluation["success_rate"], "invalid": evaluation["invalid_decode_fraction"],
                     "collision": evaluation.get("collision_rate"),
                     "tokens": data["mean_tokens_per_chunk"],
                     "val_loss_chunk": metrics["training"]["log"][-1].get("val_loss_per_chunk"),
                     "offline_plan": offline.get("velocity_nmse"), "offline_gripper": offline.get("gripper_agreement"),
                     "closed_plan": evaluation.get("closed_loop_plan_velocity_nmse"),
                     "repeat": data["naive_repeat_previous_timestep_fraction"], "train_minutes": metrics["training"]["seconds"] / 60,
                     "plan_seconds": evaluation["inference_seconds_per_replan"]})
    return runs


def mean_of(group, key, fmt):
    values = [r[key] for r in group if r[key] is not None]
    return format(np.mean(values), fmt) if values else "–"


def table(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[(run["task"], run["codec"], run["hz"])].append(run)
    lines = ["| Task | Hz | Codec | Seeds | Success (mean ± sd) | Collisions | Tokens/chunk | Invalid decodes | Offline plan NMSE | "
             "Closed-loop plan NMSE | Gripper agreement | Val NLL/chunk | Planning s/replan | Train min/run |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (task, codec, hz), group in sorted(groups.items(), key=lambda item: (item[0][0], item[0][2], item[0][1])):
        success = np.array([r["success"] for r in group])
        lines.append(f"| {task} | {hz} | {codec} | {len(group)} | {success.mean():.2f} ± {success.std():.2f} | "
                     f"{mean_of(group, 'collision', '.2f')} | {mean_of(group, 'tokens', '.1f')} | {mean_of(group, 'invalid', '.3f')} | {mean_of(group, 'offline_plan', '.4f')} | "
                     f"{mean_of(group, 'closed_plan', '.4f')} | {mean_of(group, 'offline_gripper', '.3f')} | "
                     f"{mean_of(group, 'val_loss_chunk', '.1f')} | {mean_of(group, 'plan_seconds', '.2f')} | {mean_of(group, 'train_minutes', '.1f')} |")
    return "\n".join(lines), groups


COLORS = {"naive": "#c0392b", "fast": "#2471a3", "fast-const": "#7d3c98"}


def plot(groups, path):
    tasks = sorted({task for task, _, _ in groups})
    panels = [("success", "Closed-loop success rate", "linear"), ("offline_plan", "Offline plan velocity NMSE", "log"),
              ("tokens", "Tokens per 1 s chunk", "log")]
    fig, axes = plt.subplots(len(tasks), len(panels), figsize=(4 * len(panels), 3.3 * len(tasks)), squeeze=False)
    for row, task in enumerate(tasks):
        for col, (key, ylabel, scale) in enumerate(panels):
            ax = axes[row, col]
            for codec in sorted({c for t, c, _ in groups if t == task}):
                keys = sorted(hz for t, c, hz in groups if t == task and c == codec)
                values = [[r[key] for r in groups[(task, codec, hz)] if r[key] is not None] for hz in keys]
                present = [(hz, v) for hz, v in zip(keys, values) if v]
                if not present:
                    continue
                xs, vs = zip(*present)
                ax.errorbar(xs, [np.mean(v) for v in vs], yerr=[np.std(v) for v in vs], marker="o", capsize=3,
                            color=COLORS.get(codec), label=codec)
                if key == "success":
                    for hz, v in present:
                        ax.scatter([hz] * len(v), v, color=COLORS.get(codec), alpha=0.35, s=12)
            ax.set(xscale="log", yscale=scale, xlabel="Control frequency (Hz)", ylabel=ylabel, title=f"{task} task")
            if key == "success":
                ax.set_ylim(-0.05, 1.05)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False, fontsize=8)
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def render_gif(run_dir, path, episode=0, fps=20):
    """Top-down view of one saved evaluation episode (gripper, cube, goal)."""
    from PIL import Image

    data = np.load(run_dir / "rollouts.npz")
    trace, hz = data["trace"][:, episode], int(data["hz"])
    has_obstacle = int(data["obstacle"]) if "obstacle" in data else 0
    n_waypoints = int(data["waypoints"]) if "waypoints" in data else (trace.shape[1] - 9) // 2
    stride = max(1, hz // fps)
    frames = []
    for index in range(0, len(trace), stride):
        row = trace[index]
        ee, aperture, cube, goal = row[0:3], row[3], row[4:7], row[7:9]
        waypoints = row[9:9 + 2 * n_waypoints].reshape(-1, 2)
        fig, ax = plt.subplots(figsize=(3, 3), dpi=80)
        ax.add_patch(plt.Circle(goal, 0.02, color="#2ecc71", alpha=0.4))
        for k, point in enumerate(waypoints):
            ax.add_patch(plt.Circle(point, 0.015, color="#95a5a6", alpha=0.4))
            ax.text(*point, str(k + 1), ha="center", va="center", fontsize=6)
        if has_obstacle:
            ax.add_patch(plt.Circle(row[9 + 2 * n_waypoints:11 + 2 * n_waypoints], sim.OBSTACLE_RADIUS, color="#34495e"))
        ax.plot(trace[:index + 1, 0], trace[:index + 1, 1], color="#7f8c8d", linewidth=0.8, alpha=0.7)  # gripper path so far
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

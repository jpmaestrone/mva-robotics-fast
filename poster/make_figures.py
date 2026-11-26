"""Prepare the poster's local figures from saved outputs without running codecs."""

import json
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from PIL import Image

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
ASSETS = Path(__file__).resolve().parent / "assets"
METHODS = (
    ("fast", "#006b80", "o"),
    ("bins_stride_25", "#a94913", "s"),
    ("bins_stride_1", "#535b83", "^"),
)


def plot_aloha(result):
    """Plot all five episode means and the pooled mean for each saved codec."""
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "#162a3a",
        "axes.labelcolor": "#162a3a",
        "axes.edgecolor": "#8997a3",
        "xtick.color": "#374b5a",
        "ytick.color": "#374b5a",
        "svg.fonttype": "path",
        "svg.hashsalt": "aloha-held-out",
    }
    with plt.rc_context(style):
        figure, (detail, full) = plt.subplots(
            1, 2, figsize=(7.3, 4.02), sharey=True,
            gridspec_kw={"width_ratios": [2.12, 1]},
        )
        figure.subplots_adjust(left=0.154, right=0.983, top=0.91, bottom=0.17, wspace=0.09)
        ticks = [5e-6, 2e-5, 1e-4, 5e-4, 2e-3, 6e-3]
        for axis, limits, token_ticks in (
            (detail, (33, 44), [34, 36, 38, 40, 42, 44]),
            (full, (660, 740), [700]),
        ):
            axis.set(xlim=limits, xticks=token_ticks, yscale="log", ylim=(3.3e-6, 9e-3))
            axis.yaxis.set_major_locator(FixedLocator(ticks))
            axis.yaxis.set_minor_locator(NullLocator())
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dce5e9", linewidth=0.8)
            axis.spines[["top", "right"]].set_visible(False)

        detail.set_yticks(ticks, ["0.000005", "0.00002", "0.0001", "0.0005", "0.002", "0.006"])
        detail.tick_params(axis="y", pad=4, length=0, labelsize=9)
        full.tick_params(axis="y", left=False, labelleft=False)
        full.spines["left"].set_visible(False)

        figure.text(0.027, 0.961, "Normalized reconstruction MSE · log scale", weight="bold", va="top")
        figure.text(0.55, 0.029, "Mean tokens per one-second chunk", weight="bold", ha="center")
        detail.plot(
            [1, 1], [0, 0], transform=detail.transAxes, linestyle="none", color="#8997a3",
            marker=[(-1, -0.95), (1, 0.95)], markersize=9, clip_on=False,
        )
        full.plot(
            [0, 0], [0, 0], transform=full.transAxes, linestyle="none", color="#8997a3",
            marker=[(-1, -0.95), (1, 0.95)], markersize=9, clip_on=False,
        )

        # Separate the closest labels without shifting their plotted episode means.
        label_offsets = {
            "fast": [(6, -8), (6, 4), (6, 5), (6, 5), (6, -7)],
            "bins_stride_25": [(26, -10), (26, -19), (26, -1), (26, 19), (26, 8)],
            "bins_stride_1": [(8, -3), (8, 1), (8, -2), (8, 2), (8, -2)],
        }
        for key, color, shape in METHODS:
            summary = result["summary"][key]
            axis = full if key == "bins_stride_1" else detail
            axis.scatter(
                summary["tokens_mean"], summary["mse"], s=225, marker=shape,
                facecolor="none", edgecolor=color, linewidth=1.35, zorder=2,
            )
            for (episode, point), offset in zip(
                sorted(summary["episodes"].items()), label_offsets[key], strict=True,
            ):
                crowded = key == "bins_stride_25"
                axis.scatter(
                    point["tokens"], point["mse"], s=8 if crowded else 21,
                    marker=shape, c=color, edgecolors="white", linewidths=0.4, zorder=4,
                )
                axis.annotate(
                    episode, (point["tokens"], point["mse"]), xytext=offset,
                    textcoords="offset points", color=color, fontsize=8.6,
                    ha="left" if offset[0] > 0 else "right", va="center", zorder=5,
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6} if crowded else None,
                )

        figure.savefig(ASSETS / "aloha-rate-distortion.svg", metadata={"Date": None})
        plt.close(figure)


def plot_trajectory(source):
    """Keep the saved traces and redraw their axes at a readable inset size."""
    with Image.open(source) as original:
        if original.size != (1600, 1440):
            raise ValueError("Review the trajectory crop and tick positions for the new plot dimensions.")
        # Pixel positions are measured from the right-gripper panel of the saved plot.
        crop = (170, 1056, 1575, 1345)
        figure, axis = plt.subplots(figsize=(4.5, 1.9))
        figure.subplots_adjust(left=0.20, right=0.987, top=0.975, bottom=0.26)
        axis.imshow(
            original.crop(crop), extent=(crop[0], crop[2], crop[3], crop[1]),
            aspect="auto", interpolation="none",
        )
        axis.set_xticks([233, 494, 755, 1016, 1277, 1512], [0, 10, 20, 30, 40, 49])
        axis.set_yticks([1315, 1208, 1100], ["−0.90", "−0.80", "−0.70"])
        axis.set(xlabel="Frame in chunk", ylabel="Normalized action")
        axis.tick_params(labelsize=9)
        figure.savefig(ASSETS / "aloha-right-gripper.svg", metadata={"Date": None})
        plt.close(figure)


def copy_libero_frames():
    """Extract the last saved view of each rollout for the same state and seed."""
    task = OUTPUTS / "libero-varied/libero_spatial/task-00"
    for mode in ("baseline", "fast"):
        rollout = task / mode / "state-02-seed-2" / "rollout.gif"
        with Image.open(rollout) as video:
            video.seek(video.n_frames - 1)
            video.convert("RGB").save(ASSETS / f"libero-{mode}-last.png")


def main():
    """Build local assets from the ALOHA JSON, trajectory plot, SO100 SVG, and GIF."""
    aloha = OUTPUTS / "aloha-insertion-held-out"
    ASSETS.mkdir(exist_ok=True)
    plot_aloha(json.loads((aloha / "test.json").read_text()))
    plot_trajectory(aloha / "trajectories.png")
    copyfile(OUTPUTS / "smolvla-so100-poster.svg", ASSETS / "so100-paired.svg")
    copy_libero_frames()


if __name__ == "__main__":
    main()

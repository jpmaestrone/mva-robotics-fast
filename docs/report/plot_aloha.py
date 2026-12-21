"""Draw the report's ALOHA comparison from the saved test results and first test chunk."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from transformers import AutoProcessor

from experiments.aloha.compare_aloha_codecs import (
    GRIPPER_INDICES,
    bin_reconstruct,
    digest,
    fast_reconstruct,
    load_episodes,
)


ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    "fast": ("FAST+", "#006b80", "o", "-"),
    "bins_stride_25": ("Stride-25 bins", "#a94913", "s", ":"),
    "bins_stride_1": ("Full-rate bins", "#535b83", "^", "--"),
}


def load_first_chunk(result):
    """Reconstruct the original plotted chunk and verify its saved MSE and token counts."""
    model_dir = ROOT / "models/fast-official-checkpoint"
    for name, expected in result["processor_files_sha256"].items():
        if digest(model_dir / name) != expected:
            raise ValueError(f"Tokenizer differs from the saved test run: {name}")
    for name, expected in result["data_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Dataset differs from the saved test run: {name}")

    episodes, _ = load_episodes(
        ROOT / "data/aloha_sim_insertion_human", dataset="insertion", include_insertion_test=True
    )
    first = result["chunks"][0]
    start = first["start_frame"]
    raw = episodes[first["episode"]][start:start + result["chunk_horizon"]]
    low = np.asarray(result["normalization"]["q01"])
    high = np.asarray(result["normalization"]["q99"])
    original = (raw - (high + low) / 2) / ((high - low) / 2)
    clipped = np.clip(original, -1, 1)
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    if processor.scale != result["fast"]["scale"]:
        raise ValueError("Tokenizer scale differs from the saved test run")
    reconstructions = {
        "fast": fast_reconstruct(processor, clipped),
        "bins_stride_1": bin_reconstruct(clipped, 1),
        "bins_stride_25": bin_reconstruct(clipped, result["selected_stride"]),
    }
    for method, (reconstructed, tokens) in reconstructions.items():
        saved = first["methods"][method]
        np.testing.assert_allclose(np.mean((reconstructed - original) ** 2), saved["mse"], rtol=0, atol=1e-12)
        if tokens != saved["tokens"]:
            raise ValueError(f"Token count differs from the saved test run: {method}")
    return {"original": original, **{method: actions for method, (actions, _) in reconstructions.items()}}


def main():
    """Create a vector PDF whose two panels share a codec legend and a consistent text size."""
    result = json.loads((ROOT / "outputs/aloha-insertion-held-out/test.json").read_text())
    trajectories = load_first_chunk(result)

    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        figure = plt.figure(figsize=(6.75, 2.50))
        panels = figure.add_gridspec(1, 2, width_ratios=(1.1, 1), wspace=0.36)
        broken_axis = panels[0].subgridspec(1, 2, width_ratios=(2.5, 1), wspace=0.08)
        detail = figure.add_subplot(broken_axis[0])
        full = figure.add_subplot(broken_axis[1], sharey=detail)
        motion = figure.add_subplot(panels[1])
        figure.subplots_adjust(left=0.10, right=0.98, bottom=0.19, top=0.76)

        for axis in (detail, full):
            axis.set(yscale="log", ylim=(3e-6, 8e-3))
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
        detail.set(xlim=(32, 45), xticks=[34, 38, 42], ylabel="Normalized MSE")
        full.set(xlim=(660, 740), xticks=[700])
        full.tick_params(axis="y", which="both", left=False, labelleft=False)
        full.spines["left"].set_visible(False)

        # Show the gap in token budgets without compressing the close comparison.
        for axis, edge in ((detail, 1), (full, 0)):
            axis.plot(edge, 0, transform=axis.transAxes, marker=[(-1, -0.75), (1, 0.75)],
                      markersize=7, linestyle="none", color="0.4", clip_on=False)

        for method, (_, color, marker, _) in METHODS.items():
            summary = result["summary"][method]
            episode_means = list(summary["episodes"].values())
            axis = full if method == "bins_stride_1" else detail
            axis.scatter([episode["tokens"] for episode in episode_means],
                         [episode["mse"] for episode in episode_means],
                         color=color, marker=marker, s=22, edgecolors="white", linewidths=0.35, zorder=3)
            axis.scatter(summary["tokens_mean"], summary["mse"], facecolors="none", edgecolors=color,
                         marker=marker, s=80, linewidths=1.3, zorder=4)

        motion.plot(trajectories["original"][:, GRIPPER_INDICES["right_gripper"]], color="0.2", linewidth=1.4)
        for method, (_, color, _, linestyle) in METHODS.items():
            motion.plot(trajectories[method][:, GRIPPER_INDICES["right_gripper"]],
                        color=color, linestyle=linestyle, linewidth=1.4)
        motion.set(xlabel="Frame within chunk", ylabel="Normalized action", xlim=(0, 49), xticks=[0, 10, 20, 30, 40, 49])
        motion.grid(axis="y", alpha=0.25)
        motion.set_axisbelow(True)

        figure.text((detail.get_position().x0 + full.get_position().x1) / 2, 0.04,
                    "Mean tokens per chunk", ha="center")
        figure.text((detail.get_position().x0 + full.get_position().x1) / 2, 0.79,
                    "Episode reconstruction", ha="center", weight="bold")
        motion.set_title("Right gripper", weight="bold", pad=6)
        handles = [Line2D([], [], color="0.2", label="Original")]
        handles.extend(Line2D([], [], color=color, marker=marker, linestyle=linestyle, label=label)
                       for label, color, marker, linestyle in METHODS.values())
        figure.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
        figure.savefig(ROOT / "docs/report/figures/aloha-comparison.pdf")
        plt.close(figure)


if __name__ == "__main__":
    main()

"""Analyze ALOHA validation rate-distortion, clipping, and gripper errors."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dct, idct

from compare_aloha_codecs import DATASET_REVISION, HORIZON, SPLITS, bin_reconstruct, load_episodes
from smoke_fast import OFFICIAL_PROCESSOR_SHA256


SCALES = (3, 5, 8, 10, 15, 20)
STRIDES = (1, 2, 4, 8, 12, 16, 25, 49)


def main():
    """Fit tokenizers on train and produce validation-only plots and metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/aloha_sim_transfer_cube_human"))
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/fast-official-checkpoint"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    source = args.model_dir / "processing_action_tokenizer.py"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != OFFICIAL_PROCESSOR_SHA256:
        raise ValueError("Unexpected processor source hash")
    spec = importlib.util.spec_from_file_location("reviewed_fast_processor", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    episodes, paths = load_episodes(args.data_dir)
    train = np.concatenate([episodes[index] for index in SPLITS["train"]])
    low, high = np.percentile(train, [1, 99], axis=0)
    if np.any(high <= low):
        raise ValueError("Degenerate normalization range")
    midpoint, half_range = (high + low) / 2, (high - low) / 2
    train_chunks = [chunk for index in SPLITS["train"] for chunk in
                    np.clip((episodes[index] - midpoint) / half_range, -1, 1).reshape(-1, HORIZON, 14)]
    chunks = []
    for episode in SPLITS["validation"]:
        normalized = (episodes[episode] - midpoint) / half_range
        for start in range(0, len(normalized), HORIZON):
            original = normalized[start:start + HORIZON]
            chunks.append((episode, start, original, np.clip(original, -1, 1)))

    fast_results = []
    default_records = []
    worst_example = None
    worst_mse = -1.0
    for scale in SCALES:
        processor = module.UniversalActionProcessor.fit(train_chunks, scale=scale, vocab_size=1024,
                                                        time_horizon=HORIZON, action_dim=14)
        records = []
        for episode, start, original, chunk in chunks:
            expected = np.rint(dct(chunk, axis=0, norm="ortho") * scale).astype(int)
            tokens = processor(chunk)[0]
            decoded = np.array([ord(character) + processor.min_token
                                for character in processor.bpe_tokenizer.decode(tokens)])
            if not np.array_equal(decoded, expected.ravel()):
                raise ValueError(f"BPE round trip failed at scale {scale}, episode {episode}, frame {start}")
            reconstruction = idct(decoded.reshape(chunk.shape) / scale, axis=0, norm="ortho")
            error = reconstruction - original
            chunk_mse = float(np.mean(error ** 2))
            if scale == 10 and chunk_mse > worst_mse:
                worst_mse = chunk_mse
                worst_example = (episode, start, original, chunk, reconstruction)
            records.append({"episode": episode, "start_frame": start, "tokens": len(tokens),
                            "mse": chunk_mse,
                            "gripper_mae": np.mean(np.abs(error[:, [6, 13]]), axis=0).tolist(),
                            "clipping_mse": float(np.mean((chunk - original) ** 2)),
                            "clipped_values": int(np.count_nonzero(original != chunk))})
        fast_results.append({"scale": scale, "tokens": float(np.mean([r["tokens"] for r in records])),
                             "mse": float(np.mean([r["mse"] for r in records]))})
        if scale == 10:
            default_records = records
    bin_results = []
    for stride in STRIDES:
        measurements = [(bin_reconstruct(chunk, stride), original) for _, _, original, chunk in chunks]
        bin_results.append({"stride": stride, "tokens": measurements[0][0][1],
                            "mse": float(np.mean([np.mean((reconstruction - original) ** 2)
                                                  for (reconstruction, _), original in measurements]))})

    result = {"dataset_revision": DATASET_REVISION, "data_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
              "processor_revision": "ec4d7aa71691cac0b8bed6942be45684db2110f4", "processor_sha256": source_hash,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "python": platform.python_version(), "versions": {name: importlib.metadata.version(name)
                  for name in ("numpy", "scipy", "pyarrow", "transformers", "tokenizers", "matplotlib")},
              "train_episodes": list(SPLITS["train"]), "validation_episodes": list(SPLITS["validation"]),
              "quantiles": {"q01": low.tolist(), "q99": high.tolist()}, "vocab_size": 1024,
              "fast": fast_results, "binning": bin_results, "scale_10_chunks": default_records}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    fig, axis = plt.subplots(figsize=(7, 5), layout="constrained")
    for results, label, color in ((fast_results, "Dataset-specific FAST", "#327753"),
                                  (bin_results, "256-bin + interpolation", "#c28b20")):
        axis.plot([r["tokens"] for r in results], [r["mse"] for r in results], "o-", label=label, color=color)
        for entry in results:
            offset = (-16, -12) if entry.get("scale") == 10 else (4, 4)
            axis.annotate(str(entry.get("scale", entry.get("stride"))), (entry["tokens"], entry["mse"]),
                          xytext=offset, textcoords="offset points", fontsize=8)
    axis.set(xlabel="Mean tokens per 50 × 14 chunk", ylabel="Normalized MSE (includes clipping)",
             title="ALOHA validation: compression and fidelity", xscale="log", yscale="log")
    axis.legend(title="Labels: scale / stride", fontsize=8)
    fig.savefig(args.output_dir / "rate_distortion.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    axes[0].hist([r["tokens"] for r in default_records], bins=10, color="#327753", edgecolor="white")
    axes[0].set(xlabel="FAST tokens per chunk", ylabel="Number of chunks", title="Token distribution")
    episode_numbers = list(SPLITS["validation"])
    groups = [[r for r in default_records if r["episode"] == episode] for episode in episode_numbers]
    positions = np.arange(len(episode_numbers))
    axes[1].bar(positions - 0.2, [np.mean([r["mse"] for r in group]) for group in groups], width=0.4, color="#327753", label="FAST")
    axes[1].bar(positions + 0.2, [np.mean([r["clipping_mse"] for r in group]) for group in groups], width=0.4, color="#dbad43", label="Clipping reference")
    axes[1].set(xlabel="Episode", ylabel="Normalized MSE", title="Error and clipping", xticks=positions, xticklabels=episode_numbers)
    axes[1].legend(fontsize=8)
    for index, label in enumerate(("Left", "Right")):
        axes[2].plot(episode_numbers, [np.mean([r["gripper_mae"][index] for r in group]) for group in groups], "o-", label=label)
    axes[2].set(xlabel="Episode", ylabel="Normalized MAE", title="Gripper error")
    axes[2].legend(fontsize=8)
    fig.suptitle("ALOHA validation: dataset-specific FAST, scale 10")
    fig.savefig(args.output_dir / "validation_details.png", dpi=160)
    plt.close(fig)

    episode, start, original, clipped, reconstructed = worst_example
    largest_error_dimension = int(np.argmax(np.mean((reconstructed - original) ** 2, axis=0)))
    dimensions = list(dict.fromkeys([largest_error_dimension, 6, 13]))
    fig, axes = plt.subplots(len(dimensions), 1, figsize=(9, 2.3 * len(dimensions)), sharex=True, layout="constrained")
    for axis, dimension in zip(np.atleast_1d(axes), dimensions):
        axis.plot(original[:, dimension], label="Original", color="#333333")
        axis.plot(clipped[:, dimension], label="Clipped input", color="#dbad43", linestyle="--")
        axis.plot(reconstructed[:, dimension], label="FAST", color="#327753", alpha=0.8)
        axis.set_ylabel(f"Dimension {dimension}")
    axes[0].legend(fontsize=8, ncol=3)
    axes[-1].set_xlabel("Frame within chunk")
    fig.suptitle(f"Worst validation chunk by FAST MSE: episode {episode}, frame {start} (selected after inspection)")
    fig.savefig(args.output_dir / "worst_chunk.png", dpi=160)
    plt.close(fig)
    print(json.dumps({"fast": fast_results, "binning": bin_results}, indent=2))
    print(f"Saved results and plots to {args.output_dir}")


if __name__ == "__main__":
    main()

"""Compare FAST+ and 256-level binning on saved 30-frame SO100 predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet
from transformers import AutoProcessor

from experiments.aloha.compare_aloha_codecs import bin_reconstruct, digest, fast_reconstruct
from experiments.aloha.smoke_fast import OFFICIAL_PROCESSOR_SHA256
from experiments.smolvla.overflow import compare_overflow


def fit_bounds(action_path, train_episodes, eval_episodes, quantiles, reference_bounds):
    """Fit per-joint bounds from the training rows and verify the export's original quantiles."""
    if np.intersect1d(train_episodes, eval_episodes).size:
        raise ValueError("Training and evaluation episodes overlap")
    rows = parquet.read_table(action_path, columns=["episode_index", "action"])
    episode_indices = rows["episode_index"].to_numpy()
    selected = np.isin(episode_indices, train_episodes)
    if not np.array_equal(np.unique(episode_indices[selected]), np.unique(train_episodes)):
        raise ValueError("Action Parquet is missing training episodes")
    actions = np.asarray(rows["action"].to_pylist(), dtype=np.float64)[selected]
    if actions.ndim != 2 or actions.shape[1] != 6 or not len(actions) or not np.isfinite(actions).all():
        raise ValueError("Expected finite training actions with six dimensions")
    np.testing.assert_allclose(
        np.quantile(actions, [0.01, 0.99], axis=0), reference_bounds, rtol=0, atol=1e-12,
        err_msg="Training action quantiles do not match the prediction export",
    )
    return np.percentile(actions, quantiles, axis=0)


def measure(original, clipped, reconstructed, token_count, *, error_scale):
    """Measure errors in the export's original normalization scale."""
    squared_error = ((original - reconstructed) * error_scale) ** 2
    return {
        "tokens": token_count,
        "mse": float(squared_error.mean()),
        "mse_against_clipped": float(np.mean(((clipped - reconstructed) * error_scale) ** 2)),
        "gripper_mse": float(squared_error[:, -1].mean()),
    }


def main():
    """Evaluate all saved chunks on CPU and print a JSON report to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="NPZ with chunks and train-only q01 and q99")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/fast-official-checkpoint"))
    parser.add_argument("--training-actions", type=Path, help="Pinned SO100 action Parquet for refitting bounds")
    parser.add_argument("--quantiles", nargs=2, type=float, metavar=("LOW", "HIGH"), help="Bound percentiles")
    parser.add_argument("--preserve-clipped", action="store_true", help="Compare an overflow side stream")
    args = parser.parse_args()
    if (args.training_actions is None) != (args.quantiles is None):
        parser.error("--training-actions and --quantiles must be used together")
    if args.quantiles is not None and not 0 <= args.quantiles[0] < args.quantiles[1] <= 100:
        parser.error("--quantiles must be increasing percentiles between 0 and 100")

    with np.load(args.export, allow_pickle=False) as data:
        chunks = data["chunks"].astype(np.float64)
        episodes = data["episode_indices"]
        low, high = data["q01"], data["q99"]
        provenance = {
            key: data[key].tolist()
            for key in data.files
            if key not in {"chunks", "episode_indices", "q01", "q99"}
        }
    if chunks.ndim != 3 or chunks.shape[1:] != (30, 6) or not len(chunks) or not np.isfinite(chunks).all():
        raise ValueError("Expected at least one finite SO100 chunk of shape (30, 6)")
    if episodes.shape != (len(chunks),) or not np.issubdtype(episodes.dtype, np.integer):
        raise ValueError("Expected one integer episode index per chunk")
    if low.shape != (6,) or high.shape != (6,) or not np.isfinite([low, high]).all() or np.any(high <= low):
        raise ValueError("Expected finite and nondegenerate training quantiles for all six action dimensions")

    reference_width = high - low
    if args.training_actions is not None:
        if "train_episodes" not in provenance:
            raise ValueError("Refitting bounds requires training episode IDs in the export")
        low, high = fit_bounds(
            args.training_actions, provenance["train_episodes"], episodes, args.quantiles, (low, high),
        )
    width = high - low
    if np.any(width <= 0):
        raise ValueError("Refitted bounds must span a positive interval in every dimension")
    error_scale = width / reference_width

    processor_files = {path.name: digest(path) for path in sorted(args.model_dir.iterdir()) if path.is_file()}
    if processor_files.get("processing_action_tokenizer.py") != OFFICIAL_PROCESSOR_SHA256:
        raise ValueError("FAST+ source does not match the reviewed processor")
    processor = AutoProcessor.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True)
    if processor.scale != 10:
        raise ValueError(f"Expected FAST+ scale 10, got {processor.scale}")

    normalized = 2 * (chunks - low) / width - 1
    clipped = np.clip(normalized, -1, 1)
    clipping_mask = np.abs(normalized) > 1
    fast_results = [fast_reconstruct(processor, chunk) for chunk in clipped]
    records = []
    for episode, original, bounded, outside, fast in zip(
        episodes, normalized, clipped, clipping_mask, fast_results, strict=True,
    ):
        reconstructions = {
            "fast_plus": fast,
            "bins_full_rate": bin_reconstruct(bounded, stride=1),
            "bins_stride_10": bin_reconstruct(bounded, stride=10),
            "bins_stride_8": bin_reconstruct(bounded, stride=8),
            "bins_stride_6": bin_reconstruct(bounded, stride=6),
            "bins_stride_5": bin_reconstruct(bounded, stride=5),
        }
        records.append({
            "episode": int(episode),
            "clipped_values": int(outside.sum()),
            "methods": {
                method: measure(original, bounded, *result, error_scale=error_scale)
                for method, result in reconstructions.items()
            },
        })
    summary = {
        method: {
            metric: float(np.mean([record["methods"][method][metric] for record in records]))
            for metric in ("tokens", "mse", "mse_against_clipped", "gripper_mse")
        }
        for method in records[0]["methods"]
    }
    report = {
        "export": str(args.export),
        "export_sha256": digest(args.export),
        "provenance": provenance,
        "processor_files_sha256": processor_files,
        "fast_scale": processor.scale,
        "vocabulary_sizes": {"fast_plus": processor.bpe_tokenizer.vocab_size, "bins": 256},
        "normalization": {
            "percentiles": args.quantiles or [1, 99],
            "lower": low.tolist(),
            "upper": high.tolist(),
            "training_actions_sha256": digest(args.training_actions) if args.training_actions else None,
        },
        "subsampled_frames": [0, 10, 20, 29],
        "stride_5_frames": [0, 5, 10, 15, 20, 25, 29],
        "clipped_values": int(clipping_mask.sum()),
        "clipped_by_dimension": clipping_mask.sum(axis=(0, 1)).tolist(),
        "total_values": int(clipping_mask.size),
        "clipping_only_mse": float(np.mean(((normalized - clipped) * error_scale) ** 2)),
        "summary": summary,
        "chunks": records,
    }
    if args.preserve_clipped:
        token_bits = (processor.bpe_tokenizer.vocab_size - 1).bit_length()
        report["overflow"] = compare_overflow(normalized, clipped, fast_results, episodes, error_scale, token_bits)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

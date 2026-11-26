"""Compare FAST+ and 256-level binning on saved 30-frame SO100 predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoProcessor

from experiments.aloha.compare_aloha_codecs import bin_reconstruct, digest, fast_reconstruct
from experiments.aloha.smoke_fast import OFFICIAL_PROCESSOR_SHA256


def measure(original, clipped, reconstructed, token_count):
    """Measure normalized errors before and after clipping, with gripper last."""
    squared_error = (original - reconstructed) ** 2
    return {
        "tokens": token_count,
        "mse": float(squared_error.mean()),
        "mse_against_clipped": float(np.mean((clipped - reconstructed) ** 2)),
        "gripper_mse": float(squared_error[:, -1].mean()),
    }


def main():
    """Evaluate all saved chunks on CPU and print a JSON report to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="NPZ with chunks and train-only q01 and q99")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/fast-official-checkpoint"))
    args = parser.parse_args()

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

    processor_files = {path.name: digest(path) for path in sorted(args.model_dir.iterdir()) if path.is_file()}
    if processor_files.get("processing_action_tokenizer.py") != OFFICIAL_PROCESSOR_SHA256:
        raise ValueError("FAST+ source does not match the reviewed processor")
    processor = AutoProcessor.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True)
    if processor.scale != 10:
        raise ValueError(f"Expected FAST+ scale 10, got {processor.scale}")

    normalized = 2 * (chunks - low) / (high - low) - 1
    clipped = np.clip(normalized, -1, 1)
    clipping_mask = np.abs(normalized) > 1
    records = []
    for episode, original, bounded, outside in zip(episodes, normalized, clipped, clipping_mask, strict=True):
        records.append({
            "episode": int(episode),
            "clipped_values": int(outside.sum()),
            "methods": {
                "fast_plus": measure(original, bounded, *fast_reconstruct(processor, bounded)),
                "bins_full_rate": measure(original, bounded, *bin_reconstruct(bounded, stride=1)),
                "bins_stride_10": measure(original, bounded, *bin_reconstruct(bounded, stride=10)),
                "bins_stride_5": measure(original, bounded, *bin_reconstruct(bounded, stride=5)),
            },
        })
    summary = {
        method: {
            metric: float(np.mean([record["methods"][method][metric] for record in records]))
            for metric in ("tokens", "mse", "mse_against_clipped", "gripper_mse")
        }
        for method in records[0]["methods"]
    }
    print(json.dumps({
        "export": str(args.export),
        "export_sha256": digest(args.export),
        "provenance": provenance,
        "processor_files_sha256": processor_files,
        "fast_scale": processor.scale,
        "vocabulary_sizes": {"fast_plus": processor.bpe_tokenizer.vocab_size, "bins": 256},
        "subsampled_frames": [0, 10, 20, 29],
        "stride_5_frames": [0, 5, 10, 15, 20, 25, 29],
        "clipped_values": int(clipping_mask.sum()),
        "total_values": int(clipping_mask.size),
        "clipping_only_mse": float(np.mean((normalized - clipped) ** 2)),
        "summary": summary,
        "chunks": records,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

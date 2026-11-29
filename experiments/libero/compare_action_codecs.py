"""Compare FAST+ and 256-bin reconstruction on saved LIBERO action chunks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct


FAST_MODEL_DIR = Path("/tmp/fast-official-checkpoint")
FAST_SOURCE_SHA256 = "6f021ca1f4c1b194ab6fa399d80baf3d642eadb17efb8f73301e4ac401522c20"


def load_fast_processor(model_dir, scale=10):
    """Verify the local FAST+ checkpoint before setting its DCT rounding scale."""
    from transformers import AutoProcessor

    source_hash = hashlib.sha256((model_dir / "processing_action_tokenizer.py").read_bytes()).hexdigest()
    if source_hash != FAST_SOURCE_SHA256:
        raise ValueError(f"Unexpected FAST+ processor source hash: {source_hash}")
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    if processor.scale != 10 or processor.min_token != -354:
        raise ValueError("Unexpected FAST+ processor configuration")
    processor.scale = scale
    return processor


def compress_actions(processor, actions):
    """Round-trip a ten-step action chunk and reject corrupt token decoding."""
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite actions of shape (10, 7), got {actions.shape}")
    chunk = actions.astype(np.float64)
    coefficients = np.rint(dct(chunk, axis=0, norm="ortho") * processor.scale).astype(np.int64)
    if np.any(coefficients < processor.min_token):
        raise ValueError("FAST+ would clip coefficients below its vocabulary minimum")
    sequences = processor(chunk[None])
    if len(sequences) != 1 or not sequences[0]:
        raise ValueError("FAST+ returned an invalid token sequence")
    text = processor.bpe_tokenizer.decode(sequences[0])
    recovered = np.fromiter((ord(character) + processor.min_token for character in text), dtype=np.int64)
    if not np.array_equal(recovered, coefficients.ravel()):
        raise ValueError("FAST+ token decoding changed the quantized coefficients")
    decoded = processor.decode(sequences, time_horizon=10, action_dim=7)
    if decoded.shape != (1, 10, 7) or not np.isfinite(decoded).all():
        raise ValueError("Invalid FAST+ decoded action chunk")
    if not np.allclose(decoded[0], idct(coefficients / processor.scale, axis=0, norm="ortho"), rtol=0, atol=1e-12):
        raise ValueError("FAST+ decoder output does not match the verified coefficients")
    return decoded[0], len(sequences[0])


def reconstruct_bins(chunk, retained_steps):
    """Quantize evenly spaced actions to 256 levels and interpolate the rest."""
    indices = np.rint(np.linspace(0, len(chunk) - 1, retained_steps)).astype(int)
    samples = np.clip(chunk[indices], -1, 1)
    samples = np.rint((samples + 1) * 255 / 2) * (2 / 255) - 1
    return np.column_stack([
        np.interp(np.arange(len(chunk)), indices, samples[:, dimension])
        for dimension in range(chunk.shape[1])
    ])


def compare_bounded_baseline(input_dir, processor):
    """Compare both codecs on identical complete chunks from bounded baseline rollouts."""
    results = []
    for path in sorted(input_dir.glob("**/baseline/state-*-seed-*/result.json")):
        result = json.loads(path.read_text())
        if not result.get("clip_actions"):
            raise ValueError(f"Expected a bounded baseline episode in {path.parent}")
        original = np.load(path.parent / "predicted_actions.npy")
        bounded = np.load(path.parent / "actions.npy")
        if original.shape != (result["steps"], 7) or not np.isfinite(original).all():
            raise ValueError(f"Invalid predictions in {path.parent}")
        if not np.array_equal(bounded, np.clip(original, -1, 1)):
            raise ValueError(f"Baseline commands differ from the bounded predictions in {path.parent}")
        for start in range(0, len(bounded) - 9, 10):
            chunk = bounded[start : start + 10]
            fast, fast_tokens = compress_actions(processor, chunk)
            fast = np.clip(fast, -1, 1)
            bins = reconstruct_bins(chunk, retained_steps=10)
            results.append({
                "suite": result["suite"], "task_id": result["task_id"], "initial_state": result["initial_state"],
                "seed": result["seed"], "first_step": start,
                "raw_values_clipped": int(np.count_nonzero(np.abs(original[start : start + 10]) > 1)),
                "mse": {"fast": float(np.mean((fast - chunk) ** 2)), "bins_10": float(np.mean((bins - chunk) ** 2))},
                "gripper_sign_mismatches": {
                    name: int(np.count_nonzero(np.sign(actions[:, -1]) != np.sign(chunk[:, -1])))
                    for name, actions in (("fast", fast), ("bins_10", bins))
                },
                "fast_tokens": fast_tokens,
            })
    if not results:
        raise ValueError(f"No complete ten-step bounded baseline chunks found in {input_dir}")
    return {
        "input_dir": str(input_dir),
        "reference": "Complete chunks of the commands sent by bounded baseline episodes.",
        "fast_scale": processor.scale,
        "complete_chunks": len(results),
        "values_outside_nominal_range": sum(row["raw_values_clipped"] for row in results),
        "action_values": len(results) * 70,
        "mean_mse": {name: float(np.mean([row["mse"][name] for row in results])) for name in ("fast", "bins_10")},
        "mean_tokens_per_chunk": {"fast": float(np.mean([row["fast_tokens"] for row in results])), "bins_10": 70},
        "gripper_sign_mismatches": {
            name: sum(row["gripper_sign_mismatches"][name] for row in results) for name in ("fast", "bins_10")
        },
        "vocabulary_size": {"fast": processor.vocab_size, "bins_10": 256},
        "chunks": results,
    }


def main():
    """Summarize complete ten-step chunks from saved rollout episodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/libero-varied"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fast-scale", type=float, default=None)
    parser.add_argument("--fast-model-dir", type=Path, default=FAST_MODEL_DIR)
    parser.add_argument("--baseline-reference", action="store_true",
                        help="compare both codecs on complete chunks from bounded baseline episodes")
    args = parser.parse_args()
    if args.baseline_reference and args.fast_scale is None:
        parser.error("--baseline-reference requires --fast-scale")
    processor = None
    if args.fast_scale is not None:
        if not np.isfinite(args.fast_scale) or args.fast_scale <= 0:
            parser.error("--fast-scale must be finite and positive")
        processor = load_fast_processor(args.fast_model_dir, args.fast_scale)
    summary = (compare_bounded_baseline(args.input_dir, processor) if args.baseline_reference
               else compare_saved_fast(args.input_dir, processor))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "chunks"}, indent=2))


def compare_saved_fast(input_dir, processor):
    """Reproduce the historical comparison on predictions saved by FAST+ rollouts."""
    metrics = {name: [] for name in ("fast", "bins_10", "bins_9")}
    tokens = []
    alternate_errors = []
    alternate_tokens = []
    episode_count = 0
    outside_range = 0
    for path in sorted(input_dir.glob("**/fast/state-*-seed-*/result.json")):
        result = json.loads(path.read_text())
        original = np.load(path.parent / "predicted_actions.npy")
        decoded = np.load(path.parent / "actions.npy")
        if original.shape != decoded.shape or original.ndim != 2 or original.shape[1] != 7:
            raise ValueError(f"Invalid actions in {path.parent}")
        if not np.isfinite(original).all() or not np.isfinite(decoded).all():
            raise ValueError(f"Non-finite actions in {path.parent}")
        full_chunks = len(original) // 10
        if len(result["token_counts_per_full_chunk"]) < full_chunks:
            raise ValueError(f"Missing token counts in {path}")
        tokens.extend(result["token_counts_per_full_chunk"][:full_chunks])
        episode_count += 1
        for start in range(0, full_chunks * 10, 10):
            chunk = original[start : start + 10]
            outside_range += int(np.count_nonzero(np.abs(chunk) > 1))
            metrics["fast"].append(float(np.mean((decoded[start : start + 10] - chunk) ** 2)))
            if processor is not None:
                reconstructed, token_count = compress_actions(processor, chunk)
                alternate_errors.append(float(np.mean((reconstructed - chunk) ** 2)))
                alternate_tokens.append(token_count)
            for count in (10, 9):
                reconstruction = reconstruct_bins(chunk, count)
                metrics[f"bins_{count}"].append(float(np.mean((reconstruction - chunk) ** 2)))
    if not tokens:
        raise ValueError(f"No complete ten-step FAST+ chunks found in {input_dir}")
    summary = {
        "input_dir": str(input_dir),
        "episodes": episode_count,
        "complete_chunks": len(tokens),
        "values_outside_nominal_range": outside_range,
        "action_values": len(tokens) * 10 * 7,
        "mean_mse": {name: float(np.mean(values)) for name, values in metrics.items()},
        "mean_tokens_per_chunk": {"fast": float(np.mean(tokens)), "bins_10": 70, "bins_9": 63},
        "bins_clipping": "Clip inputs to [-1, 1] before quantization; error includes clipping.",
    }
    if processor is not None:
        summary["alternate_fast_scale"] = processor.scale
        summary["mean_mse"]["alternate_fast"] = float(np.mean(alternate_errors))
        summary["mean_tokens_per_chunk"]["alternate_fast"] = float(np.mean(alternate_tokens))
    return summary


if __name__ == "__main__":
    main()

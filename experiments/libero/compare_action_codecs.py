"""Compare FAST+ and 256-bin reconstruction on saved LIBERO action chunks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct


def reconstruct_bins(chunk, retained_steps):
    """Quantize evenly spaced actions to 256 levels and interpolate the rest."""
    indices = np.rint(np.linspace(0, len(chunk) - 1, retained_steps)).astype(int)
    samples = np.clip(chunk[indices], -1, 1)
    samples = np.rint((samples + 1) * 255 / 2) * (2 / 255) - 1
    return np.column_stack([
        np.interp(np.arange(len(chunk)), indices, samples[:, dimension])
        for dimension in range(chunk.shape[1])
    ])


def main():
    """Summarize complete ten-step chunks from saved FAST+ episodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/libero-varied"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fast-scale", type=float, default=None)
    parser.add_argument("--fast-model-dir", type=Path, default=Path("/tmp/fast-official-checkpoint"))
    args = parser.parse_args()
    processor = None
    if args.fast_scale is not None:
        if args.fast_scale <= 0:
            parser.error("--fast-scale must be positive")
        from transformers import AutoProcessor

        source_hash = hashlib.sha256((args.fast_model_dir / "processing_action_tokenizer.py").read_bytes()).hexdigest()
        if source_hash != "6f021ca1f4c1b194ab6fa399d80baf3d642eadb17efb8f73301e4ac401522c20":
            raise ValueError(f"Unexpected FAST+ processor source hash: {source_hash}")
        processor = AutoProcessor.from_pretrained(str(args.fast_model_dir), trust_remote_code=True, local_files_only=True)
        if processor.scale != 10 or processor.min_token != -354:
            raise ValueError("Unexpected FAST+ processor configuration")
        processor.scale = args.fast_scale
    metrics = {name: [] for name in ("fast", "bins_10", "bins_9")}
    tokens = []
    alternate_errors = []
    alternate_tokens = []
    episode_count = 0
    outside_range = 0
    for path in sorted(args.input_dir.glob("**/fast/state-*-seed-*/result.json")):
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
                coefficients = np.rint(dct(chunk.astype(np.float64), axis=0, norm="ortho") * processor.scale).astype(np.int64)
                if np.any(coefficients < processor.min_token):
                    raise ValueError("Alternate scale clips coefficients below the tokenizer minimum")
                sequence = processor(chunk[None].astype(np.float64))
                if len(sequence) != 1 or not sequence[0]:
                    raise ValueError("Alternate scale produced an invalid token sequence")
                text = processor.bpe_tokenizer.decode(sequence[0])
                recovered = np.fromiter((ord(character) + processor.min_token for character in text), dtype=np.int64)
                if not np.array_equal(recovered, coefficients.ravel()):
                    raise ValueError("Alternate scale changed quantized coefficients during token decoding")
                reconstructed = processor.decode(sequence, time_horizon=10, action_dim=7)
                if reconstructed.shape != (1, 10, 7) or not np.allclose(
                    reconstructed[0], idct(coefficients / processor.scale, axis=0, norm="ortho"), rtol=0, atol=1e-12
                ):
                    raise ValueError("Alternate scale failed FAST+ reconstruction verification")
                alternate_errors.append(float(np.mean((reconstructed[0] - chunk) ** 2)))
                alternate_tokens.append(len(sequence[0]))
            for count in (10, 9):
                reconstruction = reconstruct_bins(chunk, count)
                metrics[f"bins_{count}"].append(float(np.mean((reconstruction - chunk) ** 2)))
    if not tokens:
        raise ValueError(f"No complete ten-step FAST+ chunks found in {args.input_dir}")
    summary = {
        "input_dir": str(args.input_dir),
        "episodes": episode_count,
        "complete_chunks": len(tokens),
        "values_outside_nominal_range": outside_range,
        "action_values": len(tokens) * 10 * 7,
        "mean_mse": {name: float(np.mean(values)) for name, values in metrics.items()},
        "mean_tokens_per_chunk": {"fast": float(np.mean(tokens)), "bins_10": 70, "bins_9": 63},
        "bins_clipping": "Clip inputs to [-1, 1] before quantization; error includes clipping.",
    }
    if processor is not None:
        summary["alternate_fast_scale"] = args.fast_scale
        summary["mean_mse"]["alternate_fast"] = float(np.mean(alternate_errors))
        summary["mean_tokens_per_chunk"]["alternate_fast"] = float(np.mean(alternate_tokens))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

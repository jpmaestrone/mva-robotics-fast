"""Deterministic encode/decode smoke test for the official FAST+ processor."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoProcessor


OFFICIAL_PROCESSOR_SHA256 = "6f021ca1f4c1b194ab6fa399d80baf3d642eadb17efb8f73301e4ac401522c20"


def main() -> None:
    """Check the reviewed processor source, then report round-trip statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    arguments = parser.parse_args()

    processor_path = arguments.model_dir / "processing_action_tokenizer.py"
    source_hash = hashlib.sha256(processor_path.read_bytes()).hexdigest()
    if source_hash != OFFICIAL_PROCESSOR_SHA256:
        raise ValueError(f"Official processor source hash changed: {source_hash}")

    time = np.arange(50, dtype=np.float64) / 50.0
    channels = np.arange(14, dtype=np.float64)
    smooth_chunk = 0.35 * np.sin(2 * np.pi * time[:, None] * (1 + channels[None, :] % 3))
    smooth_chunk += 0.12 * np.cos(2 * np.pi * time[:, None] * 0.5 + channels[None, :] / 7)
    action_chunks = np.stack((smooth_chunk, 0.8 * smooth_chunk + 0.05))
    assert action_chunks.shape == (2, 50, 14)
    assert np.max(np.abs(action_chunks)) <= 1.0

    processor = AutoProcessor.from_pretrained(str(arguments.model_dir), trust_remote_code=True)
    token_sequences = processor(action_chunks)
    reconstructed = processor.decode(token_sequences, time_horizon=50, action_dim=14)
    assert len(token_sequences) == 2
    assert all(isinstance(token, int) for sequence in token_sequences for token in sequence)
    assert all(len(sequence) > 0 for sequence in token_sequences)
    assert reconstructed.shape == action_chunks.shape
    assert np.isfinite(reconstructed).all()

    per_chunk_mse = np.mean((action_chunks - reconstructed) ** 2, axis=(1, 2))
    if np.max(per_chunk_mse) >= 0.02:
        raise AssertionError(f"Unexpectedly high reconstruction MSE: {per_chunk_mse}")
    print(json.dumps({
        "input_shape": list(action_chunks.shape),
        "decoded_shape": list(reconstructed.shape),
        "token_counts": [len(sequence) for sequence in token_sequences],
        "per_chunk_mse": per_chunk_mse.tolist(),
        "max_absolute_error": float(np.max(np.abs(action_chunks - reconstructed))),
    }, indent=2))


if __name__ == "__main__":
    main()

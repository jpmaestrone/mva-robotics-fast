"""Measure BPE compression on held-out ALOHA validation action chunks."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import time
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct

from compare_aloha_codecs import DATASET_REVISION, HORIZON, SPLITS, load_episodes
from smoke_fast import OFFICIAL_PROCESSOR_SHA256


def main():
    """Fit BPE on training episodes and verify validation coefficient round trips."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/aloha_sim_transfer_cube_human"))
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/fast-official-checkpoint"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=10)
    parser.add_argument("--vocab-size", type=int, default=1024)
    args = parser.parse_args()
    if not np.isfinite(args.scale) or args.scale <= 0 or args.vocab_size <= 0:
        parser.error("--scale and --vocab-size must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)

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
    start = time.perf_counter()
    processor = module.UniversalActionProcessor.fit(train_chunks, scale=args.scale, vocab_size=args.vocab_size,
                                                    time_horizon=HORIZON, action_dim=14)
    fit_seconds = time.perf_counter() - start

    records = []
    for episode in SPLITS["validation"]:
        normalized = (episodes[episode] - midpoint) / half_range
        for start_index in range(0, len(normalized), HORIZON):
            original = normalized[start_index:start_index + HORIZON]
            chunk = np.clip(original, -1, 1)
            coefficients = np.rint(dct(chunk, axis=0, norm="ortho") * args.scale).astype(int)
            tokens = processor(chunk)[0]
            decoded = np.array([ord(character) + processor.min_token
                                for character in processor.bpe_tokenizer.decode(tokens)])
            if not np.array_equal(decoded, coefficients.ravel()):
                raise ValueError(f"BPE coefficient round trip failed for episode {episode}, frame {start_index}")
            reconstructed = idct(decoded.reshape(chunk.shape) / args.scale, axis=0, norm="ortho")
            error = reconstructed - original
            records.append({"episode": episode, "start_frame": start_index, "tokens": len(tokens),
                            "zero_coefficients": int(np.count_nonzero(coefficients == 0)),
                            "clipped_values": int(np.count_nonzero(np.abs(original) > 1)),
                            "mse": float(np.mean(error ** 2)),
                            "max_abs_error": float(np.max(np.abs(error))),
                            "gripper_mae": np.mean(np.abs(error[:, [6, 13]]), axis=0).tolist()})

    result = {"dataset_revision": DATASET_REVISION, "processor_revision": "ec4d7aa71691cac0b8bed6942be45684db2110f4",
              "source_sha256": source_hash, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "data_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
              "versions": {name: importlib.metadata.version(name) for name in
                           ("numpy", "scipy", "pyarrow", "transformers", "tokenizers")},
              "python": platform.python_version(), "platform": platform.platform(),
              "train_episodes": list(SPLITS["train"]), "validation_episodes": list(SPLITS["validation"]),
              "normalization_q01": low.tolist(), "normalization_q99": high.tolist(),
              "scale": args.scale, "vocab_size": args.vocab_size, "train_chunks": len(train_chunks),
              "fit_seconds": fit_seconds, "coefficient_round_trips_verified": len(records), "chunks": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(f"Validation chunks: {len(records)}; mean BPE tokens: {np.mean([r['tokens'] for r in records]):.2f}; "
          f"zero fraction: {sum(r['zero_coefficients'] for r in records) / (len(records) * 700):.4f}; "
          f"MSE: {np.mean([r['mse'] for r in records]):.8f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

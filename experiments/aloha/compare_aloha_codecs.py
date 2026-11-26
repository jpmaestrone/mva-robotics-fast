"""Compare FAST+ and temporal-subsampled 256-level action codecs on ALOHA."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet
from scipy.fft import dct, idct
from transformers import AutoProcessor

if __package__:
    from .smoke_fast import OFFICIAL_PROCESSOR_SHA256
else:
    from smoke_fast import OFFICIAL_PROCESSOR_SHA256

DATASET_REVISION = "6a43d500f101255823a9d2b9dc244eeb01a2cd31"
INSERTION_REVISION = "cc571a3c661df81b566dbfde3d5c1e85fcdf7884"
DATASETS = {
    "cube-transfer": ("aloha_sim_transfer_cube_human", DATASET_REVISION, 400),
    "insertion": ("aloha_sim_insertion_human", INSERTION_REVISION, 500),
}
PROCESSOR_REVISION = "ec4d7aa71691cac0b8bed6942be45684db2110f4"
SPLITS = {"train": range(0, 40), "validation": range(40, 45), "test": range(45, 50)}
STRIDES = (1, 2, 4, 8, 12)
COARSER_STRIDES = (16, 25)
INSERTION_TEST_STRIDE = 25
HORIZON = 50
DIMENSIONS = 14
GRIPPER_INDICES = {"left_gripper": 6, "right_gripper": 13}
EPISODE_METADATA = Path("meta/episodes/chunk-000/file-000.parquet")


def digest(path):
    """Return the SHA-256 digest of a local file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_episodes(data_dir, *, dataset="cube-transfer", include_insertion_test=False):
    """Verify shard boundaries and decode insertion test actions only when requested."""
    _, _, episode_length = DATASETS[dataset]
    episode_count = SPLITS["test"].stop
    data_end = episode_count * episode_length
    insertion_test_start = SPLITS["test"].start * episode_length if dataset == "insertion" else data_end
    action_end = data_end if include_insertion_test else insertion_test_start
    info = json.loads((data_dir / "meta/info.json").read_text())
    action = info["features"]["action"]
    names = action["names"]["motors"]
    if (info["codebase_version"] != "v3.0" or info["fps"] != HORIZON or action["fps"] != HORIZON
            or info["total_episodes"] != episode_count or info["total_frames"] != data_end
            or action["dtype"] != "float32" or action["shape"] != [DIMENSIONS]
            or len(names) != DIMENSIONS or len(set(names)) != DIMENSIONS
            or any(names[index] != name for name, index in GRIPPER_INDICES.items())):
        raise ValueError(f"Unexpected {dataset} metadata or action layout")

    paths = sorted((data_dir / "data").rglob("*.parquet"))
    if not paths:
        raise ValueError("No action Parquet files found")
    episode_metadata = None
    if dataset == "insertion":
        columns = ["episode_index", "length", "dataset_from_index", "dataset_to_index", "data/chunk_index", "data/file_index"]
        episode_metadata = parquet.read_table(data_dir / EPISODE_METADATA, columns=columns).to_pydict()
        if (episode_metadata["episode_index"] != list(range(episode_count))
                or episode_metadata["length"] != [episode_length] * episode_count
                or episode_metadata["dataset_from_index"] != list(range(0, data_end, episode_length))
                or episode_metadata["dataset_to_index"] != list(range(episode_length, data_end + 1, episode_length))):
            raise ValueError("Insertion episode metadata does not describe contiguous 500-frame episodes")

    columns = {"episode_index": pa.int64(), "frame_index": pa.int64(), "index": pa.int64(),
               "timestamp": pa.float32(), "next.done": pa.bool_()}
    episodes = {}
    first_index = 0
    for path in paths:
        shard = parquet.ParquetFile(path)
        schema = shard.schema_arrow
        expected_types = {**columns, "action": pa.list_(pa.float32())}
        if any(name not in schema.names or schema.field(name).type != dtype for name, dtype in expected_types.items()):
            raise ValueError(f"Unexpected action or boundary schema in {path}")
        bounds = shard.read(columns=list(columns))
        last_index = first_index + bounds.num_rows
        if (not bounds.num_rows or last_index > data_end or last_index % episode_length
                or first_index < insertion_test_start < last_index
                or any(column.null_count for column in bounds.columns)):
            raise ValueError(f"Unexpected number of rows, split boundary, or null values in {path}")
        indices = np.arange(first_index, last_index)
        frames = indices % episode_length
        if (not np.array_equal(bounds["index"].to_numpy(), indices)
                or not np.array_equal(bounds["episode_index"].to_numpy(), indices // episode_length)
                or not np.array_equal(bounds["frame_index"].to_numpy(), frames)
                or not np.allclose(bounds["timestamp"].to_numpy(), frames / HORIZON, rtol=0, atol=1e-6)
                or not np.array_equal(bounds["next.done"].to_numpy(), frames == episode_length - 1)):
            raise ValueError(f"Invalid episode, frame, timestamp, or terminal boundary in {path}")
        shard_episodes = range(first_index // episode_length, last_index // episode_length)
        if episode_metadata is not None:
            for episode in shard_episodes:
                expected_path = info["data_path"].format(
                    chunk_index=episode_metadata["data/chunk_index"][episode],
                    file_index=episode_metadata["data/file_index"][episode],
                )
                if path.relative_to(data_dir).as_posix() != expected_path:
                    raise ValueError(f"Insertion episode {episode} is in the wrong shard: {path}")
        if last_index <= action_end:
            action_rows = shard.read(columns=["action"])["action"].to_pylist()
            if any(row is None or len(row) != DIMENSIONS for row in action_rows):
                raise ValueError(f"Actions must be {DIMENSIONS}-dimensional in {path}")
            actions = np.asarray(action_rows, dtype=np.float64)
            if not np.isfinite(actions).all():
                raise ValueError(f"Actions must be finite in {path}")
            episodes.update(zip(shard_episodes, actions.reshape(-1, episode_length, DIMENSIONS)))
        first_index = last_index
    if first_index != data_end:
        raise ValueError(f"Expected {data_end} frames across all {dataset} shards; found {first_index}")
    return episodes, paths


def bin_reconstruct(chunk, stride):
    """Quantize sampled frames to 256 endpoint levels and interpolate in time."""
    horizon = chunk.shape[0]
    sample_indices = np.unique(np.append(np.arange(0, horizon, stride), horizon - 1))
    return bin_reconstruct_frames(chunk, sample_indices)


def bin_reconstruct_frames(chunk, sample_indices):
    """Reconstruct a chunk from 256-level samples at fixed frame indices."""
    horizon, dimensions = chunk.shape
    levels = np.rint((chunk[sample_indices] + 1) * 255 / 2).astype(int)
    samples = levels * (2 / 255) - 1
    reconstruction = np.column_stack([
        np.interp(np.arange(horizon), sample_indices, samples[:, dimension])
        for dimension in range(dimensions)
    ])
    return reconstruction, len(sample_indices) * dimensions


def fast_reconstruct(processor, chunk):
    """Fail on coefficient corruption or decoder fallback before returning actions."""
    horizon, dimensions = chunk.shape
    sequences = processor(chunk[None, :, :])
    if len(sequences) != 1 or not sequences[0]:
        raise ValueError("FAST+ returned an empty or invalid sequence")
    expected = np.rint(dct(chunk, axis=0, norm="ortho") * processor.scale).astype(np.int64)
    if np.any(expected < processor.min_token):
        raise ValueError("FAST+ would clip coefficients below its vocabulary minimum")
    decoded_text = processor.bpe_tokenizer.decode(sequences[0])
    decoded_coefficients = np.fromiter((ord(character) + processor.min_token for character in decoded_text), dtype=np.int64)
    if not np.array_equal(decoded_coefficients, expected.ravel()):
        raise ValueError("FAST+ BPE coefficient round trip failed")
    reconstructed = processor.decode(sequences, time_horizon=horizon, action_dim=dimensions)
    if reconstructed.shape != (1, horizon, dimensions) or not np.isfinite(reconstructed).all():
        raise ValueError("Invalid FAST+ decoder output")
    expected_actions = idct(expected / processor.scale, axis=0, norm="ortho")
    if not np.allclose(reconstructed[0], expected_actions, rtol=0, atol=1e-12):
        raise ValueError("FAST+ decoder output does not match the verified coefficients")
    return reconstructed[0], len(sequences[0])


def error_metrics(original, reconstructed, scale):
    """Calculate normalized and raw errors, including clipping loss."""
    difference = reconstructed - original
    raw_difference = difference * scale
    return {
        "mse": float(np.mean(difference ** 2)),
        "mae": float(np.mean(np.abs(difference))),
        "max_abs": float(np.max(np.abs(difference))),
        "per_dimension_mse": np.mean(difference ** 2, axis=0).tolist(),
        "per_dimension_mae": np.mean(np.abs(difference), axis=0).tolist(),
        "per_dimension_max_abs": np.max(np.abs(difference), axis=0).tolist(),
        "raw_mse": float(np.mean(raw_difference ** 2)),
        "raw_mae": float(np.mean(np.abs(raw_difference))),
        "raw_max_abs": float(np.max(np.abs(raw_difference))),
        "raw_per_dimension_mse": np.mean(raw_difference ** 2, axis=0).tolist(),
        "raw_per_dimension_mae": np.mean(np.abs(raw_difference), axis=0).tolist(),
        "raw_per_dimension_max_abs": np.max(np.abs(raw_difference), axis=0).tolist(),
    }


def mean_gripper_errors(chunks):
    """Average each gripper's normalized reconstruction errors over equal-length chunks."""
    return {
        name: {
            metric: float(np.mean([chunk[f"per_dimension_{metric}"][index] for chunk in chunks]))
            for metric in ("mse", "mae")
        }
        for name, index in GRIPPER_INDICES.items()
    }


def summarize(records):
    """Summarize chunk metrics and retain episode-level means for uncertainty."""
    result = {}
    for method in records[0]["methods"]:
        chunks = [record["methods"][method] for record in records]
        tokens = np.array([chunk["tokens"] for chunk in chunks])
        episode_summaries = {}
        for episode in sorted({record["episode"] for record in records}):
            group = [record["methods"][method] for record in records if record["episode"] == episode]
            episode_summaries[str(episode)] = {
                key: float(np.mean([item[key] for item in group]))
                for key in ("tokens", "mse", "mae", "max_abs", "raw_mse", "raw_mae", "raw_max_abs")
            }
            episode_summaries[str(episode)]["grippers"] = mean_gripper_errors(group)
        result[method] = {
            "tokens_mean": float(np.mean(tokens)), "tokens_median": float(np.median(tokens)),
            "tokens_p90": float(np.percentile(tokens, 90)),
            "mse": float(np.mean([chunk["mse"] for chunk in chunks])),
            "mae": float(np.mean([chunk["mae"] for chunk in chunks])),
            "max_abs": float(max(chunk["max_abs"] for chunk in chunks)),
            "grippers": mean_gripper_errors(chunks),
            "episode_mean_mse_sd": float(np.std([episode["mse"] for episode in episode_summaries.values()], ddof=1)) if len(episode_summaries) > 1 else None,
            "episode_mean_mae_sd": float(np.std([episode["mae"] for episode in episode_summaries.values()], ddof=1)) if len(episode_summaries) > 1 else None,
            "episodes": episode_summaries,
        }
    return result


def make_plots(output_dir, records, examples, names):
    """Save per-chunk rate–distortion plots and one representative trajectory."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method in records[0]["methods"]:
        values = [record["methods"][method] for record in records]
        for axis, metric in zip(axes, ("mse", "mae")):
            axis.scatter([value["tokens"] for value in values], [value[metric] for value in values], s=12, alpha=0.5, label=method)
            axis.set(xlabel="Tokens per chunk", ylabel=f"Normalized {metric.upper()}")
    axes[0].legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(output_dir / "rate_distortion.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for axis, dimension in zip(axes, (0, 6, 7, 13)):
        for method, trajectory in examples.items():
            axis.plot(trajectory[:, dimension], label=method, linewidth=1)
        axis.set_ylabel(names[dimension])
    axes[0].legend(fontsize="small", ncol=3)
    axes[-1].set_xlabel("Frame within first test chunk")
    figure.suptitle("Normalized trajectories before clipping")
    figure.tight_layout()
    figure.savefig(output_dir / "trajectories.png", dpi=160)
    plt.close(figure)


def main():
    """Run validation or test using a fixed episode split and saved validation choice."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="cube-transfer")
    parser.add_argument("--data-dir", type=Path, help="Override the local directory for the selected dataset")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/fast-official-checkpoint"))
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-chunks-per-episode", type=int)
    parser.add_argument("--include-coarser-bins", action="store_true",
                        help="Include bin strides 16 and 25 in validation")
    parser.add_argument("--validation-results", type=Path)
    args = parser.parse_args()
    if args.max_chunks_per_episode is not None and (args.max_chunks_per_episode < 1 or args.split != "validation"):
        parser.error("--max-chunks-per-episode must be positive and is validation-only")
    if args.include_coarser_bins and args.split != "validation":
        parser.error("--include-coarser-bins is validation-only")
    if args.split == "test" and not args.validation_results:
        parser.error("test requires --validation-results from a complete validation run")
    dataset_name, dataset_revision, episode_length = DATASETS[args.dataset]
    if args.data_dir is None:
        args.data_dir = Path("data") / dataset_name
    source_hash = digest(args.model_dir / "processing_action_tokenizer.py")
    if source_hash != OFFICIAL_PROCESSOR_SHA256:
        raise ValueError(f"Official processor source hash changed: {source_hash}")
    episodes, paths = load_episodes(args.data_dir, dataset=args.dataset)
    train_actions = np.concatenate([episodes[episode] for episode in SPLITS["train"]])
    low, high = np.percentile(train_actions, [1, 99], axis=0)
    if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(high <= low):
        raise ValueError("Invalid or degenerate training quantiles")
    midpoint, scale = (high + low) / 2, (high - low) / 2
    processor = AutoProcessor.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True)
    if processor.scale != 10:
        raise ValueError(f"Expected FAST+ scale 10, got {processor.scale}")
    file_hashes = {str(path): digest(path) for path in paths}
    metadata_paths = [args.data_dir / "meta/info.json"]
    if args.dataset == "insertion":
        metadata_paths.append(args.data_dir / EPISODE_METADATA)
    metadata_hashes = {str(path): digest(path) for path in metadata_paths}
    model_hashes = {path.name: digest(path) for path in sorted(args.model_dir.iterdir()) if path.is_file()}
    package_versions = {name: __import__(name).__version__ for name in ("numpy", "scipy", "pyarrow", "transformers", "tokenizers", "matplotlib")}
    episode_split = {name: list(episodes_range) for name, episodes_range in SPLITS.items()}
    selected_stride = None
    validation_results_sha256 = None
    strides = STRIDES + COARSER_STRIDES if args.include_coarser_bins else STRIDES
    if args.split == "test":
        validation_bytes = args.validation_results.read_bytes()
        validation = json.loads(validation_bytes)
        if (validation["split"] != "validation" or validation["max_chunks_per_episode"] is not None
                or validation["episode_split"] != episode_split
                or validation["dataset_revision"] != dataset_revision or validation.get("metadata_sha256") != metadata_hashes
                or validation["data_sha256"] != file_hashes or validation["processor_source_sha256"] != source_hash
                or validation["processor_files_sha256"] != model_hashes or validation["package_versions"] != package_versions
                or validation["normalization"]["q01"] != low.tolist() or validation["normalization"]["q99"] != high.tolist()
                or validation["script_sha256"] != digest(Path(__file__))):
            raise ValueError("Validation provenance does not match this complete test run")
        selected_stride = validation["selected_stride"]
        if selected_stride not in STRIDES + COARSER_STRIDES or selected_stride not in validation.get("bin_strides", []):
            raise ValueError("Invalid validation-selected stride")
        if args.dataset == "insertion":
            if (validation["bin_strides"] != list(STRIDES + COARSER_STRIDES)
                    or selected_stride != INSERTION_TEST_STRIDE):
                raise ValueError("Insertion test requires complete closer token-budget validation selecting stride 25")
            episodes, _ = load_episodes(args.data_dir, dataset=args.dataset, include_insertion_test=True)
        validation_results_sha256 = hashlib.sha256(validation_bytes).hexdigest()
        strides = tuple(sorted({1, selected_stride}))
    records, examples = [], {}
    outside_count = np.zeros(DIMENSIONS, dtype=np.int64)
    clipping_squared_error = 0.0
    clipping_mse_by_episode = {}
    for episode in SPLITS[args.split]:
        episode_actions = episodes[episode]
        chunks = len(episode_actions) // HORIZON
        if args.max_chunks_per_episode is not None:
            chunks = min(chunks, args.max_chunks_per_episode)
        episode_clipping_squared_error = 0.0
        for chunk_index in range(chunks):
            raw = episode_actions[chunk_index * HORIZON:(chunk_index + 1) * HORIZON]
            normalized = (raw - midpoint) / scale
            outside_count += np.sum(np.abs(normalized) > 1, axis=0)
            clipped = np.clip(normalized, -1, 1)
            episode_clipping_squared_error += np.sum((clipped - normalized) ** 2)
            fast, token_count = fast_reconstruct(processor, clipped)
            methods = {"fast": {"tokens": token_count, **error_metrics(normalized, fast, scale)}}
            reconstructions = {"original": normalized, "fast": fast}
            for stride in strides:
                reconstructed, token_count = bin_reconstruct(clipped, stride)
                method = f"bins_stride_{stride}"
                methods[method] = {"tokens": token_count, **error_metrics(normalized, reconstructed, scale)}
                reconstructions[method] = reconstructed
            records.append({"episode": episode, "start_frame": chunk_index * HORIZON, "methods": methods})
            if not examples:
                examples = reconstructions
        clipping_mse_by_episode[str(episode)] = float(episode_clipping_squared_error / (chunks * HORIZON * DIMENSIONS))
        clipping_squared_error += episode_clipping_squared_error
    summary = summarize(records)
    if args.split == "validation":
        fast_mean = summary["fast"]["tokens_mean"]
        selected_stride = min(strides, key=lambda stride: (abs(summary[f"bins_stride_{stride}"]["tokens_mean"] - fast_mean), stride))
    names = json.loads((args.data_dir / "meta/info.json").read_text())["features"]["action"]["names"]["motors"]
    git_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--short"], text=True).strip()
    value_count = len(records) * HORIZON
    results = {
        "dataset": f"lerobot/{dataset_name}", "dataset_revision": dataset_revision,
        "processor_revision": PROCESSOR_REVISION,
        "processor_source_sha256": source_hash, "processor_files_sha256": model_hashes, "data_sha256": file_hashes,
        "metadata_sha256": metadata_hashes,
        "script_sha256": digest(Path(__file__)), "git_revision": git_revision, "git_status": git_status,
        "python": sys.version, "platform": platform.platform(),
        "package_versions": package_versions,
        "split": args.split, "episode_split": episode_split,
        "validation_results_sha256": validation_results_sha256,
        "max_chunks_per_episode": args.max_chunks_per_episode,
        "episode_lengths": {str(episode): episode_length for episode in range(SPLITS["test"].stop)},
        "action_episodes_loaded": sorted(episodes),
        "fps": HORIZON, "chunk_horizon": HORIZON, "action_names": names, "gripper_indices": GRIPPER_INDICES,
        "normalization": {"q01": low.tolist(), "q99": high.tolist(), "fit_episodes": list(SPLITS["train"])},
        "outside_interval_counts_per_dimension": outside_count.tolist(), "values_per_dimension": value_count,
        "clipping": {
            "fraction": float(outside_count.sum() / (value_count * DIMENSIONS)),
            "fraction_per_dimension": (outside_count / value_count).tolist(),
            "reference_mse": float(clipping_squared_error / (value_count * DIMENSIONS)),
            "reference_mse_by_episode": clipping_mse_by_episode,
        },
        "fast": {"scale": processor.scale, "vocab_size": processor.vocab_size, "vocabulary": "released FAST+"},
        "bin_strides": list(strides),
        "selected_stride": selected_stride, "selection_rule": "closest validation mean token count to FAST; ties choose smaller stride",
        "baseline": "256 endpoint levels; sample stride and final frame, linearly interpolate",
        "summary": summary, "chunks": records,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / f"{args.split}.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    if args.split == "test":
        make_plots(args.output_dir, records, examples, names)
        lines = ["| Method | Mean tokens | Median tokens | P90 tokens | Normalized MSE | Normalized MAE | Max absolute error | Episode mean MSE SD |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for method, metrics in summary.items():
            lines.append(f"| {method} | {metrics['tokens_mean']:.2f} | {metrics['tokens_median']:.2f} | {metrics['tokens_p90']:.2f} | {metrics['mse']:.6g} | {metrics['mae']:.6g} | {metrics['max_abs']:.6g} | {metrics['episode_mean_mse_sd']:.6g} |")
        (args.output_dir / "results_table.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"result_file": str(result_path), "split": args.split, "chunks": len(records),
                      "episode_lengths": results["episode_lengths"], "outside_interval_counts_per_dimension": outside_count.tolist(),
                      "values_per_dimension": value_count, "selected_stride": selected_stride,
                      "summary": {name: {key: value for key, value in metrics.items() if key != "episodes"} for name, metrics in summary.items()}}, indent=2))


if __name__ == "__main__":
    main()

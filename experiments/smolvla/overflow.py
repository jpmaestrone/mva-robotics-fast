"""Compare a byte-aligned side stream for SO100 actions outside the coding bounds."""

import numpy as np

from experiments.aloha.compare_aloha_codecs import bin_reconstruct_frames


OVERFLOW_ENTRY = np.dtype([("index", "u1"), ("value", "<f2")])


def encode_overflow(original, clipped):
    """Store a one-byte count, then the flattened index and float16 value for each overflow."""
    indices = np.flatnonzero(original != clipped)
    if original.size > 255:
        raise ValueError("Overflow indices and the entry count must fit in one byte")
    values = original.ravel()[indices]
    if np.any(np.abs(values) > np.finfo(np.float16).max):
        raise ValueError("Overflow value exceeds the float16 range")
    entries = np.empty(len(indices), dtype=OVERFLOW_ENTRY)
    entries["index"] = indices
    entries["value"] = values
    return bytes([len(entries)]) + entries.tobytes()


def restore_overflow(reconstructed, payload):
    """Replace the decoded actions at the positions carried by the side stream."""
    if not payload or len(payload) != 1 + payload[0] * OVERFLOW_ENTRY.itemsize:
        raise ValueError("Invalid overflow payload length")
    entries = np.frombuffer(payload, dtype=OVERFLOW_ENTRY, offset=1)
    decoded = reconstructed.flatten()
    decoded[entries["index"]] = entries["value"]
    return decoded.reshape(reconstructed.shape)


def estimate_grouped_bits(original, clipped):
    """Count a byte for the run count, two bytes per run, and float16 values."""
    outside = original != clipped
    starts = outside.copy()
    starts[1:] &= ~outside[:-1]
    # Each run header fits a three-bit joint, a five-bit start and a five-bit length.
    return 8 + 16 * (int(starts.sum()) + int(outside.sum()))


def bin_frame_indices(mean_bits, shape):
    """Pick the uniform frame schedule closest to the mean payload budget."""
    horizon, dimensions = shape
    count = int(np.clip(np.rint(mean_bits / (8 * dimensions)), 2, horizon))
    return np.rint(np.linspace(0, horizon - 1, count)).astype(int)


def scores(target, decoded, bits, error_scale):
    """Report payload bits and MSE in the same units as the clipping sweep."""
    squared = ((decoded - target) * error_scale) ** 2
    return {"bits": bits, "mse": float(squared.mean()), "gripper_mse": float(squared[:, -1].mean())}


def average_scores(records):
    """Average equal-length chunk scores for each method."""
    return {
        method: {
            metric: float(np.mean([record["methods"][method][metric] for record in records]))
            for metric in ("bits", "mse", "gripper_mse")
        }
        for method in records[0]["methods"]
    }


def compare_overflow(original, clipped, fast_results, episodes, error_scale, token_bits):
    """Compare plain and overflow-preserving codecs with similar mean bit budgets."""
    payloads = [encode_overflow(target, bounded) for target, bounded in zip(original, clipped, strict=True)]
    token_counts = [count for _, count in fast_results]
    if max(token_counts) > 255:
        raise ValueError("FAST+ token count exceeds the one-byte header")
    # One byte for the token count, then packed token IDs with byte padding.
    fast_bits = [8 * (1 + (token_bits * count + 7) // 8) for count in token_counts]
    side_bits = [8 * len(payload) for payload in payloads]
    core_frames = bin_frame_indices(np.mean(fast_bits), clipped.shape[1:])
    total_frames = bin_frame_indices(np.mean(fast_bits) + np.mean(side_bits), clipped.shape[1:])
    records = []
    for episode, target, bounded, (fast, _), core, side, payload in zip(
        episodes, original, clipped, fast_results, fast_bits, side_bits, payloads, strict=True,
    ):
        bins_core, core_tokens = bin_reconstruct_frames(bounded, core_frames)
        bins_total, total_tokens = bin_reconstruct_frames(bounded, total_frames)
        records.append({
            "episode": int(episode),
            "overflow_values": payload[0],
            "side_bits": side,
            "estimated_grouped_side_bits": estimate_grouped_bits(target, bounded),
            "methods": {
                "fast_clipped": scores(target, fast, core, error_scale),
                "fast_with_overflow": scores(target, restore_overflow(fast, payload), core + side, error_scale),
                "bins_clipped_at_core_budget": scores(target, bins_core, core_tokens * 8, error_scale),
                "bins_clipped_at_total_budget": scores(target, bins_total, total_tokens * 8, error_scale),
                "bins_with_overflow": scores(target, restore_overflow(bins_core, payload), core_tokens * 8 + side, error_scale),
            },
        })
    return {
        "bin_frames_at_core_budget": core_frames.tolist(),
        "bin_frames_at_total_budget": total_frames.tolist(),
        "mean_side_bits": float(np.mean(side_bits)),
        "mean_estimated_grouped_side_bits": float(
            np.mean([record["estimated_grouped_side_bits"] for record in records])
        ),
        "summary": average_scores(records),
        "by_episode": {
            str(episode): average_scores([record for record in records if record["episode"] == episode])
            for episode in np.unique(episodes)
        },
        "chunks": records,
    }

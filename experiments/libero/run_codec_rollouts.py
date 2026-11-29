"""Run the paired LIBERO codec pilot, then evaluate the fixed follow-up settings."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np

from compare_action_codecs import compare_bounded_baseline, load_fast_processor
from rollout_policy import SETTLING_STEPS, SUITE_MAX_STEPS


SUITES = ("libero_spatial", "libero_goal")
CONDITIONS = {"baseline": "baseline", "fast-scale-80": "fast", "bins": "bins"}
FAST_SCALE = 80


def write_json(path, record):
    """Save an auditable record as indented JSON."""
    path.write_text(json.dumps(record, indent=2) + "\n")


def check_episode(episode_dir, suite, state, seed, condition):
    """Verify rollout artifacts, protocol settings, bounds, and token counts."""
    record = json.loads((episode_dir / "result.json").read_text())
    max_steps = SUITE_MAX_STEPS[suite]
    expected = (suite, 0, state, seed, condition, CONDITIONS[condition], max_steps, True)
    fields = ("suite", "task_id", "initial_state", "seed", "condition", "codec", "max_steps", "clip_actions")
    if tuple(record[key] for key in fields) != expected:
        raise ValueError(f"Unexpected episode settings in {episode_dir}")
    steps = record["steps"]
    if not (0 < steps <= max_steps and (record["success"] or steps == max_steps)):
        raise ValueError(f"Incomplete episode in {episode_dir}")
    predictions = np.load(episode_dir / "predicted_actions.npy")
    commands = np.load(episode_dir / "actions.npy")
    chunks = np.load(episode_dir / "predicted_chunks.npy")
    chunk_count = (steps + 9) // 10
    if (
        predictions.shape != (steps, 7) or commands.shape != predictions.shape
        or chunks.shape != (chunk_count, 10, 7)
        or not np.array_equal(predictions, chunks.reshape(-1, 7)[:steps])
        or not np.isfinite(chunks).all() or not np.isfinite(commands).all()
        or np.any(np.abs(commands) > 1) or not (episode_dir / "rollout.gif").stat().st_size
    ):
        raise ValueError(f"Invalid episode artifacts in {episode_dir}")
    tokens = record["token_counts_per_full_chunk"]
    if condition == "baseline":
        if tokens or record["codec_action_mse"] != 0 or not np.array_equal(commands, np.clip(predictions, -1, 1)):
            raise ValueError(f"Baseline did not apply the bounded predictions in {episode_dir}")
    elif condition == "bins":
        if tokens != [70] * chunk_count:
            raise ValueError(f"Expected 70 bin tokens per full planned chunk in {episode_dir}")
    elif record["fast_scale"] != FAST_SCALE or len(tokens) != chunk_count or any(count <= 0 for count in tokens):
        raise ValueError(f"Missing verified FAST+ scale-{FAST_SCALE} chunks in {episode_dir}")
    return record, chunks[0]


def run_phase(phase_dir, settings, fast_model_dir):
    """Run each matched setting serially and verify the common start across its three arms."""
    results = []
    for suite, state, seed in settings:
        runs = {}
        first_chunk = None
        for condition, codec in CONDITIONS.items():
            episode_dir = phase_dir / suite / "task-00" / condition / f"state-{state:02d}-seed-{seed}"
            episode_dir.mkdir(parents=True, exist_ok=True)
            log_path = episode_dir / "stdout.log"
            command = [
                sys.executable, str(Path(__file__).with_name("rollout_policy.py")),
                "--suite", suite, "--initial-state", str(state), "--seed", str(seed), "--codec", codec,
                "--clip-actions", "--fast-model-dir", str(fast_model_dir), "--output-dir", str(phase_dir),
            ]
            if codec == "fast":
                command.extend(("--fast-scale", str(FAST_SCALE)))
            print(f"{phase_dir.name}: {suite}, state {state}, seed {seed}, {condition}", flush=True)
            with log_path.open("w") as log:
                finished = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if finished.returncode:
                raise RuntimeError(f"Rollout exited {finished.returncode}. See {log_path}")
            record, chunk = check_episode(episode_dir, suite, state, seed, condition)
            if first_chunk is None:
                first_chunk = chunk
            elif (
                record["post_settling_state_sha256"] != runs["baseline"]["post_settling_state_sha256"]
                or not np.array_equal(chunk, first_chunk)
            ):
                raise ValueError(f"Post-settling state or first predicted chunk differs in {episode_dir}")
            runs[condition] = record
            print(f"  success={record['success']}, steps={record['steps']}, seconds={record['elapsed_seconds']:.1f}", flush=True)
        results.append({"suite": suite, "initial_state": state, "seed": seed, "runs": runs})
    return results


def summarize(results):
    """Count successes and discordant outcomes by suite and across matched settings."""
    summary = {}
    for label in (*SUITES, "all"):
        groups = [row["runs"] for row in results if row["suite"] == label or label == "all"]
        fast_only = sum(group["fast-scale-80"]["success"] and not group["bins"]["success"] for group in groups)
        bins_only = sum(group["bins"]["success"] and not group["fast-scale-80"]["success"] for group in groups)
        summary[label] = {
            "settings": len(groups),
            "successes": {condition: sum(group[condition]["success"] for group in groups) for condition in CONDITIONS},
            "fast_only": fast_only,
            "bins_only": bins_only,
            "paired_success_difference": (fast_only - bins_only) / len(groups),
        }
    return summary


def main():
    """Record the protocol, pass the pilot gate, then save evaluation and same-input results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/libero-codec-rollouts"))
    parser.add_argument("--fast-model-dir", type=Path, default=Path("models/fast-official-checkpoint"))
    args = parser.parse_args()
    pilot = list(product(SUITES, (5,), (5,)))
    evaluation = list(product(SUITES, (3, 4), (3, 4)))
    source_dir = Path(__file__).parent
    args.output_dir.mkdir(parents=True, exist_ok=True)
    phase_summary = "summary.json"
    for phase in ("pilot", "eval"):
        (args.output_dir / phase / phase_summary).unlink(missing_ok=True)
    (args.output_dir / "eval" / "same-input-codecs.json").unlink(missing_ok=True)
    write_json(args.output_dir / "manifest.json", {
        "task_id": 0, "pilot": pilot, "evaluation": evaluation, "conditions": list(CONDITIONS),
        "fast_scale": FAST_SCALE, "clip_actions": True, "settling_steps": SETTLING_STEPS,
        "max_steps": {suite: SUITE_MAX_STEPS[suite] for suite in SUITES}, "steps_per_replan": 10,
        "pulsevla_revision": "f85a37fbd3fe724c3067d4bd0a6a531ca5b3a1c4",
        "fast_revision": "ec4d7aa71691cac0b8bed6942be45684db2110f4",
        "fast_model_dir": str(args.fast_model_dir),
        "libero_commit": subprocess.check_output(["git", "-C", "data/libero", "rev-parse", "HEAD"], text=True).strip(),
        "repo_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {
            name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
            for name in ("rollout_policy.py", "compare_action_codecs.py", Path(__file__).name)
        },
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "mujoco", "robosuite", "numpy", "scipy", "transformers")},
    })
    pilot_dir = args.output_dir / "pilot"
    piloted = run_phase(pilot_dir, pilot, args.fast_model_dir)
    write_json(pilot_dir / phase_summary, {"checks_passed": True, "settings": piloted})
    print("Pilot checks passed. Starting evaluation.", flush=True)
    eval_dir = args.output_dir / "eval"
    evaluated = run_phase(eval_dir, evaluation, args.fast_model_dir)
    summary = summarize(evaluated)
    write_json(eval_dir / phase_summary, {"success_counts": summary, "settings": evaluated})
    processor = load_fast_processor(args.fast_model_dir, FAST_SCALE)
    write_json(eval_dir / "same-input-codecs.json", compare_bounded_baseline(eval_dir, processor))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

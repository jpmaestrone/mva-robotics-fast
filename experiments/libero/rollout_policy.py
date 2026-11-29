"""Run one exploratory PulseVLA policy rollout in LIBERO on the CPU."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from safetensors.torch import load_file
from smolvla import SmolVLA, SmolVLAProcessor, Tokenizer, load_lerobot_norm_stats, load_smolvla_config
from smolvla.types import Obs

from compare_action_codecs import FAST_MODEL_DIR, FAST_SOURCE_SHA256, compress_actions, load_fast_processor, reconstruct_bins


MODEL_DIR = Path("models/pulsevla-libero")
OUTPUT_DIR = Path("outputs/libero-paired")
SUITE_MAX_STEPS = {"libero_object": 280, "libero_spatial": 280, "libero_goal": 300}
SETTLING_STEPS = 10


def policy_observation(observation, task_description):
    """Format LIBERO cameras and robot state as the policy's documented inputs."""
    images = {}
    for name, camera in (("image", "agentview_image"), ("image2", "robot0_eye_in_hand_image")):
        frame = np.ascontiguousarray(observation[camera][::-1, ::-1])
        images[name] = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float() / 255

    quaternion = np.asarray(observation["robot0_eef_quat"], dtype=np.float32)
    scalar = np.clip(quaternion[3], -1, 1)
    denominator = np.sqrt(max(1 - scalar * scalar, 0))
    axis_angle = np.zeros(3) if denominator <= 1e-10 else quaternion[:3] / denominator * (2 * np.arccos(scalar))
    state = np.concatenate(
        [observation["robot0_eef_pos"], axis_angle, observation["robot0_gripper_qpos"]]
    ).astype(np.float32)
    return Obs(images=images, state=torch.from_numpy(state).unsqueeze(0), task=[task_description])


def main():
    """Run a single fixed-initial-state episode and save its frames and outcome."""
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--initial-state", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--suite", choices=tuple(SUITE_MAX_STEPS), default="libero_object")
    parser.add_argument("--codec", choices=("baseline", "fast", "bins"), default="baseline")
    parser.add_argument("--fast-scale", type=float, help="FAST+ rounding scale (default: 10)")
    parser.add_argument("--fast-model-dir", type=Path, default=FAST_MODEL_DIR)
    parser.add_argument("--clip-actions", action="store_true",
                        help="clip predictions and reconstructed commands to [-1, 1]")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.max_steps is None:
        args.max_steps = SUITE_MAX_STEPS[args.suite]
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.initial_state < 0:
        parser.error("--initial-state must be nonnegative")
    if args.fast_scale is not None:
        if args.codec != "fast":
            parser.error("--fast-scale requires --codec fast")
        if not np.isfinite(args.fast_scale) or args.fast_scale <= 0:
            parser.error("--fast-scale must be finite and positive")
    fast_scale = (10 if args.fast_scale is None else args.fast_scale) if args.codec == "fast" else None
    fast_processor = load_fast_processor(args.fast_model_dir, fast_scale) if fast_scale is not None else None

    config = load_smolvla_config(MODEL_DIR / "config.json")
    model = SmolVLA(config).float().eval()
    model.load_state_dict(load_file(str(MODEL_DIR / "model.safetensors")))
    tokenizer = Tokenizer(str(MODEL_DIR / "tokenizer.json"), max_length=config.tokenizer_max_length)
    stats = load_lerobot_norm_stats(str(MODEL_DIR / "norm_stats.safetensors"))
    processor = SmolVLAProcessor(config, tokenizer, stats, device="cpu")
    torch.manual_seed(args.seed)

    suite = benchmark.get_benchmark_dict()[args.suite]()
    if not 0 <= args.task_id < suite.n_tasks:
        parser.error(f"--task-id must be between 0 and {suite.n_tasks - 1}")
    task = suite.get_task(args.task_id)
    task_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    state_path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    # LIBERO's fixed initial states include NumPy objects; load only the pinned source's file.
    initial_states = torch.load(state_path, weights_only=False)
    if args.initial_state >= len(initial_states):
        parser.error(f"--initial-state must be less than {len(initial_states)}")
    environment = OffScreenRenderEnv(bddl_file_name=str(task_path), camera_heights=256, camera_widths=256)
    frames = []
    executed_actions = []
    predicted_actions = []
    predicted_chunks = []
    token_counts = []
    decoded_outside_range = 0
    success = False
    try:
        environment.seed(args.seed)
        environment.reset()
        observation = environment.set_init_state(initial_states[args.initial_state])
        for _ in range(SETTLING_STEPS):
            observation, _, _, _ = environment.step([0, 0, 0, 0, 0, 0, -1])
        state_hash = hashlib.sha256(environment.get_sim_state().tobytes()).hexdigest()
        print(f"Task: {task.language}", flush=True)
        while len(frames) < args.max_steps and not success:
            model_input = processor.to_model_input(policy_observation(observation, task.language))
            with torch.inference_mode():
                actions = processor.postprocess_action(model.predict_action_chunk(model_input)[:, :10])[0].numpy()
            if actions.shape != (10, 7) or not np.isfinite(actions).all():
                raise ValueError(f"Expected finite predictions of shape (10, 7), got {actions.shape}")
            predicted_chunks.append(actions.copy())
            codec_input = np.clip(actions, -1, 1) if args.clip_actions else actions
            if fast_processor is not None:
                decoded, token_count = compress_actions(fast_processor, codec_input)
                token_counts.append(token_count)
            elif args.codec == "bins":
                decoded = reconstruct_bins(codec_input, retained_steps=10)
                token_counts.append(int(codec_input.size))
            else:
                decoded = codec_input
            sent_actions = np.clip(decoded, -1, 1) if args.clip_actions else decoded
            for predicted_action, decoded_action, action in zip(actions, decoded, sent_actions):
                observation, _, _, _ = environment.step(action)
                executed_actions.append(action.copy())
                predicted_actions.append(predicted_action.copy())
                decoded_outside_range += np.count_nonzero(np.abs(decoded_action) > 1)
                frames.append(Image.fromarray(np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])))
                success = bool(environment.check_success())
                if success or len(frames) >= args.max_steps:
                    break
            print(f"Steps: {len(frames)}, success: {success}", flush=True)
    finally:
        environment.close()

    suite_dir = args.output_dir if args.suite == "libero_object" else args.output_dir / args.suite
    condition = args.codec
    if fast_scale is not None and fast_scale != 10:
        condition = f"fast-scale-{fast_scale!r}".removesuffix(".0")
    output_dir = suite_dir / f"task-{args.task_id:02d}" / condition / f"state-{args.initial_state:02d}-seed-{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "result.json"
    result_path.unlink(missing_ok=True)
    frames[0].save(output_dir / "rollout.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
    executed_actions = np.asarray(executed_actions)
    predicted_actions = np.asarray(predicted_actions)
    np.save(output_dir / "actions.npy", executed_actions)
    np.save(output_dir / "predicted_actions.npy", predicted_actions)
    np.save(output_dir / "predicted_chunks.npy", np.asarray(predicted_chunks))
    errors = executed_actions - predicted_actions
    reference = np.clip(predicted_actions, -1, 1) if args.clip_actions else predicted_actions
    if args.codec == "bins" and not args.clip_actions:
        reference = np.clip(predicted_actions, -1, 1)
    result = {"suite": args.suite, "task_id": args.task_id, "task": task.language, "initial_state": args.initial_state,
              "seed": args.seed, "codec": args.codec, "condition": condition, "fast_scale": fast_scale,
              "clip_actions": args.clip_actions, "post_settling_state_sha256": state_hash,
              "steps": len(frames), "max_steps": args.max_steps, "elapsed_seconds": perf_counter() - started,
              "success": success, "action_mse": float(np.mean(errors ** 2)),
              "action_max_abs_error": float(np.max(np.abs(errors))),
              "codec_action_mse": float(np.mean((executed_actions - reference) ** 2)),
              "gripper_sign_mismatches": int(np.count_nonzero(np.sign(executed_actions[:, -1]) != np.sign(reference[:, -1]))),
              "predicted_outside_nominal_range": int(np.count_nonzero(np.abs(predicted_actions) > 1)),
              "decoded_outside_nominal_range": int(decoded_outside_range),
              "token_counts_per_full_chunk": token_counts,
              "fast_source_sha256": FAST_SOURCE_SHA256 if fast_processor is not None else None}
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved rollout, actions, and result to {output_dir}")


if __name__ == "__main__":
    main()

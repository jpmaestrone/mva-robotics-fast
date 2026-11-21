"""Run one exploratory PulseVLA policy rollout in LIBERO on the CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from safetensors.torch import load_file
from scipy.fft import dct, idct
from smolvla import SmolVLA, SmolVLAProcessor, Tokenizer, load_lerobot_norm_stats, load_smolvla_config
from smolvla.types import Obs


MODEL_DIR = Path("models/pulsevla-libero")
OUTPUT_DIR = Path("outputs/libero-paired")
FAST_SOURCE_SHA256 = "6f021ca1f4c1b194ab6fa399d80baf3d642eadb17efb8f73301e4ac401522c20"
SUITE_MAX_STEPS = {"libero_object": 280, "libero_spatial": 280, "libero_goal": 300}


def load_fast_processor(model_dir):
    """Load the reviewed official FAST+ processor from a local checkpoint."""
    from transformers import AutoProcessor

    source_hash = hashlib.sha256((model_dir / "processing_action_tokenizer.py").read_bytes()).hexdigest()
    if source_hash != FAST_SOURCE_SHA256:
        raise ValueError(f"Unexpected FAST+ processor source hash: {source_hash}")
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    if processor.scale != 10 or processor.min_token != -354:
        raise ValueError("Unexpected FAST+ processor configuration")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--initial-state", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--suite", choices=tuple(SUITE_MAX_STEPS), default="libero_object")
    parser.add_argument("--codec", choices=("baseline", "fast"), default="baseline")
    parser.add_argument("--fast-model-dir", type=Path, default=Path("/tmp/fast-official-checkpoint"))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.max_steps is None:
        args.max_steps = SUITE_MAX_STEPS[args.suite]
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.initial_state < 0:
        parser.error("--initial-state must be nonnegative")
    fast_processor = load_fast_processor(args.fast_model_dir) if args.codec == "fast" else None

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
    token_counts = []
    success = False
    try:
        environment.seed(args.seed)
        environment.reset()
        observation = environment.set_init_state(initial_states[args.initial_state])
        for _ in range(10):
            observation, _, _, _ = environment.step([0, 0, 0, 0, 0, 0, -1])
        print(f"Task: {task.language}", flush=True)
        while len(frames) < args.max_steps and not success:
            model_input = processor.to_model_input(policy_observation(observation, task.language))
            with torch.inference_mode():
                actions = processor.postprocess_action(model.predict_action_chunk(model_input)[:, :10])[0].numpy()
            if fast_processor is not None:
                sent_actions, token_count = compress_actions(fast_processor, actions)
                token_counts.append(token_count)
            else:
                sent_actions = actions
            for predicted_action, action in zip(actions, sent_actions):
                observation, _, _, _ = environment.step(action)
                executed_actions.append(action.copy())
                predicted_actions.append(predicted_action.copy())
                frames.append(Image.fromarray(np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])))
                success = bool(environment.check_success())
                if success or len(frames) >= args.max_steps:
                    break
            print(f"Steps: {len(frames)}, success: {success}", flush=True)
    finally:
        environment.close()

    suite_dir = args.output_dir if args.suite == "libero_object" else args.output_dir / args.suite
    output_dir = suite_dir / f"task-{args.task_id:02d}" / args.codec / f"state-{args.initial_state:02d}-seed-{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    frames[0].save(output_dir / "rollout.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
    np.save(output_dir / "actions.npy", np.asarray(executed_actions))
    np.save(output_dir / "predicted_actions.npy", np.asarray(predicted_actions))
    errors = np.asarray(executed_actions) - np.asarray(predicted_actions)
    result = {"suite": args.suite, "task_id": args.task_id, "task": task.language, "initial_state": args.initial_state,
              "seed": args.seed, "codec": args.codec, "steps": len(frames), "max_steps": args.max_steps,
              "success": success, "action_mse": float(np.mean(errors ** 2)),
              "action_max_abs_error": float(np.max(np.abs(errors))),
              "predicted_outside_nominal_range": int(np.count_nonzero(np.abs(predicted_actions) > 1)),
              "token_counts_per_full_chunk": token_counts,
              "fast_source_sha256": FAST_SOURCE_SHA256 if fast_processor is not None else None}
    (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved rollout, actions, and result to {output_dir}")


if __name__ == "__main__":
    main()

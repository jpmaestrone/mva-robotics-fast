"""Run one exploratory PulseVLA policy rollout in LIBERO on the CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from safetensors.torch import load_file
from smolvla import SmolVLA, SmolVLAProcessor, Tokenizer, load_lerobot_norm_stats, load_smolvla_config
from smolvla.types import Obs


MODEL_DIR = Path("models/pulsevla-libero")
OUTPUT_DIR = Path("outputs/libero-policy")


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
    parser.add_argument("--max-steps", type=int, default=280)
    parser.add_argument("--initial-state", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.initial_state < 0:
        parser.error("--initial-state must be nonnegative")

    config = load_smolvla_config(MODEL_DIR / "config.json")
    model = SmolVLA(config).float().eval()
    model.load_state_dict(load_file(str(MODEL_DIR / "model.safetensors")))
    tokenizer = Tokenizer(str(MODEL_DIR / "tokenizer.json"), max_length=config.tokenizer_max_length)
    stats = load_lerobot_norm_stats(str(MODEL_DIR / "norm_stats.safetensors"))
    processor = SmolVLAProcessor(config, tokenizer, stats, device="cpu")
    torch.manual_seed(args.seed)

    suite = benchmark.get_benchmark_dict()["libero_object"]()
    task = suite.get_task(0)
    task_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    state_path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    # LIBERO's fixed initial states include NumPy objects; load only the pinned source's file.
    initial_states = torch.load(state_path, weights_only=False)
    if args.initial_state >= len(initial_states):
        parser.error(f"--initial-state must be less than {len(initial_states)}")
    environment = OffScreenRenderEnv(bddl_file_name=str(task_path), camera_heights=256, camera_widths=256)
    frames = []
    executed_actions = []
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
            for action in actions:
                observation, _, _, _ = environment.step(action)
                executed_actions.append(action.copy())
                frames.append(Image.fromarray(np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])))
                success = bool(environment.check_success())
                if success or len(frames) >= args.max_steps:
                    break
            print(f"Steps: {len(frames)}, success: {success}", flush=True)
    finally:
        environment.close()

    output_dir = OUTPUT_DIR / f"state-{args.initial_state:02d}-seed-{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    frames[0].save(output_dir / "rollout.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
    np.save(output_dir / "actions.npy", np.asarray(executed_actions))
    result = {"suite": "libero_object", "task_id": 0, "task": task.language, "initial_state": args.initial_state,
              "seed": args.seed, "steps": len(frames), "max_steps": args.max_steps, "success": success}
    (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved rollout, actions, and result to {output_dir}")


if __name__ == "__main__":
    main()

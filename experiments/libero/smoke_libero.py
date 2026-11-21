"""Reset a LIBERO task, advance ten no-op steps, and save a camera frame."""

from pathlib import Path

from PIL import Image
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def main():
    """Run the simulator-only smoke test on the first LIBERO-10 task."""
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(0)
    task_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    print(f"Task: {task.language}", flush=True)

    environment = OffScreenRenderEnv(
        bddl_file_name=str(task_path), camera_heights=128, camera_widths=128
    )
    try:
        environment.seed(0)
        environment.reset()
        environment.set_init_state(suite.get_task_init_states(0)[0])
        for _ in range(10):
            observation, _, _, _ = environment.step([0.0] * 7)

        image = observation["agentview_image"]
        output_path = Path("outputs/libero-smoke/frame.png")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image[::-1, ::-1]).save(output_path)
        print(f"Completed 10 steps; saved {image.shape} image to {output_path}")
    finally:
        environment.close()


if __name__ == "__main__":
    main()

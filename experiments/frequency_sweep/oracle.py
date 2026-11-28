"""Codec-only check: execute the noise-free expert's plans after an encode/decode round trip.

At every replan, the expert's plan for the next chunk is computed from the current state
(on a copy of the environment), encoded, decoded and executed open loop for the task's
execution length. Any failure is caused by the codec, not by learning.
"""

import argparse

import numpy as np

import action_codecs
import tasks
import train_eval


def oracle(task, hz, codec_name, scale, demos, episodes, chunk_seconds=1.0):
    horizon = int(round(chunk_seconds * hz))
    train, _ = tasks.collect_demos(task, demos, hz, 0)
    _, chunks = train_eval.build_chunks(train, horizon, max(1, hz // 10), 0)
    codec = action_codecs.build(codec_name, chunks, horizon, task.action_dim, scale, bounds_percentile=task.bounds_percentile)
    lengths = [len(t) for t in codec.encode(chunks[:5000])]
    env = tasks.make_env(task, episodes, hz, train_eval.EVAL_SEED)
    env.reset()
    execute = max(1, int(round(task.execute_seconds * hz)))
    for start in range(0, int(round(task.episode_seconds * hz)), execute):
        plans = train_eval.expert_plans(env, horizon)
        actions = np.stack([codec.decode(t)[0] for t in codec.encode(plans)])
        for k in range(execute):
            env.step(actions[:, k])
    return {"success": float(env.success.mean()), "collision": float(env.collided.mean()),
            "tokens": float(np.mean(lengths)), **env.extra_metrics()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(tasks.TASKS), default="trace")
    parser.add_argument("--hz", type=int, nargs="+", default=[10, 25, 50, 100])
    parser.add_argument("--codecs", nargs="+", default=["naive", "dct", "fast"])
    parser.add_argument("--scale", type=float, help="FAST and DCT-only scale; default set by --task")
    parser.add_argument("--demos", type=int, default=300, help="demos used to fit the codecs")
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    task = tasks.TASKS[args.task]
    scale = args.scale or task.fast_scale
    print(f"| Codec | Hz | Success | Collisions | Tokens/chunk | Tracking error (mm) |\n| --- | ---: | ---: | ---: | ---: | ---: |")
    for name in args.codecs:
        for hz in args.hz:
            r = oracle(task, hz, name, scale, args.demos, args.episodes)
            tracking = f"{r['tracking_error_mean_mm']:.2f}" if "tracking_error_mean_mm" in r else "–"
            print(f"| {name} | {hz} | {r['success']:.0%} | {r['collision']:.0%} | {r['tokens']:.1f} | {tracking} |", flush=True)


if __name__ == "__main__":
    main()

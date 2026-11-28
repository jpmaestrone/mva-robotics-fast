"""Train an autoregressive token policy on scripted demos, then evaluate it in closed loop.

One run = one (task, control frequency, tokenizer, training seed). Demos depend only on
--task, --data-seed and the frequency, so every tokenizer and seed sees the same data.
Tasks come from `sim.py` (pick-and-place) and `trace_sim.py` (curve tracing).
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import action_codecs
import tasks
from policy import Policy

OUTPUT_DIR = Path("outputs/frequency-sweep")
EVAL_SEED = 10_000  # evaluation initial states never appear in the demos
SAVED_ROLLOUTS = 8


def build_chunks(episodes, horizon, stride=1, seed=0):
    """Chunks start every `stride` steps (random phase per episode); actions past the end repeat the last one."""
    rng = np.random.default_rng(seed)
    observations, chunks = [], []
    for obs, actions in episodes:
        padded = np.concatenate([actions, np.repeat(actions[-1:], horizon, 0)])
        starts = np.arange(rng.integers(stride), len(actions), stride)
        observations.append(obs[starts])
        chunks.append(np.stack([padded[t:t + horizon] for t in starts]))
    return np.concatenate(observations).astype(np.float32), np.concatenate(chunks).astype(np.float32)


def pack(token_lists, eos, pad):
    """Rows of [t_1 .. t_n, EOS, pad ...]; returns array and lengths including EOS."""
    lengths = np.array([len(t) + 1 for t in token_lists])
    packed = np.full((len(token_lists), lengths.max()), pad, dtype=np.int16)
    for i, tokens in enumerate(token_lists):
        packed[i, :len(tokens)] = tokens
        packed[i, len(tokens)] = eos
    return packed, lengths


def batch_tensors(packed, lengths, index, bos, device):
    length = int(lengths[index].max())
    target = torch.from_numpy(packed[index, :length].astype(np.int64)).to(device)
    mask = torch.arange(length, device=device)[None] < torch.from_numpy(lengths[index]).to(device)[:, None]
    inputs = torch.cat([torch.full_like(target[:, :1], bos), target[:, :-1]], 1)
    inputs = torch.where(mask, inputs, torch.zeros_like(inputs))  # padding inputs are never attended by targets
    return inputs, target.masked_fill(~mask, -100)


def evaluate_loss(model, obs, packed, lengths, device, batch_size=256):
    model.eval()
    total, tokens = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(obs), batch_size):
            index = np.arange(start, min(start + batch_size, len(obs)))
            inputs, target = batch_tensors(packed, lengths, index, model.bos, device)
            logits = model(torch.from_numpy(obs[index]).to(device), inputs)
            total += F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), ignore_index=-100, reduction="sum").item()
            tokens += int((target != -100).sum())
    model.train()
    return total / tokens, total / len(obs)


def expert_plans(env, horizon):
    """Noise-free expert actions for the next `horizon` steps from every env's current state."""
    ghost = copy.deepcopy(env)
    obs, plans = ghost.observe(), []
    for _ in range(horizon):
        action = ghost.expert(obs)
        plans.append(action)
        obs = ghost.step(action)
    return np.stack(plans, 1)


def plan_errors(codec, predicted, reference, gripper_dim):
    """Per-row normalized velocity MSE (over steps and velocity dims) and gripper-sign agreement (None without a gripper)."""
    difference = action_codecs.normalize(predicted, codec.low, codec.high) - action_codecs.normalize(reference, codec.low, codec.high)
    dims = [d for d in range(codec.dim) if d != gripper_dim]
    velocity = np.mean(difference[..., dims] ** 2, axis=(-2, -1))
    if gripper_dim is None:
        return velocity, None
    gripper = np.mean((predicted[..., gripper_dim] > 0) == (reference[..., gripper_dim] > 0), axis=-1)
    return velocity, gripper


def decode_options(codec, mode):
    """Keyword arguments for Policy.generate: fixed length for naive, optional count constraint for FAST."""
    options = {"fixed_length": codec.fixed_length}
    if codec.fixed_length is None and mode == "constrained":
        options.update(token_lengths=codec.token_lengths(), target_count=codec.horizon * codec.dim)
    return options


def offline_plan_error(model, codec, obs_n, chunks, device, max_tokens, count, decoding, gripper_dim, batch_size=250):
    """Greedy plans on held-out demo states against the recorded expert chunks."""
    index = np.linspace(0, len(obs_n) - 1, min(count, len(obs_n))).astype(np.int64)
    model.eval()
    velocity, gripper, invalid = [], [], 0
    for start in range(0, len(index), batch_size):
        part = index[start:start + batch_size]
        rows = model.generate(torch.from_numpy(obs_n[part]).to(device), max_tokens, **decoding)
        decoded = [codec.decode(row) for row in rows]
        invalid += sum(not ok for _, ok in decoded)
        v, g = plan_errors(codec, np.stack([chunk for chunk, _ in decoded]), chunks[part].astype(np.float64), gripper_dim)
        velocity.append(v)
        gripper.append(g)
    model.train()
    return {"chunks": len(index), "velocity_nmse": float(np.concatenate(velocity).mean()),
            "gripper_agreement": None if gripper_dim is None else float(np.concatenate(gripper).mean()),
            "invalid_decode_fraction": invalid / len(index)}


def rollout(model, codec, obs_mean, obs_std, hz, episodes, execute_seconds, device, max_tokens, task, decoding,
            plan_error=True):
    env = tasks.make_env(task, episodes, hz, EVAL_SEED)
    obs = env.reset()
    saved = min(SAVED_ROLLOUTS, episodes)
    horizon = codec.horizon
    execute = max(1, min(horizon, int(round(execute_seconds * hz))))
    max_steps = int(round(task.episode_seconds * hz))
    success_step = np.full(episodes, -1)
    invalid, generated, replans, inference_seconds = 0, [], 0, 0.0
    plan_full, plan_executed, plan_gripper = [], [], []
    trace = []
    step = 0
    model.eval()
    while step < max_steps:
        start = time.perf_counter()
        rows = model.generate(torch.from_numpy((obs - obs_mean) / obs_std).to(device), max_tokens, **decoding)
        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_seconds += time.perf_counter() - start
        replans += 1
        decoded = [codec.decode(row) for row in rows]
        invalid += sum(not ok for _, ok in decoded)
        generated += [len(row) for row in rows]
        actions = np.stack([chunk for chunk, _ in decoded])
        active = ~env.success
        if plan_error and active.any():
            reference = expert_plans(env, horizon)
            full, gripper = plan_errors(codec, actions[active], reference[active], task.gripper_dim)
            executed, _ = plan_errors(codec, actions[active, :execute], reference[active, :execute], task.gripper_dim)
            plan_full.append(full)
            plan_executed.append(executed)
            if gripper is not None:
                plan_gripper.append(gripper)
        for k in range(execute):
            trace.append(env.trace_row(saved))
            obs = env.step(actions[:, k])
            success_step[env.success & (success_step < 0)] = step
            step += 1
            if step >= max_steps:
                break
        if env.success.all():
            break
    successes = success_step >= 0
    return {
        "success_rate": float(successes.mean()),
        "successes": int(successes.sum()),
        "collision_rate": float(env.collided.mean()),
        "episodes": episodes,
        "mean_seconds_to_success": float((success_step[successes] + 1).mean() / hz) if successes.any() else None,
        "invalid_decode_fraction": invalid / (replans * episodes),
        "mean_generated_tokens": float(np.mean(generated)),
        "replans": replans,
        "execute_steps_per_replan": execute,
        "inference_seconds_per_replan": inference_seconds / replans,
        # Policy plan vs the noise-free expert plan from the same state, over replans of unfinished episodes.
        "closed_loop_plan_velocity_nmse": float(np.concatenate(plan_full).mean()) if plan_full else None,
        "closed_loop_plan_velocity_nmse_executed": float(np.concatenate(plan_executed).mean()) if plan_executed else None,
        "closed_loop_plan_gripper_agreement": float(np.concatenate(plan_gripper).mean()) if plan_gripper else None,
        **env.extra_metrics(),
    }, np.stack(trace), successes, env.render_info(saved)


def expert_reference(hz, episodes, task):
    env = tasks.make_env(task, episodes, hz, EVAL_SEED)
    obs = env.reset()
    for _ in range(int(round(task.episode_seconds * hz))):
        obs = env.step(env.expert(obs))
    return float(env.success.mean())


def parse_steps(text):
    return sorted({int(x) for x in text.split(",") if x.strip()}) if text else []


CURVE_CLOSED_LOOP_KEYS = ("success_rate", "collision_rate", "invalid_decode_fraction", "tracking_error_mean_mm",
                          "tube_violation_rate", "closed_loop_plan_velocity_nmse")


def checkpoint(model, codec, args, task, step, trained_tokens, train_seconds, val_obs_n, val_chunks, obs_mean, obs_std,
               device, max_tokens, decoding):
    """Learning-curve point: offline plan error and a smaller closed-loop evaluation, without saving traces."""
    offline = offline_plan_error(model, codec, val_obs_n, val_chunks, device, max_tokens, args.curve_plan_chunks, decoding,
                                 task.gripper_dim)
    evaluation = rollout(model, codec, obs_mean, obs_std, args.hz, args.curve_episodes, args.execute_seconds, device,
                         max_tokens, task, decoding, plan_error=False)[0]
    model.train()
    return {"step": step, "trained_tokens": trained_tokens, "train_seconds": train_seconds,
            "offline_plan_velocity_nmse": offline["velocity_nmse"], "offline_invalid_decode_fraction": offline["invalid_decode_fraction"],
            **{k: evaluation.get(k) for k in CURVE_CLOSED_LOOP_KEYS}, "episodes": args.curve_episodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hz", type=int, required=True)
    parser.add_argument("--codec", choices=("naive", "dct", "fast"), required=True,
                        help="dct: FAST without BPE (one token per rounded DCT coefficient, fixed length)")
    parser.add_argument("--task", choices=tuple(tasks.TASKS), default="easy")
    parser.add_argument("--seed", type=int, default=1, help="training seed")
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--demos", type=int, default=2000, help="attempted demos; failed ones are dropped")
    parser.add_argument("--chunk-starts-per-second", type=float, default=10.0,
                        help="training chunks per demo second; equal across frequencies so dataset size matches")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--chunk-seconds", type=float, default=1.0)
    parser.add_argument("--execute-seconds", type=float, help="open-loop execution per plan; default set by --task")
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--fast-scale", type=float, help="FAST and DCT-only rounding scale; default set by --task (easy 10, hard 20)")
    parser.add_argument("--fast-vocab", type=int, default=1024)
    parser.add_argument("--fast-scale-reference-hz", type=float,
                        help="use scale * sqrt(reference / hz) so FAST token counts stay roughly constant across frequencies")
    parser.add_argument("--fast-decoding", choices=("lenient", "constrained"), default="lenient",
                        help="lenient: pad or truncate wrong-length FAST outputs; constrained: mask tokens so the coefficient count is exact")
    parser.add_argument("--plan-eval-chunks", type=int, default=500, help="held-out demo states for offline plan error")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--curve-steps", default="1000,2000,4000,8000",
                        help="comma-separated training steps for learning-curve checkpoints ('' to disable)")
    parser.add_argument("--curve-episodes", type=int, default=32, help="closed-loop episodes per checkpoint")
    parser.add_argument("--curve-plan-chunks", type=int, default=200, help="held-out states for offline plan error per checkpoint")
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    task = tasks.TASKS[args.task]
    if args.execute_seconds is None:
        args.execute_seconds = task.execute_seconds
    if args.fast_scale is None:
        args.fast_scale = task.fast_scale
    fast_scale = args.fast_scale
    if args.fast_scale_reference_hz and args.codec == "fast":
        fast_scale = args.fast_scale * math.sqrt(args.fast_scale_reference_hz / args.hz)
    label = args.codec
    if args.codec == "fast":
        label += ("-const" if args.fast_scale_reference_hz else "") + ("-constrained" if args.fast_decoding == "constrained" else "")
    prefix = "" if args.task == "easy" else f"{args.task}-"
    run_dir = args.output_dir / f"{prefix}{label}-{args.hz:03d}hz-seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    episodes, demo_success = tasks.collect_demos(task, args.demos, args.hz, args.data_seed)
    split = max(1, int(round(len(episodes) * (1 - args.val_fraction))))
    horizon = int(round(args.chunk_seconds * args.hz))
    stride = max(1, int(round(args.hz / args.chunk_starts_per_second)))
    train_obs, train_chunks = build_chunks(episodes[:split], horizon, stride, args.data_seed)
    val_obs, val_chunks = build_chunks(episodes[split:], horizon, stride, args.data_seed + 1)
    codec = action_codecs.build(args.codec, train_chunks, horizon, task.action_dim, fast_scale, args.fast_vocab,
                                task.bounds_percentile)
    train_tokens, val_tokens = codec.encode(train_chunks), codec.encode(val_chunks)
    naive_reference = action_codecs.NaiveBins(codec.low, codec.high, horizon, task.action_dim)
    naive_train = np.stack(naive_reference.encode(train_chunks)).reshape(len(train_chunks), horizon, task.action_dim)
    repeat_fraction = float(np.mean(naive_train[:, 1:] == naive_train[:, :-1]))

    val_decoded = np.stack([codec.decode(t)[0] for t in val_tokens[:2000]])
    codec_nmse = float(np.mean((action_codecs.normalize(val_decoded, codec.low, codec.high)
                                - action_codecs.normalize(val_chunks[:2000], codec.low, codec.high)) ** 2))
    obs_mean, obs_std = train_obs.mean(0), train_obs.std(0) + 1e-6
    train_obs_n, val_obs_n = (train_obs - obs_mean) / obs_std, (val_obs - obs_mean) / obs_std

    train_packed, train_lengths = pack(train_tokens, codec.vocab_size + 1, 0)
    val_packed, val_lengths = pack(val_tokens, codec.vocab_size + 1, 0)
    max_tokens = int(max(train_lengths.max(), val_lengths.max())) + 16
    data_seconds = time.time() - started
    print(f"{len(episodes)} demos ({demo_success:.0%} expert success), {len(train_obs)} train chunks, "
          f"{np.mean(train_lengths) - 1:.1f} tokens/chunk, vocab {codec.vocab_size}, data {data_seconds:.0f}s", flush=True)

    model = Policy(task.obs_dim, codec.vocab_size, max_tokens, args.d_model, args.layers, args.heads, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / args.steps))))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    decoding = decode_options(codec, args.fast_decoding)
    curve_steps = [k for k in parse_steps(args.curve_steps) if k < args.steps]
    log, curve, trained_tokens, paused = [], [], 0, 0.0
    train_started = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        index = rng.integers(0, len(train_obs_n), args.batch_size)
        inputs, target = batch_tensors(train_packed, train_lengths, index, model.bos, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(torch.from_numpy(train_obs_n[index]).to(device), inputs)
        loss = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        trained_tokens += int(inputs.numel())
        if step in curve_steps:
            checkpoint_started = time.time()
            curve.append(checkpoint(model, codec, args, task, step, trained_tokens, checkpoint_started - train_started - paused,
                                    val_obs_n, val_chunks, obs_mean, obs_std, device, max_tokens, decoding))
            print(json.dumps({"curve": curve[-1]}), flush=True)
            paused += time.time() - checkpoint_started
        if step % args.log_every == 0 or step == args.steps:
            elapsed = time.time() - train_started - paused
            entry = {"step": step, "train_loss": loss.item(), "seconds": elapsed, "tokens_per_second": trained_tokens / elapsed}
            if step % (args.log_every * 4) == 0 or step == args.steps:
                entry["val_loss_per_token"], entry["val_loss_per_chunk"] = evaluate_loss(model, val_obs_n, val_packed, val_lengths, device)
            log.append(entry)
            print(json.dumps(entry), flush=True)
    train_seconds = time.time() - train_started - paused

    torch.save({"model": model.state_dict(), "codec": action_codecs.dumps(codec), "obs_mean": obs_mean, "obs_std": obs_std,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "max_tokens": max_tokens},
               run_dir / "model.pt")
    eval_started = time.time()
    offline = offline_plan_error(model, codec, val_obs_n, val_chunks, device, max_tokens, args.plan_eval_chunks, decoding,
                                 task.gripper_dim)
    print(json.dumps({"offline_plan_error": offline}), flush=True)
    evaluation, trace, successes, render = rollout(model, codec, obs_mean, obs_std, args.hz, args.eval_episodes,
                                                   args.execute_seconds, device, max_tokens, task, decoding)
    evaluation["seconds"] = time.time() - eval_started
    evaluation["expert_success_rate"] = expert_reference(args.hz, args.eval_episodes, task)
    evaluation["offline_plan_error"] = offline
    curve.append({"step": args.steps, "trained_tokens": trained_tokens, "train_seconds": train_seconds,
                  "offline_plan_velocity_nmse": offline["velocity_nmse"], "offline_invalid_decode_fraction": offline["invalid_decode_fraction"],
                  **{k: evaluation.get(k) for k in CURVE_CLOSED_LOOP_KEYS}, "episodes": args.eval_episodes})
    np.savez_compressed(run_dir / "rollouts.npz", trace=trace, success=successes[:SAVED_ROLLOUTS], hz=args.hz, **render)

    metrics = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "label": label,
        "fast_effective_scale": fast_scale if args.codec in ("fast", "dct") else None,
        "device": str(device),
        "torch": torch.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "data": {
            "demos_kept": len(episodes), "demo_expert_success": demo_success, "train_episodes": split,
            "train_chunks": len(train_obs), "val_chunks": len(val_obs), "horizon": horizon, "chunk_stride_steps": stride,
            "vocab_size": codec.vocab_size, "mean_tokens_per_chunk": float(np.mean(train_lengths) - 1),
            "max_tokens_per_chunk": int(train_lengths.max() - 1),
            "val_codec_normalized_mse": codec_nmse,
            "naive_clip_fraction": naive_reference.clip_fraction(train_chunks),
            "naive_repeat_previous_timestep_fraction": repeat_fraction,
            "seconds": data_seconds,
        },
        "training": {"seconds": train_seconds, "tokens_per_second": trained_tokens / train_seconds, "log": log},
        "learning_curve": curve,
        "evaluation": evaluation,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"run": run_dir.name, **{k: evaluation[k] for k in ("success_rate", "collision_rate", "invalid_decode_fraction", "mean_generated_tokens",
                                                                          "closed_loop_plan_velocity_nmse")},
                      **{k: evaluation[k] for k in ("tracking_error_mean_mm", "tube_violation_rate") if k in evaluation},
                      "offline_plan_velocity_nmse": offline["velocity_nmse"],
                      "train_seconds": round(train_seconds), "eval_seconds": round(evaluation["seconds"])}), flush=True)


if __name__ == "__main__":
    main()

"""Train and evaluate one spline-prediction run (one tokenizer, sampling rate and seed).

Run from the repository root, for example:
    .venv-spline/bin/python -m experiments.spline.train --tokenizer fast --timesteps 200 --seed 0
Writes outputs/spline/<run>/metrics.json (and model.pt with --save-model).
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .data import DATA_SEED, SPLIT_SIZES, make_splits
from .model import N_PREFIX, SplinePolicy
from .tokenizers import TOKENIZERS, build_tokenizer


def encode_split(tokenizer, targets):
    return [tokenizer.encode(x) for x in targets]


def batch_tensors(sequences, eos, device):
    """Pad to the batch maximum. inputs = [BOS] + seq, targets = seq + [EOS]."""
    length = max(len(s) for s in sequences) + 1
    targets = torch.full((len(sequences), length), eos, dtype=torch.long)
    mask = torch.zeros(len(sequences), length)
    for row, seq in enumerate(sequences):
        targets[row, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[row, :len(seq) + 1] = 1
    inputs = torch.cat([torch.full((len(sequences), 1), eos - 1, dtype=torch.long), targets[:, :-1]], dim=1)
    return inputs.to(device), targets.to(device), mask.to(device)


def copy_rate(sequences):
    """Fraction of tokens (after the first) equal to the preceding token."""
    pairs = [(a == b) for s in sequences for a, b in zip(s[:-1], s[1:])]
    return float(np.mean(pairs)) if pairs else float("nan")


@torch.no_grad()
def evaluate(model, tokenizer, split, sequences, timesteps, device, batch_size):
    model.eval()
    nll_sum = correct = count = 0.0
    predictions, generated = [], []
    for start in range(0, len(sequences), batch_size):
        points = torch.tensor(split.points[start:start + batch_size], dtype=torch.float32, device=device)
        inputs, targets, mask = batch_tensors(sequences[start:start + batch_size], model.eos, device)
        loss, logits = model.loss(points, inputs, targets, mask)
        nll_sum += loss.item() * mask.sum().item()
        correct += ((logits.argmax(-1) == targets).float() * mask).sum().item()
        count += mask.sum().item()
        out = model.generate(points, None if tokenizer.variable_length else timesteps).cpu().tolist()
        for row in out:
            ids = row[:row.index(model.eos)] if model.eos in row else row
            ids = [t for t in ids if t < tokenizer.vocab_size]
            generated.append(ids)
            predictions.append(tokenizer.decode(ids, timesteps))
    decoded = np.stack([p for p, _ in predictions])
    valid = np.array([v for _, v in predictions])
    per_example = ((decoded - split.targets) ** 2).mean(axis=1)
    first_action = ((decoded - decoded[:, :1]) ** 2).mean(axis=1)  # ~0 when the model copies its first action
    failures = {}
    if hasattr(tokenizer, "diagnose"):
        reasons = [tokenizer.diagnose(g, timesteps) for g in generated]
        failures = {r: reasons.count(r) for r in sorted(set(reasons))}
    return {
        "decode_diagnosis": failures,
        "mse": float(per_example.mean()),
        "mse_median": float(np.median(per_example)),
        "mse_valid_only": float(per_example[valid].mean()) if valid.any() else float("nan"),
        "invalid_rate": float(1 - valid.mean()),
        "teacher_forced_nll": nll_sum / count,
        "teacher_forced_accuracy": correct / count,
        "generated_copy_rate": copy_rate(generated),
        "generated_length": float(np.mean([len(g) for g in generated])),
        "flat_prediction_rate": float((first_action < 1e-4).mean()),
        "per_example_mse": per_example.tolist(),
    }, decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", choices=sorted(TOKENIZERS), required=True)
    parser.add_argument("--timesteps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--token-budget", type=float,
                        help="train for this many sequence positions instead of --steps (compute matching); "
                             "steps = budget / (batch size x mean positions per example)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--n-train", type=int, default=SPLIT_SIZES["train"])
    parser.add_argument("--n-test", type=int, default=SPLIT_SIZES["test"])
    parser.add_argument("--eval-batch-size", type=int, default=250)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/spline"))
    parser.add_argument("--run-name")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_name = args.run_name or f"{args.tokenizer}-T{args.timesteps}-seed{args.seed}"
    out_dir = args.output_root / run_name
    if (out_dir / "metrics.json").exists() and not args.overwrite:
        raise FileExistsError(out_dir / "metrics.json")
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    splits = make_splits(args.timesteps)
    train, test = splits["train"], splits["test"]
    train.points, train.targets = train.points[:args.n_train], train.targets[:args.n_train]
    test.points, test.targets = test.points[:args.n_test], test.targets[:args.n_test]

    tokenizer = build_tokenizer(args.tokenizer, train.targets)  # fitted on training targets only
    train_seqs, test_seqs = encode_split(tokenizer, train.targets), encode_split(tokenizer, test.targets)
    codec = np.stack([tokenizer.decode(s, args.timesteps)[0] for s in test_seqs])
    max_tokens = 2 * max(len(s) for s in train_seqs) + 1 if tokenizer.variable_length else args.timesteps + 1

    positions_per_example = N_PREFIX + 1 + float(np.mean([len(s) for s in train_seqs]))
    if args.token_budget is not None:
        args.steps = max(1, round(args.token_budget / (args.batch_size * positions_per_example)))
        print(f"[{run_name}] token budget {args.token_budget:.3g} -> {args.steps} steps", flush=True)

    device = torch.device(args.device)
    model = SplinePolicy(tokenizer.vocab_size, max_tokens, args.dim, args.depth, args.heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(1, args.steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + np.cos(np.pi * min(1, s / args.steps))))

    # Compute actually spent, counting padded positions. FLOPs follow the usual estimate:
    # training ~ 3 x forward, forward ~ 2 x non-embedding params per position + attention scores.
    non_embedding = sum(p.numel() for name, p in model.named_parameters()
                        if not name.startswith(("token_embed", "position", "head")))
    positions = flops = 0.0
    log, start_time = [], time.perf_counter()
    model.train()
    for step in range(args.steps):
        index = rng.integers(0, len(train_seqs), args.batch_size)
        points = torch.tensor(train.points[index], dtype=torch.float32, device=device)
        inputs, targets, mask = batch_tensors([train_seqs[i] for i in index], model.eos, device)
        length = N_PREFIX + inputs.shape[1]
        positions += args.batch_size * length
        flops += 3 * args.batch_size * (2 * non_embedding * length + 4 * args.depth * length ** 2 * args.dim)
        loss, _ = model.loss(points, inputs, targets, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % 200 == 0 or step == args.steps - 1:
            log.append({"step": step, "loss": loss.item(), "seconds": time.perf_counter() - start_time})
            print(f"[{run_name}] step {step:5d} loss {loss.item():.4f} ({log[-1]['seconds']:.0f}s)", flush=True)
    train_seconds = time.perf_counter() - start_time

    eval_start = time.perf_counter()
    metrics, decoded = evaluate(model, tokenizer, test, test_seqs, args.timesteps, device, args.eval_batch_size)
    result = {
        "run": run_name,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "data_seed": DATA_SEED,
        "tokenizer": {"name": tokenizer.name, "vocab_size": tokenizer.vocab_size,
                      "mean_length": float(np.mean([len(s) for s in train_seqs])),
                      "max_length": max(len(s) for s in train_seqs)},
        "codec_mse": float(((codec - test.targets) ** 2).mean()),
        "target_copy_rate": copy_rate(test_seqs),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": train_seconds,
        "train_positions": positions,
        "train_flops_estimate": flops,
        "eval_seconds": time.perf_counter() - eval_start,
        "train_log": log,
        "test": metrics,
        "examples": {"points": test.points[:8].tolist(), "target": test.targets[:8].tolist(),
                     "prediction": decoded[:8].tolist()},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "device": args.device},
    }
    (out_dir / "metrics.json").write_text(json.dumps(result))
    if args.save_model:
        torch.save(model.state_dict(), out_dir / "model.pt")
    print(f"[{run_name}] test mse {metrics['mse']:.3e} (codec {result['codec_mse']:.1e}) invalid "
          f"{metrics['invalid_rate']:.1%} copy {metrics['generated_copy_rate']:.2f} "
          f"train {train_seconds:.0f}s eval {result['eval_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

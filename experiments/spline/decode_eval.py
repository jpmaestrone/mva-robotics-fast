"""Re-evaluate a saved FAST spline model under three decode policies (plan item A1).

Train the model with the unchanged training script and `--save-model`, into a separate
output root so the main grid and its plots are untouched:

    .venv-spline/bin/python -m experiments.spline.train --tokenizer fast --timesteps 200 --seed 0 \
        --save-model --output-root outputs/spline-decoding
    .venv-spline/bin/python -m experiments.spline.decode_eval outputs/spline-decoding/fast-T200-seed0

Writes `decoding.json` next to the model. Policies, all on the same test splines:
- official: unconstrained greedy output; a malformed sequence becomes an all-zero chunk.
- lenient: the same output, padded or truncated to T coefficients (as DCT-only does).
- constrained: greedy decoding masked to sequences of exactly T coefficients.
The script first checks that the reloaded model reproduces the saved official metrics.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import make_splits
from .decoding import FASTDecoding
from .model import SplinePolicy
from .tokenizers import build_tokenizer
from .train import encode_split, evaluate


def summarize(decoded, valid, targets):
    per_example = ((decoded - targets) ** 2).mean(axis=1)
    return {"mse": float(per_example.mean()), "mse_median": float(np.median(per_example)),
            "mse_p95": float(np.quantile(per_example, 0.95)),
            "mse_valid_only": float(per_example[valid].mean()) if valid.any() else float("nan"),
            "invalid_rate": float(1 - valid.mean()), "per_example_mse": per_example.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-batch-size", type=int, default=250)
    args = parser.parse_args()

    saved = json.loads((args.run_dir / "metrics.json").read_text())
    config = saved["config"]
    if config["tokenizer"] != "fast":
        raise ValueError("decode policies apply to the fast tokenizer only")
    timesteps, device = config["timesteps"], torch.device(args.device)

    splits = make_splits(timesteps)
    train, test = splits["train"], splits["test"]
    train.points, train.targets = train.points[:config["n_train"]], train.targets[:config["n_train"]]
    test.points, test.targets = test.points[:config["n_test"]], test.targets[:config["n_test"]]
    tokenizer = build_tokenizer("fast", train.targets)
    train_seqs, test_seqs = encode_split(tokenizer, train.targets), encode_split(tokenizer, test.targets)
    if float(np.mean([len(s) for s in train_seqs])) != saved["tokenizer"]["mean_length"]:
        raise RuntimeError("refitted BPE differs from the one used in training")
    helper = FASTDecoding(tokenizer)
    for seq in test_seqs:  # byte table must agree with the official decoder
        if helper.chars(seq) != [ord(c) for c in tokenizer.bpe.decode(seq)]:
            raise RuntimeError("byte-level table disagrees with the BPE decoder")

    max_tokens = 2 * max(len(s) for s in train_seqs) + 1
    model = SplinePolicy(tokenizer.vocab_size, max_tokens, config["dim"], config["depth"], config["heads"]).to(device)
    model.load_state_dict(torch.load(args.run_dir / "model.pt", map_location=device))
    model.eval()

    start = time.perf_counter()
    official, _ = evaluate(model, tokenizer, test, test_seqs, timesteps, device, args.eval_batch_size)
    official_seconds = time.perf_counter() - start
    reproduced = abs(official["mse"] - saved["test"]["mse"]) <= 1e-6 + 1e-3 * saved["test"]["mse"]

    unconstrained, constrained, limit_hits, constrained_seconds = [], [], [], 0.0
    with torch.no_grad():
        for first in range(0, len(test_seqs), args.eval_batch_size):
            points = torch.tensor(test.points[first:first + args.eval_batch_size], dtype=torch.float32, device=device)
            for row in model.generate(points, None).cpu().tolist():
                ids = row[:row.index(model.eos)] if model.eos in row else row
                unconstrained.append([t for t in ids if t < tokenizer.vocab_size])
            start = time.perf_counter()
            ids, hit = helper.constrained_generate(model, points, timesteps)
            constrained_seconds += time.perf_counter() - start
            constrained.extend(ids)
            limit_hits.extend(hit.tolist())

    policies = {}
    for name, sequences, decode in (("official", unconstrained, tokenizer.decode),
                                    ("lenient", unconstrained, helper.lenient_decode),
                                    ("constrained", constrained, helper.lenient_decode)):
        pairs = [decode(s, timesteps) for s in sequences]
        policies[name] = summarize(np.stack([p for p, _ in pairs]), np.array([v for _, v in pairs]), test.targets)
    policies["constrained"]["position_limit_hits"] = int(sum(limit_hits))
    policies["constrained"]["generated_length"] = float(np.mean([len(s) for s in constrained]))
    changed = [i for i, (a, b) in enumerate(zip(unconstrained, constrained)) if a != b]
    policies["constrained"]["sequences_changed"] = len(changed)

    result = {"run": saved["run"], "timesteps": timesteps, "seed": config["seed"],
              "codec_mse": saved["codec_mse"], "reproduced_saved_official_mse": bool(reproduced),
              "saved_official_mse": saved["test"]["mse"], "reloaded_official_mse": official["mse"],
              "official_eval_seconds": official_seconds, "constrained_generate_seconds": constrained_seconds,
              "device": args.device, "policies": policies}
    (args.run_dir / "decoding.json").write_text(json.dumps(result))
    print(f"[{saved['run']}] reproduced={reproduced} codec {saved['codec_mse']:.1e}")
    for name, p in policies.items():
        print(f"  {name:11s} mse {p['mse']:.3e} median {p['mse_median']:.3e} p95 {p['mse_p95']:.3e} "
              f"invalid {p['invalid_rate']:.1%}")
    print(f"  constrained changed {len(changed)} sequences, position-limit hits {sum(limit_hits)}")


if __name__ == "__main__":
    main()

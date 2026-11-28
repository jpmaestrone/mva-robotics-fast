"""Inference speed of each tokenizer: time to generate one action chunk, plus logged grid timings.

Latency depends on the architecture and on how many tokens are generated, not on the trained
weights, so it is benchmarked on freshly initialized models of the grid's size: batch size 1 (one
robot, one chunk), greedy decoding with the KV cache, generating exactly the number of tokens the
trained grid model generated on average (T for bins and DCT-only, about 6-13 plus EOS for FAST).
The second panel shows the grid's logged wall-clock times (training for 10,000 steps, and decoding
the 1,000 test splines at batch 250), averaged over seeds.

Run it while nothing else uses the GPU:

    MPLCONFIGDIR=/tmp/fast-matplotlib-cache .venv-spline/bin/python -m experiments.spline.latency
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch

from .model import N_PREFIX, SplinePolicy
from .plot import STYLE


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def chunk_latency(vocab_size, n_tokens, config, device, repeats):
    model = SplinePolicy(vocab_size, n_tokens + 1, config["dim"], config["depth"], config["heads"]).to(device).eval()
    points = torch.rand(1, N_PREFIX, device=device) * 2 - 1
    for _ in range(2):  # warm-up
        model.generate(points, n_tokens)
    sync(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.generate(points, n_tokens)
        sync(device)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid-root", type=Path, default=Path("outputs/spline"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/spline-latency"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    device = torch.device(args.device)

    grid = defaultdict(list)  # (tokenizer, T) -> results over seeds
    for path in sorted(args.grid_root.glob("*/metrics.json")):
        result = json.loads(path.read_text())
        grid[(result["config"]["tokenizer"], result["config"]["timesteps"])].append(result)
    if not grid:
        raise SystemExit(f"No runs under {args.grid_root}")

    rows = {}
    for (tok, T), results in sorted(grid.items(), key=lambda item: (item[0][1], item[0][0])):
        first = results[0]
        generated = np.mean([r["test"]["generated_length"] for r in results])
        # FAST also generates EOS; the fixed-length tokenizers stop after exactly T tokens.
        n_tokens = int(round(generated)) + (1 if tok == "fast" else 0)
        latency = chunk_latency(first["tokenizer"]["vocab_size"], n_tokens, first["config"], device, args.repeats)
        rows[(tok, T)] = {"tokens": n_tokens, "latency": latency, "seeds": len(results),
                          "train_seconds": float(np.mean([r["train_seconds"] for r in results])),
                          "eval_seconds": float(np.mean([r["eval_seconds"] for r in results]))}
        print(f"{tok:5s} T={T:4d} tokens={n_tokens:4d} latency={latency * 1e3:8.1f} ms", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rates = sorted({T for _, T in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for tok, (label, color) in STYLE.items():
        keys = [T for T in rates if (tok, T) in rows]
        axes[0].plot(keys, [rows[(tok, T)]["latency"] * 1e3 for T in keys], "-o", color=color, label=label)
        axes[1].plot(keys, [rows[(tok, T)]["train_seconds"] / 60 for T in keys], "-o", color=color, label=label)
    axes[0].set(ylabel="Milliseconds per chunk", title="Time to generate one chunk\n(batch 1, greedy, KV cache)")
    axes[1].set(ylabel="Minutes", title="Training time, 10,000 steps\n(grid runs, logged)")
    for ax in axes:
        ax.set(xscale="log", yscale="log", xlabel="Timesteps per chunk")
        ax.set_xticks(rates, labels=rates)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "inference_speed.png", dpi=200)

    lines = ["| T | Tokenizer | Tokens generated | Latency per chunk (batch 1) | Decode 1,000 test splines (batch 250) | Training, 10,000 steps | Seeds |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for T in rates:
        for tok, (label, _) in STYLE.items():
            if (tok, T) in rows:
                r = rows[(tok, T)]
                lines.append(f"| {T} | {label} | {r['tokens']} | {r['latency'] * 1e3:.1f} ms | {r['eval_seconds']:.1f} s | "
                             f"{r['train_seconds'] / 60:.1f} min | {r['seeds']} |")
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "latency.json").write_text(json.dumps(
        {f"{tok}-T{T}": r for (tok, T), r in rows.items()} | {"device": args.device, "repeats": args.repeats,
                                                              "torch": torch.__version__}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

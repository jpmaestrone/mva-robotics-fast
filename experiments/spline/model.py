"""Small decoder-only transformer conditioned on the four spline control values.

Sequence layout: [p1 p2 p3 p4] [BOS] t_1 ... t_n [EOS]. The four control values enter as
continuous prefix embeddings; the action tokens are predicted autoregressively. The same
architecture and size are used for every tokenizer; only the vocabulary and length change.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

N_PREFIX = 4


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, cache=None):
        batch, length, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        if cache is not None:  # incremental decoding: append to cached keys and values
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], dim=2), torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        # A query block of length L attends to all cached keys plus a causal mask within the block.
        causal = cache is None or length > 1
        if causal and k.shape[2] != length:
            raise ValueError("causal prefill expects an empty cache")
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        x = x + self.proj(attended.transpose(1, 2).reshape(batch, length, dim))
        return x + self.mlp(self.norm2(x))


class SplinePolicy(nn.Module):
    def __init__(self, vocab_size: int, max_tokens: int, dim: int = 128, depth: int = 4, heads: int = 4):
        super().__init__()
        self.vocab_size = vocab_size  # action tokens only
        self.bos, self.eos = vocab_size, vocab_size + 1
        self.max_tokens = max_tokens  # action tokens + EOS
        self.point_embed = nn.Linear(1, dim)
        self.token_embed = nn.Embedding(vocab_size + 2, dim)
        self.position = nn.Parameter(torch.zeros(N_PREFIX + 1 + max_tokens, dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size + 2)
        nn.init.normal_(self.position, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def _embed(self, points, tokens, offset):
        parts = []
        if points is not None:
            parts.append(self.point_embed(points.unsqueeze(-1)))
        if tokens is not None and tokens.shape[1]:
            parts.append(self.token_embed(tokens))
        x = torch.cat(parts, dim=1)
        return x + self.position[offset:offset + x.shape[1]]

    def forward(self, points, tokens, caches=None, offset=0):
        """points: [B, 4] or None (when continuing from a cache); tokens: [B, L] starting with BOS."""
        x = self._embed(points, tokens, offset)
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i])
        return self.head(self.norm(x))

    def loss(self, points, inputs, targets, mask):
        """inputs = [BOS, t_1..t_n], targets = [t_1..t_n, EOS]; mask marks real target positions."""
        logits = self(points, inputs)[:, N_PREFIX:]
        losses = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        return (losses * mask).sum() / mask.sum(), logits

    @torch.no_grad()
    def generate(self, points, fixed_length: int | None):
        """Greedy decoding with a KV cache. Fixed-length tokenizers generate exactly that many
        action tokens (EOS disallowed); variable-length ones stop at EOS or `max_tokens`."""
        batch, device = points.shape[0], points.device
        caches = [dict() for _ in self.blocks]
        bos = torch.full((batch, 1), self.bos, device=device)
        logits = self(points, bos, caches)[:, -1]
        steps = fixed_length if fixed_length is not None else self.max_tokens
        out = torch.full((batch, steps), self.eos, device=device)
        done = torch.zeros(batch, dtype=torch.bool, device=device)
        for step in range(steps):
            logits[:, self.bos] = -math.inf
            if fixed_length is not None:
                logits[:, self.eos] = -math.inf
            token = logits.argmax(-1)
            token = torch.where(done, torch.full_like(token, self.eos), token)
            out[:, step] = token
            done |= token == self.eos
            if done.all():
                break
            logits = self(None, token[:, None], caches, offset=N_PREFIX + 1 + step)[:, -1]
        return out

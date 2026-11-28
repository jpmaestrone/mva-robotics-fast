"""Small decoder-only transformer that predicts action tokens conditioned on the state."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, d_model, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv, self.proj = nn.Linear(d_model, 3 * d_model), nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model), nn.Dropout(dropout))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        x = x + F.dropout(self.proj(y.transpose(1, 2).reshape(b, t, d)), self.dropout, self.training)
        return x + self.mlp(self.norm2(x))


class Policy(nn.Module):
    """Sequence: [state prefix (P embeddings), BOS, a_1 ... a_n]; predicts a_1 ... a_n, EOS."""

    def __init__(self, obs_dim, vocab_size, max_tokens, d_model=256, layers=6, heads=4, dropout=0.1, prefix=4):
        super().__init__()
        self.vocab_size, self.prefix, self.d_model = vocab_size, prefix, d_model
        self.bos, self.eos = vocab_size, vocab_size + 1
        self.obs_proj = nn.Sequential(nn.Linear(obs_dim, d_model), nn.GELU(), nn.Linear(d_model, prefix * d_model))
        self.token = nn.Embedding(vocab_size + 2, d_model)
        self.position = nn.Embedding(prefix + max_tokens + 2, d_model)
        self.blocks = nn.ModuleList(Block(d_model, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size + 2)

    def forward(self, obs, tokens):
        """obs (B, obs_dim), tokens (B, T) starting with BOS -> logits (B, T, vocab+2)."""
        b, t = tokens.shape
        x = torch.cat([self.obs_proj(obs).view(b, self.prefix, self.d_model), self.token(tokens)], 1)
        x = x + self.position(torch.arange(x.shape[1], device=x.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:, self.prefix:]))

    @torch.no_grad()
    def generate(self, obs, max_tokens, fixed_length=None, token_lengths=None, target_count=None):
        """Greedy decoding. With fixed_length, EOS is masked until exactly that many tokens.

        Constrained variable-length decoding: with token_lengths (coefficients covered by each
        token id) and target_count, a token is allowed only if the coefficients still missing
        after it can be covered exactly by the token lengths in the vocabulary within the
        remaining token budget, and EOS only at exactly target_count. Without the budget rule,
        an uncertain model that keeps choosing short tokens runs out of max_tokens, or reaches
        a remainder no token length fits, and fails to decode.
        """
        b = obs.shape[0]
        tokens = torch.full((b, 1), self.bos, dtype=torch.long, device=obs.device)
        done = torch.zeros(b, dtype=torch.bool, device=obs.device)
        steps = fixed_length if fixed_length is not None else max_tokens + 1
        constrained = token_lengths is not None
        if constrained:
            lengths = torch.as_tensor(token_lengths, device=obs.device)
            reach = torch.as_tensor(reachable_counts(token_lengths, target_count, steps), device=obs.device)
            count = torch.zeros(b, dtype=torch.long, device=obs.device)
        for position in range(steps):
            logits = self(obs, tokens)[:, -1].float()
            logits[:, self.bos] = float("-inf")
            if fixed_length is not None:
                logits[:, self.eos] = float("-inf")
            if constrained:
                after = count[:, None] + lengths[None]
                content_left = max(steps - position - 2, 0)  # content tokens that can still follow, leaving one slot for EOS
                allowed = (after <= target_count) & reach[content_left][(target_count - after).clamp(min=0)]
                fallback = (after <= target_count) & ~allowed.any(1, keepdim=True)  # never mask every token
                logits[:, :self.vocab_size] = logits[:, :self.vocab_size].masked_fill(~(allowed | fallback), float("-inf"))
                logits[:, self.eos] = torch.where(count == target_count, logits[:, self.eos], torch.full_like(logits[:, self.eos], float("-inf")))
            nxt = torch.where(done, torch.full_like(done, self.eos, dtype=torch.long), logits.argmax(-1))
            if constrained:
                count = count + torch.where(nxt < self.vocab_size, lengths[nxt.clamp(max=self.vocab_size - 1)], 0)
            tokens = torch.cat([tokens, nxt[:, None]], 1)
            done |= nxt == self.eos
            if done.all():
                break
        rows = []
        for row in tokens[:, 1:].tolist():
            rows.append(row[:row.index(self.eos)] if self.eos in row else row)
        return rows


def reachable_counts(token_lengths, target, budget):
    """reach[k, r]: r coefficients can be covered exactly by at most k tokens with these lengths."""
    sizes = sorted({int(n) for n in token_lengths if 0 < n <= target})
    reach = np.zeros((budget + 1, target + 1), dtype=bool)
    reach[:, 0] = True
    for k in range(1, budget + 1):
        reach[k] = reach[k - 1]
        for n in sizes:
            reach[k, n:] |= reach[k - 1, :target + 1 - n]
    return reach

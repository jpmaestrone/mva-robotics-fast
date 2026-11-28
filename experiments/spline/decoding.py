"""Alternative decode policies for the FAST spline tokenizer (plan item A1).

The official processor turns any malformed token sequence into an all-zero chunk. This
module adds two alternatives that leave the trained model untouched:

- `lenient`: decode the same greedy output, drop bytes that do not form a valid character
  in the coefficient alphabet, then pad with zero coefficients or truncate to T. This is the
  rule `DCTOnly.decode` already applies, so FAST and DCT-only are compared on equal terms.
- `constrained`: greedy decoding with a mask. A token is allowed only if its bytes continue
  valid UTF-8, every completed character is in the coefficient alphabet, and the coefficient
  count cannot overshoot T; EOS is allowed only at exactly T coefficients. The output always
  decodes, unless the model's position limit is reached first (counted separately).

This file is new and is not imported by `train.py` or `sweep.py`, so a running grid is unaffected.
"""

import math

import numpy as np
import torch
from scipy.fft import idct

from .model import N_PREFIX


def _byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-to-unicode table used by the byte-level BPE."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    codes, extra = printable[:], 0
    for b in range(256):
        if b not in printable:
            printable.append(b)
            codes.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(printable, codes)}


class FASTDecoding:
    """Byte-level view of a fitted `tokenizers.FAST` instance."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.vocab_size = tokenizer.vocab_size
        self.max_char = tokenizer.max_token - tokenizer.min_token  # largest valid character code
        if self.max_char >= 0x800:
            raise ValueError("coefficient alphabet needs 3-byte UTF-8; not supported")
        table = _byte_decoder()
        self.token_bytes = []  # None for tokens the byte-level decoder cannot map
        for i in range(self.vocab_size):
            piece = tokenizer.bpe.id_to_token(i)
            self.token_bytes.append(bytes(table[c] for c in piece) if piece and all(c in table for c in piece) else None)
        self._build_tables()

    # ---- lenient decoding -------------------------------------------------------------
    def chars(self, ids) -> list[int]:
        raw = b"".join(self.token_bytes[i] for i in ids if 0 <= i < self.vocab_size and self.token_bytes[i] is not None)
        return [ord(c) for c in raw.decode("utf-8", errors="ignore") if ord(c) <= self.max_char]

    def lenient_decode(self, ids, timesteps: int) -> tuple[np.ndarray, bool]:
        chars = self.chars(ids)
        valid = len(chars) == timesteps and self.tok.decode(list(ids), timesteps)[1]
        coefficients = np.zeros(timesteps)
        kept = np.asarray(chars[:timesteps], dtype=float) + self.tok.min_token
        coefficients[: len(kept)] = kept
        return idct(coefficients / self.tok.scale, norm="ortho"), valid

    # ---- constrained decoding ---------------------------------------------------------
    def _build_tables(self):
        """State 0 = at a character boundary; state s > 0 = waiting for the continuation
        byte of a two-byte character whose lead byte is 0xC0 + s."""
        n_states = 32
        valid = np.zeros((n_states, self.vocab_size), dtype=bool)
        n_chars = np.zeros((n_states, self.vocab_size), dtype=np.int64)
        next_state = np.zeros((n_states, self.vocab_size), dtype=np.int64)
        for state in range(n_states):
            for token, data in enumerate(self.token_bytes):
                if not data:
                    continue
                s, count, ok = state, 0, True
                for b in data:
                    if s == 0:
                        if b < 0x80:
                            ok, count = b <= self.max_char, count + 1
                        elif 0xC2 <= b <= 0xDF:
                            s = b - 0xC0
                        else:
                            ok = False
                    else:
                        if 0x80 <= b <= 0xBF:
                            code = ((s & 0x1F) << 6) | (b & 0x3F)
                            ok, count, s = code <= self.max_char, count + 1, 0
                        else:
                            ok = False
                    if not ok:
                        break
                valid[state, token], n_chars[state, token], next_state[state, token] = ok, count, s
        self.valid, self.n_chars, self.next_state = map(torch.from_numpy, (valid, n_chars, next_state))

    @torch.no_grad()
    def constrained_generate(self, model, points, timesteps: int):
        """Greedy decoding restricted to sequences that decode to exactly `timesteps`
        coefficients. Returns (token lists, reached_limit flags)."""
        device, batch = points.device, points.shape[0]
        valid, n_chars, next_state = (t.to(device) for t in (self.valid, self.n_chars, self.next_state))
        caches = [dict() for _ in model.blocks]
        logits = model(points, torch.full((batch, 1), model.bos, device=device), caches)[:, -1]
        state = torch.zeros(batch, dtype=torch.long, device=device)
        count = torch.zeros(batch, dtype=torch.long, device=device)
        done = torch.zeros(batch, dtype=torch.bool, device=device)
        out = torch.full((batch, model.max_tokens), model.eos, device=device)
        for step in range(model.max_tokens):
            added, pending = n_chars[state], (next_state[state] > 0).long()
            allowed = valid[state] & (count[:, None] + added + pending <= timesteps)
            complete = (count == timesteps) & (state == 0)
            mask = torch.cat([allowed, torch.zeros(batch, 1, dtype=torch.bool, device=device), complete[:, None]], dim=1)
            token = logits.masked_fill(~mask, -math.inf).argmax(-1)
            token = torch.where(done, torch.full_like(token, model.eos), token)
            out[:, step] = token
            is_action = ~done & (token != model.eos)
            safe = torch.where(is_action, token, torch.zeros_like(token))
            count = torch.where(is_action, count + n_chars[state, safe], count)
            state = torch.where(is_action, next_state[state, safe], state)
            done |= token == model.eos
            if done.all() or step == model.max_tokens - 1:
                break
            logits = model(None, token[:, None], caches, offset=N_PREFIX + 1 + step)[:, -1]
        rows = out.cpu().tolist()
        ids = [row[:row.index(model.eos)] if model.eos in row else row for row in rows]
        return ids, (~done).cpu().numpy()

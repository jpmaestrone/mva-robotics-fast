"""Naive per-timestep binning, DCT-only and FAST (DCT + BPE) action tokenizers.

All map each action dimension to [-1, 1] using the 1st and 99th training
percentiles by default (the full range when `bounds_percentile=0`). Naive binning clips to that range (it cannot represent anything
outside it); FAST does not clip, following the paper. DCT-only is FAST without
BPE: one token per rounded coefficient, so every chunk has exactly H*D tokens.
It separates the effect of decorrelating the chunk from the effect of compressing it.
"""

import json

import numpy as np
from tokenizers import Tokenizer, models, trainers

CHAR_OFFSET = 0x100  # map integer coefficients to printable, non-surrogate code points


def fit_bounds(actions, percentile=1.0):
    """Per-dimension normalization range: the [percentile, 100 - percentile] training percentiles."""
    flat = actions.reshape(-1, actions.shape[-1])
    low, high = np.percentile(flat, percentile, axis=0), np.percentile(flat, 100 - percentile, axis=0)
    same = high - low < 1e-6
    low, high = np.where(same, low - 1, low), np.where(same, high + 1, high)
    return low.astype(np.float64), high.astype(np.float64)


def normalize(chunks, low, high):
    return 2 * (chunks - low) / (high - low) - 1


def denormalize(values, low, high):
    return (values + 1) / 2 * (high - low) + low


def dct_matrix(n):
    """Orthonormal DCT-II matrix: coefficients = C @ signal along time."""
    k, t = np.arange(n)[:, None], np.arange(n)[None, :]
    matrix = np.sqrt(2 / n) * np.cos(np.pi * (2 * t + 1) * k / (2 * n))
    matrix[0] /= np.sqrt(2)
    return matrix


class NaiveBins:
    name = "naive"

    def __init__(self, low, high, horizon, dim, bins=256):
        self.low, self.high, self.horizon, self.dim, self.bins = low, high, horizon, dim, bins
        self.vocab_size = bins
        self.fixed_length = horizon * dim

    def encode(self, chunks):
        """(N, H, D) actions -> (N, H*D) tokens, time-major like RT-2 and OpenVLA."""
        values = np.clip(normalize(chunks, self.low, self.high), -1, 1)
        tokens = np.rint((values + 1) / 2 * (self.bins - 1)).astype(np.int64)
        return [row for row in tokens.reshape(len(chunks), -1)]

    def decode(self, tokens):
        tokens = list(tokens)
        valid = len(tokens) == self.fixed_length and all(0 <= t < self.bins for t in tokens)
        tokens = fit_length([min(max(t, 0), self.bins - 1) for t in tokens], self.fixed_length, (self.bins - 1) / 2)
        values = np.asarray(tokens, dtype=np.float64).reshape(self.horizon, self.dim) / (self.bins - 1) * 2 - 1
        return denormalize(values, self.low, self.high), valid

    def clip_fraction(self, chunks):
        values = normalize(chunks, self.low, self.high)
        return float(np.mean(np.abs(values) > 1))

    def state(self):
        return {"name": self.name, "low": self.low.tolist(), "high": self.high.tolist(),
                "horizon": self.horizon, "dim": self.dim, "bins": self.bins}


def quantized_coefficients(chunks, low, high, dct, scale):
    """(N, H, D) -> (N, H*D) integers, coefficient-major (low frequencies of all dims first)."""
    values = normalize(chunks, low, high)
    coefficients = np.einsum("kt,ntd->nkd", dct, values)
    return np.rint(coefficients * scale).astype(np.int64).reshape(len(chunks), -1)


def from_coefficients(integers, horizon, dim, dct, scale, low, high):
    coefficients = np.asarray(integers, dtype=np.float64).reshape(horizon, dim) / scale
    return denormalize(dct.T @ coefficients, low, high)


class DCTOnly:
    name = "dct"

    def __init__(self, low, high, horizon, dim, scale=10.0, min_value=None, max_value=None):
        self.low, self.high, self.horizon, self.dim, self.scale = low, high, horizon, dim, scale
        self.dct = dct_matrix(horizon)
        self.fixed_length = horizon * dim
        self.min_value, self.max_value = min_value, max_value
        self.vocab_size = None if min_value is None else max_value - min_value + 1

    def fit(self, chunks):
        integers = quantized_coefficients(chunks, self.low, self.high, self.dct, self.scale)
        self.min_value, self.max_value = int(integers.min()), int(integers.max())
        self.vocab_size = self.max_value - self.min_value + 1
        return self

    def encode(self, chunks):
        integers = quantized_coefficients(chunks, self.low, self.high, self.dct, self.scale)
        return [row for row in np.clip(integers, self.min_value, self.max_value) - self.min_value]

    def decode(self, tokens):
        tokens = list(tokens)
        valid = len(tokens) == self.fixed_length and all(0 <= t < self.vocab_size for t in tokens)
        integers = [min(max(t, 0), self.vocab_size - 1) + self.min_value for t in tokens]
        integers = fit_length(integers, self.fixed_length, 0)
        return from_coefficients(integers, self.horizon, self.dim, self.dct, self.scale, self.low, self.high), valid

    def state(self):
        return {"name": self.name, "low": self.low.tolist(), "high": self.high.tolist(), "horizon": self.horizon,
                "dim": self.dim, "scale": self.scale, "min_value": self.min_value, "max_value": self.max_value}


class FastBPE:
    name = "fast"
    fixed_length = None

    def __init__(self, low, high, horizon, dim, scale=10.0, vocab_size=1024, bpe_json=None, min_value=None, max_value=None):
        self.low, self.high, self.horizon, self.dim, self.scale = low, high, horizon, dim, scale
        self.target_vocab = vocab_size
        self.dct = dct_matrix(horizon)
        self.min_value, self.max_value = min_value, max_value
        self.bpe = Tokenizer.from_str(bpe_json) if bpe_json else None
        self.vocab_size = self.bpe.get_vocab_size() if self.bpe else None

    def coefficients(self, chunks):
        return quantized_coefficients(chunks, self.low, self.high, self.dct, self.scale)

    def fit(self, chunks, max_fit_chunks=50000, seed=0):
        integers = self.coefficients(chunks)
        # Leave margin so a policy-free alphabet covers values slightly outside the training range.
        self.min_value, self.max_value = int(integers.min()) - 8, int(integers.max()) + 8
        rng = np.random.default_rng(seed)
        if len(integers) > max_fit_chunks:
            integers = integers[rng.choice(len(integers), max_fit_chunks, replace=False)]
        alphabet = [chr(CHAR_OFFSET + v - self.min_value) for v in range(self.min_value, self.max_value + 1)]
        vocab = max(self.target_vocab, len(alphabet) + 1)
        trainer = trainers.BpeTrainer(vocab_size=vocab, min_frequency=2, initial_alphabet=alphabet,
                                      special_tokens=[], show_progress=False, max_token_length=10000)
        self.bpe = Tokenizer(models.BPE())
        self.bpe.train_from_iterator((self.to_string(row) for row in integers), trainer=trainer)
        self.vocab_size = self.bpe.get_vocab_size()
        return self

    def to_string(self, row):
        row = np.clip(row, self.min_value, self.max_value)
        return "".join(chr(CHAR_OFFSET + int(v) - self.min_value) for v in row)

    def encode(self, chunks):
        integers = self.coefficients(chunks)
        encodings = self.bpe.encode_batch([self.to_string(row) for row in integers])
        return [np.asarray(e.ids, dtype=np.int64) for e in encodings]

    def decode(self, tokens):
        length = self.horizon * self.dim
        pieces = [self.bpe.id_to_token(int(t)) for t in tokens]
        valid = all(p is not None for p in pieces)
        text = "".join(p for p in pieces if p is not None)
        integers = [ord(c) - CHAR_OFFSET + self.min_value for c in text]
        valid = valid and len(integers) == length
        integers = fit_length(integers, length, 0)
        return from_coefficients(integers, self.horizon, self.dim, self.dct, self.scale, self.low, self.high), valid

    def token_lengths(self):
        """Number of coefficients each token id covers (characters are single coefficients)."""
        return [len(self.bpe.id_to_token(i)) for i in range(self.vocab_size)]

    def state(self):
        return {"name": self.name, "low": self.low.tolist(), "high": self.high.tolist(), "horizon": self.horizon,
                "dim": self.dim, "scale": self.scale, "vocab_size": self.target_vocab, "bpe_json": self.bpe.to_str(),
                "min_value": self.min_value, "max_value": self.max_value}


def fit_length(values, length, fill):
    return (list(values) + [fill] * length)[:length]


def build(name, train_chunks, horizon, dim, fast_scale=10.0, fast_vocab=1024, bounds_percentile=1.0):
    low, high = fit_bounds(train_chunks, bounds_percentile)
    if name == "naive":
        return NaiveBins(low, high, horizon, dim)
    if name == "dct":
        return DCTOnly(low, high, horizon, dim, scale=fast_scale).fit(train_chunks)
    return FastBPE(low, high, horizon, dim, scale=fast_scale, vocab_size=fast_vocab).fit(train_chunks)


def load(state):
    state = dict(state)
    name = state.pop("name")
    state["low"], state["high"] = np.asarray(state["low"]), np.asarray(state["high"])
    return {"naive": NaiveBins, "dct": DCTOnly, "fast": FastBPE}[name](**state)


def dumps(codec):
    return json.dumps(codec.state())

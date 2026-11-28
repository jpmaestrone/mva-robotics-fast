"""Action tokenizers for the 1-D spline task.

All tokenizers map a [T] float sequence to a list of integer IDs in [0, vocab_size) and back.
They are fitted on training targets only.

- `NaiveBins`: one of 256 uniform bins per time step (RT-2 / OpenVLA style), fixed length T.
- `DCTOnly`: orthonormal DCT, multiply by `scale`, round; one token per coefficient (FAST
  without BPE, paper Section VI-D), fixed length T.
- `FAST`: the same quantized coefficients compressed with byte-level BPE, variable length.
  This mirrors the official `UniversalActionProcessor` (physical-intelligence/fast, revision
  ec4d7aa7): coefficients are shifted by the training minimum, mapped to Unicode code points,
  joined into one string and compressed by a `ByteLevelBPETokenizer` trained with
  `min_frequency=2` and an initial alphabet covering the quantized range. Like the official
  decoder, an invalid token sequence decodes to all zeros; we also count those failures.

The spline has one action dimension, so frequency-first and time-first coefficient ordering
give the same sequence; the ordering ablation needs multi-dimensional actions.
"""

import numpy as np
from scipy.fft import dct, idct
from tokenizers import ByteLevelBPETokenizer
from tokenizers.trainers import BpeTrainer


class NaiveBins:
    name = "naive"

    def __init__(self, train_targets: np.ndarray, n_bins: int = 256):
        self.low, self.high = float(train_targets.min()), float(train_targets.max())
        self.n_bins = n_bins
        self.vocab_size = n_bins
        self.variable_length = False

    def encode(self, x: np.ndarray) -> list[int]:
        unit = (np.clip(x, self.low, self.high) - self.low) / (self.high - self.low)
        return np.rint(unit * (self.n_bins - 1)).astype(int).tolist()

    def decode(self, ids: list[int], timesteps: int) -> tuple[np.ndarray, bool]:
        ids = np.asarray(ids[:timesteps], dtype=float)
        valid = len(ids) == timesteps
        if not valid:  # pad a short sequence by repeating its last value (or zeros)
            ids = np.pad(ids, (0, timesteps - len(ids)), mode="edge") if len(ids) else np.full(timesteps, (self.n_bins - 1) / 2)
        return self.low + ids / (self.n_bins - 1) * (self.high - self.low), valid


def quantized_dct(x: np.ndarray, scale: float) -> np.ndarray:
    return np.rint(dct(x, axis=-1, norm="ortho") * scale).astype(int)


class DCTOnly:
    name = "dct"

    def __init__(self, train_targets: np.ndarray, scale: float = 10):
        self.scale = scale
        coefficients = quantized_dct(train_targets, scale)
        self.min_token, self.max_token = int(coefficients.min()), int(coefficients.max())
        self.vocab_size = self.max_token - self.min_token + 1
        self.variable_length = False

    def encode(self, x: np.ndarray) -> list[int]:
        return (np.clip(quantized_dct(x, self.scale), self.min_token, self.max_token) - self.min_token).tolist()

    def decode(self, ids: list[int], timesteps: int) -> tuple[np.ndarray, bool]:
        coefficients = np.zeros(timesteps)
        ids = np.asarray(ids[:timesteps])
        coefficients[: len(ids)] = ids + self.min_token
        return idct(coefficients / self.scale, norm="ortho"), len(ids) == timesteps


class FAST:
    name = "fast"

    def __init__(self, train_targets: np.ndarray, scale: float = 10, vocab_size: int = 1024):
        self.scale = scale
        coefficients = quantized_dct(train_targets, scale)
        self.min_token, self.max_token = int(coefficients.min()), int(coefficients.max())
        if self.max_token - self.min_token > vocab_size:
            raise ValueError(f"Quantized range {self.max_token - self.min_token} exceeds vocab size {vocab_size}")
        alphabet = [chr(i) for i in range(self.max_token - self.min_token + 1)]
        trainer = BpeTrainer(vocab_size=vocab_size, min_frequency=2, show_progress=False, special_tokens=[],
                             initial_alphabet=alphabet, max_token_length=10000)
        self.bpe = ByteLevelBPETokenizer()
        self.bpe._tokenizer.train_from_iterator((self._to_string(row) for row in coefficients), trainer=trainer)
        self.vocab_size = self.bpe.get_vocab_size()
        self.variable_length = True

    def _to_string(self, coefficients: np.ndarray) -> str:
        return "".join(map(chr, np.maximum(coefficients - self.min_token, 0)))

    def encode(self, x: np.ndarray) -> list[int]:
        coefficients = np.clip(quantized_dct(x, self.scale), self.min_token, self.max_token)
        return self.bpe.encode(self._to_string(coefficients)).ids

    def decode(self, ids: list[int], timesteps: int) -> tuple[np.ndarray, bool]:
        try:
            coefficients = np.array([ord(c) for c in self.bpe.decode(list(ids))]) + self.min_token
            if coefficients.shape != (timesteps,):
                raise ValueError(f"decoded {coefficients.shape[0]} coefficients, expected {timesteps}")
        except Exception:
            return np.zeros(timesteps), False  # official processor behaviour on failure
        return idct(coefficients / self.scale, norm="ortho"), True

    def diagnose(self, ids: list[int], timesteps: int) -> str:
        """Why a sequence fails to decode: bad_utf8 (a token split a multi-byte character),
        too_few or too_many coefficients, or ok."""
        text = self.bpe.decode(list(ids))
        if "�" in text:
            return "bad_utf8"
        return "ok" if len(text) == timesteps else ("too_few" if len(text) < timesteps else "too_many")


TOKENIZERS = {cls.name: cls for cls in (NaiveBins, DCTOnly, FAST)}


def build_tokenizer(name: str, train_targets: np.ndarray):
    return TOKENIZERS[name](train_targets)

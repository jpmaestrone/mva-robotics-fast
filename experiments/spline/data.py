"""Synthetic spline task from FAST Section IV (Fig. 3).

Each example has four random values at fixed times 0, 1/3, 2/3 and 1. The target is the
cubic spline through those points, sampled at T evenly spaced times on [0, 1]. The control
points are drawn once from a fixed seed, so every sampling rate uses the same functions.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

KNOT_TIMES = np.array([0.0, 1 / 3, 2 / 3, 1.0])
SPLIT_SIZES = {"train": 20_000, "val": 1_000, "test": 1_000}
DATA_SEED = 0


@dataclass
class SplineSplit:
    points: np.ndarray  # [N, 4] control values (the conditioning input)
    targets: np.ndarray  # [N, T] spline sampled at T steps


def control_points(seed: int = DATA_SEED) -> dict[str, np.ndarray]:
    """Draw control values for every split from one generator, in a fixed order."""
    rng = np.random.default_rng(seed)
    return {name: rng.uniform(-1, 1, size=(size, len(KNOT_TIMES))) for name, size in SPLIT_SIZES.items()}


def sample_splines(points: np.ndarray, timesteps: int) -> np.ndarray:
    """Evaluate the cubic spline through each row of points at `timesteps` times."""
    times = np.linspace(0, 1, timesteps)
    # With four knots, the not-a-knot cubic spline is the unique interpolating cubic.
    return CubicSpline(KNOT_TIMES, points, axis=1, bc_type="not-a-knot")(times)


def make_splits(timesteps: int, seed: int = DATA_SEED) -> dict[str, SplineSplit]:
    return {name: SplineSplit(points, sample_splines(points, timesteps)) for name, points in control_points(seed).items()}

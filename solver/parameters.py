"""The numbers the sampler moves: one row of 6 per mode.

    theta (per mode) = [ln d1, ln d2, ln d3, r1, r2, r3]

d1 <= d2 <= d3 are the mean edge lengths in unit cells, sorted (fixes the axis symmetry: E and
TEM cannot tell which axis is x). r = sigma / mean per axis. Log edges and relative sigmas make
the prior a simple box (see prior.py).
"""

import numpy as np

from plmorph.morphology import Morphology

PER_MODE = 6


def sort_edges(theta: np.ndarray) -> np.ndarray:
    """Sort the three edges of every mode (and carry their sigmas along). theta: (..., 6n)."""
    t = theta.reshape(*theta.shape[:-1], -1, 2, 3)          # (..., n, [ln d | r], axis)
    order = np.argsort(t[..., 0, :], axis=-1)
    t = np.take_along_axis(t, order[..., None, :], axis=-1)
    return t.reshape(theta.shape)


def to_morphology(theta: np.ndarray, weights: np.ndarray) -> Morphology:
    """One parameter vector (6n,) plus mode weights (n,) -> Morphology."""
    t = theta.reshape(-1, 2, 3)
    means = np.exp(t[:, 0])
    return Morphology(means=means, sigmas=t[:, 1] * means, weights=weights)

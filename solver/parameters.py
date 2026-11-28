"""The numbers the sampler moves: one row of 6 per mode.

    theta (per mode) = [ln d1, ln d2, ln d3, r1, r2, r3]

d1 <= d2 <= d3 are the mean edge lengths in unit cells, sorted (fixes the axis symmetry: E and
TEM cannot tell which axis is x). r = sigma / mean per axis. Log edges and relative sigmas make
the prior a simple box (see prior.py).
"""

import numpy as np

from plmorph.morphology import Morphology

PER_MODE = 6
SHAPES = ("cube", "rod", "plate")
SHAPE_RATIO = 1.5  # an edge counts as "longer" if it is at least 1.5 x the next shorter one


def shape_class(edges: np.ndarray) -> np.ndarray:
    """Sorted edges (..., 3) -> shape index into SHAPES (...,), same rule as lz_projection:
    cube if both ratios d2 / d1 and d3 / d2 are below 1.5; otherwise plate if d2 / d1 is the
    larger ratio (one thin edge), rod if d3 / d2 is (one long edge)."""
    low, high = edges[..., 1] / edges[..., 0], edges[..., 2] / edges[..., 1]
    cube = np.maximum(low, high) < SHAPE_RATIO
    return np.where(cube, 0, np.where(low >= high, 2, 1))


def lz_projection(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted edges (..., 3) -> (L, z), the 2D projection of the (L, z) plots.

    z is the odd edge out: the thin edge of a plate-like mode, the long edge of a rod-like one
    (whichever gap, ln(d2/d1) or ln(d3/d2), is larger). L is the geometric mean of the other two.
    Plates land at small z / large L, rods at large z / small L, cubes near L = z.
    """
    plate_like = edges[..., 1] / edges[..., 0] >= edges[..., 2] / edges[..., 1]
    z = np.where(plate_like, edges[..., 0], edges[..., 2])
    L = np.where(plate_like, np.sqrt(edges[..., 1] * edges[..., 2]), np.sqrt(edges[..., 0] * edges[..., 1]))
    return L, z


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

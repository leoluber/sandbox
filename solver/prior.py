"""Where the sampler is allowed to look: a box in parameter space (see parameters.py).

Edges are log-uniform between edge_min and edge_max (unit cells), relative sigmas uniform
between rel_sigma_min and rel_sigma_max.

equal_shapes (default): the box gives the three shape classes very different volume (plates
fill most of it, cubes a thin sliver). Since PL alone cannot tell a cube from a thick plate or
a rod from a plate one ML thinner, that volume would decide the answer. So the prior density
of every mode is divided by the volume fraction of its shape class: each class (cube, rod,
plate) gets the same prior probability, and the posterior class probabilities reflect the fit.
Inside a class the prior stays flat. User input or a low-energy-tail bias go here later.
"""

from dataclasses import dataclass, field

import numpy as np

from .parameters import PER_MODE, SHAPES, shape_class, sort_edges


@dataclass
class Prior:
    edge_min: float = 2.0         # uc
    edge_max: float = 60.0        # uc
    rel_sigma_min: float = 0.01   # 0.01 on a 3 ML edge = single ML
    rel_sigma_max: float = 0.35
    equal_shapes: bool = True     # equal prior probability for cube / rod / plate per mode
    class_volume: np.ndarray = field(init=False)  # fraction of the box per shape class

    def __post_init__(self):
        edges = np.exp(self.sample(np.random.default_rng(0), 1, 200_000)[:, :3])
        self.class_volume = np.bincount(shape_class(edges), minlength=len(SHAPES)) / len(edges)

    def lower(self, n_modes: int) -> np.ndarray:
        return np.tile([np.log(self.edge_min)] * 3 + [self.rel_sigma_min] * 3, n_modes)

    def upper(self, n_modes: int) -> np.ndarray:
        return np.tile([np.log(self.edge_max)] * 3 + [self.rel_sigma_max] * 3, n_modes)

    def sample(self, rng: np.random.Generator, n_modes: int, size: int) -> np.ndarray:
        """Random parameter vectors from the box, shape (size, 6 n_modes), edges sorted per mode."""
        theta = rng.uniform(self.lower(n_modes), self.upper(n_modes), size=(size, PER_MODE * n_modes))
        return sort_edges(theta)

    def log_density(self, theta: np.ndarray) -> np.ndarray:
        """Log prior density inside the box (up to a constant). theta: (size, 6n) -> (size,)."""
        if not self.equal_shapes:
            return np.zeros(len(theta))
        edges = np.exp(theta.reshape(len(theta), -1, 2, 3)[:, :, 0])   # (size, n, 3)
        return -np.log(self.class_volume[shape_class(edges)]).sum(axis=1)

    def contains(self, theta: np.ndarray) -> np.ndarray:
        """True where all parameters lie inside the box. theta: (size, 6n) -> (size,)."""
        n_modes = theta.shape[-1] // PER_MODE
        return np.all((theta >= self.lower(n_modes)) & (theta <= self.upper(n_modes)), axis=-1)

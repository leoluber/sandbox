"""Where the sampler is allowed to look: a box in parameter space (see parameters.py).

Edges are log-uniform between edge_min and edge_max (unit cells), relative sigmas uniform
between rel_sigma_min and rel_sigma_max. User input or a low-energy-tail bias go here later
(e.g. "plates only" = upper bound on d1).
"""

from dataclasses import dataclass

import numpy as np

from .parameters import PER_MODE, sort_edges


@dataclass
class Prior:
    edge_min: float = 2.0         # uc
    edge_max: float = 60.0        # uc
    rel_sigma_min: float = 0.01   # 0.01 on a 3 ML edge = single ML
    rel_sigma_max: float = 0.35

    def lower(self, n_modes: int) -> np.ndarray:
        return np.tile([np.log(self.edge_min)] * 3 + [self.rel_sigma_min] * 3, n_modes)

    def upper(self, n_modes: int) -> np.ndarray:
        return np.tile([np.log(self.edge_max)] * 3 + [self.rel_sigma_max] * 3, n_modes)

    def sample(self, rng: np.random.Generator, n_modes: int, size: int) -> np.ndarray:
        """Random parameter vectors, shape (size, 6 n_modes), edges sorted per mode."""
        theta = rng.uniform(self.lower(n_modes), self.upper(n_modes), size=(size, PER_MODE * n_modes))
        return sort_edges(theta)

    def contains(self, theta: np.ndarray) -> np.ndarray:
        """True where all parameters lie inside the box. theta: (size, 6n) -> (size,)."""
        n_modes = theta.shape[-1] // PER_MODE
        return np.all((theta >= self.lower(n_modes)) & (theta <= self.upper(n_modes)), axis=-1)

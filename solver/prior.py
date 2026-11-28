"""Where the sampler is allowed to look: a box in parameter space (see parameters.py).

Edges are log-uniform between edge_min and edge_max (unit cells), relative sigmas uniform
between rel_sigma_min and rel_sigma_max. Optional isotropy preference: a Gaussian penalty on
the log aspect ratio ln(d3 / d1) of every mode, width aspect_sigma ("near-isotropic unless the
data insist"). User input or a low-energy-tail bias go here later (e.g. "plates only").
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
    aspect_sigma: float | None = None  # e.g. 0.3: aspect ratio 1.35 costs half a unit of log L

    def lower(self, n_modes: int) -> np.ndarray:
        return np.tile([np.log(self.edge_min)] * 3 + [self.rel_sigma_min] * 3, n_modes)

    def upper(self, n_modes: int) -> np.ndarray:
        return np.tile([np.log(self.edge_max)] * 3 + [self.rel_sigma_max] * 3, n_modes)

    def sample(self, rng: np.random.Generator, n_modes: int, size: int) -> np.ndarray:
        """Random parameter vectors, shape (size, 6 n_modes), edges sorted per mode."""
        theta = rng.uniform(self.lower(n_modes), self.upper(n_modes), size=(size, PER_MODE * n_modes))
        return sort_edges(theta)

    def log_density(self, theta: np.ndarray) -> np.ndarray:
        """Log prior density inside the box (up to a constant). theta: (size, 6n) -> (size,)."""
        if self.aspect_sigma is None:
            return np.zeros(len(theta))
        t = theta.reshape(len(theta), -1, 2, 3)
        log_aspect = t[:, :, 0, 2] - t[:, :, 0, 0]                 # ln d3 - ln d1, per mode
        return -0.5 * np.sum((log_aspect / self.aspect_sigma) ** 2, axis=1)

    def contains(self, theta: np.ndarray) -> np.ndarray:
        """True where all parameters lie inside the box. theta: (size, 6n) -> (size,)."""
        n_modes = theta.shape[-1] // PER_MODE
        return np.all((theta >= self.lower(n_modes)) & (theta <= self.upper(n_modes)), axis=-1)

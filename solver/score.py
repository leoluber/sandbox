"""How well a parameter vector explains the target (energy distribution, or PL with a kernel).

For each mode: Morphology marginals -> binning -> its own energy distribution c_k(E).
Mode weights are not sampled: for fixed shapes the mixture is linear, F = sum_k w_k F_k
(F = cumulative distribution), so the best w >= 0 comes from non-negative least squares.
Score = Wasserstein-1 distance = area between target and model cumulative distributions (eV).
"""

import numpy as np
from scipy.optimize import nnls

from plmorph.binning import Binning
from plmorph.grid import EnergyGrid, Grid
from plmorph.lineshape import ThermalKernel

from .parameters import to_morphology

CUTOFF = 1e-6  # marginal values below CUTOFF * max are ignored (keeps the binning small)


class Score:
    def __init__(self, energies: np.ndarray, p: np.ndarray, grid: Grid, egrid: EnergyGrid, binning: Binning,
                 kernel: ThermalKernel | None = None):
        """energies (eV), p: target, any energy axis and scale. Without kernel the target is the
        transition-energy distribution; with a thermal kernel it is the PL spectrum, and every
        mode's p(E) is convolved with the kernel before comparing."""
        target = np.interp(egrid.centers, energies, p, left=0, right=0)
        self.F_target = np.cumsum(target) / target.sum()
        self.grid, self.egrid, self.binning, self.kernel = grid, egrid, binning, kernel

    def mode_cdfs(self, theta: np.ndarray) -> np.ndarray | None:
        """Cumulative energy distribution of every mode, shape (n, n_bins).
        None if a mode puts less than half of its mass inside the energy window."""
        morph = to_morphology(theta, weights=np.ones(len(theta) // 6))
        cdfs = []
        for k in range(morph.n_modes):
            marginals = morph.marginals(k, self.grid)
            box = tuple(slice(*np.flatnonzero(m > CUTOFF * m.max())[[0, -1]] + [0, 1]) for m in marginals)
            px, py, pz = (m[b] for m, b in zip(marginals, box))
            c = self.binning.apply(np.einsum("i,j,l->ijl", px, py, pz), box)
            if c.sum() < 0.5:
                return None
            if self.kernel is not None:
                c = self.kernel.apply(c, self.egrid)
            cdfs.append(np.cumsum(c) / c.sum())
        return np.array(cdfs)

    def __call__(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """theta (6n,) -> (Wasserstein-1 distance in eV, best mode weights (n,), sum 1)."""
        F = self.mode_cdfs(theta)
        if F is None:
            return np.inf, np.full(len(theta) // 6, np.nan)
        w = nnls(F.T, self.F_target)[0]
        w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
        return float(np.abs(self.F_target - w @ F).sum() * self.egrid.de), w

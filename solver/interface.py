"""The one entry point: transition-energy distribution (or PL) in, morphologies with uncertainties out.

    results = solve(energies, p, n_max=2)                 # p: transition-energy distribution
    results = solve(energies, pl, kernel=kernel)          # pl: measured PL, kernel: lineshape.ThermalKernel
    results[1].morphology      # Morphology (median of the most probable solution, n = 1)
    results[1].uncertainty     # 16-84 % ranges
    results[2].clusters        # all solutions for n = 2 with probabilities
    results[2].log_evidence    # compare n = 1 and n = 2

Everything inside (prior, score, sampler) can change without changing this interface.
"""

import numpy as np

from plmorph.binning import Binning
from plmorph.energy_map import EnergyMap
from plmorph.grid import EnergyGrid, Grid
from plmorph.lineshape import ThermalKernel

from .parameters import to_morphology
from .prior import Prior
from .result import Explored, Samples, SolverResult, build_result, mode_label
from .sampler import smc
from .score import Score


def solve(energies: np.ndarray, p: np.ndarray, n_max: int = 3, prior: Prior = Prior(), tau: float = 0.010,
          n_particles: int = 400, seed: int = 0, grid: Grid = Grid(n_max=70),
          energy_map: EnergyMap = EnergyMap(), kernel: ThermalKernel | None = None) -> dict[int, SolverResult]:
    """energies (eV), p: transition-energy distribution, or the PL if a thermal kernel is given
    (any scale). tau (eV): score tolerance, ~ the map error. Returns {n: SolverResult}, n = 1 .. n_max."""
    egrid = EnergyGrid()
    score = Score(energies, p, grid, egrid, Binning(energy_map(*grid.mesh()), egrid), kernel)
    rng = np.random.default_rng(seed)
    results = {}
    for n in range(1, n_max + 1):
        explored_theta, explored_w1 = [], []          # every evaluated point, for the error map

        def log_likelihood(t):
            w1 = score(t)[0]
            explored_theta.append(t); explored_w1.append(w1)
            return -w1 / tau

        theta, _, log_evidence = smc(log_likelihood, prior, n, rng, n_particles)
        explored = Explored(np.exp(np.array(explored_theta).reshape(-1, n, 2, 3)[:, :, 0]), np.array(explored_w1))
        results[n] = build_result(_to_samples(theta, score, energy_map), explored, log_evidence)
    return results


def _to_samples(theta: np.ndarray, score: Score, energy_map: EnergyMap) -> Samples:
    """Particles -> Samples: weights filled in, modes ordered by energy (high to low)."""
    means, sigmas, weights, w1 = [], [], [], []
    for t in theta:
        d, w = score(t)
        m = to_morphology(t, w)
        order = np.argsort(-energy_map(*m.means.T))
        means.append(m.means[order]); sigmas.append(m.sigmas[order]); weights.append(m.weights[order]); w1.append(d)
    means, sigmas, weights = np.array(means), np.array(sigmas), np.array(weights)
    labels = np.array([" + ".join(mode_label(d) for d in sample) for sample in means])
    return Samples(means, sigmas, weights, np.array(w1), labels)

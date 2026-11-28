"""What the solver returns for one number of modes n.

Posterior samples are grouped into solutions ("clusters") by a simple shape label per mode, from
the sorted mean edges d1 <= d2 <= d3 (rule: parameters.shape_class):
    cube   d2 / d1 and d3 / d2 both < 1.5       label "cube"
    plate  d2 / d1 the larger ratio             label "plate 3 ML" (d1 rounded)
    rod    d3 / d2 the larger ratio             label "rod 3 ML" (d1 = cross-section edge)
A cluster's probability is its share of the samples. Each cluster has its own median Morphology
and 16-84 % ranges (Uncertainty).
"""

from dataclasses import dataclass

import numpy as np

from plmorph.morphology import Morphology

from .parameters import SHAPES, shape_class


@dataclass
class Uncertainty:
    """16th and 84th percentiles over the posterior samples (unit cells; weights unitless)."""
    means_lo: np.ndarray    # (n, 3)
    means_hi: np.ndarray
    sigmas_lo: np.ndarray   # (n, 3)
    sigmas_hi: np.ndarray
    weights_lo: np.ndarray  # (n,)
    weights_hi: np.ndarray


@dataclass
class Cluster:
    label: str              # e.g. "plate 3 ML + cube"
    probability: float      # share of the posterior samples
    morphology: Morphology  # median of the samples in this cluster
    uncertainty: Uncertainty


@dataclass
class Samples:
    """All posterior samples, modes ordered by energy (high to low), for maps and plots."""
    means: np.ndarray       # (S, n, 3) sorted edges, uc
    sigmas: np.ndarray      # (S, n, 3) uc
    weights: np.ndarray     # (S, n)
    w1: np.ndarray          # (S,) Wasserstein-1 distance to the target, eV
    labels: np.ndarray      # (S,) cluster label per sample


@dataclass
class Explored:
    """Every point the sampler evaluated (not only the final samples): the error map."""
    means: np.ndarray       # (M, n, 3) sorted edges, uc
    w1: np.ndarray          # (M,) Wasserstein-1 distance to the target, eV


@dataclass
class SolverResult:
    n_modes: int
    clusters: list[Cluster]  # most probable first
    best: Morphology         # single sample with the lowest W1
    best_w1: float           # eV
    log_evidence: float      # compare between n (higher = better supported)
    samples: Samples
    explored: Explored

    @property
    def morphology(self) -> Morphology:
        """Median morphology of the most probable cluster."""
        return self.clusters[0].morphology

    @property
    def uncertainty(self) -> Uncertainty:
        return self.clusters[0].uncertainty


def mode_label(d: np.ndarray) -> str:
    """Shape label of one mode from its sorted mean edges d = (d1, d2, d3) in uc."""
    shape = SHAPES[int(shape_class(d))]
    return shape if shape == "cube" else f"{shape} {round(d[0])} ML"


def _summary(means, sigmas, weights) -> tuple[Morphology, Uncertainty]:
    q = lambda a, p: np.percentile(a, p, axis=0)
    morph = Morphology(means=q(means, 50), sigmas=q(sigmas, 50), weights=q(weights, 50))
    unc = Uncertainty(q(means, 16), q(means, 84), q(sigmas, 16), q(sigmas, 84), q(weights, 16), q(weights, 84))
    return morph, unc


def build_result(samples: Samples, explored: Explored, log_evidence: float) -> SolverResult:
    clusters = []
    for label in set(samples.labels):
        s = samples.labels == label
        morph, unc = _summary(samples.means[s], samples.sigmas[s], samples.weights[s])
        clusters.append(Cluster(label, float(s.mean()), morph, unc))
    clusters.sort(key=lambda c: -c.probability)
    i = int(np.argmin(samples.w1))
    best = Morphology(means=samples.means[i], sigmas=samples.sigmas[i], weights=samples.weights[i])
    return SolverResult(samples.means.shape[1], clusters, best, float(samples.w1[i]), log_evidence, samples, explored)

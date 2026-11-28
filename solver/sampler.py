"""Sequential Monte Carlo with tempering: find all parameter regions that explain the target.

    log L(theta) = -W1(theta) / tau          (tau ~ map error: a shift of tau costs one unit)

1. Draw n_particles parameter vectors from the prior box, resampled by the prior density.
2. Raise the "temperature" step by step (beta: 0 -> 1, posterior ~ prior * L**beta). Each step
   is chosen so that half of the particles keep a useful weight.
3. After each step: resample particles by weight, then move each one a few times with a
   random-walk Metropolis step (proposal shaped like the current particle cloud).
At beta = 1 the particles are samples of the posterior. Separate solutions survive as separate
groups of particles. The evidence (sum of the mean weights per step) compares different n.
"""

import numpy as np

from .parameters import sort_edges
from .prior import Prior


def _next_beta(log_l: np.ndarray, beta: float, ess_fraction: float) -> float:
    """Largest beta step that keeps the effective sample size at ess_fraction * N."""
    def ess(b):
        w = np.exp((b - beta) * (log_l - log_l.max()))
        return w.sum() ** 2 / (w ** 2).sum() / len(w)
    if ess(1.0) >= ess_fraction:
        return 1.0
    lo, hi = beta, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ess(mid) >= ess_fraction else (lo, mid)
    return lo


def smc(log_likelihood, prior: Prior, n_modes: int, rng: np.random.Generator,
        n_particles: int = 400, n_moves: int = 5, ess_fraction: float = 0.5):
    """Returns (theta (N, 6n), log L (N,), log evidence)."""
    candidates = prior.sample(rng, n_modes, 10 * n_particles)   # box, then weighted by the prior density
    w0 = np.exp(prior.log_density(candidates))
    theta = candidates[rng.choice(len(candidates), size=n_particles, p=w0 / w0.sum())]
    log_p = prior.log_density(theta)
    log_l = np.array([log_likelihood(t) for t in theta])
    beta, log_evidence = 0.0, 0.0
    while beta < 1.0:
        finite = np.where(np.isfinite(log_l), log_l, -1e12)
        new_beta = max(_next_beta(finite, beta, ess_fraction), beta + 1e-6)
        log_w = (new_beta - beta) * finite
        log_evidence += log_w.max() + np.log(np.mean(np.exp(log_w - log_w.max())))
        w = np.exp(log_w - log_w.max())
        keep = rng.choice(n_particles, size=n_particles, p=w / w.sum())
        theta, log_l, log_p, beta = theta[keep], log_l[keep], log_p[keep], new_beta

        step = np.cov(theta.T) * 2.38 ** 2 / theta.shape[1] + 1e-8 * np.eye(theta.shape[1])
        for _ in range(n_moves):
            proposal = sort_edges(theta + rng.multivariate_normal(np.zeros(theta.shape[1]), step, n_particles))
            inside = prior.contains(proposal)
            log_l_prop = np.array([log_likelihood(t) if ok else -np.inf for t, ok in zip(proposal, inside)])
            log_p_prop = prior.log_density(proposal)
            accept = np.log(rng.uniform(size=n_particles)) < (log_p_prop - log_p) + beta * (log_l_prop - log_l)
            theta[accept], log_l[accept], log_p[accept] = proposal[accept], log_l_prop[accept], log_p_prop[accept]
    return theta, log_l, log_evidence

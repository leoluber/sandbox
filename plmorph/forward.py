"""Forward pass: morphology -> transition-energy distribution p(E) -> (optionally) PL(E).

    for each mode k:  component_k = weight_k * bin(mode_k)    (binning built once from E(x, y, z))
    p = sum of components, normalized so that sum(p) * de = 1
    PL = p convolved with the thermal kernel (lineshape.ThermalKernel), if one is given

No brightness yet (B = 1).
"""

from dataclasses import dataclass

import numpy as np

from .binning import Binning
from .grid import EnergyGrid, Grid
from .lineshape import ThermalKernel
from .morphology import Morphology


@dataclass
class ForwardResult:
    p: np.ndarray           # (n_bins,) total, sum(p) * de = 1
    components: np.ndarray  # (K, n_bins) one row per mode, rows sum to p
    pl: np.ndarray | None = None             # (n_bins,) p convolved with the thermal kernel
    pl_components: np.ndarray | None = None  # (K, n_bins)


def forward(morph: Morphology, grid: Grid, egrid: EnergyGrid, binning: Binning,
            kernel: ThermalKernel | None = None) -> ForwardResult:
    components = np.array([w * binning.apply(morph.mode(k, grid)) for k, w in enumerate(morph.weights)])
    components /= components.sum() * egrid.de
    result = ForwardResult(p=components.sum(axis=0), components=components)
    if kernel is not None:
        result.pl_components = kernel.apply(components, egrid)
        result.pl = result.pl_components.sum(axis=0)
    return result

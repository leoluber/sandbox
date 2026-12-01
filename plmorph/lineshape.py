"""Step 4: the thermal kernel. PL(E) = p(E) convolved with K(E).

K is the GaLa lineshape (leoluber/gala, Luber et al., Nano Lett. 2026) with the Gaussian width set
to the residual broadening sigma0: a Gaussian (sigma0) convolved with an asymmetric Laplace
(low-energy tail w_l, high-energy tail w_h ~ k_B T). The inhomogeneous part is no longer forced to
be Gaussian: it is whatever p(E) the morphology implies.

The tails come from an initial single-GaLa fit of the measured PL (fit_tails); sigma0 is fixed.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erfcx

from .grid import EnergyGrid


def gala(x_meV: np.ndarray, sigma: float, w_h: float, w_l: float) -> np.ndarray:
    """Closed-form GaLa (fastGaLa in leoluber/gala), centred at 0, peak 1. All widths in meV."""
    with np.errstate(over="ignore", invalid="ignore"):   # far tails: 0 * inf -> nan, set to 0
        g = np.exp(-x_meV ** 2 / (2 * sigma ** 2))
        left = g * erfcx((x_meV + sigma ** 2 / w_l) / (np.sqrt(2) * sigma))
        right = g * erfcx((-x_meV + sigma ** 2 / w_h) / (np.sqrt(2) * sigma))
    f = np.nan_to_num(left) + np.nan_to_num(right)
    return f / f.max()


@dataclass(frozen=True)
class ThermalKernel:
    sigma0: float = 14.7   # meV, residual (homogeneous) broadening
    w_h: float = 26.0      # meV, high-energy tail (~ k_B T)
    w_l: float = 40.0      # meV, low-energy tail

    def kernel(self, de: float) -> np.ndarray:
        """K on a symmetric grid with spacing de (eV), odd length, sums to 1."""
        half = int(np.ceil(10 * max(self.w_h, self.w_l, 3 * self.sigma0) / (1000 * de)))
        k = gala(np.arange(-half, half + 1) * de * 1000, self.sigma0, self.w_h, self.w_l)
        return k / k.sum()

    def apply(self, p: np.ndarray, egrid: EnergyGrid) -> np.ndarray:
        """p(E) on egrid -> PL(E) on egrid (same area inside the window). Works on (..., n_bins)."""
        k = self.kernel(egrid.de)
        return np.apply_along_axis(lambda row: np.convolve(row, k, mode="same"), -1, p)


def fit_tails(energies: np.ndarray, intensity: np.ndarray, sigma0: float = 14.7) -> tuple[ThermalKernel, dict]:
    """Initial single-GaLa fit of a measured PL spectrum (energy in eV, any intensity scale).
    Returns the thermal kernel (fitted tails, sigma = sigma0) and all fit parameters
    (x0 in eV; sigma, w_h, w_l in meV)."""
    y = intensity / intensity.max()

    def model(E, x0, sigma, w_h, w_l):
        return gala((E - x0) * 1000, sigma, w_h, w_l)

    p0 = [energies[np.argmax(y)], 20, 25, 30]
    popt, _ = curve_fit(model, energies, y, p0=p0, bounds=([energies.min(), 1, 1, 1], [energies.max(), 200, 200, 200]))
    fit = dict(zip(("x0", "sigma", "w_h", "w_l"), popt))
    return ThermalKernel(sigma0=sigma0, w_h=fit["w_h"], w_l=fit["w_l"]), fit

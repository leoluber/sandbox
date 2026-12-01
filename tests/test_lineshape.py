import numpy as np

from plmorph.binning import Binning
from plmorph.energy_map import EnergyMap
from plmorph.examples import EXAMPLES
from plmorph.forward import forward
from plmorph.grid import EnergyGrid, Grid
from plmorph.lineshape import ThermalKernel, fit_tails, gala

EGRID = EnergyGrid()


def test_kernel_normalized_and_peaked_at_zero():
    k = ThermalKernel().kernel(EGRID.de)
    assert len(k) % 2 == 1
    assert abs(k.sum() - 1) < 1e-12
    assert abs(np.argmax(k) - len(k) // 2) <= 3            # GaLa peak close to the Gaussian centre


def test_forward_with_kernel_keeps_area():
    grid = Grid()
    binning = Binning(EnergyMap()(*grid.mesh()), EGRID)
    res = forward(EXAMPLES["cube 10 nm"][0], grid, EGRID, binning, kernel=ThermalKernel())
    assert abs(res.pl.sum() - res.p.sum()) / res.p.sum() < 0.01
    np.testing.assert_allclose(res.pl_components.sum(axis=0), res.pl, atol=1e-12)


def test_fit_tails_recovers_synthetic_gala():
    E = np.linspace(2.2, 2.7, 600)
    I = gala((E - 2.45) * 1000, 22.0, 26.0, 40.0)
    kernel, fit = fit_tails(E, I, sigma0=14.7)
    assert abs(fit["x0"] - 2.45) < 1e-3
    np.testing.assert_allclose([fit["sigma"], fit["w_h"], fit["w_l"]], [22, 26, 40], rtol=0.02)
    assert kernel.sigma0 == 14.7 and abs(kernel.w_h - 26) < 1

import numpy as np

from plmorph.binning import Binning
from plmorph.energy_map import EnergyMap
from plmorph.examples import EXAMPLES
from plmorph.forward import forward
from plmorph.grid import EnergyGrid, Grid
from solver import Prior, solve
from solver.parameters import lz_projection, shape_class, sort_edges, to_morphology
from solver.score import Score

GRID, EGRID = Grid(n_max=70), EnergyGrid()
BINNING = Binning(EnergyMap()(*GRID.mesh()), EGRID)
PLATE = EXAMPLES["jp201_72h"][0]  # 3 ML, 8.1 x 8.6 nm


def plate_theta():
    d, s = np.sort(PLATE.means[0]), PLATE.sigmas[0][np.argsort(PLATE.means[0])]
    return np.concatenate([np.log(d), s / d])


def test_sort_edges_keeps_sigmas_with_their_edge():
    theta = np.array([np.log(20), np.log(3), np.log(10), 0.1, 0.02, 0.2])
    np.testing.assert_allclose(sort_edges(theta), [np.log(3), np.log(10), np.log(20), 0.02, 0.2, 0.1])


def test_prior_samples_are_inside_and_sorted():
    theta = Prior().sample(np.random.default_rng(0), n_modes=2, size=100)
    assert Prior().contains(theta).all()
    edges = theta.reshape(100, 2, 2, 3)[:, :, 0]
    assert np.all(np.diff(edges, axis=-1) >= 0)


def test_score_is_zero_for_the_truth():
    target = forward(PLATE, GRID, EGRID, BINNING).p
    w1, weights = Score(EGRID.centers, target, GRID, EGRID, BINNING)(plate_theta())
    assert w1 < 1e-4
    np.testing.assert_allclose(weights, [1.0])
    np.testing.assert_allclose(to_morphology(plate_theta(), weights).means[0], np.sort(PLATE.means[0]))


def test_solve_finds_plate_thickness():
    target = forward(PLATE, GRID, EGRID, BINNING).p
    result = solve(EGRID.centers, target, n_max=1, tau=0.002, n_particles=300)[1]
    assert result.clusters[0].label == "plate 3 ML"
    assert result.clusters[0].probability > 0.6
    assert abs(result.morphology.means[0, 0] - 3) < 0.2


def test_equal_shapes_prior_balances_class_volume():
    prior = Prior()
    theta = prior.sample(np.random.default_rng(1), 1, 100_000)
    w = np.exp(prior.log_density(theta))
    classes = shape_class(np.exp(theta[:, :3]))
    shares = np.bincount(classes, weights=w, minlength=3) / w.sum()
    np.testing.assert_allclose(shares, 1 / 3, atol=0.02)
    np.testing.assert_allclose(Prior(equal_shapes=False).log_density(theta[:5]), 0)


def test_lz_projection_separates_plates_and_rods():
    L, z = lz_projection(np.array([[3.0, 14, 14], [4, 4, 40], [10, 10, 10]]))
    np.testing.assert_allclose(z, [3, 40, 10])
    np.testing.assert_allclose(L, [14, 4, 10])

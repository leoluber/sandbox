"""Solver demo on synthetic targets (perfect map).

  out/solver_cases.png       per case: target vs fitted p(E), (L, z) cluster map for n = 1 and 2
  out/solver_population.png  true vs recovered single modes (morphplot.population_map)
  out/solver_maps.png        per case: error map (every evaluated point) and clusters, flat box prior
                             vs equal shape classes; cubes, a plate, realistic rods

All maps use the (L, z) projection (solver.parameters.lz_projection): z = odd edge out (thin edge
of a plate, long edge of a rod), L = geometric mean of the other two. Cluster colours follow the
shape class: cubes teal, plates blue, rods violet.

Plotting uses Leo's morphplot package (plotting sandbox), found via the MORPHPLOT_DIR environment
variable or next to this repo (../plotting).
Run:  python solver_demo.py
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from plmorph.binning import Binning
from plmorph.energy_map import EnergyMap
from plmorph.examples import EXAMPLES, UC_NM
from plmorph.forward import forward
from plmorph.grid import EnergyGrid, Grid
from plmorph.morphology import Morphology
from solver import Prior, solve
from solver.parameters import lz_projection

sys.path.insert(0, os.environ.get("MORPHPLOT_DIR", str(Path(__file__).resolve().parents[1] / "plotting")))
from morphplot import plots, style as st  # noqa: E402

GRID, EGRID = Grid(n_max=70), EnergyGrid()
BINNING = Binning(EnergyMap()(*GRID.mesh()), EGRID)
E = EGRID.centers
ERROR_CMAP = LinearSegmentedColormap.from_list("error", [st.INK, st.LIGHT])
SHAPE_COLORS = {"cube": st.TEAL, "plate": st.BLUE, "rod": st.VIOLET}
PRIORS = {"flat box prior": Prior(equal_shapes=False), "equal shape classes": Prior()}
LIM = (1, 40)  # nm


def rod(n, length, rel_sigma=0.10):
    """Rod with an n x n uc cross-section; realistic spread on all edges."""
    return Morphology(means=[[n, n, length]], sigmas=[[rel_sigma * n, rel_sigma * n, 0.1 * length]])


def lz_axes(ax):
    ax.plot(LIM, LIM, color=st.GREY, lw=0.5, ls=(0, (4, 3)))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*LIM); ax.set_ylim(*LIM)
    ax.set_aspect("equal")
    ax.set_xlabel(st.LABELS["L"]); ax.set_ylabel(st.LABELS["z"])


def mark_truth(ax, truth):
    L, z = lz_projection(np.sort(truth.means, axis=1) * UC_NM)
    ax.scatter(L, z, marker="x", s=30, color=st.INK, lw=1.2, zorder=3)


def energy_panel(ax, truth, result):
    """Target p(E) as points, fitted modes as light fills, their sum as a black line."""
    target = forward(truth, GRID, EGRID, BINNING).p
    fit = forward(result.best, GRID, EGRID, BINNING)
    ax.scatter(E[::3], target[::3], s=4, color=st.GREY, alpha=0.6, lw=0)
    for k, c in enumerate(fit.components):
        ax.fill_between(E, c, color=st.POP_COLORS[k], alpha=0.22, lw=0)
        ax.plot(E, c, color=st.POP_COLORS[k], lw=0.8)
    ax.plot(E, fit.p, color=st.INK, lw=0.8)
    peak = E[np.argmax(target)]
    ax.set_xlim(peak - 0.25, peak + 0.25); ax.set_ylim(0, None); ax.set_yticks([])
    ax.set_xlabel(st.LABELS["E"]); ax.set_ylabel(st.LABELS["density"])
    ax.text(0.03, 0.95, f"n = {result.n_modes}, best W1 = {result.best_w1 * 1e3:.1f} meV", transform=ax.transAxes,
            va="top", fontsize=5.5)


def cluster_panel(ax, result, truth):
    """Every mode of every posterior sample in (L, z), coloured by shape class; top clusters listed."""
    L, z = lz_projection(result.samples.means.reshape(-1, 3) * UC_NM)
    shapes = np.array([label.split()[0] for sample in result.samples.labels for label in sample.split(" + ")])
    for shape, color in SHAPE_COLORS.items():
        s = shapes == shape
        ax.scatter(L[s], z[s], s=4, color=color, alpha=0.5, lw=0, rasterized=True)
    mark_truth(ax, truth)
    lz_axes(ax)
    text = "\n".join(f"{c.probability:.2f}  {c.label}" for c in result.clusters[:4])
    ax.text(0.97, 0.97, text, transform=ax.transAxes, ha="right", va="top", fontsize=5.5)


def error_panel(ax, result, truth):
    """Every evaluated mode in (L, z), coloured by W1 (dark = low error), low error drawn on top."""
    L, z = lz_projection(result.explored.means.reshape(-1, 3) * UC_NM)
    w1 = np.repeat(result.explored.w1, result.n_modes) * 1e3
    order = np.argsort(-w1)
    sc = ax.scatter(L[order], z[order], c=np.clip(w1[order], 0.1, 30), cmap=ERROR_CMAP, norm=LogNorm(0.1, 30),
                    s=2, alpha=0.4, lw=0, rasterized=True)
    mark_truth(ax, truth)
    lz_axes(ax)
    return sc


def cases_figure(tau=0.002):
    cases = {"3 ML plate (jp201_72h)": EXAMPLES["jp201_72h"][0], "cube 10 nm": EXAMPLES["cube 10 nm"][0],
             "cube 10 nm + 4 ML plate (60 / 40)": Morphology(means=[[17, 17, 17], [34, 34, 4]],
                                                             sigmas=[[1.7, 1.7, 1.7], [3.4, 3.4, 0.1]],
                                                             weights=[0.6, 0.4])}
    fig, axes = plt.subplots(len(cases), 3, figsize=(10, 3.4 * len(cases)), gridspec_kw=dict(wspace=0.35, hspace=0.5))
    for row, (name, truth) in zip(axes, cases.items()):
        results = solve(E, forward(truth, GRID, EGRID, BINNING).p, n_max=2, tau=tau, n_particles=1000)
        energy_panel(row[0], truth, results[truth.n_modes])
        row[0].set_title(name, fontsize=7, loc="left")
        for ax, n in zip(row[1:], (1, 2)):
            cluster_panel(ax, results[n], truth)
            ax.set_title(f"n = {n}", fontsize=7, loc="left")
    return fig


def population_figure(tau=0.002):
    keys = {"cube 6 nm": "QD 6 nm", "cube 10 nm": "cube 10 nm", "NPL 3 ML (jp201_72h)": "jp201_72h",
            "NPL 3 ML (PL02P)": "PL02P", "NPL 4 ML (nina)": "synth nina", "NPL 4 ML (LL28)": "LL28"}
    true, rec = {k: [] for k in ("L", "z", "sL", "sz")}, {k: [] for k in ("L", "z", "sL", "sz")}
    for name, key in keys.items():
        truth = EXAMPLES[key][0]
        result = solve(E, forward(truth, GRID, EGRID, BINNING).p, n_max=1, tau=tau, n_particles=1000)[1]
        for store, m in ((true, truth), (rec, result.morphology)):
            order = np.argsort(m.means[0])
            d, s = m.means[0][order] * UC_NM, (m.sigmas[0] / m.means[0])[order]
            store["L"].append(np.sqrt(d[1] * d[2])); store["z"].append(d[0])
            store["sL"].append(np.sqrt(s[1] * s[2])); store["sz"].append(s[0])
    fig, _ = plots.population_map(list(keys), {k: np.array(v) for k, v in true.items()},
                                  {k: np.array(v) for k, v in rec.items()}, L_lim=(2, 40), z_lim=(1, 40))
    return fig


def maps_figure(tau=0.010):
    cases = {"QD 6 nm": EXAMPLES["QD 6 nm"][0], "cube 10 nm": EXAMPLES["cube 10 nm"][0],
             "3 ML plate (jp201_72h)": EXAMPLES["jp201_72h"][0],
             "rod 4x4x40 uc, 15 %": rod(4, 40, 0.15), "rod 6x6x30 uc, 15 %": rod(6, 30, 0.15)}
    fig, axes = plt.subplots(len(cases), 3, figsize=(9.5, 3.2 * len(cases)), gridspec_kw=dict(wspace=0.35, hspace=0.4))
    for row, (name, truth) in zip(axes, cases.items()):
        target = forward(truth, GRID, EGRID, BINNING).p
        results = {p: solve(E, target, n_max=1, tau=tau, n_particles=1000, prior=prior)[1] for p, prior in PRIORS.items()}
        sc = error_panel(row[0], results["equal shape classes"], truth)
        row[0].set_title(f"{name}: error map", fontsize=7, loc="left")
        for ax, (prior_name, result) in zip(row[1:], results.items()):
            cluster_panel(ax, result, truth)
            ax.set_title(prior_name, fontsize=7, loc="left")
    st.mini_colorbar(axes[0, 0], sc, [0.1, 1, 10], "W1 (meV)", loc=(0.05, 0.92, 0.35, 0.022))
    fig.suptitle(f"tau = {tau * 1e3:.0f} meV; truth as x; cubes teal, plates blue, rods violet", x=0.1, y=0.905,
                 ha="left", fontsize=7)
    return fig


if __name__ == "__main__":
    st.use()
    Path("out").mkdir(exist_ok=True)
    cases_figure().savefig("out/solver_cases.png")
    population_figure().savefig("out/solver_population.png")
    maps_figure().savefig("out/solver_maps.png")
    print("saved out/solver_cases.png, out/solver_population.png, out/solver_maps.png")

"""Solver demo on synthetic targets (perfect map, so tau is small: 2 meV).

  out/solver_cases.png       per case: target vs fitted p(E), and the sorted (d1, d2) map for n = 1, 2
  out/solver_population.png  true vs recovered single modes (morphplot.population_map)
  out/solver_cube_maps.png   error maps (every evaluated point) for cubes and one plate,
                             flat box prior vs equal shape classes
  out/solver_clusters.png    posterior samples coloured by cluster, cubes / plate / rods

Plotting uses Leo's morphplot package (plotting sandbox). It is found via the MORPHPLOT_DIR
environment variable, or next to this repo (../plotting).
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

sys.path.insert(0, os.environ.get("MORPHPLOT_DIR", str(Path(__file__).resolve().parents[1] / "plotting")))
from morphplot import plots, style as st  # noqa: E402

TAU = 0.002
GRID, EGRID = Grid(n_max=70), EnergyGrid()
BINNING = Binning(EnergyMap()(*GRID.mesh()), EGRID)
E = EGRID.centers
ERROR_CMAP = LinearSegmentedColormap.from_list("error", [st.INK, st.LIGHT])

CASES = {
    "3 ML plate (jp201_72h)": EXAMPLES["jp201_72h"][0],
    "cube 10 nm": EXAMPLES["cube 10 nm"][0],
    "cube 10 nm + 4 ML plate (60 / 40)": Morphology(means=[[17, 17, 17], [34, 34, 4]],
                                                    sigmas=[[1.7, 1.7, 1.7], [3.4, 3.4, 0.1]], weights=[0.6, 0.4]),
}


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
    ax.set_xlim(peak - 0.25, peak + 0.25)
    ax.set_ylim(0, None)
    ax.set_yticks([])
    ax.set_xlabel(st.LABELS["E"])
    ax.set_ylabel(st.LABELS["density"])
    ax.text(0.03, 0.95, f"n = {result.n_modes}, best W1 = {result.best_w1 * 1e3:.1f} meV", transform=ax.transAxes,
            va="top", fontsize=5.5)


def map_panel(ax, truth, result):
    """Sorted projection (d1, d2) of every mode of every posterior sample, coloured by W1;
    truth as crosses; cluster probabilities as text."""
    s = result.samples
    d = s.means.reshape(-1, 3) * UC_NM
    w1 = np.repeat(s.w1, result.n_modes) * 1e3
    sc = ax.scatter(d[:, 0], d[:, 1], c=w1, cmap=ERROR_CMAP, norm=LogNorm(max(w1.min(), 0.05), w1.max()),
                    s=4, alpha=0.5, lw=0, rasterized=True)
    true_edges = np.sort(truth.means, axis=1) * UC_NM
    ax.scatter(true_edges[:, 0], true_edges[:, 1], marker="x", s=30, color=st.PINK, lw=1.2, zorder=3)
    ax.plot([1, 40], [1, 40], color=st.GREY, lw=0.5, ls=(0, (4, 3)))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1, 40); ax.set_ylim(1, 40)
    ax.set_xlabel("d1, thinnest edge (nm)"); ax.set_ylabel("d2, middle edge (nm)")
    text = "\n".join(f"{c.probability:.2f}  {c.label}" for c in result.clusters[:3])
    ax.text(0.97, 0.03, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5)
    ax.set_title(f"n = {result.n_modes}", fontsize=7, loc="left")
    return sc


def error_map(ax, result, truth, axes=(0, 1)):
    """Every evaluated mode in the sorted projection (d_i, d_j), coloured by W1 (dark = low error);
    the final posterior samples as small white dots, truth as a cross."""
    d = result.explored.means[:, 0] * UC_NM
    w1 = result.explored.w1 * 1e3
    order = np.argsort(-w1)                      # low error drawn last (on top)
    sc = ax.scatter(d[order, axes[0]], d[order, axes[1]], c=np.clip(w1[order], 0.1, 30), cmap=ERROR_CMAP,
                    norm=LogNorm(0.1, 30), s=2, alpha=0.4, lw=0, rasterized=True)
    post = result.samples.means[:, 0] * UC_NM
    ax.scatter(post[:, axes[0]], post[:, axes[1]], s=1, color="white", alpha=0.6, lw=0, rasterized=True)
    true_edges = np.sort(truth.means[0]) * UC_NM
    ax.scatter(true_edges[axes[0]], true_edges[axes[1]], marker="x", s=30, color=st.PINK, lw=1.2, zorder=3)
    ax.plot([1, 40], [1, 40], color=st.GREY, lw=0.5, ls=(0, (4, 3)))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 40); ax.set_ylim(1, 40)
    ax.set_xlabel(f"d{axes[0] + 1} (nm)"); ax.set_ylabel(f"d{axes[1] + 1} (nm)")
    c = result.clusters[0]
    ax.text(0.97, 0.03, f"{c.probability:.2f}  {c.label}\nlog Z = {result.log_evidence:.1f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.5)
    return sc


PRIORS = {"flat box prior": Prior(equal_shapes=False), "equal shape classes": Prior()}
ROD_CASES = {"rod 4x4x40 uc": Morphology(means=[[4, 4, 40]], sigmas=[[0.1, 0.1, 4]]),
             "rod 6x6x30 uc": Morphology(means=[[6, 6, 30]], sigmas=[[0.1, 0.1, 3]])}


def cube_maps_figure():
    keys = ["QD 6 nm", "cube 10 nm", "cube 15 nm", "jp201_72h"]
    priors = PRIORS
    fig, axes = plt.subplots(len(keys), 4, figsize=(12, 3 * len(keys)), gridspec_kw=dict(wspace=0.4, hspace=0.45))
    for row, key in zip(axes, keys):
        truth = EXAMPLES[key][0]
        target = forward(truth, GRID, EGRID, BINNING).p
        for col, (name, prior) in enumerate(priors.items()):
            result = solve(E, target, n_max=1, tau=TAU, n_particles=1000, prior=prior)[1]
            sc = error_map(row[2 * col], result, truth, (0, 1))
            error_map(row[2 * col + 1], result, truth, (0, 2))
            row[2 * col].set_title(f"{key}, {name}", fontsize=7, loc="left")
    st.mini_colorbar(axes[0, 3], sc, [0.1, 1, 10], "W1 (meV)", loc=(0.05, 0.92, 0.35, 0.022))
    return fig


def cluster_panel(ax, result, truth, axes=(0, 1)):
    """Posterior samples in the sorted projection, coloured by cluster (top 4, rest grey)."""
    d = result.samples.means[:, 0] * UC_NM
    top = [c.label for c in result.clusters[:4]]
    for label, color in zip(top + ["other"], st.POP_COLORS[:len(top)] + [st.GREY]):
        s = np.isin(result.samples.labels, top, invert=True) if label == "other" else result.samples.labels == label
        if s.any():
            share = s.mean()
            ax.scatter(d[s, axes[0]], d[s, axes[1]], s=4, color=color, alpha=0.5, lw=0, rasterized=True,
                       label=f"{share:.2f}  {label}")
    true_edges = np.sort(truth.means[0]) * UC_NM
    ax.scatter(true_edges[axes[0]], true_edges[axes[1]], marker="x", s=30, color=st.INK, lw=1.2, zorder=3)
    ax.plot([1, 40], [1, 40], color=st.GREY, lw=0.5, ls=(0, (4, 3)))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 40); ax.set_ylim(1, 40)
    ax.set_xlabel(f"d{axes[0] + 1} (nm)"); ax.set_ylabel(f"d{axes[1] + 1} (nm)")


def cluster_figure(tau=0.010):
    cases = {"QD 6 nm": EXAMPLES["QD 6 nm"][0], "cube 10 nm": EXAMPLES["cube 10 nm"][0],
             "3 ML plate (jp201_72h)": EXAMPLES["jp201_72h"][0], **ROD_CASES}
    fig, axes = plt.subplots(len(cases), 4, figsize=(12, 3 * len(cases)), gridspec_kw=dict(wspace=0.4, hspace=0.5))
    for row, (name, truth) in zip(axes, cases.items()):
        target = forward(truth, GRID, EGRID, BINNING).p
        for col, (prior_name, prior) in enumerate(PRIORS.items()):
            result = solve(E, target, n_max=1, tau=tau, n_particles=1000, prior=prior)[1]
            cluster_panel(row[2 * col], result, truth, (0, 1))
            cluster_panel(row[2 * col + 1], result, truth, (0, 2))
            row[2 * col].set_title(f"{name}, {prior_name}", fontsize=7, loc="left")
            row[2 * col + 1].legend(loc="lower right", fontsize=5.5, handletextpad=0.2, markerscale=2)
    fig.suptitle(f"Posterior samples coloured by cluster (tau = {tau * 1e3:.0f} meV), truth as x", x=0.1, y=0.91, ha="left",
                 fontsize=8)
    return fig


def cases_figure():
    fig, axes = plt.subplots(len(CASES), 3, figsize=(10, 3.2 * len(CASES)), gridspec_kw=dict(wspace=0.35, hspace=0.5))
    for row, (name, truth) in zip(axes, CASES.items()):
        results = solve(E, forward(truth, GRID, EGRID, BINNING).p, n_max=2, tau=TAU, n_particles=1000)
        n_fit = 2 if truth.n_modes == 2 else 1
        energy_panel(row[0], truth, results[n_fit])
        row[0].set_title(name, fontsize=7, loc="left")
        sc = map_panel(row[1], truth, results[1])
        map_panel(row[2], truth, results[2])
        st.mini_colorbar(row[2], sc, [0.1, 1, 10], "W1 (meV)", loc=(0.05, 0.92, 0.35, 0.022))
    return fig


def population_figure():
    keys = {"cube 6 nm": "QD 6 nm", "cube 10 nm": "cube 10 nm", "NPL 3 ML (jp201_72h)": "jp201_72h",
            "NPL 3 ML (PL02P)": "PL02P", "NPL 4 ML (nina)": "synth nina", "NPL 4 ML (LL28)": "LL28"}
    true, rec = {k: [] for k in ("L", "z", "sL", "sz")}, {k: [] for k in ("L", "z", "sL", "sz")}
    for name, key in keys.items():
        truth = EXAMPLES[key][0]
        result = solve(E, forward(truth, GRID, EGRID, BINNING).p, n_max=1, tau=TAU, n_particles=1000)[1]
        for store, m in ((true, truth), (rec, result.morphology)):
            order = np.argsort(m.means[0])
            d, s = m.means[0][order] * UC_NM, (m.sigmas[0] / m.means[0])[order]
            store["L"].append(np.sqrt(d[1] * d[2])); store["z"].append(d[0])
            store["sL"].append(np.sqrt(s[1] * s[2])); store["sz"].append(s[0])
        print(f"{name:22s} recovered: {result.clusters[0].label} ({result.clusters[0].probability:.2f})")
    fig, ax = plots.population_map(list(keys), {k: np.array(v) for k, v in true.items()},
                                   {k: np.array(v) for k, v in rec.items()}, L_lim=(2, 40), z_lim=(1, 40))
    return fig


if __name__ == "__main__":
    st.use()
    Path("out").mkdir(exist_ok=True)
    cases_figure().savefig("out/solver_cases.png")
    population_figure().savefig("out/solver_population.png")
    cube_maps_figure().savefig("out/solver_cube_maps.png")
    cluster_figure().savefig("out/solver_clusters.png")
    print("saved out/solver_cases.png, out/solver_population.png, out/solver_cube_maps.png, out/solver_clusters.png")

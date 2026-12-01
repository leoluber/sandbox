"""Real-data check: five cube samples, measured PL (data/pl, wavelength in nm; third column =
normalized, background-corrected), TEM mean edge and std by hand (data/confinement_data.csv).

Per sample: an initial single-GaLa fit gives the tails -> thermal kernel (sigma0 = 14.7 meV);
the solver fits the PL directly (forward pass + kernel, n = 1, blind: TEM not used).
Panels: measured PL, PL predicted from the TEM size, solver fit. Last panel: solver vs TEM size.
Run:  python real_cubes.py      -> out/real_cubes.png (uses morphplot, see solver_demo.py)
"""

import csv
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plmorph.binning import Binning
from plmorph.energy_map import EnergyMap
from plmorph.examples import UC_NM, cube
from plmorph.forward import forward
from plmorph.grid import EnergyGrid, Grid
from plmorph.lineshape import fit_tails
from solver import solve

sys.path.insert(0, os.environ.get("MORPHPLOT_DIR", str(Path(__file__).resolve().parents[1] / "plotting")))
from morphplot import style as st  # noqa: E402

GRID, EGRID = Grid(n_max=70), EnergyGrid()
BINNING = Binning(EnergyMap()(*GRID.mesh()), EGRID)
E = EGRID.centers
TAU = 0.010
HC = 1239.841984  # eV nm


def load_pl(sample):
    """Measured PL on an energy axis (Jacobian lambda^2 / hc, as in leoluber/gala), ascending."""
    d = np.loadtxt(f"data/pl/{sample}.txt", delimiter=",")
    wl, intensity = d[:, 0], d[:, 2]
    return (HC / wl)[::-1], (intensity * wl ** 2 / HC)[::-1]


tem = {r["sample_id"]: (float(r["mean(nm)"]), float(r["std(nm)"]))
       for r in csv.DictReader(open("data/confinement_data.csv"), delimiter=";")}

st.use()
fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.5), gridspec_kw=dict(wspace=0.3, hspace=0.5))
sizes = []
for ax, (sample, (mean_nm, std_nm)) in zip(axes.flat, sorted(tem.items(), key=lambda s: s[1][0])):
    energies, intensity = load_pl(sample)
    kernel, _ = fit_tails(energies, intensity)
    measured = np.interp(E, energies, intensity, left=0, right=0)
    predicted = forward(cube(mean_nm, std_nm), GRID, EGRID, BINNING, kernel).pl
    result = solve(energies, intensity, n_max=1, tau=TAU, n_particles=1000, kernel=kernel)[1]
    fit = forward(result.best, GRID, EGRID, BINNING, kernel).pl

    ax.fill_between(E, measured / measured.max(), color=st.LIGHT, lw=0, label="measured")
    ax.plot(E, predicted / predicted.max(), color=st.PINK, lw=0.8, label=f"from TEM ({mean_nm} ± {std_nm} nm)")
    ax.plot(E, fit / fit.max(), color=st.INK, lw=0.8, label="solver fit (blind)")
    peak = E[np.argmax(measured)]
    ax.set_xlim(peak - 0.12, peak + 0.12); ax.set_ylim(0, 1.15); ax.set_yticks([])
    ax.set_xlabel(st.LABELS["E"]); ax.set_title(sample, fontsize=7, loc="left")
    ax.legend(loc="upper left", fontsize=5.5)

    c = result.clusters[0]
    in_top = result.samples.labels == c.label                           # samples of the most probable solution
    edges = np.exp(np.mean(np.log(result.samples.means[in_top, 0] * UC_NM), axis=1))  # geometric mean edge per sample
    sizes.append((mean_nm, std_nm, *np.percentile(edges, [16, 50, 84])))
    ax.text(0.97, 0.97, f"{c.probability:.2f} {c.label}\nW1 {result.best_w1 * 1e3:.1f} meV", transform=ax.transAxes,
            ha="right", va="top", fontsize=5.5)

ax = axes.flat[-1]
s = np.array(sizes)
ax.errorbar(s[:, 0], s[:, 3], xerr=s[:, 1], yerr=[s[:, 3] - s[:, 2], s[:, 4] - s[:, 3]], fmt="o", ms=4,
            color=st.TEAL, mec="white", mew=0.6, elinewidth=0.8, capsize=0)
ax.plot([4, 20], [4, 20], color=st.GREY, lw=0.5, ls=(0, (4, 3)))
ax.set_xlim(4, 20); ax.set_ylim(4, 20)
ax.set_xlabel("TEM edge (nm)"); ax.set_ylabel("solver edge, geometric mean (nm)")
ax.set_title("size: solver (top cluster) vs TEM", fontsize=7, loc="left")

Path("out").mkdir(exist_ok=True)
fig.savefig("out/real_cubes.png")
print("saved out/real_cubes.png")
for row in s:
    print(f"TEM {row[0]:5.1f} ± {row[1]:.1f} nm   solver {row[3]:5.1f} nm (16-84 %: {row[2]:.1f}-{row[4]:.1f})")

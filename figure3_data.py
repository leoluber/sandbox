"""Compute everything Figure 3 shows and save it to out/fig3_data.npz (plotting lives in the
plotting sandbox: morphplot/inverse.py and fig3.py there).

Cases
  real   real cube sample NHB9: measured PL fitted with the thermal kernel (blind, n = 1);
         also stored: its MultiGaLa Gaussian component, TEM mean/std and a crop of a TEM image
  mix    the Figure 2 ensemble (cubes 8.9 nm + 3/4 ML NPLs, morphplot.model), p(E) as in
         Figure 2e, solved for n = 1..3
  sweep  single synthetic modes (cubes, own plates, a rod): truth vs solved
  ruler  size sweeps (cubes: geometric mean edge; 3 ML plates: effective lateral size): solved vs true
  cubes  all five real cube samples (measured PL + thermal kernel): solver vs TEM

Run:  python figure3_data.py      (~5 min)
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from plmorph.binning import Binning
from plmorph.energy_map import EnergyMap
from plmorph.examples import EXAMPLES, UC_NM
from plmorph.forward import forward
from plmorph.grid import EnergyGrid, Grid
from plmorph.lineshape import fit_tails
from plmorph.morphology import Morphology
from solver import solve
from solver.parameters import SHAPES, lz_projection, shape_class

sys.path.insert(0, os.environ.get("MORPHPLOT_DIR", str(Path(__file__).resolve().parents[1] / "plotting")))
from morphplot import model  # noqa: E402

GRID, EGRID = Grid(n_max=70), EnergyGrid()
BINNING = Binning(EnergyMap()(*GRID.mesh()), EGRID)
E = EGRID.centers
N_PARTICLES = 1000
HC = 1239.841984  # eV nm
out = {"E": E, "grid_uc": GRID.axis}


def load_pl(sample):
    """Measured PL on an energy axis (Jacobian lambda^2 / hc, as in leoluber/gala), ascending."""
    d = np.loadtxt(f"data/pl/{sample}.txt", delimiter=",")
    wl, intensity = d[:, 0], d[:, 2]
    return (HC / wl)[::-1], (intensity * wl ** 2 / HC)[::-1]


def w1(energies, target, p_model):
    """Wasserstein-1 distance (eV) between a target on its own energy axis and a model on E."""
    F_t = np.cumsum(np.interp(E, energies, target, left=0, right=0))
    return float(np.abs(F_t / F_t[-1] - np.cumsum(p_model) / p_model.sum()).sum() * EGRID.de)


def store(prefix, result, energies, target, kernel=None):
    """Save one SolverResult under prefix_*: posterior, explored points (L, z), clusters, best fit.
    With a kernel the target is the PL and W1 is computed on the PL."""
    s, x = result.samples, result.explored
    L, z = lz_projection(x.means.reshape(-1, 3) * UC_NM)
    keep = np.random.default_rng(0).permutation(len(L))[:30000]        # enough points for the map
    out[f"{prefix}_explored_L"], out[f"{prefix}_explored_z"] = L[keep], z[keep]
    out[f"{prefix}_explored_w1"] = np.repeat(x.w1, result.n_modes)[keep]
    out[f"{prefix}_means"], out[f"{prefix}_sigmas"] = s.means * UC_NM, s.sigmas * UC_NM   # (S, n, 3) nm
    out[f"{prefix}_weights"], out[f"{prefix}_w1"], out[f"{prefix}_labels"] = s.weights, s.w1, s.labels
    out[f"{prefix}_cluster_labels"] = np.array([c.label for c in result.clusters])
    out[f"{prefix}_cluster_probs"] = np.array([c.probability for c in result.clusters])
    best = result.best
    fit = forward(best, GRID, EGRID, BINNING)
    out[f"{prefix}_best_means"], out[f"{prefix}_best_sigmas"] = best.means * UC_NM, best.sigmas * UC_NM
    out[f"{prefix}_best_weights"], out[f"{prefix}_best_w1"] = best.weights, result.best_w1
    out[f"{prefix}_fit_p"], out[f"{prefix}_fit_components"] = fit.p, fit.components
    out[f"{prefix}_log_evidence"] = result.log_evidence
    # representative solution of the most probable cluster: its median for one mode; for several
    # modes its best-fitting sample (medians of separate modes do not combine into a good fit).
    # The spread is shown by the map.
    if result.n_modes == 1:
        top = result.clusters[0].morphology
    else:
        in_top = np.flatnonzero(s.labels == result.clusters[0].label)
        i = in_top[np.argmin(s.w1[in_top])]
        top = Morphology(means=s.means[i], sigmas=s.sigmas[i], weights=s.weights[i])
    top_fit = forward(top, GRID, EGRID, BINNING, kernel)                 # its p(E): matches the 3D panel
    out[f"{prefix}_top_fit_components"] = top_fit.components
    out[f"{prefix}_top_fit_w1"] = w1(energies, target, top_fit.p if kernel is None else top_fit.pl)
    out[f"{prefix}_top_means"], out[f"{prefix}_top_sigmas"] = top.means * UC_NM, top.sigmas * UC_NM
    out[f"{prefix}_top_weights"] = top.weights
    # recovered distribution for the 3D panel, axes ordered as in (L, z): x, y = the two similar
    # edges, z = the odd edge (thin edge of a plate, long edge of a rod)
    P, shapes = [], []
    for k, w in enumerate(top.weights):
        d = np.sort(top.means[k])
        order = np.argsort(top.means[k])
        plate_like = d[1] / d[0] >= d[2] / d[1]
        order = order[[1, 2, 0]] if plate_like else order
        marg = top.marginals(k, GRID)
        P.append(w * np.einsum("i,j,l->ijl", *(marg[i] for i in order)))
        shapes.append(SHAPES[int(shape_class(d))])
    out[f"{prefix}_P"], out[f"{prefix}_shapes"] = np.array(P, dtype=np.float32), np.array(shapes)


# ---- real cube NHB9 (row 1) ------------------------------------------------------------------
tem = {r["sample_id"]: (float(r["mean(nm)"]), float(r["std(nm)"]))
       for r in csv.DictReader(open("data/confinement_data.csv"), delimiter=";")}
data = np.loadtxt("data/NHB9_results.csv", delimiter=",", skiprows=1)     # Gaussian component (shown only)
out["real_input_E"], out["real_input_p"], out["real_tem"] = data[:, 0], data[:, 1], np.array(tem["NHB9"])
pl_E, pl = load_pl("NHB9")
kernel, _ = fit_tails(pl_E, pl)
out["real_pl_E"], out["real_pl"] = pl_E, pl
out["real_kernel"] = np.array([kernel.sigma0, kernel.w_h, kernel.w_l])
real = solve(pl_E, pl, n_max=1, tau=0.010, n_particles=N_PARTICLES, kernel=kernel)[1]
store("real", real, pl_E, pl, kernel)
image = Image.open("data/tem/NH_6_501 nm_012.tif")                       # NHB9 (PL peak 501 nm)
out["real_tem_image"] = np.array(image.crop((380, 300, 980, 900)), dtype=np.uint8)     # 600 x 600 px, 260 nm
out["real_tem_nm_per_px"] = 1e7 / float(image.tag_v2[282])               # resolution in px/cm
top = Morphology(means=out["real_top_means"] / UC_NM, sigmas=out["real_top_sigmas"] / UC_NM)  # edges as TEM sees them
rng = np.random.default_rng(1)
edges = rng.normal(top.means[0], top.sigmas[0], size=(20000, 3)).ravel()
out["real_edge_samples"] = np.round(edges[edges > 0.5]) * UC_NM
print("real done")

# ---- Figure 2 ensemble (row 2) ---------------------------------------------------------------
pops = model.default_populations()
n_uc, P2 = model.lattice_mass(pops)
E2, p2, p2_pop = model.transition_energies(n_uc, P2)
out["mix_input_E"], out["mix_input_p"], out["mix_input_pop"] = E2, p2, p2_pop
out["mix_true_median_nm"] = np.array([p.median_nm for p in pops])
out["mix_true_sigma_log"] = np.array([p.sigma_log for p in pops])
out["mix_true_weights"] = np.array([p.weight for p in pops])
# truth in (L, z, sL, sz): cubes 8.85 nm; NPLs 14.16 nm, 60 % 3 ML / 40 % 4 ML (log mean and std)
z_log = 0.6 * np.log(3) + 0.4 * np.log(4)
out["mix_true_lz"] = np.array([[8.85, 8.85, 0.10, 0.10],
                               [14.16, np.exp(z_log) * UC_NM, 0.10, np.sqrt(0.24) * np.log(4 / 3)]])
results = solve(E2, p2, n_max=3, tau=0.005, n_particles=N_PARTICLES)
for n, r in results.items():
    store(f"mix{n}", r, E2, p2)
    print(f"mix n={n}: best W1 {r.best_w1 * 1e3:.1f} meV, log Z {r.log_evidence:.1f},",
          ", ".join(f"{c.label} {c.probability:.2f}" for c in r.clusters[:3]))

# ---- single-mode sweep: truth vs solved (population map) -------------------------------------
sweep = {"cube 6 nm": EXAMPLES["QD 6 nm"][0], "cube 10 nm": EXAMPLES["cube 10 nm"][0],
         "NPL 3 ML, 8 nm": EXAMPLES["jp201_72h"][0], "NPL 3 ML, 16 nm": EXAMPLES["PL02P"][0],
         "NPL 4 ML, 6 nm": EXAMPLES["synth nina"][0], "NPL 4 ML, 18 nm": EXAMPLES["LL28"][0],
         "rod 2.4 x 24 nm": Morphology(means=[[4, 4, 40]], sigmas=[[0.6, 0.6, 4]])}


def lz_summary(means_nm, sigmas_nm):
    """(L, z, sL, sz) of one mode: L, z from lz_projection, relative sigmas carried along."""
    order = np.argsort(means_nm)
    d, r = means_nm[order], (sigmas_nm / means_nm)[order]
    L, z = lz_projection(d[None])
    plate_like = d[1] / d[0] >= d[2] / d[1]
    sL = np.sqrt(r[1] * r[2]) if plate_like else np.sqrt(r[0] * r[1])
    sz = r[0] if plate_like else r[2]
    return [float(L[0]), float(z[0]), float(sL), float(sz)]


true_rows, rec_rows = [], []
for name, m in sweep.items():
    r = solve(E, forward(m, GRID, EGRID, BINNING).p, n_max=1, tau=0.002, n_particles=N_PARTICLES)[1]
    top = r.clusters[0].morphology
    true_rows.append(lz_summary(m.means[0] * UC_NM, m.sigmas[0] * UC_NM))
    rec_rows.append(lz_summary(top.means[0] * UC_NM, top.sigmas[0] * UC_NM))
    print(f"sweep {name}: {r.clusters[0].label} {r.clusters[0].probability:.2f}")
out["sweep_names"] = np.array([n.strip() for n in sweep])
top2 = Morphology(means=out["mix2_top_means"] / UC_NM, sigmas=out["mix2_top_sigmas"] / UC_NM,
                  weights=out["mix2_top_weights"])  # Figure 2 ensemble, n = 2, representative solution
order = np.argsort(EnergyMap()(*top2.means.T))       # low energy first: cubes, then the NPL mode (as mix_true_lz)
out["mix_rec_lz"] = np.array([lz_summary(top2.means[k] * UC_NM, top2.sigmas[k] * UC_NM) for k in order])
out["sweep_true"], out["sweep_rec"] = np.array(true_rows), np.array(rec_rows)

# ---- ruler range: solved vs true size --------------------------------------------------------
for kind, sizes in (("cube", [4, 5, 6, 8, 10, 12, 15, 20]), ("plate", [4, 5, 6, 8, 10, 12, 15, 20])):
    rows = []
    for size in sizes:
        uc = size / UC_NM
        m = (Morphology(means=[[uc] * 3], sigmas=[[0.1 * uc] * 3]) if kind == "cube" else
             Morphology(means=[[uc, uc, 3]], sigmas=[[0.13 * uc, 0.13 * uc, 0.1]]))
        r = solve(E, forward(m, GRID, EGRID, BINNING).p, n_max=1, tau=0.010, n_particles=N_PARTICLES)[1]
        top = r.samples.labels == r.clusters[0].label                     # samples of the top solution
        d = np.sort(r.samples.means[top, 0], axis=1) * UC_NM
        # cubes: geometric mean edge; plates: the lateral size PL actually measures,
        # L_eff = sqrt(2 / (1/a^2 + 1/b^2)) (the energy depends on a, b only through 1/a^2 + 1/b^2)
        est = np.exp(np.log(d).mean(1)) if kind == "cube" else np.sqrt(2 / (1 / d[:, 1] ** 2 + 1 / d[:, 2] ** 2))
        rows.append([size, *np.percentile(est, [16, 50, 84])])
    out[f"ruler_{kind}"] = np.array(rows)
    print(f"ruler {kind} done")

# ---- five real cubes: solver vs TEM ----------------------------------------------------------
rows = []
for sample, (mean_nm, std_nm) in sorted(tem.items(), key=lambda s: s[1][0]):
    pl_E, pl = load_pl(sample)
    r = solve(pl_E, pl, n_max=1, tau=0.010, n_particles=N_PARTICLES, kernel=fit_tails(pl_E, pl)[0])[1]
    c = r.clusters[0]
    edges = np.exp(np.log(r.samples.means[r.samples.labels == c.label, 0] * UC_NM).mean(1))
    rows.append([mean_nm, std_nm, *np.percentile(edges, [16, 50, 84])])
out["cubes_tem_vs_solver"] = np.array(rows)
print("cubes done")

Path("out").mkdir(exist_ok=True)
np.savez_compressed("out/fig3_data.npz", **out)
print("saved out/fig3_data.npz")

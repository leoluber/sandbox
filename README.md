# PLmorph sandbox

"The exciton as a ruler": turn a morphology distribution into a transition-energy distribution
p(E), and later invert it. Synthetic data only. This file is the spec; it is changed only by Leo
or Claude.

## Pipeline

```
Morphology ──► P(x,y,z) ──► E(x,y,z) ──► Binning ──► p(E)
 step 1         density      step 2       step 3     forward()
```

| File | Contents | Does |
|---|---|---|
| `plmorph/grid.py` | `Grid`, `EnergyGrid` | edge lengths 2–50 uc per axis (default); energy bins 2.0–3.0 eV, 1 meV |
| `plmorph/morphology.py` | `Morphology` | K modes (means, sigmas, weights) → P on the grid |
| `plmorph/energy_map.py` | `EnergyMap` | E(x, y, z) in eV, E_map v1 |
| `plmorph/binning.py` | `Binning` | grid weights → energy bins (linear interpolation between two bins) |
| `plmorph/forward.py` | `forward()` | morphology → p(E), plus one component per mode; with a kernel also PL(E) |
| `plmorph/lineshape.py` | `ThermalKernel`, `fit_tails` | thermal kernel = GaLa with σ = σ₀ and fitted tails (leoluber/gala); PL = p(E) ⊗ kernel |
| `plmorph/examples.py` | `EXAMPLES` | 18 single modes from reported CsPbBr₃ sizes |
| `proof_of_concept.py` | script | examples → p(E), PL, peak/FWHM, local identifiability → `out/proof_of_concept.png` |

```python
grid, egrid = Grid(), EnergyGrid()
binning = Binning(EnergyMap()(*grid.mesh()), egrid)   # built once
res = forward(EXAMPLES["cube 10 nm"], grid, egrid, binning)   # res.p, res.components
```

## Solver (`solver/`)

One entry point: transition-energy distribution in, morphologies with uncertainties out.

```python
from solver import solve
results = solve(energies, p, n_max=2)          # {n: SolverResult}
results[1].morphology, results[1].uncertainty  # median Morphology of the most probable solution, 16-84 % ranges
results[2].clusters                            # all solutions for n = 2 (label, probability, Morphology)
```

| File | Does |
|---|---|
| `solver/interface.py` | `solve()`: runs the sampler for n = 1 .. n_max, builds the results |
| `solver/parameters.py` | per mode 6 numbers: log of the sorted edges d1 ≤ d2 ≤ d3, sigma / mean per edge |
| `solver/prior.py` | `Prior`: a box in those numbers (edges 2–60 uc, sigma/mean 0.01–0.35) |
| `solver/score.py` | `Score`: Wasserstein-1 between target and model p(E); mode weights by non-negative least squares |
| `solver/sampler.py` | `smc()`: sequential Monte Carlo with tempering, log L = −W1 / tau |
| `solver/result.py` | `SolverResult`, `Cluster`, `Uncertainty`, `Samples`; shape labels (plate / rod / cube) |
| `solver_demo.py` | synthetic cases → `out/solver_cases.png`, `out/solver_population.png` (uses morphplot from the plotting sandbox) |

## Model and decisions

- **Units:** edge lengths in unit cells (1 uc = 1 ML = 0.59 nm, CsPbBr₃; nm only inside the
  energy map), energies in eV.
- **Morphology:** the one object the solver works on. A weighted sum of K modes; each mode is a
  discrete normal with diagonal covariance (means and sigmas in uc), evaluated at the lattice points
  and renormalized. No kinds: a plate is a mode with small σ on one axis (σ = 0.1 → single ML),
  a mean between two ML with σ ≈ 0.4 spreads one mode over both. Decisions: `solver.md` (project).
- **E_map v1:** sorted edges d₁ ≤ d₂ ≤ d₃ in nm, ΔE = A/(d₁+d₀)^p + b(1/d₂² + 1/d₃²);
  A = 1.329, d₀ = 0.955 nm, p = 1.457, b = 0.5 eV·nm², E0 = 2.375 eV (fixed).
  Plates 705 / 440 / 308 / 232 meV for 1–4 ML (data 672 / 488 / 306 / 223); largest miss 2 ML −10 %.
  Emission mapping, Stokes shift included.
- **Forward:** p = Σ_k weight_k · Binning(mode_k), normalized to Σ p·dE = 1. Grid points whose energy
  falls outside the window are dropped (`Binning.outside`).
- **Lineshape:** PL = p(E) ⊗ K, K = Gaussian(σ₀ = 14.7 meV) ⊗ asymmetric Laplace(w_l, w_h); tails from an initial single-GaLa fit of the measured PL. The solver can fit the PL directly (`solve(..., kernel=K)`), so p(E) is not forced to be Gaussian.
- **Not in yet:** brightness B (= 1), TEM forward operator.
- Absorption is not an observable.

## Running

```powershell
conda run -p "C:\Users\leolu\miniconda3\envs\research" python -m pytest
```

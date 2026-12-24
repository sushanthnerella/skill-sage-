# Dataset access log

Record of which public PDE benchmark datasets were reachable from this build
environment, what was actually downloaded, and why the project does not depend
on any of them.

**Tested:** 2026-12-24, from a cloud container with a restricted network
allowlist.

---

## Summary

**No external dataset was needed, and none was used.** All training and
evaluation data is generated locally by `src/tripwire/solver.py`. The host
reachability test below is recorded so that anyone extending this work knows
what to expect, and so the choice to self-generate is documented as deliberate
rather than as a workaround for a blocked download.

Self-generation is the right call here on the merits, not just for convenience:

- **Exact ground truth.** The reference solution is the solver's own output, so
  there is no interpolation or format-conversion error between "truth" and what
  the surrogate is scored against.
- **Controlled distribution shift.** The benchmark needs regimes that differ in
  one specified way (viscosity only; forcing only). Public datasets do not
  offer matched pairs like that — their regimes differ in many variables at
  once, which would confound the detector comparison.
- **Size.** The full six-split dataset is 313 MB and regenerates in 5.1
  minutes on 4 CPU cores. PDEBench's 2D files are 6–100 GB; The Well is 15 TB.
  Neither fits this build.
- **Reproducibility.** Every trajectory's seed is derived from
  `(split_name, index)`, so the dataset is reproducible bit-for-bit from a
  clean checkout with no download step at all.

---

## Host reachability from this environment

| Host | Status | Serves |
|---|---|---|
| `raw.githubusercontent.com` | **200 OK** | reference solver source, repo READMEs |
| `github.com` | **200 OK** | all benchmark code repositories |
| `darus.uni-stuttgart.de` | **200 OK** | PDEBench data (DaRUS dataverse) |
| `huggingface.co` | **200 OK** | The Well mirrors, dataset metadata API |
| `zenodo.org` | **403 blocked by proxy** | some PDEArena / misc. releases |

Only `zenodo.org` was refused, by this session's network policy rather than by
the site. No host allowance was requested, because nothing in this project
depends on it — the project generates its own data by design. Anyone who does
need it can add the host in their environment's network settings.

---

## The datasets, with links

Recorded so the project's relationship to the standard benchmarks is explicit.

### Original FNO Navier-Stokes data
- **Code:** https://github.com/neuraloperator/neuraloperator
- **Reference solver (still available):** https://github.com/neuraloperator/physics_informed — `solver/random_fields.py`, `solver/legacy_solver.py`
- **Contents:** vorticity trajectories, periodic unit square, 64×64 downsampled from 256×256, ν ∈ {1e-3, 1e-4, 1e-5}.
- **Relationship to this project:** we **reimplement this generator** rather than download its output. Same Crank-Nicolson pseudo-spectral scheme, same 2/3 dealiasing, same GRF initial conditions (α = 2.5, τ = 7), same forcing `0.1(sin(2π(x+y)) + cos(2π(x+y)))`. Our trajectories are therefore directly comparable to the FNO literature. See `solver.py` and `02-physics-primer.md`.
- **One deliberate difference:** we record every 0.1 time units rather than every 1.0. A finer recorded step makes the one-step learning problem easier and the rollout longer in step count, which gives the detectors more resolution to be scored at.

### PDEBench
- **Paper:** arXiv:2210.07182 (NeurIPS 2022 Datasets & Benchmarks)
- **Code:** https://github.com/pdebench/PDEBench
- **Data:** DOI `10.18419/darus-2986` at https://darus.uni-stuttgart.de/dataverse/sciml_benchmark — **reachable from here**
- **Size:** 1D files 4–20 GB, 2D 6–100 GB, 3D 60–80 GB (HDF5).
- **Why not used:** its 2D incompressible Navier-Stokes set uses **Dirichlet** boundary conditions at 256×256, not the periodic vorticity formulation the neural-operator rollout literature is built on. Downloading tens of GB to then not match the standard setup is the wrong trade.

### PDEArena
- **Paper:** arXiv:2209.15616
- **Code + data generation:** https://github.com/microsoft/pdearena, docs at https://pdearena.github.io
- **Why not used:** its Navier-Stokes data is in **velocity** form with buoyancy, closed domain, Dirichlet BCs, 128×128. A different problem from periodic vorticity-form turbulence. Useful as an architecture-comparison reference only.

### The Well
- **Paper:** arXiv:2412.00568 (NeurIPS 2024 D&B)
- **Code:** https://github.com/PolymathicAI/the_well (`pip install the_well`)
- **Data:** Flatiron Institute + HuggingFace mirrors — **metadata API reachable from here**
- **Size:** **15 TB** across 16 datasets; individual sets 6.9 GB – 5.1 TB.
- **Why not used:** orders of magnitude beyond this build's disk and compute. Relevant as the reference for what the field now considers a serious benchmark.

### APEBench
- **Paper:** arXiv:2411.00180 (NeurIPS 2024 D&B)
- **Code:** https://github.com/tum-pbs/apebench (`pip install apebench`, MIT) — **reachable from here**
- **Notable:** like this project, APEBench has **no dataset download at all** — it regenerates data procedurally and deterministically from a JAX ETDRK pseudo-spectral solver, in seconds. Its solver is differentiable.
- **Most relevant upstream work.** The natural next step for extending TRIPWIRE beyond one PDE is to run the same detector-evaluation harness over APEBench's 46 dynamics rather than to write new solvers. Noted as future work in the PRD.

---

## Reproducing this project's data

No download required:

```bash
cd tripwire
PYTHONPATH=src python3 -m tripwire.datagen --out data
```

Produces six splits, 313 MB total, in ~5 minutes on 4 cores.

| Split | Regime | Trajectories | Shape | ν | Mean enstrophy |
|---|---|---|---|---|---|
| `train` | R1 | 32 | (32, 201, 64, 64) | 1e-3 | 0.345 |
| `val` | R1 | 8 | (8, 201, 64, 64) | 1e-3 | 0.341 |
| `calib` | R1 | 16 | (16, 201, 64, 64) | 1e-3 | 0.342 |
| `test_R1` | R1 | 16 | (16, 201, 64, 64) | 1e-3 | 0.336 |
| `test_R2` | R2 | 16 | (16, 201, 64, 64) | 3e-4 | 0.678 |
| `test_R3` | R3 | 16 | (16, 201, 64, 64) | 1e-3 | 0.955 |

Maximum CFL across all runs: 0.029 (limit ~1), so every trajectory is
comfortably within the solver's stability region.

The `.npz` files are **not committed** — they are reproducible from seed and
would add 313 MB to the repository. `.gitignore` excludes them.

# TRIPWIRE

**How early can we tell a neural PDE surrogate is about to fail?**

A benchmark that treats failure-onset detection for neural PDE surrogate
rollouts as a **detection problem** — comparing published trigger signals on
identical rollouts, calibrated to identical false-alarm budgets, and reporting
the metric those signals' own claims require: **lead time at a fixed
false-alarm rate**.

> **Status: working research prototype.** One PDE, one surrogate architecture,
> small samples. Results below are real and reproducible, but this is not a
> publication artifact. Limitations are documented in
> [`docs/05-results.md`](docs/05-results.md#6-limitations--several-of-these-matter),
> and several of them matter.

---

## The gap this fills

Neural surrogates are trained to take one timestep, then run autoregressively
for thousands. Errors compound and the rollout eventually fails. A growing
family of hybrid methods detects that onset and hands control back to a
classical solver — and each proposes a different **trigger signal**, each
claiming to "detect error growth early."

At least eight mutually incompatible triggers are in print. **Nobody has
compared them.** And the field makes early-warning claims without
early-warning metrics: lead time at a fixed false-alarm rate appears nowhere in
this literature, while being standard practice in plasma disruption prediction,
robot-policy failure monitoring, and change-point detection.

This project imports that standard and reports what it reveals.

*(This is the project's second design. The first — a hybrid solver with a
triggered handoff — was killed by a literature check that found it already
published, twice. The full record is in
[`docs/00-pivot-decision.md`](docs/00-pivot-decision.md).)*

---

## Headline finding

**AUROC does not rank detectors by how much warning they give — and on one
regime it ranks them almost exactly backwards.**

On the forcing-shift regime, `mahalanobis` has the **highest AUROC of any
detector (0.860)** and warns of **zero failures in time**. `residual_ema` has
the **worst AUROC among non-trivial triggers (0.531)** and warns of **every
failure, with a median 132 steps of lead**.

The reason is structural: AUROC asks whether a signal separates pre-failure
steps from healthy ones. A signal that rises sharply but *late* separates the
classes beautifully while providing no actionable warning.

**And no trigger wins everywhere** — the ranking reverses between regimes and
between failure definitions. Published claims that a particular trigger detects
failure early are, on this evidence, not portable.

**But lead time alone is also gameable**: `resolution_consistency` tops the
lead-time table at 151 steps while warning only 25% of failures, because it
alarms almost immediately. Neither metric is sufficient alone — which is itself
the argument for the benchmark.

![cost vs lead](figures/fig5_cost_vs_lead.png)

---

## Results at a glance

Viscosity-shift regime, correlation onset, false-alarm target 0.1:

| Trigger | Median useful lead | Failures warned | AUROC | Cost (ms/step) |
|---|---|---|---|---|
| `resolution_consistency` | 151 | 25% | 0.502 | 11.6 |
| `ensemble_spread` | 147 | **94%** | 0.761 | 18.9 |
| `residual_ema` | 31 | **94%** | **0.928** | **0.48** |
| `mahalanobis` | 21 | 6% | 0.886 | 0.24 |
| `spectral_tail` | 19 | 6% | 0.879 | 0.24 |
| `state_norm` *(trivial baseline)* | — | 0% | 0.628 | 0.007 |
| `enstrophy_drift` | — | 0% | 0.608 | 0.009 |

The trivial baseline genuinely fails everywhere, so the sophisticated triggers
are earning something. Full tables, the regime reversal, and limitations:
[`docs/05-results.md`](docs/05-results.md).

---

## Setup

**PDE.** 2D incompressible Navier-Stokes, vorticity form, periodic unit square,
64×64. Solved pseudo-spectrally with 2/3 dealiasing, Crank-Nicolson on the
viscous term. Scheme and parameters follow Li et al. (ICLR 2021,
arXiv:2010.08895), so trajectories are comparable to the neural-operator
literature.

**No dataset download.** Ground truth is generated locally — exact, unlimited,
reproducible from seed, and it lets the distribution shifts differ in exactly
one controlled variable. See
[`docs/03-dataset-access-log.md`](docs/03-dataset-access-log.md).

**Surrogate.** Compact FNO, 926k parameters, single-step Markov formulation.
One-step relative L2 **0.00066** against an identity baseline of **0.00983**
(15× better than copying the input), and **6.0 ms/step** against the solver's
**35.9 ms** (6× speedup).

**Regimes.** `R1` in-distribution (never fails → the null set), `R2` viscosity
shift ν 1e-3 → 3e-4, `R3` forcing shift. R2 and R3 fail on 16/16 trajectories,
mid-rollout.

**Failure definitions.** Both are computed, because the literature uses both and
they disagree by up to 2.3×: relative L2 above tolerance, and vorticity
correlation below 0.8 (the field convention for 2D turbulence). A crossing must
be *permanent* to count, so transient excursions are not labelled as failure.

---

## Reproducing

Needs numpy, scipy, matplotlib, torch. CPU only; the full pipeline is about an
hour on 4 cores.

```bash
cd tripwire && pip install -r requirements.txt
```

```bash
PYTHONPATH=src python3 tests/test_solver.py
```

```bash
PYTHONPATH=src python3 tests/test_metrics.py
```

```bash
PYTHONPATH=src python3 -m tripwire.datagen --out data
```

```bash
PYTHONPATH=src python3 -m tripwire.train --data data --out checkpoints --epochs 8 --ensemble 3 --target-val-error 0.0006
```

```bash
PYTHONPATH=src python3 experiments/run_benchmark.py --out results/benchmark.json
```

```bash
PYTHONPATH=src python3 experiments/make_figures.py --regime test_R2
```

Run the two test scripts first — they validate the solver's physics and the
detector-evaluation metrics, and everything downstream depends on both.

---

## Validation

The project is built on two things that must be correct, and both are tested
against known answers rather than against their own previous output.

**Solver — 9/9 physics checks.** Spectral differentiation exact to 1.8e-13;
recovered velocity divergence-free to 2.8e-14; inviscid enstrophy conserved to
0.002% over 1000 steps; viscous runs dissipate monotonically; forced runs reach
a statistical steady state.

**Detector evaluation — 26/26 checks.** A synthetic trigger planted to rise
exactly 20 steps before onset is measured at exactly 20 steps of lead. Pure
noise scores 0.570 AUROC (chance). Threshold calibration is monotone in the
false-alarm budget. AUROC handles ties correctly (constant scores → exactly
0.5), which matters because real triggers saturate.

---

## Layout

```
tripwire/
├── src/tripwire/
│   ├── solver.py      pseudo-spectral Navier-Stokes ground truth
│   ├── datagen.py     three regimes, six splits, seeded
│   ├── fno.py         compact 2D Fourier Neural Operator
│   ├── train.py       training + ensemble members
│   ├── rollout.py     autoregressive rollout, failure labels
│   ├── triggers.py    the seven detectors, one streaming interface
│   └── metrics.py     calibration, lead time, AUROC/AP
├── experiments/       benchmark runner, figures
├── tests/             physics validation, metric validation
└── docs/
    ├── 00-pivot-decision.md      what was killed and why
    ├── 01-PRD.md                 goals, non-goals, anti-goals
    ├── 02-physics-primer.md      the fluid dynamics, from scratch
    ├── 03-dataset-access-log.md  host reachability, why self-generated
    ├── 04-build-journal.md       every step, including dead ends
    └── 05-results.md             full results and limitations
```

Unrelated to the `FORGE-3D` forensic-reconstruction design on `main`; that
project is untouched.

---

## The honest next step

The first change any follow-up should make is **more null trajectories**. With
8 calibration trajectories the achievable false-alarm granularity is 1/8, so a
0.1 target cannot be hit exactly and measured rates ran 0.25–0.375. The
comparison is therefore only approximately at matched false-alarm rate. Null
trajectories cost 3 seconds each; this is the cheapest available improvement in
rigour and it should come before anything else.

After that: more seeds with confidence intervals, a second architecture to test
whether the ranking is a property of the detector or of the FNO, a second and
third PDE spanning diffusive → chaotic, and finally closing the loop by driving
a real hybrid solver with each trigger.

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

## Four findings

**1. Calibration protocol dominates reported detection rates.** Running with 16
null trajectories — more than most papers in this area appear to use — the two
best triggers looked like they caught **94%** of failures. With 160 nulls, so
that a 0.1 false-alarm budget is actually representable, the same triggers catch
**50–62%**. Nothing about the detectors changed; only the honesty of the
threshold. Detection rates in this literature are not interpretable without the
calibration protocol, and none of the surveyed papers report one.

**2. AUROC does not identify which detectors give usable warning.** On the
forcing-shift regime, four triggers score AUROC **0.71–0.76** — the kind of
number reported as evidence a signal works — while warning of **exactly zero
failures in time**. A signal that rises sharply but *late* separates the classes
beautifully and warns nobody.

**3. The two best triggers reverse between failure modes.** `residual_ema` goes
from **6% → 100%** useful detection between the viscosity and forcing shifts;
`ensemble_spread` goes from **62.5% → 0%**. There is a physical reading:
equation-residual signals catch systematic physics violation, ensemble signals
catch unfamiliar inputs. Each is blind to the other's failure mode, so published
"detects error growth early" claims are not portable.

**4. Lead time is gameable too.** `resolution_consistency` posts the longest
lead of any trigger (147 steps) while warning 6% of failures, because it alarms
almost immediately — chance-level AUROC exposes it. **Neither metric suffices
alone**, which is itself the argument for the benchmark.

![cost vs lead](figures/fig5_cost_vs_lead.png)

---

## Results at a glance

Correlation onset, false-alarm budget 0.1. Note how the ordering flips:

| Trigger | R2 viscosity shift | R3 forcing shift | AUROC (R3) | Cost (ms/step) |
|---|---|---|---|---|
| `residual_ema` | 50% warned, 16 steps | **100% warned, 132 steps** | 0.906 | **0.47** |
| `ensemble_spread` | **62.5% warned, 145 steps** | 25% warned, 10 steps | 0.850 | 19.1 |
| `mahalanobis` | 6% | 0% | 0.725 | 0.23 |
| `spectral_tail` | 6% | 0% | 0.712 | 0.22 |
| `resolution_consistency` | 6% | 0% | 0.263 | 11.5 |
| `enstrophy_drift` *(baseline)* | 0% | 0% | 0.764 | 0.010 |
| `state_norm` *(baseline)* | 0% | 0% | 0.748 | 0.007 |

The trivial baselines fail everywhere despite AUROC up to 0.76, so the
sophisticated triggers earn something real — and AUROC alone would not have told
you which. Cost-adjusted, `residual_ema` is the recommendation: 8% of a
surrogate step, against `ensemble_spread` at 3.2× a surrogate step.

Full tables and limitations: [`docs/05-results.md`](docs/05-results.md).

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

The most interesting claim — that the two best triggers reverse between failure
modes — currently rests on **16 trajectories per regime**. The margin is far
larger than the 6.25% granularity that implies, but no confidence intervals were
computed. More seeds, with intervals on that reversal, should come before
anything else.

After that: a second architecture (U-Net or Dilated ResNet) to test whether the
ranking is a property of the detector or of the FNO; a third failure mode to
test whether the residual-versus-ensemble split generalises as the physical
reading predicts; a second and third PDE spanning diffusive → chaotic; and
finally closing the loop by driving a real hybrid solver with each trigger and
measuring whether better detection actually produces a better accuracy versus
wall-clock frontier. Published negative results suggest that answer is not
obvious.

A residual calibration overshoot also remains (empirical 0.225 against a 0.1
target for the costliest triggers): the 2-step persistence alarm rule and the
calibration statistic are not exactly dual under a bounded sample.

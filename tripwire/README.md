# TRIPWIRE

**How early can we tell a neural PDE surrogate is about to fail?**

A benchmark that treats failure-onset detection for neural PDE surrogate
rollouts as a **detection problem** — comparing published trigger signals on
identical rollouts, calibrated to identical false-alarm budgets, and reporting
the metric those signals' own claims require: **lead time at a fixed
false-alarm rate**.

> **⚠ Three headline claims below were overturned by a 2026-12-25 audit.**
> Read [`docs/09-next-steps.md`](docs/09-next-steps.md) first.
>
> **Status: working research prototype.** The FNO arm is complete and its
> findings are solid. A three-architecture extension (FNO / U-Net / BLNO) is
> built but only partly run — see
> [`docs/08-handoff.md`](docs/08-handoff.md) for exactly what is finished,
> what stopped where, and how to resume. Results below are real and
> reproducible, but this is not a publication artifact; limitations are in
> [`docs/05-results.md`](docs/05-results.md#8-limitations).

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
null trajectories — the two
best triggers looked like they caught **94%** of failures. With 160 nulls, so
that a 0.1 false-alarm budget is actually representable, the same triggers catch
**60–69%**. Nothing about the detectors changed; only the honesty of the
threshold. Detection rates in this literature are not interpretable without the
calibration protocol. (How widely such protocols are reported was not
verified against full texts, only search summaries.)

**2. AUROC does not identify which detectors give usable warning.** On the
forcing-shift regime, four triggers score AUROC **0.71–0.76** — the kind of
number reported as evidence a signal works — while warning of **exactly zero
failures in time**. A signal that rises sharply but *late* separates the classes
beautifully and warns nobody.

**3. The two best triggers reverse between failure modes — tested, not
eyeballed.** The claim is an interaction, so it is tested as one, with a
bootstrap that resamples both the test trajectories and the null calibration
set. Under the L2 failure rule it is an unambiguous sign flip with both arms
individually significant:

```
d1       = D(residual_ema) − D(ensemble_spread)  on R2 = −0.583 [−0.812, −0.021]
d2       = D(residual_ema) − D(ensemble_spread)  on R3 = +1.000 [+1.000, +1.000]
reversal = d1 − d2                                     = −1.583 [−1.812, −1.021]   p = 0.0
```

Under the correlation rule the interaction still holds (p = 0.0) even though
the R2 arm alone does **not** (−0.083 [−0.354, +0.458]) — a textbook case of
why comparing two intervals by eye is not a substitute for testing the
interaction. There is a physical reading: equation-residual signals catch
systematic physics violation, ensemble signals catch unfamiliar inputs. Each is
blind to the other's failure mode, so published "detects error growth early"
claims are not portable.

**And the intervals changed the reading, not just its precision.**
`ensemble_spread` on R2 is 0.688 **[0.104, 0.938]** — an interval spanning
almost the whole range, because its threshold is unstable under resampling. A
point estimate alone would have hidden that entirely.

**4. Lead time is gameable too.** `resolution_consistency` posts the longest
lead of any trigger (154 steps) while warning 12.5% of failures, because it
alarms almost immediately — near-chance AUROC exposes it. **No single number
suffices**, which is itself the argument for the benchmark.

![cost vs lead](figures/fig5_cost_vs_lead.png)

---

## Results at a glance

Correlation onset, false-alarm budget 0.1, 48 trajectories per regime.
Intervals are 95% percentile bootstrap over 4000 replicates:

| Trigger | R2 viscosity shift | R3 forcing shift | AUROC (R3) | ms/step |
|---|---|---|---|---|
| `residual_ema` | 0.604 [0.333, 0.812] | **1.000 [1.000, 1.000]** | 0.767 | **0.47** |
| `ensemble_spread` | **0.688 [0.104, 0.938]** | 0.125 [0.000, 0.229] | 0.838 | 19.1 |
| `resolution_consistency` | 0.125 [0.021, 0.250] | 0.000 [0.000, 0.000] | 0.297 | 11.5 |
| `mahalanobis` | 0.062 [0.000, 0.146] | 0.000 [0.000, 0.000] | 0.760 | 0.23 |
| `spectral_tail` | 0.042 [0.000, 0.104] | 0.000 [0.000, 0.000] | 0.752 | 0.22 |
| `enstrophy_drift` *(baseline)* | 0.000 [0.000, 0.000] | 0.062 [0.000, 0.125] | 0.788 | 0.010 |
| `state_norm` *(baseline)* | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.774 | 0.007 |

Values are the share of failures warned *before* onset. The trivial baselines
warn nothing anywhere despite AUROC up to 0.79, so the sophisticated triggers
earn something real — and AUROC alone would not have told you which.
Detector costs relative to each other are sound (`residual_ema` 0.47 ms,
`ensemble_spread` 19.1 ms); the surrogate-step denominator they were expressed
against is withdrawn — see corrections.

![reversal test](figures/fig7_reversal.png)

Full tables, both onset rules, and limitations:
[`docs/05-results.md`](docs/05-results.md).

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
**35.9 ms** — but that solver timing was taken 30× below its stability limit
and is **withdrawn**: re-tuned, the solver is ~10× cheaper and ~10× more
accurate than the surrogate. See [`docs/09-next-steps.md`](docs/09-next-steps.md).

**Regimes.** `R1` in-distribution (never fails → the null set), `R2` viscosity
shift ν 1e-3 → 3e-4, `R3` forcing shift. 48 trajectories per test regime and
160 nulls; R2 and R3 fail on 48/48, mid-rollout, while R1 fails on 0/48.

**Failure definitions.** Both are computed, because the literature uses both and
they disagree by up to 2.2×: relative L2 above tolerance, and vorticity
correlation below 0.8 (the field convention for 2D turbulence). A crossing must
be *permanent* to count, so transient excursions are not labelled as failure.

---

## Reproducing

Needs numpy, scipy, matplotlib, torch. CPU only; the full pipeline is about an
hour on 4 cores.

```bash
cd tripwire && pip install -r requirements.txt
```

Everything at once — about 1h45m on 4 cores, resuming any stage whose output
already exists:

```bash
./run_all.sh
```

Or stage by stage:

```bash
PYTHONPATH=src python3 tests/test_solver.py
```

```bash
PYTHONPATH=src python3 tests/test_metrics.py
```

```bash
PYTHONPATH=src python3 tests/test_bootstrap.py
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
PYTHONPATH=src python3 experiments/bootstrap_analysis.py --onset corr --far 0.1
```

```bash
PYTHONPATH=src python3 experiments/make_figures.py --regime test_R2 --far 0.1
```

The benchmark saves raw per-trajectory scores to `results/rollouts.npz`, so
`bootstrap_analysis.py` re-runs in seconds under a different budget
(`--far`), failure rule (`--onset l2`) or trigger pair (`--pair`) without
touching the surrogate.

Run the three test scripts first — they validate the solver's physics and the
detector-evaluation metrics, and everything downstream depends on both.

---

## Validation

The project is built on two things that must be correct, and both are tested
against known answers rather than against their own previous output.

**Solver — 9/9 physics checks.** Spectral differentiation exact to 1.8e-13;
recovered velocity divergence-free to 2.8e-14; inviscid enstrophy conserved to
0.002% over 1000 steps; viscous runs dissipate monotonically; forced runs reach
a statistical steady state.

**Bootstrap — 12/12 checks.** The fast path, which reduces each trajectory to
sufficient statistics so a replicate is pure array arithmetic, reproduces the
slow reference in `metrics.py` **exactly** (0.00e+00 difference in both
detection rate and median lead, across four false-alarm budgets). A planted
reversal is detected (p = 0.0); and — the test that matters most — the reversal
test does **not** fire on data constructed to contain no reversal (p = 0.883),
with a measured false-positive rate of 2.5% against a nominal 5%.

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
│   ├── metrics.py     calibration, lead time, AUROC/AP
│   ├── bootstrap.py   confidence intervals, reversal interaction test
│   └── architectures.py  U-Net and BLNO, plus the model factory
├── run_all.sh         reproduce everything end to end
├── experiments/       benchmark runner, bootstrap analysis, figures
├── tests/             physics, metric and bootstrap validation
└── docs/
    ├── 00-pivot-decision.md      what was killed and why
    ├── 01-PRD.md                 goals, non-goals, anti-goals
    ├── 02-physics-primer.md      the fluid dynamics, from scratch
    ├── 03-dataset-access-log.md  host reachability, why self-generated
    ├── 04-build-journal.md       every step, including dead ends
    ├── 05-results.md             full results and limitations
    ├── 06-bibliography.md        sources, with verification level per citation
    ├── 07-architectures.md       FNO / U-Net / BLNO, and BLNO's novelty check
    └── 08-handoff.md             current state: what is done, what is not
```

Unrelated to the `FORGE-3D` forensic-reconstruction design on `main`; that
project is untouched.

---

## The honest next step

The reversal has now been tested rather than asserted, so the weakest remaining
link is **architecture**: everything here uses a single FNO, and the literature
repeatedly finds U-Nets outperform FNO on 2D long rollouts. A second
architecture would establish whether the trigger ranking is a property of the
detector or of this one surrogate. The physical reading in finding 3 predicts
it should persist; that is a hypothesis, untested.

After that: a third failure mode to test whether the residual-versus-ensemble
split generalises; fixing `ensemble_spread`'s unstable threshold with more and
data-resampled ensemble members; a second and third PDE spanning diffusive →
chaotic (APEBench is the natural vehicle, since like this project it generates
data procedurally); and finally closing the loop by driving a real hybrid solver
with each trigger and measuring whether better detection actually produces a
better accuracy versus wall-clock frontier. Published negative results suggest
that answer is not obvious.

A residual calibration overshoot also remains — empirical 0.225 against a 0.1
target for the costliest triggers — because the 2-step persistence alarm rule
and the calibration statistic are not exactly dual under a bounded sample.

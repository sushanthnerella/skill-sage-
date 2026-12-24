# Pivot decision: from method paper to detector benchmark

**Date:** 2026-12-24
**Status:** Decided. The original design is abandoned; the replacement is specified below.

This document records a research design that was killed by a literature check,
why it was killed, and what replaced it. It is kept in full rather than quietly
deleted, because the reasoning is the most useful artifact produced so far and
because anyone picking up this project will otherwise re-propose the dead idea.

---

## 1. What was originally proposed

A **hybrid PDE time-stepping scheme**:

1. A neural operator surrogate advances the solution cheaply.
2. An error/validity estimator predicts when the rollout is about to become
   unreliable.
3. When the estimator crosses a threshold, control hands back to a classical
   solver for a few steps to re-anchor the trajectory, then returns to neural
   stepping.

Headline claim: a wall-clock-vs-accuracy Pareto frontier where the hybrid
dominates both pure-neural and pure-classical, plus evidence that the estimator
fires *before* blowup rather than after.

## 2. Why it is dead

Two adversarial literature searches were run. The instruction to the search was
to *kill* the idea, not to confirm it. It succeeded.

### 2.1 The decisive prior work

**ANCHOR: Error-Controlled Adaptive Numerical Correction for Neural Operator
Time Marching** — Roy et al., arXiv:2512.19643 (December 2025). The v1 title was
*"The Best of Both Worlds: Hybridizing Neural Operators and Solvers for Stable
Long-Horizon Inference."*

This is the proposal, component for component:

| Proposed here | Present in arXiv:2512.19643 |
|---|---|
| Neural operator as primary time-marcher | Yes (TI-DeepONet / TI-FNO) |
| Error estimator without ground truth | Yes — EMA of the normalized PDE residual, explicitly data-free |
| Estimator validated against true error | Yes — authors report strong correlation with true relative L2 |
| Threshold-triggered classical correction | Yes, then neural marching resumes |
| Cost/accuracy dial via correction frequency | Yes |
| "Fires before blowup" | Pre-empted: their stated motivation for an *adaptive* threshold is that a fixed threshold **lags** error growth |

The project had even been named ANCHOR before this was discovered, which is a
useful reminder that an idea feeling original is not evidence.

**HyPER: Model-Agnostic Knowledge Guided Correction for Improved Neural
Surrogate Rollout** — Srikishan, O'Malley, Mehana, Lubbers, Muralidhar,
**ICLR 2025**, arXiv:2503.10048, code at `github.com/scailab/HyPER`.

Covers the *learned-gate* variant: a reinforcement-learning policy decides at
each step whether to keep stepping with the surrogate or call the physics
simulator. Cost-aware by construction, model-agnostic, reports 47–78%
in-distribution rollout error reduction while calling the simulator on roughly
30% of steps. Peer-reviewed, top venue, a year before ANCHOR.

### 2.2 The surrounding crowd

Even without those two, the design space is occupied:

- **Solver-in-the-Loop** (Um et al., NeurIPS 2020, arXiv:2007.00016) — the
  foundational hybrid, but *unconditional*: solver and network run every step.
  Notably this one does **not** kill the proposal; the conditional trigger was
  the distinguishing feature. It is the papers above that occupy that feature.
- **HINTS** (Zhang, Kahana, Turkel, Ranade, Pathak, Karniadakis,
  arXiv:2208.13273) — interleaves DeepONet with classical relaxation at a fixed
  ratio. Source of the standard spectral-bias complementarity argument.
- **A Greedy PDE Router** (arXiv:2509.24814) — learns to route each iteration
  among several classical solvers and neural operators. The proposal is a
  two-arm instance of this general case.
- **INC: Indirect Neural Corrector** (NeurIPS 2025, arXiv:2511.12764) — claims
  the best accuracy–performance Pareto position across 6 PDEs, 4 architectures.
- **XRePIT** (*Computers & Fluids* 314, 2026) — residual-threshold handoff back
  to a CFD solver, engineered into OpenFOAM. The idea is not only published, it
  is in production.
- **Adaptive multi-fidelity model management** — trust-region reduced-basis
  methods have used error certificates to switch fidelity for ~15 years.
- **On-the-fly machine-learning interatomic potentials** (Jinnouchi et al.;
  FLARE, Vandermause et al., npj Comput. Mater. 2020) — cheap learned model
  steps the dynamics, per-step uncertainty crosses a threshold, expensive
  first-principles solver is called, dynamics resume. Since ~2015, in a
  neighbouring field, bypassing >99% of expensive calls.

A reviewer needs only one of these to reject the paper. There are at least six.

### 2.3 Published evidence the headline claim may not even hold

Two results argue the Pareto-dominance claim is not safe to assume:

- An uncertainty-gating study reports the gated loop running at **0.94–0.96×**
  — a *slowdown* — once the gate's own cost was charged and the surrogate's
  share of critical-path wall clock (16.9%) capped the achievable speedup by
  Amdahl's law. It also found offline accuracy did not rank surrogates for
  deployment.
- A perspective piece reports re-anchoring every 50 steps still crashing at the
  same horizon, because drift had already spread across the state, and a
  correction cadence tight enough to arrest it would forfeit the speedup.

So the original project risked spending months to arrive at a result that is
both already published and possibly negative.

### 2.4 Verification status

The two killer papers (arXiv:2512.19643 and the ICLR 2025 HyPER paper) were
**independently re-verified** by direct search after the agent report, because
the report itself flagged that it could not fetch full texts and some of its
citations looked malformed. Titles, authors, venues, mechanisms and headline
numbers are confirmed from abstracts and venue listings. Numbers quoted above
are the respective authors' own reported figures, taken from abstracts rather
than full-text reads, and should be re-checked against the PDFs before being
cited in a submission.

Citations in §2.2 that were **not** individually re-verified are marked as such
in `docs/04-bibliography.md`. Treat them as leads, not as established facts.

---

## 3. What replaced it

> **TRIPWIRE — the first comparative benchmark of failure-onset detection for
> neural PDE surrogate rollouts.**

### 3.1 The gap

The mechanism is crowded, but the *evaluation* of the mechanism is empty.
At least eight mutually incompatible trigger signals are in print:

| # | Trigger signal | Origin |
|---|---|---|
| 1 | EMA of normalized PDE residual | ANCHOR (arXiv:2512.19643) |
| 2 | Learned RL gating policy | HyPER (ICLR 2025) |
| 3 | Horizon-consistency disagreement (T vs. two steps of T/2) | Hybrid Neural World Models |
| 4 | Conservation-law residual | XRePIT |
| 5 | Conformal / nonconformity scores | split-CP for neural operators |
| 6 | Spectral and energy-drift diagnostics | spectral OOD error prediction |
| 7 | Ensemble disagreement | standard UQ |
| 8 | Mahalanobis distance to training distribution | standard OOD detection |

**Nobody has compared them.** Each paper proposes one, validates it against its
own surrogate on its own PDEs, and claims it "detects error growth early."

Worse: the field makes early-warning claims without using early-warning
metrics. The quantity that an early-warning claim actually requires is
**lead time at a fixed false-alarm rate** — how many steps of warning you get,
holding false alarms constant so the comparison is fair. No paper found in
roughly 25 searches reports it.

### 3.2 Why this gap is defensible rather than lucky

The missing methodology is not hard; it is simply *in other fields*. Mature
detector-evaluation practice already exists in:

- **plasma disruption prediction** — false alarms per negative shot at fixed
  sensitivity, with median lead time in seconds, and the documented finding
  that a classifier which looks strong on static windows collapses under
  rolling evaluation;
- **robot-policy failure detection** — balanced accuracy plus detection time,
  with explicit penalties for late detection, all estimators scoring identical
  rollouts so differences come from the scores alone;
- **change-point detection** — calibrating every detector to the same
  average-run-length on a held-out null window, so differences in lead time
  reflect the detectors rather than arbitrary threshold choices.

The contribution is to import that standard into neural-operator research and
show what it reveals. That is a position *supported* by the prior art instead
of threatened by it: the hybrid-solver papers need a principled way to choose
their trigger, and no such comparison exists.

### 3.3 The claims to be tested

1. **Ranking.** Under matched false-alarm rates, the eight triggers do not rank
   equally, and the ranking depends on PDE regime (diffusive vs. advective vs.
   chaotic).
2. **Lead time is short.** The practically useful quantity — warning steps at a
   fixed false-alarm budget — is small enough to matter, and some triggers that
   look good by AUROC provide almost no usable lead.
3. **Cost matters.** Charging each trigger its own inference cost reorders the
   ranking: cheap mediocre detectors can beat expensive excellent ones.
4. **Honest negative regimes.** There exist regimes where no trigger provides
   useful warning, because error growth is not gradual. Reporting where
   detection fails is part of the contribution, not a flaw in it.

### 3.4 Why this fits the available resources

- Runs entirely on CPU at 64×64, which is what this machine has.
- Needs no external dataset: ground truth comes from the solver in
  `src/tripwire/solver.py`, already built and physics-validated.
- Scales down gracefully — a benchmark with four triggers and two PDEs is still
  a result; a method paper that is scooped is worth nothing.
- Suits an author with a developing physics background: the contribution rests
  on careful measurement and honest accounting, not on new numerical analysis.

### 3.5 Expected venue

A benchmark/datasets track or a workshop (NeurIPS Datasets & Benchmarks, ICLR
workshops on AI for science, ML4PS) rather than a main-track method paper. This
is a realistic assessment, not a downgrade: a measurement paper that becomes the
reference comparison is cited more than a method paper that is one of twenty.

---

## 4. What carried over

Nothing built before the pivot was wasted. The new project needs *more* of the
same infrastructure, not less:

| Asset | Status | Role after pivot |
|---|---|---|
| Pseudo-spectral Navier-Stokes solver | Built, 9/9 physics checks pass | Ground truth + the "expensive" arm |
| Physics validation suite | Built | Unchanged |
| Data generation plan | Pending | Now also needs OOD splits to *induce* failures |
| FNO surrogate | Pending | Now the shared substrate all triggers score |
| Rollout + error measurement | Pending | Now produces the ground-truth failure-onset labels |
| Hybrid controller | **Dropped** | Replaced by the detector-evaluation harness |

The single component removed is the one that was already published.

---

## 5. Lesson recorded

The novelty check was run *before* the model was trained, and cost roughly ten
minutes. Had it been run after the prototype was working — the more natural
order, and the one originally planned for later in the build — the sunk cost
would have made an honest pivot much harder. Run the adversarial search first,
and instruct it to kill the idea rather than to support it.

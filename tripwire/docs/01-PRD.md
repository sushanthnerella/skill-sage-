# TRIPWIRE — Product Requirements Document

**How early can we tell a neural PDE surrogate is about to fail?**

**Version:** 1.0 (draft)
**Date:** 2026-12-24
**Status:** Design approved for prototype build.
**Scope of this build:** a *working research prototype* that demonstrates the
method end to end at small scale. Not a publication-grade artifact; not a
released library.

---

## 1. Problem

Neural surrogates for PDEs (FNO, DeepONet and successors) are trained to take
one timestep. At inference they are run autoregressively — fed their own output,
thousands of times. Errors compound, the trajectory drifts off the manifold of
states seen during training, and the surrogate fails: energy blows up, fine
structure smears away, or the solution decays to nothing.

A growing family of hybrid methods handles this by *detecting* the onset of
failure and handing control back to a classical solver. Each proposes a
different **trigger signal**, and each claims its trigger "detects error growth
early."

**None of these claims has been measured as a detection problem, and no two
triggers have been compared against each other.**

This matters because the practitioner's question is not "does a trigger exist"
but "**which** trigger, and how much warning does it actually buy me?" A trigger
that fires one step before blowup is useless — there is no time to act. A
trigger that fires constantly is equally useless. The quantity that decides
between them is **lead time at a fixed false-alarm rate**, and it is not
reported anywhere in this literature.

## 2. What this project builds

A benchmark that treats failure-onset detection as a **detection problem**, with
the evaluation standards already normal in plasma disruption prediction, robot
policy monitoring, and change-point analysis — fields that learned the hard way
that AUROC on static windows does not survive rolling deployment.

Concretely:

1. One shared PDE ground-truth generator (built, validated).
2. One shared neural surrogate, trained once.
3. A library of **trigger signals**, each reduced to a common interface: given
   the rollout so far, emit a scalar score at every step.
4. Ground-truth **failure-onset labels** derived from the true solution.
5. A **detector-evaluation harness** that scores every trigger on identical
   rollouts, calibrated to identical false-alarm budgets.

## 3. Goals

- **G1.** Score ≥5 trigger signals on identical rollouts, so differences come
  from the signals alone and not from differing surrogates or data.
- **G2.** Report **lead time at fixed false-alarm rate** — the metric the field's
  own claims require and does not currently produce.
- **G3.** Report AUROC/AUPRC for "will exceed tolerance within *h* steps," and
  show whether these rank triggers the same way lead time does. The hypothesis
  is that they do not.
- **G4.** Charge every trigger its own compute cost, and show whether the
  ranking changes once cost is accounted for.
- **G5.** Identify at least one regime where **no** trigger gives useful warning,
  and explain why.
- **G6.** Make the whole thing reproducible from a clean checkout on CPU in
  under an hour.

## 4. Non-goals

- **NG1.** Not proposing a new trigger. The design space is crowded
  (see `00-pivot-decision.md`); adding a ninth is not the contribution.
- **NG2.** Not proposing a new hybrid solver. Published repeatedly already.
- **NG3.** Not competing on surrogate accuracy. The surrogate is a substrate,
  deliberately held fixed; it does not need to be state of the art.
- **NG4.** Not scaling to 3D, large grids, or GPU. Small and complete beats
  large and unfinished.
- **NG5.** Not building a reusable public library, CLI polish, or packaging.

## 5. Anti-goals — what would make this a failure even if it ran

- **AG1. Declaring a winner by cherry-picking the metric.** If the triggers
  rank differently under AUROC and under lead time, both rankings get reported.
- **AG2. Hiding the cost of the detectors.** A trigger that needs an ensemble of
  five surrogates is five times the inference cost. Reporting its accuracy
  without its price is the exact error the hybrid-solver literature already
  makes.
- **AG3. Suppressing negative regimes.** If detection fails everywhere on
  chaotic flow, that is the finding.
- **AG4. Tuning thresholds per trigger on the test set.** Thresholds are
  calibrated on held-out *null* trajectories, once, by a fixed rule.
- **AG5. Claiming generality from one PDE.** Claims are scoped to what was run.

## 6. Method

### 6.1 Substrate

| Component | Choice | Rationale |
|---|---|---|
| PDE | 2D incompressible Navier-Stokes, vorticity form, periodic | Standard neural-operator benchmark; incompressibility free via streamfunction |
| Ground truth | Pseudo-spectral, CN + explicit Euler, 2/3 dealiasing | Matches Li et al. (arXiv:2010.08895) so trajectories are comparable to the literature |
| Resolution | 64 x 64 | Fits CPU budget; retains genuine turbulent dynamics |
| Surrogate | Compact FNO (2D, spectral conv layers) | The reference architecture this literature is built on |

### 6.2 Regimes

Failure must be *induced* to be *detected*. Three regimes, chosen to span the
difficulty axis the field cares about:

| Regime | Setting | Expected failure mode |
|---|---|---|
| **R1 in-distribution** | nu = 1e-3, same forcing as training | Slow drift; failure late or not at all |
| **R2 viscosity shift** | nu = 3e-4 (unseen) | Finer structures than trained on; faster divergence |
| **R3 forcing shift** | unseen forcing amplitude/phase | Systematic bias; failure mode different in character |

### 6.3 Failure-onset label

For each rollout step *t*, compute the true relative L2 error against the
solver. **Failure onset** is the first *t* where the error crosses tolerance
tau and never returns below it. This gives each trajectory one onset index, or
none if it never fails. Tolerance is swept, not fixed at one arbitrary value.

### 6.4 Triggers to implement

All are *post-hoc on the same rollouts* — none requires retraining the
surrogate, except the ensemble, which is trained once as a set.

| ID | Signal | Cost |
|---|---|---|
| `residual_ema` | EMA of normalized PDE residual (ANCHOR's) | 1 solver residual eval/step |
| `horizon_consistency` | Disagreement between one step of 2dt and two steps of dt | 1 extra surrogate call/step |
| `spectral_tail` | Energy fraction in the top third of the spectrum | ~free (one FFT) |
| `enstrophy_drift` | Deviation of enstrophy from training statistics | ~free |
| `ensemble_spread` | Std-dev across an ensemble of surrogates | N x inference cost |
| `mahalanobis` | Distance to training-state distribution in feature space | ~free after fit |
| `input_norm` | Growth of \|\|w\|\|, the dumbest possible baseline | free |

`input_norm` is included deliberately: if a trivial baseline matches the
sophisticated triggers, that is the single most useful result in the paper.

### 6.5 Detector evaluation

The core of the project, and the part that does not exist in the literature.

1. **Calibration.** Each trigger's threshold is set on held-out *null*
   trajectories (in-distribution, non-failing) to achieve a target false-alarm
   rate. Same target for every trigger. This is what makes the comparison fair.
2. **Lead time.** On failing trajectories, lead time = (failure onset step) −
   (first alarm step). Positive means genuine warning; negative means the alarm
   came too late. Report the distribution, not just the mean.
3. **Detection curves.** AUROC/AUPRC for "error will exceed tau within *h*
   steps," swept over *h*.
4. **Rolling evaluation.** Scores are computed in streaming order, never with
   access to the future. The plasma-prediction literature's cautionary result —
   that static-window performance collapses under rolling evaluation — is the
   reason this is specified explicitly.
5. **Cost accounting.** Wall-clock per trigger per step, measured, reported
   alongside accuracy.

## 7. Deliverables for this prototype build

| # | Deliverable | Acceptance test |
|---|---|---|
| D1 | Validated ground-truth solver | 9/9 physics checks pass — **done** |
| D2 | Dataset generator with R1/R2/R3 splits | Trajectories stable, statistics logged |
| D3 | Trained FNO surrogate | One-step relative L2 below 5% on held-out data |
| D4 | Rollout engine + failure labels | Divergence visibly reproduced on R2/R3 |
| D5 | ≥5 triggers behind a common interface | Each emits a score per step, streaming |
| D6 | Detector-evaluation harness | Lead time + AUROC computed, thresholds calibrated on null set |
| D7 | Figures | Error-vs-time, trigger scores vs. onset, lead-time distribution |
| D8 | Results document | Including whatever failed to work |
| D9 | Physics primer | So the author can defend the setup, not just run it |
| D10 | Build journal | Every step, every dead end |

## 8. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Surrogate too weak — fails instantly, nothing to detect | Medium | Tune capacity/training until in-distribution rollout survives ≥50 steps before failing |
| Surrogate too strong — never fails in-distribution | Low | That is why R2/R3 shift regimes exist |
| CPU too slow to train FNO | Medium | 64x64, small width/modes, few epochs; it only needs to be a *representative* surrogate |
| Failure is abrupt, so lead time is ~0 for all triggers | Medium | This is result G5, not a failure of the project |
| Only one PDE — reviewers want more | High (for publication) | Out of scope for the prototype; noted as future work |

## 9. Out of scope, recorded as future work

Additional PDEs (Burgers, Kuramoto-Sivashinsky) to span diffusive → chaotic;
additional surrogate architectures to test model-agnosticism; GPU scaling;
closing the loop by actually driving a hybrid solver with the best trigger and
measuring whether better detection translates into a better Pareto frontier.

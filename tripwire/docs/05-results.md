# Results

Prototype run, 2026-12-24. 64 trajectories × 200 rollout steps × 7 triggers,
on CPU. All numbers below are from `results/benchmark.json`, reproducible with
`experiments/run_benchmark.py`.

**Status: working prototype, not a publication artifact.** One PDE, one
surrogate architecture, 16 trajectories per regime, 8 calibration trajectories.
The limitations in §6 are real and several of them matter.

---

## 1. The setup worked

| Split | Regime | Fails (L2 > 0.3) | Fails (corr < 0.8) | Final correlation |
|---|---|---|---|---|
| `calib` | R1 in-distribution | 0/16 | 0/16 | 0.995 |
| `test_R1` | R1 in-distribution | 0/16 | 0/16 | 0.994 |
| `test_R2` | viscosity shift | **16/16** | **16/16** | 0.561 |
| `test_R3` | forcing shift | **16/16** | **16/16** | 0.351 |

This is exactly the structure the benchmark needs, and it was not guaranteed:

- **In-distribution rollouts never fail**, giving a clean null set for
  false-alarm calibration. Had the surrogate failed in-distribution there would
  have been no healthy trajectories to calibrate against.
- **Both shifted regimes always fail**, mid-rollout rather than immediately, so
  there is room for lead time to be positive.

The surrogate itself: one-step relative L2 of **0.00066** against an identity
baseline (predict no change) of **0.00983** — a **15× improvement**, so the
learning task is real and not a copying artifact. Inference costs **6.0 ms**
per step against **35.9 ms** for the classical solver, a **6.0× speedup**.

![rollout error](../figures/fig1_rollout_error.png)

---

## 2. Headline: the two failure definitions disagree

| Regime | Median onset, L2 > 0.3 | Median onset, corr < 0.8 | Ratio |
|---|---|---|---|
| R2 viscosity shift | step 88 | step 148 | 1.7× |
| R3 forcing shift | step 58 | step 134.5 | 2.3× |

Up to a **factor of 2.3**. Which definition you adopt changes what counts as
"early warning," and therefore changes which detector looks good. This was
hypothesised in the PRD and is now measured; the benchmark reports both
throughout rather than picking one.

---

## 3. Headline: AUROC does not rank detectors by how much warning they give

**R2 viscosity shift, correlation onset, false-alarm target 0.1:**

| Trigger | Median useful lead | Failures warned | AUROC (h=10) | Cost (ms/step) |
|---|---|---|---|---|
| `resolution_consistency` | 151 | 25% | 0.502 | 11.6 |
| `ensemble_spread` | 147 | **94%** | 0.761 | 18.9 |
| `residual_ema` | 31 | **94%** | **0.928** | **0.48** |
| `mahalanobis` | 21 | 6% | 0.886 | 0.24 |
| `spectral_tail` | 19 | 6% | 0.879 | 0.24 |
| `state_norm` | — | 0% | 0.628 | 0.007 |
| `enstrophy_drift` | — | 0% | 0.608 | 0.009 |

**R3 forcing shift, correlation onset, false-alarm target 0.1** — and here the
ranking nearly inverts:

| Trigger | Median useful lead | Failures warned | AUROC (h=10) |
|---|---|---|---|
| `residual_ema` | **132** | **100%** | **0.531** |
| `ensemble_spread` | 29 | 25% | 0.818 |
| `resolution_consistency` | 4 | 6% | 0.479 |
| `mahalanobis` | — | **0%** | **0.860** |
| `spectral_tail` | — | **0%** | 0.848 |
| `enstrophy_drift` | — | 0% | 0.805 |
| `state_norm` | — | 0% | 0.797 |

Read those last four rows carefully. On R3, **`mahalanobis` has the highest
AUROC of any detector (0.860) and warns of exactly zero failures in time.**
Meanwhile `residual_ema` has the *worst* AUROC among the non-trivial triggers
(0.531, barely above chance) and warns of **every** failure with a median 132
steps of lead.

AUROC is the metric this field would naturally reach for. On this regime it
ranks the detectors **almost exactly backwards** with respect to the quantity
a practitioner needs.

The reason is structural, not a quirk of this dataset. AUROC asks "can this
signal separate pre-failure steps from healthy ones?" A signal that rises
sharply but *late* — after the trajectory has already started to go — separates
the classes beautifully while providing no actionable warning. Lead time at a
fixed false-alarm rate asks the operational question instead, and gets a
different answer.

![AUROC vs horizon](../figures/fig4_auroc_horizon.png)

---

## 4. But lead time alone is also misleading

`resolution_consistency` tops the R2 lead-time table at 151 steps — and warns
only 25% of failures, with an AUROC of 0.502, which is chance.

Inspecting its score series explains it: on those trajectories it alarms within
the first few steps, essentially unconditionally. Its "lead time" is large
because the alarm is early, not because it is informative. A detector that
always fires has infinite lead and zero value.

So **neither metric is sufficient alone**. The useful reading requires three
numbers together: lead time, the share of failures actually warned, and
discrimination against healthy operation at a matched false-alarm budget. Any
single-number summary of this problem can be gamed, which is itself an argument
for the benchmark.

![lead times](../figures/fig3_lead_times.png)

---

## 5. Cost changes the picture again

`residual_ema` costs **0.48 ms/step**; `ensemble_spread` costs **18.9 ms/step**
— **39× more**, and it also requires training and storing three surrogates
rather than one. On R2 the ensemble buys 147 steps of lead against 31, at equal
94% detection. On R3 that premium buys *less* warning, not more (29 steps
against 132).

For scale: the surrogate step itself is 6.0 ms. `ensemble_spread` therefore
**triples the cost of the thing it is monitoring**, which in a hybrid solver
would consume much of the speedup that motivated using a surrogate at all. The
cheap triggers cost under 10% of a surrogate step.

![cost vs lead](../figures/fig5_cost_vs_lead.png)

---

## 6. Limitations — several of these matter

**Calibration is coarse, and this is the most important caveat.** With 8
calibration trajectories, the achievable false-alarm granularity is 1/8 =
0.125, so a target of 0.10 cannot be hit exactly. Measured rates on held-out
nulls ran **0.25–0.375 against a 0.1 target** for several triggers. The
comparison is therefore only *approximately* at matched false-alarm rate.

This is itself a methodological finding worth stating: calibrating a detector
to a tight false-alarm budget needs far more null trajectories than this
literature typically generates. Fixing it is cheap here — null trajectories
cost 3 seconds each — and should be the first change in any follow-up.

**One PDE, one architecture.** Everything is 2D incompressible Navier-Stokes
with a single FNO. The literature repeatedly finds U-Nets outperform FNO on 2D
long rollouts, so nothing here establishes model-agnosticism. Claims are scoped
to what was run.

**Small samples.** 16 trajectories per regime; medians over 16 values, and over
as few as 1–4 for triggers with low detection rates. The R2-vs-R3 reversal is
large enough to be unlikely to be noise, but no confidence intervals are
computed and no seed-level repetition was done.

**The ensemble captures initialisation variance only.** Three members trained
from different seeds on identical data. Data-resampled ensembles would likely
behave differently.

**`residual_ema` has a non-zero floor by construction.** Its time derivative is
a first-order difference over the recorded step, which is 100 internal solver
steps, so its truncation error is not negligible even for the exact solution.
It detects *growth* above that floor, not absolute equation violation.

**Chaos caveat.** Decorrelation from the reference trajectory is not the same
as being unphysical; a surrogate may be on a different valid trajectory of the
same attractor. What is measured is departure from *this* reference, which is
what a hybrid solver cares about, but it is not a claim about physical validity.

---

## 7. What the prototype establishes

1. The experimental design works: a null regime that never fails, two shifted
   regimes that always fail mid-rollout, and a surrogate that is 15× better
   than trivial and 6× faster than the solver.
2. The measuring instrument is verified — 26/26 checks, including exact
   recovery of a planted 20-step lead and chance-level scoring of pure noise.
3. **AUROC and lead time rank detectors differently, and on one regime nearly
   invert.** This is the finding that justifies the project.
4. **No trigger wins everywhere.** The best detector depends on the regime and
   on the failure definition. Published claims that a particular trigger
   "detects error growth early" are, on this evidence, not portable.
5. The trivial baselines genuinely fail (0% useful detection everywhere), so
   the sophisticated triggers are earning something — the straw man did not
   win.

## 8. The next experiment

In priority order:

1. **More null trajectories** (200+) so the false-alarm rate is actually
   matched. Cheapest fix, largest effect on rigour.
2. **More regimes and seeds**, with confidence intervals on the rankings.
3. **A second architecture** (U-Net or Dilated ResNet) to test whether the
   trigger ranking is a property of the detector or of the FNO.
4. **A second and third PDE** spanning diffusive → chaotic. APEBench is the
   natural vehicle, since like this project it generates data procedurally.
5. **Close the loop**: drive an actual hybrid solver with each trigger and
   measure whether better detection produces a better accuracy/wall-clock
   frontier. That is the question the field assumes has an obvious answer, and
   the published negative results suggest it does not.

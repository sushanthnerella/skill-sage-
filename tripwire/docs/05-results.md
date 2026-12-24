# Results

Prototype run, 2026-12-24. 208 trajectories × 200 rollout steps × 7 triggers,
on CPU, with 160 null trajectories for threshold calibration. All numbers below
are from `results/benchmark.json`, reproducible with
`experiments/run_benchmark.py`.

**Status: working prototype, not a publication artifact.** One PDE, one
surrogate architecture, 16 trajectories per test regime. Limitations in §7.

> **This run supersedes an earlier one that used only 16 null trajectories.**
> That matters enough to lead with — see §3. The under-calibrated run reported
> detection rates roughly 50% higher than the properly calibrated one.

---

## 1. The setup worked

| Split | Regime | Fails (L2 > 0.3) | Fails (corr < 0.8) | Final correlation |
|---|---|---|---|---|
| `calib` | R1 in-distribution | 1/160 | **0/160** | 0.993 |
| `test_R1` | R1 in-distribution | 0/16 | 0/16 | 0.994 |
| `test_R2` | viscosity shift | **16/16** | **16/16** | 0.561 |
| `test_R3` | forcing shift | **16/16** | **16/16** | 0.351 |

Exactly the structure the benchmark needs, and not guaranteed in advance:

- **In-distribution rollouts essentially never fail** — 0/160 by the
  correlation criterion, 1/160 by the stricter L2 one — giving a clean null set.
- **Both shifted regimes always fail**, mid-rollout rather than immediately, so
  lead time has room to be positive.

The surrogate: one-step relative L2 **0.00066** against an identity baseline
(predict no change) of **0.00983** — **15× better than copying**, so the
learning task is real. Inference **6.0 ms/step** against the solver's
**35.9 ms** — a **6.0× speedup**.

![rollout error](../figures/fig1_rollout_error.png)

---

## 2. The two failure definitions disagree

| Regime | Median onset, L2 > 0.3 | Median onset, corr < 0.8 | Ratio |
|---|---|---|---|
| R2 viscosity shift | step 88 | step 148 | 1.7× |
| R3 forcing shift | step 58 | step 134.5 | 2.3× |

Up to **2.3×**. Which definition you adopt changes what counts as early
warning, and therefore which detector looks good. The benchmark reports both
throughout rather than quietly picking one.

---

## 3. Finding 1: loose calibration inflates detection rates by ~50%

The first run of this benchmark used 16 null trajectories, split 8 for fitting
the threshold and 8 for measuring the realised false-alarm rate. The achievable
granularity is then 1/8 = 0.125, so a 0.1 target **cannot be represented at
all**. Measured false-alarm rates came out at 0.25–0.375 against that 0.1
target — the thresholds were far too permissive, and detection looked
correspondingly good.

Rerunning with 160 nulls (80/80):

| Trigger | Useful detection, 16 nulls | Useful detection, 160 nulls |
|---|---|---|
| `ensemble_spread` | 94% | **62.5%** |
| `residual_ema` | 94% | **50%** |

Empirical false-alarm rates improved from 0.25–0.375 to **0.075–0.225** against
the 0.1 target.

**The 94% was an artifact of miscalibration.** Nothing about the detectors
changed; only the honesty of the threshold did. Since every published claim in
this area is of the form "our trigger detects failure early," and since none of
the papers surveyed report how their threshold was calibrated or on how much
held-out null data, this is a methodological result in its own right: *detection
rates in this literature are not interpretable without the calibration
protocol.*

A residual overshoot remains for the costlier triggers (0.225 against 0.1 for
`ensemble_spread`). The alarm rule uses a 2-step persistence requirement while
calibration takes the highest level sustained for 2 steps, and the two are not
exactly dual under a bounded sample. Worth tightening.

---

## 4. Finding 2: AUROC does not identify which detectors give usable warning

**R3 forcing shift, correlation onset, false-alarm budget 0.1:**

| Trigger | Median useful lead | Failures warned | AUROC (h=10) |
|---|---|---|---|
| `residual_ema` | **132.5** | **100%** | 0.906 |
| `ensemble_spread` | 10.5 | 25% | 0.850 |
| `enstrophy_drift` | — | **0%** | 0.764 |
| `state_norm` | — | **0%** | 0.748 |
| `mahalanobis` | — | **0%** | 0.725 |
| `spectral_tail` | — | **0%** | 0.712 |
| `resolution_consistency` | — | 0% | 0.263 |

Four triggers score AUROC between **0.71 and 0.76** — comfortably above chance,
the kind of number a paper would report as evidence the signal works — while
warning of **exactly zero failures in time**.

**L2 onset, R2 viscosity shift**, where the ordering inverts outright:

| Trigger | Median useful lead | Failures warned | AUROC (h=10) |
|---|---|---|---|
| `ensemble_spread` | 84.5 | **62.5%** | 0.735 |
| `residual_ema` | 62 | 6% | **0.816** |
| `resolution_consistency` | 88 | 6% | 0.383 |

`residual_ema` has the higher AUROC and warns of a tenth as many failures.

The cause is structural rather than a quirk of this data. AUROC asks whether a
signal separates pre-failure steps from healthy ones. A signal that rises
sharply but **late** separates the classes beautifully and provides no
actionable warning. Lead time at a fixed false-alarm rate asks the operational
question, and gets a different answer.

![AUROC vs horizon](../figures/fig4_auroc_horizon.png)

---

## 5. Finding 3: no trigger wins everywhere — the two best reverse

| Condition | Best by useful detection | Runner-up |
|---|---|---|
| corr onset, R2 viscosity | `ensemble_spread` **62.5%** | `residual_ema` 50% |
| corr onset, R3 forcing | `residual_ema` **100%** | `ensemble_spread` 25% |
| L2 onset, R2 viscosity | `ensemble_spread` **62.5%** | `residual_ema` 6% |
| L2 onset, R3 forcing | `residual_ema` **100%** | everything else 0% |

The two strongest detectors **swap places depending on the regime**, and the
margin is not small — `residual_ema` goes from 6% to 100%, `ensemble_spread`
from 62.5% to 0%, across the two shift types.

This has a physical reading. `residual_ema` substitutes predictions into the
governing equation, so it is sensitive to a *systematic* violation of the
physics — which is what a forcing shift (R3) produces. `ensemble_spread`
measures disagreement among independently trained models, which grows where the
input is *unfamiliar* — which is what a viscosity shift (R2) produces, since
lower viscosity creates finer structure than any member was trained on.

Each detector is good at the failure mode it was implicitly designed for, and
blind to the other. On this evidence, published claims that a given trigger
"detects error growth early" are **not portable across failure modes**, and a
practitioner cannot pick one from the literature without knowing which kind of
shift they face.

---

## 6. Finding 4: lead time alone is gameable too

`resolution_consistency` reports 147 steps of lead on R2 — the longest of any
trigger — while warning **6%** of failures, with AUROC **0.508** (chance). Its
scores show why: it alarms within the first few steps, essentially
unconditionally. The "lead" is large because the alarm is early, not because it
is informative. On L2/R3 its AUROC is **0.036** — strongly *anti*-correlated
with failure.

So **neither metric suffices alone.** A faithful reading needs three numbers
together: lead time, share of failures actually warned, and discrimination
against healthy operation at a matched false-alarm budget. Any single-number
summary of this problem can be gamed — which is itself an argument for the
benchmark.

![lead times](../figures/fig3_lead_times.png)

---

## 7. Cost

| Trigger | ms/step | × surrogate step (6.0 ms) |
|---|---|---|
| `state_norm` | 0.007 | 0.001× |
| `enstrophy_drift` | 0.010 | 0.002× |
| `spectral_tail` | 0.223 | 0.04× |
| `mahalanobis` | 0.231 | 0.04× |
| `residual_ema` | 0.469 | 0.08× |
| `resolution_consistency` | 11.5 | **1.9×** |
| `ensemble_spread` | 19.1 | **3.2×** |

`ensemble_spread` **more than triples the cost of the thing it monitors**, and
needs three trained surrogates rather than one. In a hybrid solver that would
consume most of the 6× speedup that motivated using a surrogate at all —
the surrogate plus its monitor would cost 25 ms against the solver's 36 ms.

`residual_ema` costs **8% of a surrogate step** and is the only trigger that
reaches 100% useful detection in any condition. On a cost-adjusted basis it is
the clear recommendation, which is not what the raw accuracy tables alone would
suggest.

![cost vs lead](../figures/fig5_cost_vs_lead.png)

---

## 8. Limitations

**One PDE, one architecture.** Everything is 2D incompressible Navier-Stokes
with a single FNO. The literature repeatedly finds U-Nets outperform FNO on 2D
long rollouts, so nothing here establishes model-agnosticism. The physical
explanation in §5 predicts the reversal should persist across architectures,
but that is a hypothesis, untested.

**Small test samples.** 16 trajectories per regime, so detection rates move in
steps of 6.25% and medians are taken over as few as 1–4 values where detection
is rare. The R2/R3 reversal is far larger than that granularity, but no
confidence intervals are computed and no seed-level repetition was done.

**Residual calibration overshoot.** Empirical false-alarm rates still exceed
target for the costlier triggers (0.225 against 0.1). See §3.

**The ensemble captures initialisation variance only** — three members from
different seeds on identical data. Data-resampled ensembles would likely behave
differently, probably better.

**`residual_ema` has a non-zero floor by construction.** Its time derivative is
a first-order difference over the recorded step, which spans 100 internal
solver steps, so truncation error is not negligible even for the exact
solution. It detects *growth* above that floor, not absolute equation violation.

**Chaos caveat.** Decorrelation from the reference is not the same as being
unphysical; the surrogate may be on a different valid trajectory of the same
attractor. What is measured is departure from *this* reference — which is what
a hybrid solver cares about, but it is not a claim about physical validity.

---

## 9. What the prototype establishes

1. The experimental design works: a null regime that essentially never fails
   (0/160 by correlation), two shifted regimes that always fail mid-rollout, a
   surrogate 15× better than trivial and 6× faster than the solver.
2. The measuring instrument is verified — 26/26 checks, including exact
   recovery of a planted 20-step lead and chance scoring of pure noise.
3. **Calibration protocol dominates reported detection rates.** Moving from 16
   to 160 nulls cut apparent detection from 94% to 50–62%.
4. **AUROC does not identify usable detectors.** Four triggers at AUROC
   0.71–0.76 give zero timely warning on R3.
5. **The two best triggers reverse between failure modes**, with a physical
   explanation: equation-residual signals catch systematic physics violation,
   ensemble signals catch unfamiliar inputs.
6. **Lead time is gameable**, so all three numbers must be read together.
7. The trivial baselines fail everywhere (0% useful detection), so the
   sophisticated triggers are earning something real.

## 10. The next experiment, in priority order

1. **More seeds and trajectories**, with confidence intervals on the reversal
   in §5 — it is the most interesting claim and currently rests on n=16.
2. **A second architecture** (U-Net or Dilated ResNet) to test whether the
   ranking is a property of the detector or of the FNO.
3. **A third failure mode** — resolution shift or a different forcing spectrum
   — to test whether the residual-vs-ensemble split in §5 generalises as the
   physical reading predicts.
4. **A second and third PDE** spanning diffusive → chaotic. APEBench is the
   natural vehicle, since like this project it generates data procedurally.
5. **Close the loop**: drive a real hybrid solver with each trigger and measure
   whether better detection produces a better accuracy/wall-clock frontier.
   Published negative results suggest the answer is not obvious.

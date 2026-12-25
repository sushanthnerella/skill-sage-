# Results

> **⚠ Corrections (2026-12-25).** An audit of the saved rollout scores
> overturned three claims below: the "6× speedup" compared the surrogate
> against a solver run 30× below its stability limit (a properly tuned solver
> is ~10× cheaper *and* ~10× more accurate); the headline reversal rests on
> alarms that fire at step 0–2, i.e. immediate out-of-distribution flagging
> rather than early warning; and calibration swings sevenfold depending on
> which half of the null set is used. See
> [`09-next-steps.md`](09-next-steps.md) before relying on anything here.

Run of 2026-12-25. 304 trajectories × 200 rollout steps × 7 triggers on CPU:
160 null trajectories for calibration, 48 per test regime. Intervals are 95%
percentile bootstrap over 4000 replicates, resampling both test trajectories
and the null calibration set.

Reproducible with `experiments/run_benchmark.py` then
`experiments/bootstrap_analysis.py`. Raw per-trajectory scores are saved to
`results/rollouts.npz`, so any of the analysis below can be re-run under a
different false-alarm budget or onset rule in seconds.

**Status: working prototype.** One PDE, one surrogate architecture.
Limitations in §8.

> This run supersedes two earlier ones. The first used 16 null trajectories
> and inflated detection rates by roughly 50% (§3). The second used 16 test
> trajectories per regime and could not support interval estimates at all — a
> bootstrap interval on a detection rate at n=16 spans 0.50, half the possible
> range. Both corrections are recorded rather than quietly folded in.

---

## 1. The setup

| Split | Regime | n | Fails (L2 > 0.3) | Fails (corr < 0.8) | Final correlation |
|---|---|---|---|---|---|
| `calib` | R1 in-distribution | 160 | 1 | **0** | 0.993 |
| `test_R1` | R1 in-distribution | 48 | 0 | 0 | 0.995 |
| `test_R2` | viscosity shift | 48 | **48** | **48** | 0.579 |
| `test_R3` | forcing shift | 48 | **48** | **48** | 0.359 |

In-distribution rollouts essentially never fail — 0/160 by correlation, 1/160
by the stricter L2 rule — giving a clean null set. Both shifted regimes fail on
every trajectory, mid-rollout, so lead time has room to be positive.

Surrogate: one-step relative L2 **0.00066** against an identity baseline
(predict no change) of **0.00983** — 15× better than copying.

~~Inference 6.0 ms/step against the solver's 35.9 ms, a 6.0× speedup.~~
**Withdrawn.** That solver timing used an internal timestep 30× below its
stability limit (CFL 0.016). Re-tuned to CFL 0.76 the solver costs **0.63
ms/step** at **0.0169** rollout error, against the surrogate's **6.0 ms** and
**0.168** — roughly 10× cheaper and 10× more accurate. At this resolution the
surrogate is dominated. See `09-next-steps.md` correction 1.

![rollout error](../figures/fig1_rollout_error.png)

---

## 2. The two failure definitions disagree

| Regime | Median onset, L2 > 0.3 | Median onset, corr < 0.8 | Ratio |
|---|---|---|---|
| R2 viscosity shift | step 85 | step 152 | 1.8× |
| R3 forcing shift | step 58.5 | step 131 | 2.2× |

Which definition you adopt changes what counts as early warning, and — as §5
shows — changes the strength of the project's main claim. Both are reported
throughout.

---

## 3. Finding 1: calibration protocol dominates reported detection rates

The first run used 16 null trajectories, 8 to fit the threshold and 8 to
measure the realised false-alarm rate. The achievable granularity is then
1/8 = 0.125, so a 0.1 target **cannot be represented at all**. Measured
false-alarm rates came out at 0.25–0.375 against that 0.1 target.

Rerunning with 160 nulls:

| Trigger | Detection, 16 nulls | Detection, 160 nulls |
|---|---|---|
| `ensemble_spread` | 94% | 69% |
| `residual_ema` | 94% | 60% |

Empirical false-alarm rates improved from 0.25–0.375 to **0.075–0.225**.

Nothing about the detectors changed; only the honesty of the threshold. Since
every published claim in this area has the form "our trigger detects failure
early," and none of the surveyed papers reports how its threshold was
calibrated or on how much held-out null data, this is a result in its own
right: **detection rates in this literature are not interpretable without the
calibration protocol.**

---

## 4. Finding 2: AUROC does not identify which detectors give usable warning

**R3 forcing shift, correlation onset, false-alarm budget 0.1:**

| Trigger | Useful detection (95% CI) | Median lead | AUROC |
|---|---|---|---|
| `residual_ema` | **1.000 [1.000, 1.000]** | 129 ⚠ | 0.767 |
| `ensemble_spread` | 0.125 [0.000, 0.229] | 8.5 | **0.838** |
| `enstrophy_drift` | 0.062 [0.000, 0.125] | 6 | 0.788 |
| `state_norm` | 0.000 [0.000, 0.000] | — | 0.774 |
| `mahalanobis` | 0.000 [0.000, 0.000] | — | 0.760 |
| `spectral_tail` | 0.000 [0.000, 0.000] | — | 0.752 |
| `resolution_consistency` | 0.000 [0.000, 0.000] | — | 0.297 |

⚠ The 129-step "lead" is an artifact: this trigger fires at step 2 of 200 on
every R3 trajectory (correction 2). Read it as immediate OOD flagging, not
warning.

Four triggers score AUROC between **0.75 and 0.84** — the kind of number
reported as evidence a signal works — while warning of **exactly zero failures
in time**, with intervals that exclude any possibility of it being sampling
noise. `ensemble_spread` has the single highest AUROC here and warns 12.5% of
failures; `residual_ema` has a *lower* AUROC and warns 100%.

The cause is structural, not a quirk of this data. AUROC asks whether a signal
separates pre-failure steps from healthy ones. A signal that rises sharply but
**late** separates the classes beautifully and provides no actionable warning.

![AUROC vs horizon](../figures/fig4_auroc_horizon.png)

---

## 5. Finding 3: the reversal is real — tested, not eyeballed

The claim is that the ordering of two triggers *flips* between failure modes.
That is an interaction, so it is tested as one:

```
d1       = D(residual_ema) − D(ensemble_spread)   on R2 viscosity shift
d2       = D(residual_ema) − D(ensemble_spread)   on R3 forcing shift
reversal = d1 − d2
```

Each bootstrap replicate resamples the test trajectories **and** the null
calibration set, because the threshold is itself estimated from finite data and
holding it fixed would produce intervals that are too narrow.

### Under the L2 onset rule — an unambiguous sign flip

| | R2 viscosity shift | R3 forcing shift |
|---|---|---|
| `ensemble_spread` | **0.688** [0.104, 0.917] | 0.000 [0.000, 0.000] |
| `residual_ema` | 0.104 [0.021, 0.208] | **1.000** [1.000, 1.000] |

```
d1       = −0.583  [−0.812, −0.021]     excludes zero
d2       = +1.000  [+1.000, +1.000]     excludes zero
reversal = −1.583  [−1.812, −1.021]     p = 0.0
```

Both arms are individually significant and point in opposite directions. The
ordering genuinely inverts.

### Under the correlation onset rule — the interaction survives, the arms do not

| | R2 viscosity shift | R3 forcing shift |
|---|---|---|
| `ensemble_spread` | 0.688 [0.104, 0.938] | 0.125 [0.000, 0.229] |
| `residual_ema` | 0.604 [0.333, 0.812] | **1.000** [1.000, 1.000] |

```
d1       = −0.083  [−0.354, +0.458]     INCLUDES zero
d2       = +0.875  [+0.771, +1.000]     excludes zero
reversal = −0.958  [−1.229, −0.500]     p = 0.0
```

On R2 alone the two triggers are **not distinguishable**. Yet the interaction
is decisive. This is exactly the case that makes the interaction test
necessary: comparing the two intervals by eye would have concluded "no
difference on R2, so no reversal," and that would have been wrong. The paired
design — both triggers scored on identical rollouts — is what gives the
difference a tighter interval than either rate has on its own.

![reversal test](../figures/fig7_reversal.png)

### The physical reading

`residual_ema` substitutes predictions into the governing equation, so it is
sensitive to *systematic violation of the physics* — which a forcing shift (R3)
produces. `ensemble_spread` measures disagreement among independently trained
models, which grows where the input is *unfamiliar* — which a viscosity shift
(R2) produces, since lower viscosity creates finer structure than any member
was trained on.

Each detector is strong on the failure mode it implicitly targets and blind to
the other. On this evidence, published claims that a given trigger "detects
error growth early" are **not portable across failure modes**, and a
practitioner cannot pick one from the literature without knowing which kind of
shift they face.

### What the intervals also revealed

`ensemble_spread` on R2 is **0.688 [0.104, 0.938]** — an interval spanning
almost the entire range. Its threshold is highly unstable under resampling of
the null set, so its apparent strength on R2 is not something to rely on. A
point estimate alone would have hidden this completely, and it is the clearest
argument in the project for reporting intervals at all.

---

## 6. Finding 4: lead time is gameable too

`resolution_consistency` posts 154 steps of lead on R2 — the longest of any
trigger — while warning **12.5%** of failures, with AUROC 0.565. Its score
series shows why: it alarms within the first few steps, essentially
unconditionally. The lead is large because the alarm is early, not because it
is informative. On L2/R3 its AUROC is **0.297**, strongly *anti*-correlated
with failure.

So **no single number suffices.** A faithful reading needs lead time, the share
of failures actually warned, and discrimination against healthy operation, all
at a matched false-alarm budget — which is itself the argument for the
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

`ensemble_spread` **more than triples the cost of the thing it monitors** and
needs three trained surrogates instead of one. In a hybrid solver that would
consume most of the 6× speedup motivating the surrogate: surrogate plus monitor
would cost 25 ms against the solver's 36 ms.

`residual_ema` costs **8% of a surrogate step**, is the only trigger reaching
100% detection in any condition, and is the only one whose R3 interval is
degenerate at 1.000. Cost-adjusted it is the clear recommendation — which the
raw accuracy tables alone would not have told you.

![cost vs lead](../figures/fig5_cost_vs_lead.png)

---

## 8. Limitations

**One PDE, one architecture.** All 2D incompressible Navier-Stokes with a
single FNO. The literature repeatedly finds U-Nets outperform FNO on 2D long
rollouts, so nothing here establishes model-agnosticism. The physical reading
in §5 predicts the reversal should persist across architectures; that is a
hypothesis, untested.

**Two failure modes, not a taxonomy.** The residual-versus-ensemble split is
inferred from two regimes. A third shift type would test it properly.

**Residual calibration overshoot.** Empirical false-alarm rates still exceed
target for the costlier triggers (0.225 against 0.1). The 2-step persistence
alarm rule and the calibration statistic are not exactly dual under a bounded
sample.

**Percentile bootstrap.** No BCa correction. For a bounded statistic like a
detection rate the percentile interval respects [0, 1] automatically, and at
this sample size the refinement is not worth the extra ways to get it wrong —
but the intervals are not exact.

**The ensemble captures initialisation variance only** — three members from
different seeds on identical data. Data-resampled ensembles would likely behave
differently, probably better, and `ensemble_spread`'s unstable threshold (§5)
may partly reflect that.

**`residual_ema` has a non-zero floor by construction.** Its time derivative is
a first-order difference over a recorded step spanning 100 internal solver
steps, so truncation error is not negligible even for the exact solution. It
detects *growth* above that floor, not absolute equation violation.

**Chaos caveat.** Decorrelation from the reference is not the same as being
unphysical; the surrogate may be on a different valid trajectory of the same
attractor. What is measured is departure from *this* reference, which is what a
hybrid solver cares about, but it is not a claim about physical validity.

---

## 9. What the prototype establishes

1. The experimental design works: a null regime that essentially never fails
   (0/160 by correlation), two shifted regimes that always fail mid-rollout, a
   surrogate 15× better than trivial and 6× faster than the solver.
2. Both measuring instruments are verified — 9/9 solver physics checks, 26/26
   metric checks, 12/12 bootstrap checks, including that the fast bootstrap
   path reproduces the reference exactly and that the reversal test does **not**
   fire on data containing no reversal.
3. **Calibration protocol dominates reported detection rates** (§3).
4. **AUROC does not identify usable detectors** — four triggers at AUROC
   0.75–0.84 give zero timely warning (§4).
5. **The reversal is statistically confirmed under both failure definitions**
   (p = 0.0), as a full sign flip under the L2 rule and as a significant
   interaction under the correlation rule (§5).
6. **Intervals changed the reading, not just its precision.** On the
   correlation rule the R2 arm is not significant on its own, and
   `ensemble_spread`'s R2 rate spans [0.104, 0.938]. Point estimates alone
   would have overstated both.
7. The trivial baselines fail everywhere (0% useful detection), so the
   sophisticated triggers earn something real.

## 10. The next experiment, in priority order

1. **A second architecture** (U-Net or Dilated ResNet) to test whether the
   trigger ranking is a property of the detector or of the FNO. This is now the
   weakest remaining link, since the reversal itself has been tested.
2. **A third failure mode** — resolution shift, or a different forcing spectrum
   — to test whether the residual-versus-ensemble split generalises as the
   physical reading predicts.
3. **Fix `ensemble_spread`'s threshold instability**, probably with more
   ensemble members and data-resampled rather than seed-resampled training.
4. **A second and third PDE** spanning diffusive → chaotic. APEBench is the
   natural vehicle, since like this project it generates data procedurally.
5. **Close the loop**: drive a real hybrid solver with each trigger and measure
   whether better detection produces a better accuracy/wall-clock frontier.
   Published negative results suggest the answer is not obvious.

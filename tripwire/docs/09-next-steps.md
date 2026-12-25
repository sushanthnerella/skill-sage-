# Corrections and next steps

**Written 2026-12-25 after auditing the saved rollout scores against the
headline claims.** Three of those claims do not survive the audit. This
document leads with the corrections, because the next steps follow from them.

Nothing here is a new experiment: every number below comes from
`results/fno/rollouts.npz` and from re-timing the existing solver, both already
in the repository.

---

## Correction 1 — the "6× speedup" is backwards

Reported throughout: surrogate **6.0 ms/step** against solver **35.9 ms/step**,
a 6× speedup, "confirming the premise that makes surrogates interesting."

That compared the surrogate against a solver running an internal timestep
**30× smaller than its own stability limit**. Measured CFL was 0.016 against a
limit near 1 — the solver was being run far more conservatively than necessary,
and that conservatism was being billed as its cost.

Re-timed on the same trajectory, 200 recorded steps, error measured against the
dt = 1e-3 reference:

| | ms per recorded step | relative error at step 200 | CFL |
|---|---|---|---|
| FNO surrogate | 6.0 (idle) / 13.8 (loaded) | **0.168** | — |
| solver, dt = 1e-2 | 3.32 | 0.0031 | 0.15 |
| solver, dt = 2e-2 | 1.55 | 0.0065 | 0.30 |
| solver, dt = 5e-2 | **0.63** | **0.0169** | 0.76 |

The classical solver at dt = 5e-2 is roughly **ten times cheaper and ten times
more accurate** than the surrogate, and remains stable. At this resolution the
surrogate is not on the Pareto frontier at all — it is dominated outright.

This is precisely the objection the first novelty check surfaced and that I
recorded and then failed to apply to my own numbers: a published negative
result (arXiv:2608.23075) reports uncertainty gating producing a *net slowdown*
once the real runtime share is counted.

**What this invalidates:** the entire cost framing in `05-results.md` §7 —
"ensemble_spread triples the cost of the thing it monitors", "surrogate plus
monitor would cost 25 ms against the solver's 36 ms", and the claim that
`residual_ema` is "the clear recommendation" on cost-adjusted grounds. Those
comparisons are against a baseline that was handicapped.

**What survives:** the *relative* cost of detectors against each other
(`state_norm` 0.007 ms, `residual_ema` 0.47 ms, `ensemble_spread` 19.1 ms) is
measured directly and is unaffected. The claim that a detector's price belongs
next to its accuracy also survives — it is only the surrogate-versus-solver
denominator that was wrong.

**Why it happened:** `SolverConfig` defaults were copied from the FNO paper's
data-generation settings, where a small timestep is chosen for *ground-truth
fidelity*, and then reused unexamined as a *deployment baseline*. Those are
different jobs.

---

## Correction 2 — the headline reversal rests on degenerate alarms

I criticised `resolution_consistency` for posting a long lead while alarming
almost immediately, and wrote that "the lead is large because the alarm is
early, not because it is informative." I then failed to run that same check on
the two triggers in my headline reversal. Running it now:

| Trigger | Regime | Detection | Median alarm step | Latest alarm across all warned trajectories |
|---|---|---|---|---|
| `residual_ema` | R3 forcing | 1.000 | **step 2** | step 3 |
| `ensemble_spread` | R2 viscosity | 0.688 | **step 0** | **step 0** |
| `residual_ema` | R2 viscosity | 0.604 | step 129 | step 165 |
| `mahalanobis` | R2 viscosity | 0.062 | step 142 | step 178 |

`residual_ema` on R3 fires at step 2 of 200 on every trajectory. `ensemble_spread`
on R2 fires at step 0 on *every* warned trajectory without exception. Neither is
early warning of impending failure. Both are detecting **that the regime is
out-of-distribution from the first frame**, which is a different and much
easier task.

For `residual_ema` on R3 the mechanism is identifiable: the trigger evaluates
the PDE residual using the **training** forcing (`run_benchmark.py` passes R1's
forcing and viscosity), while R3 *is* a forcing shift. The residual is large
immediately because the forcing is wrong, not because the rollout is failing.

**What this invalidates:** the interpretation. "132 steps of lead" and "100%
detection with a median 129-step lead" describe an always-on alarm, not a
warning. The physical story I told — residual signals catch systematic physics
violation, ensemble signals catch unfamiliar inputs — is still *consistent*
with the data, but the evidence for it is much weaker than presented: both are
detecting regime identity at frame one.

**What survives:** the reversal as a *statistic* is unaffected — the interaction
interval and p-value are computed from detection rates, which are what they are.
And `residual_ema` on R2 (median alarm step 129, onset 152) does look like
genuine early warning. So the finding becomes narrower and more interesting:
**detection rate alone cannot distinguish early warning from immediate
out-of-distribution flagging, and the benchmark must separate them.**

The fix is a metric the harness does not currently compute: the distribution of
alarm *times*, and a rule that discards alarms firing before the surrogate has
plausibly degraded at all. `resolution_consistency` was caught by eye; the
others were not, because nothing automated looked.

---

## Correction 3 — calibration is far less stable than reported

`05-results.md` reports empirical false-alarm rates of 0.075–0.225 against a
0.1 target, from calibrating on the first 80 nulls. Recomputing on the *other*
80, and on all 160:

| Trigger | FAR, first 80 | FAR, last 80 | FAR, all 160 | R2 detection (first 80 / last 80 / all 160) |
|---|---|---|---|---|
| `residual_ema` | 0.175 | **0.025** | 0.094 | 0.604 / **0.375** / 0.500 |
| `ensemble_spread` | 0.225 | **0.050** | 0.094 | 0.688 / **0.167** / 0.229 |
| `resolution_consistency` | 0.163 | 0.075 | 0.094 | 0.125 / 0.062 / 0.125 |

A seven-fold swing in realised false-alarm rate, and detection rates moving by
a factor of four, purely from *which half of the null set* is used. The
bootstrap intervals did capture some of this — `ensemble_spread` on R2 was
reported as 0.688 [0.104, 0.938] — but the point estimates were presented with
far more confidence than that interval warrants.

Calibrating on **all 160** nulls gives an empirical FAR of 0.094 for every
trigger, against the 0.1 target: close to exact. My earlier decision to
calibrate on only half, to make the bootstrap match `run_benchmark`, made the
calibration *worse*. The right fix is the opposite one: calibrate on all 160 in
both places, and measure the realised rate by cross-fitting.

---

## What still stands

- The solver and its 9 physics checks. Unaffected.
- The data generation, the three regimes, and the fact that R1 never fails
  while R2/R3 always do. Unaffected.
- **Finding 1** (calibration protocol dominates reported detection rates) —
  strengthened, not weakened. Correction 3 is a second, sharper instance of it.
- **Finding 2** (AUROC does not identify usable detectors). The specific AUROC
  figures are inconsistent between documents — README says 0.71–0.76, results
  says 0.75–0.84 — and need reconciling, but the qualitative point stands:
  triggers with respectable AUROC warn of nothing in time.
- The bootstrap machinery and its 12 validation checks, including that it does
  not fire on data containing no reversal. Unaffected.
- The relative cost ranking of detectors. Unaffected.

---

## The new architecture (BLNO): current status and revised outlook

**Status: built, parameter-matched, never trained, never benchmarked.** 0 of 3
ensemble members exist. The code is complete and `band_limit` is verified
correct to machine precision against the solver's own dealiasing mask.

Two things from this audit change its outlook, both unfavourably:

1. **Correction 1 moves the goalposts.** If a properly-tuned classical solver
   is already 10× cheaper and 10× more accurate than the surrogate, then the
   axis that matters for any surrogate at this resolution is *speed*, not
   accuracy. BLNO is the **slowest** of the three (9.8 ms against 8.0 ms), so
   it moves in the wrong direction on the axis that now matters most.
2. **The novelty check already returned CROWDED** (McCabe et al. TMLR 2023 own
   the motivation, the placement and the target failure mode; CNO owns the
   band-limiting mechanism). Combined with (1), the architecture is not where
   the remaining value is.

The band-limiting *observation* remains genuinely interesting and is cheap to
report without any new architecture: FNO puts **54%** of its output energy
above a cutoff where the true solution has 3.6e-16, and U-Net puts **50%**.
That is a measurable, provable artifact, and it can be stated as a diagnostic
finding about existing architectures rather than as a proposal for a new one.

**Recommendation: do not train BLNO next.** Run the ablation that could deflate
it (output-only versus every-layer projection) only if the architecture thread
is resumed at all, and resume it only after the corrections above are settled.

---

## Next steps, in priority order

**1. Fix the surrogate-versus-solver baseline.** Re-time against a solver
tuned to a CFL near its stability limit, and state plainly that at 64×64 the
surrogate is dominated. Then decide whether the project's framing is "surrogate
deployment economics" (in which case this resolution is the wrong testbed and
it should move to 128² or 256², where the solver's cost grows and the
surrogate's advantage may reappear) or "detector comparison given a surrogate"
(in which case the cost framing should be dropped, not patched). *These are
different papers; pick one.* Half a day.

**2. Separate early warning from immediate OOD flagging.** Add alarm-time
distributions to the harness and a rule that discards alarms firing before any
measurable degradation. Re-run the reversal on the surviving alarms. This is
the experiment most likely to change what the project claims, and it needs no
new rollouts — the scores are saved. Half a day.

**3. Give `residual_ema` the regime's own forcing, as an ablation.** Its R3
behaviour is currently a forcing-mismatch detector. Running it both ways —
training forcing (deployment-realistic) and true forcing (failure-onset only) —
separates "the regime changed" from "the rollout is failing", which is exactly
the distinction correction 2 says the benchmark is missing. One hour.

**4. Calibrate on all 160 nulls everywhere**, with cross-fitting for the
realised rate. Removes the seven-fold instability in correction 3. One hour.

**5. Reconcile the inconsistent numbers across documents** — AUROC ranges,
5.8 vs 6.0 ms, 6.0× vs 6.2× — and soften two unsupported claims: "none of the
surveyed papers report [a calibration protocol]" and "more than most papers in
this area appear to use", neither of which was verified against full texts.
One hour.

**6. Only then**, if the architecture thread is resumed: finish U-Net's third
ensemble member and run the architecture × detector interaction. That claim is
still open and still the strongest available, but it is worth nothing if the
detectors it compares are measuring regime identity rather than failure onset.

---

## Process note

All three corrections were findable from data already in the repository, and
none required a new experiment. Two of them (the degenerate alarms, the
unexamined solver baseline) are failures to apply a check I had already
written down and applied elsewhere — I caught `resolution_consistency` firing
immediately and then did not test the triggers I was promoting, and I recorded
the Amdahl objection from the novelty check and then did not apply it to my own
timing.

The lesson is narrower than "be careful": **the checks that catch a favourable
result are the ones that have to be automated**, because the incentive to run
them by hand disappears exactly when they would matter most. Alarm-time
reporting and a CFL-tuned baseline both belong in the harness, not in a
reviewer's hands.

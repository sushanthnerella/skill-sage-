# Build journal

Chronological record of the build, including the dead ends. Kept because the
mistakes are more instructive than the successes, and because a later reader
(including the author) will otherwise repeat them.

Session date: 2026-12-24. Environment: cloud container, 4 CPU cores, 15 GB
RAM, no GPU, restricted network.

---

## 1. Project selection

Four candidate projects were weighed: satellite cloud removal, a crop-yield
digital twin, forensic 3D scene reconstruction, and clinical-trial failure
prediction. Neural PDE surrogates emerged later as a fifth option and won on a
single criterion that overrides the others at this scale: **the ground truth is
free and unlimited**, because it is produced by running a classical solver. Most
student research projects die on data acquisition. This one structurally cannot.

The repository already contained a complete design for the forensic project
(FORGE-3D, ~2,400 lines of PRD and design docs, no code). It was left untouched
on `main`.

## 2. Solver first, and the reason

The solver was built before anything else, because every later claim rests on
it. A bug in the spectral bookkeeping would not crash — it would produce a
plausible but wrong dataset, and every downstream result would be quietly
invalid.

So the solver is validated against **physics properties**, not software
assertions:

| Property | Measured |
|---|---|
| Spectral differentiation exact for band-limited fields | 1.8e-13 |
| Recovered velocity divergence-free | 2.8e-14 |
| curl(u) round-trips to vorticity | 4.6e-15 |
| Inviscid unforced enstrophy conservation | 0.002% drift / 1000 steps |
| Viscous unforced run dissipates monotonically | 0.0515 → 0.0082 |
| Forced run reaches statistical steady state | 0.164 ± 25.6% |

All 9 checks passed on the first run. The enstrophy test is the important one:
it is the sharpest available probe of the nonlinear advection term, where a
sign error or a dealiasing mistake would show up immediately.

## 3. The pivot — the most important event in the build

**Two adversarial literature searches were run before any model was trained.**
The novelty check was instructed to *kill* the idea rather than support it.

It did. The original design — neural operator + error estimator +
threshold-triggered classical correction — is published at least twice in
substantially that form:

- **arXiv:2512.19643 (ANCHOR)**, Dec 2025: same architecture, same data-free
  residual-EMA estimator, same threshold trigger, same correct-and-resume loop,
  same cost/accuracy dial. It even pre-empts the "fires before blowup"
  sub-claim.
- **HyPER, ICLR 2025 (arXiv:2503.10048)**: the learned-gate variant, peer
  reviewed at a top venue a year earlier.

Both were **independently re-verified by direct search** before acting, because
the agent report flagged that it could not fetch full texts and several of its
arXiv IDs looked malformed. Titles, venues, authors and mechanisms confirmed.

The project had been named ANCHOR before this was discovered. That coincidence
is a useful reminder: an idea feeling original is not evidence that it is.

**Timing mattered enormously.** The check cost about ten minutes and ran before
any model existed. Had it run after a working prototype — the more natural
order, and the order originally planned — the sunk cost would have made an
honest pivot far harder. Run the adversarial search first.

The replacement is recorded in `00-pivot-decision.md`: the mechanism is
crowded, but the *evaluation* of the mechanism is empty. At least eight
incompatible trigger signals are in print and nobody has compared them. The
field also makes early-warning claims without early-warning metrics — lead time
at a fixed false-alarm rate appears nowhere, while being standard practice in
plasma disruption prediction, robot-policy failure monitoring and change-point
detection.

Nothing built before the pivot was wasted. The new project needs *more* of the
same infrastructure; only the hybrid controller — the already-published part —
was dropped.

## 4. Data generation

Six splits, 313 MB, 5.1 minutes on 4 cores. Three regimes with clean
separation in enstrophy: 0.34 (in-distribution) / 0.68 (viscosity shift) /
0.95 (forcing shift). Max CFL 0.029 against a limit of ~1, so every trajectory
sits far inside the stability region.

Two decisions worth recording:

- **Warm-up of 5 time units before recording.** A Gaussian random field is not
  a physically realised flow — right spectrum, no coherent vortex structure.
  Training on the transient would teach relaxation rather than turbulence.
- **Seeds derived from `(split_name, index)`** via SHA-256, so the dataset
  regenerates bit-for-bit and splits can be regenerated independently. The
  `.npz` files are gitignored; reproducing them needs no download.

## 5. Dead end: the surrogate was too easy to train

First training run hit the early-stopping target after **a single epoch**
(validation relative L2 = 0.00153). The stopping threshold had been set to
0.02, which was far too lenient.

The immediate worry was that the task was degenerate — that the model was
simply copying its input, since with a recorded timestep of 0.1 the field
barely changes between frames. So the **identity baseline** was measured:
predicting `w(t+dt) = w(t)` gives relative L2 of **0.00983**.

The surrogate at 0.00153 is therefore **6.4× better than copying**. The task is
real, not degenerate. This check should have been written before training
rather than after; measuring the trivial baseline is the cheapest possible
guard against a meaningless benchmark.

Retrained with a tighter target (0.0006) over 8 epochs to get a properly
converged model, after verifying that failures still occur.

## 6. The behaviour the benchmark depends on

Rollout from the first trained model, 200 steps:

| Regime | err@200 | corr@200 | onset (L2 > 0.3) | onset (corr < 0.8) |
|---|---|---|---|---|
| R1 in-distribution | 0.242 | 0.975 | never | never |
| R2 viscosity shift | 0.835 | 0.576 | step 73 | step 140 |
| R3 forcing shift | 0.922 | 0.437 | step 61 | step 146 |

Exactly the structure the benchmark needs:

- **R1 never fails** → a clean null set for false-alarm calibration. This was
  designed for but not guaranteed; had the surrogate failed in-distribution,
  there would have been no healthy trajectories to calibrate against.
- **R2 and R3 fail mid-rollout** → room for lead time to be positive. A failure
  at step 5 would leave nothing to detect in advance.
- **The two failure definitions disagree by nearly 2×** (73 vs 140 on R2).
  This was hypothesised in the PRD and is now observed. It is a finding, not a
  nuisance: which definition is used changes what "early warning" means, so
  both are reported.

## 7. Verifying the measuring instrument

The benchmark's entire claim is that it measures detection properly, so the
evaluation code was tested against analytically known answers rather than
against its own earlier output. 26/26 checks pass. The decisive ones:

- A synthetic trigger planted to rise **exactly 20 steps before onset** is
  measured at **20 steps of lead**.
- A pure-noise trigger scores **0.570 AUROC** — chance. If this had scored
  high, the benchmark would have been rewarding randomness.
- Threshold calibration is **monotone** in the false-alarm budget, and the
  realised rate on held-out nulls tracks the target (0.225 vs 0.25).
- AUROC handles ties correctly (constant scores → exactly 0.5), which matters
  because triggers saturate in practice.
- The onset rule rejects transient excursions and only fires on permanent ones.

## 8. The second dead end: the first results were wrong

The first full benchmark run used 16 null trajectories for threshold
calibration — 8 to fit, 8 to measure the realised false-alarm rate. It produced
a clean, quotable headline: the two best triggers each caught 94% of failures.

The limitation was noticed while writing it up rather than while running it.
With 8 calibration trajectories the achievable false-alarm granularity is
1/8 = 0.125, so a **0.1 target cannot be represented at all**. The measured
false-alarm rates confirmed it: 0.25–0.375 against a 0.1 target. The thresholds
were simply too permissive, and detection looked correspondingly good.

Regenerating with 160 nulls (7 minutes of compute) and rerunning:

| Trigger | 16 nulls | 160 nulls |
|---|---|---|
| `ensemble_spread` | 94% | 62.5% |
| `residual_ema` | 94% | 50% |

Empirical false-alarm rates improved from 0.25–0.375 to 0.075–0.225.

**The 94% was an artifact of miscalibration**, and it would have been the
headline number. This is now Finding 1 in the results rather than a footnote,
because it generalises: every published claim in this area has the form "our
trigger detects failure early," and none of the surveyed papers reports how its
threshold was calibrated or on how much held-out null data. If 16 nulls inflate
detection by 50%, those claims are not interpretable.

The lesson is the same one as §3, in a different costume: the cheap rigour
check — here, *is my false-alarm budget even representable at this sample
size?* — pays for itself many times over, and is easiest to skip precisely when
the results already look good.

A residual overshoot remains (0.225 against 0.1 for the costliest triggers).
The alarm rule uses 2-step persistence while calibration takes the highest
level sustained for 2 steps, and the two are not exactly dual under a bounded
sample. Recorded as an open item rather than quietly smoothed over.

## 9. Environment notes

- `download.pytorch.org` is blocked by the network policy; the PyPI fallback
  works and installs a CUDA build that runs fine on CPU.
- `zenodo.org` is blocked. Nothing depends on it, so no host allowance was
  requested. Full reachability table in `03-dataset-access-log.md`.
- Measured costs on this machine: classical solver **35.9 ms** per recorded
  step, surrogate **5.8 ms** — a **6.2× speedup**, confirming the premise that
  makes surrogates interesting at all.

## 10. Open items

- Only one PDE. Extending to Burgers and Kuramoto-Sivashinsky would span the
  diffusive → chaotic axis; APEBench is the natural vehicle, since like this
  project it generates data procedurally rather than shipping files.
- Only one surrogate architecture. The literature repeatedly finds U-Nets beat
  FNO on 2D long rollouts, so model-agnosticism is untested here.
- The ensemble is three members trained from different seeds on identical data.
  That captures initialisation variance only, not data variance.
- No closing of the loop: the best trigger is never actually used to drive a
  hybrid solver. Whether better detection translates into a better
  accuracy/wall-clock frontier is left open, and is the obvious next study.

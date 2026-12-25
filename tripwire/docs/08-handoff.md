# Handoff

**Written 2026-12-25, on request, after stopping work mid-run.**

> **Superseded in part.** A later audit overturned three findings this document
> summarises. Read [`09-next-steps.md`](09-next-steps.md) alongside it. The
> inventory of what is built and what is half-done below remains accurate.

State of the project, what is finished and trustworthy, what is half-finished
and exactly where it stopped, and the commands to resume. Everything described
here is committed and pushed to `claude/vigilant-fermat-azkl91`.

---

## 1. One-paragraph summary

TRIPWIRE is a benchmark that treats **failure-onset detection for neural PDE
surrogate rollouts as a detection problem** — comparing seven published trigger
signals on identical rollouts, calibrated to identical false-alarm budgets, and
reporting lead time at a fixed false-alarm rate, which this literature claims
and never measures. The FNO arm is **complete and the findings are solid**,
including a statistically confirmed reversal. A three-architecture extension
(FNO / U-Net / BLNO) is **partly built and not yet run**.

---

## 2. Finished and trustworthy

### Infrastructure
- **Pseudo-spectral Navier-Stokes solver**, validated against 9 physics
  properties (enstrophy conservation to 0.002%, divergence-free velocity to
  2.8e-14, spectral differentiation exact to 1.8e-13). This is the ground
  truth everything else rests on.
- **Dataset**, self-generated, no download: 6 splits, 313 MB + 482 MB
  calibration. `train` 32 / `val` 8 / `calib` 160 / `test_R1` `test_R2`
  `test_R3` 48 each. Reproducible bit-for-bit from seeds.
- **Three architectures** behind one interface, parameter-matched within 6%:
  FNO 926,177 · U-Net 941,761 · BLNO 888,665.
- **Seven triggers** behind one streaming interface, with per-call cost
  accounting.
- **Detector evaluation**: threshold calibration on held-out nulls, lead time,
  AUROC/AP, all with bootstrap intervals.
- **47 tests pass**: 9/9 solver physics, 26/26 metrics, 12/12 bootstrap.

### Results (FNO only)
Full benchmark over 304 trajectories × 200 steps × 7 triggers, with 4000-replicate
bootstrap intervals. Four findings, written up in `05-results.md`:

1. **Calibration protocol dominates reported detection rates.** 16 nulls →
   apparent 94% detection; 160 nulls → 60–69%. The difference is entirely the
   honesty of the threshold.
2. **AUROC does not identify usable detectors.** Four triggers score AUROC
   0.75–0.84 while warning of *zero* failures in time.
3. **The regime reversal is statistically confirmed**, p = 0.0 under both
   failure definitions. Under the L2 rule it is a full sign flip with both arms
   individually significant; under the correlation rule the interaction is
   decisive even though the R2 arm alone is not.
4. **Lead time is gameable**, so all three numbers must be read together.

### Documentation
`00-pivot-decision` (the first design was killed by a literature check — read
this first), `01-PRD`, `02-physics-primer` (written as learning material),
`03-dataset-access-log`, `04-build-journal` (every dead end), `05-results`,
`06-bibliography` (verification level per citation), `07-architectures`
(including the novelty check on BLNO).

---

## 3. Half-finished, and exactly where it stopped

### Training
| Architecture | Models trained | Status |
|---|---|---|
| **FNO** | 3 of 3 | **complete** — val 0.00066 / 0.00063 / 0.00063 |
| **U-Net** | 2 of 3 | `surrogate.pt` (0.00117), `ensemble_1.pt` (0.00110). **`ensemble_2.pt` missing** |
| **BLNO** | 0 of 3 | **not started** |

`ensemble_spread` needs at least two members, so U-Net could be benchmarked as
it stands with a two-member ensemble — but that would not be comparable to
FNO's three-member ensemble, and `ensemble_spread` is one of the two triggers
in the headline reversal. **Train the third member before benchmarking U-Net.**

### Written but never executed
- `experiments/compare_architectures.py` — the cross-architecture comparison
  and the architecture × detector interaction test. **Syntactically complete,
  never run**, because no second architecture has benchmark results yet.
- `run_all.sh` — rewritten for the three-architecture layout
  (`checkpoints/<arch>/`, `results/<arch>/`). **The new form has not been run
  end to end.** The FNO results were moved into `results/fno/` to match it.

### Not attempted at all
Three experiments the novelty check says the architecture claim owes a
reviewer, listed in `07-architectures.md` §4:

1. **McCabe's learnable filter and a CNO-style oversampled activation as
   head-to-head baselines.** Without these, any BLNO claim is desk-rejectable
   as "CNO plus McCabe."
2. **The `band_limit_activations=False` ablation**, separating output-only
   projection from every-layer projection. The config flag exists and is
   wired; the run was never done. If output-only recovers most of the gain,
   BLNO's contribution collapses to a one-line output mask — so this is the
   experiment most likely to deflate the idea, which is why it should be run
   early.
3. **A cutoff-mismatch sweep**, varying the assumed band away from the true
   2/3. Without it, the benefit is arguably an artifact of a solver-specific
   dataset.

---

## 4. The most important thing to know before continuing

**The novelty check on BLNO came back CROWDED, one step from dead**, and it was
run before training rather than after. Full record in `07-architectures.md`.

- McCabe et al. (TMLR 2023, arXiv:2306.10619) share BLNO's motivation
  verbatim, its placement (filters after every nonlinearity), and its target
  failure mode — and explicitly argue *against* a fixed cutoff in favour of a
  learned filter.
- CNO (NeurIPS 2023) band-limits around every activation with the output
  band-limited by construction. ReNO (NeurIPS 2023) supplies the theory.

What survives is narrow: the cutoff here is **read off the data-generating
solver** rather than chosen, so above-band content is *provably artifact rather
than approximation error* — a distinction this literature does not draw.

**So do not write BLNO up as a novel architecture.** The check also found that
the **architecture × detector interaction is OPEN** and is the stronger claim
by a wide margin: no published work crosses architecture × detector as the
experimental variable. That is what `compare_architectures.py` was built to
test, and it is where the remaining value is.

A rank reversal across architectures is the result that matters. A magnitude
difference is a table. The script says so explicitly when no reversal is found.

---

## 5. Resuming

All commands from `tripwire/`, with `PYTHONPATH=src`.

Finish U-Net's ensemble (about 9 minutes):

```bash
PYTHONPATH=src python3 -m tripwire.train --arch unet --ensemble 3 --epochs 8
```

Train BLNO (about 30 minutes; `--ensemble 3` retrains all members):

```bash
PYTHONPATH=src python3 -m tripwire.train --arch blno --ensemble 3 --epochs 8
```

Benchmark each new architecture (about 45 minutes each):

```bash
PYTHONPATH=src python3 experiments/run_benchmark.py --checkpoints checkpoints/unet --out results/unet/benchmark.json --steps 200 --fars 0.05 0.1 0.25
```

Then the comparison and the interaction test (seconds):

```bash
PYTHONPATH=src python3 experiments/compare_architectures.py --archs fno unet blno --regime test_R2 --onset corr --far 0.1
```

Or everything, resuming whatever is already done:

```bash
cd tripwire && ./run_all.sh
```

Training is the only expensive step that cannot be re-used; the benchmark saves
raw per-trajectory scores to `results/<arch>/rollouts.npz`, so any re-analysis
under a different budget, onset rule or trigger pair is instant.

---

## 6. Known rough edges

- **`training_summary.json` for U-Net was never written**, because the run was
  stopped before the loop finished. The checkpoints themselves each carry their
  own history, so nothing is lost; re-running training regenerates it.
- **U-Net is 1.8× behind FNO on one-step error** at equal budget (0.00117 vs
  0.00066), which is a real result but confounded with training budget. It had
  not converged as flatly as FNO. If U-Net rollouts turn out to fail
  in-distribution, the null set breaks for that architecture and the
  comparison needs a longer U-Net training run rather than a caveat.
- **Residual calibration overshoot** persists from the FNO run: empirical
  false-alarm rates reach 0.225 against a 0.1 target for the costliest
  triggers, because the 2-step persistence alarm rule and the calibration
  statistic are not exactly dual under a bounded sample.
- **Trained checkpoints are gitignored** (18 MB) and live only in this
  container, so the partly-trained U-Net does not survive a fresh checkout.
  Training is seeded and deterministic, so it is reproducible by re-running
  the command, but it is not recoverable as data.
- **`zenodo.org` is blocked** by this environment's network policy. Nothing
  depends on it.

---

## 7. If only one thing gets done next

Run the **`band_limit_activations=False` ablation** on BLNO before investing in
the full three-architecture benchmark:

```bash
PYTHONPATH=src python3 -m tripwire.train --arch blno --ensemble 3 --epochs 8 --set band_limit_activations=false --out checkpoints/blno_outputonly
```

It is the cheapest experiment that can deflate the idea, and knowing early
whether every-layer projection earns its keep decides whether the architecture
work is worth continuing at all.

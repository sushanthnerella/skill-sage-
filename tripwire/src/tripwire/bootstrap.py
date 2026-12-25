"""Bootstrap confidence intervals for the detector comparison.

The point estimates in `metrics.py` say which trigger looked better on the
trajectories we happened to run. This module says whether that difference
would survive running different trajectories.

What is resampled, and why both
-------------------------------
Each replicate resamples **two** things with replacement:

1. **Test trajectories**, within each regime -- the obvious source of
   sampling error.
2. **Null (calibration) trajectories** -- less obvious and easy to forget.
   Every trigger's alarm threshold is estimated from a finite null set, so the
   threshold is itself a random quantity. Holding it fixed while resampling
   the test set would treat an estimated threshold as if it were known, and
   would produce intervals that are too narrow. Since the headline claim of
   this benchmark is specifically about comparison *at a matched false-alarm
   rate*, understating threshold uncertainty would undercut the one thing the
   project is for.

The reversal statistic
----------------------
The claim under test is not "trigger A beats trigger B". It is that the
*ordering flips* between two failure modes -- which is an interaction, and has
to be tested as one:

    d_1       = D(A, regime_1) - D(B, regime_1)
    d_2       = D(A, regime_2) - D(B, regime_2)
    reversal  = d_1 - d_2

where D is the useful-detection rate (share of failures warned *before* onset).
A reversal interval that excludes zero means the flip is not sampling noise. It
is possible for both d_1 and d_2 to have intervals overlapping zero while the
reversal does not, which is precisely why the interaction is the right test and
why comparing two separate intervals by eye is not.

Making this cheap
-----------------
A naive implementation re-runs the alarm logic inside every replicate, which
is millions of passes over the score series. Instead each (trigger,
trajectory) pair is reduced once to sufficient statistics, after which a
replicate is pure array arithmetic:

- ``sustained[i] = min(scores[i : i+persistence])`` -- the level held for the
  persistence window, so a threshold is crossed at ``i`` exactly when
  ``sustained[i] > T``.
- ``runmax = cumulative max of sustained`` -- non-decreasing, so the first
  alarm index at threshold ``T`` is ``(runmax <= T).sum()``, vectorised across
  trajectories with no search loop.
- ``pre_onset_max = max(sustained[:onset])`` -- a trajectory is warned *in
  time* at threshold ``T`` precisely when ``pre_onset_max > T``. One scalar
  per trajectory decides useful detection, which is what makes 4000 replicates
  affordable.
- ``null_stat = max(sustained)`` over each null trajectory -- resampling these
  and taking a quantile reproduces :func:`metrics.calibrate_threshold` exactly.

Intervals are percentile bootstrap. For a bounded statistic like a detection
rate the percentile interval respects the [0, 1] range automatically, and at
this sample size the refinement from BCa is not worth the extra machinery or
the extra ways to get it wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "TriggerStats",
    "summarise_trigger",
    "BootstrapResult",
    "bootstrap_rates",
    "bootstrap_reversal",
    "percentile_ci",
]


# --------------------------------------------------------------------------
# Sufficient statistics
# --------------------------------------------------------------------------


def _sustained(scores: np.ndarray, persistence: int) -> np.ndarray:
    """Level sustained for ``persistence`` consecutive steps, per start index."""
    scores = np.asarray(scores, dtype=float)
    if persistence <= 1:
        return scores
    if len(scores) < persistence:
        return np.full(1, scores.min())
    windows = np.lib.stride_tricks.sliding_window_view(scores, persistence)
    return windows.min(axis=1)


@dataclass
class TriggerStats:
    """Per-trigger sufficient statistics for one regime, plus its null set."""

    name: str
    runmax: np.ndarray
    """Running max of the sustained series, shape ``(n_traj, n_windows)``."""

    pre_onset_max: np.ndarray
    """Highest sustained level strictly before onset, shape ``(n_traj,)``."""

    onsets: np.ndarray
    """Ground-truth onset index per trajectory, shape ``(n_traj,)``."""

    null_stat: np.ndarray
    """Highest sustained level per null trajectory, shape ``(n_null,)``."""

    def detection_and_lead(
        self, traj_idx: np.ndarray, threshold: float
    ) -> tuple[float, float]:
        """Useful-detection rate and median useful lead for a resample.

        "Useful" means the alarm fired strictly before onset. An alarm after
        onset is not counted as a detection here: operationally it buys
        nothing, and counting it would flatter a detector that is reliably
        too slow.
        """
        warned = self.pre_onset_max[traj_idx] > threshold
        rate = float(warned.mean()) if traj_idx.size else float("nan")
        if not warned.any():
            return rate, float("nan")

        rows = traj_idx[warned]
        # runmax is non-decreasing along each row, so counting entries at or
        # below the threshold gives the first crossing index directly.
        alarm = (self.runmax[rows] <= threshold).sum(axis=1)
        lead = self.onsets[rows] - alarm
        lead = lead[lead > 0]
        return rate, (float(np.median(lead)) if lead.size else float("nan"))


def summarise_trigger(
    name: str,
    failing_scores: list[np.ndarray],
    failing_onsets: list[int],
    null_scores: list[np.ndarray],
    persistence: int = 2,
) -> TriggerStats:
    """Reduce raw score series to the statistics the bootstrap needs.

    Trajectories that never failed (``onset < 0``) are dropped: the reversal is
    about detection *of failures*, and a trajectory with no failure has no
    onset to be early or late relative to.
    """
    keep = [i for i, o in enumerate(failing_onsets) if o >= 0]
    if not keep:
        raise ValueError(f"trigger {name}: no failing trajectories")

    sustained = [_sustained(failing_scores[i], persistence) for i in keep]
    width = min(len(s) for s in sustained)
    sustained_arr = np.stack([s[:width] for s in sustained])
    runmax = np.maximum.accumulate(sustained_arr, axis=1)

    onsets = np.array([failing_onsets[i] for i in keep], dtype=int)
    pre_onset = np.empty(len(keep), dtype=float)
    for row, onset in enumerate(onsets):
        cut = min(onset, width)
        # A trajectory whose onset is at step 0 cannot be warned in time at
        # all; -inf makes that explicit rather than letting it pass at a low
        # threshold.
        pre_onset[row] = sustained_arr[row, :cut].max() if cut > 0 else -np.inf

    null_stat = np.array(
        [_sustained(s, persistence).max() for s in null_scores], dtype=float
    )

    return TriggerStats(
        name=name,
        runmax=runmax,
        pre_onset_max=pre_onset,
        onsets=onsets,
        null_stat=null_stat,
    )


# --------------------------------------------------------------------------
# Intervals
# --------------------------------------------------------------------------


def percentile_ci(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval, ignoring non-finite replicates.

    Replicates can be non-finite when a resample contains no detected failure
    and the median lead is therefore undefined. Dropping them is reported
    alongside the interval via ``n_valid`` so the reader can see how often it
    happened.
    """
    finite = samples[np.isfinite(samples)]
    if finite.size < 2:
        return float("nan"), float("nan")
    lo = float(np.percentile(finite, 100 * alpha / 2))
    hi = float(np.percentile(finite, 100 * (1 - alpha / 2)))
    return lo, hi


@dataclass
class BootstrapResult:
    """A point estimate with its bootstrap interval."""

    point: float
    lo: float
    hi: float
    n_valid: int
    n_boot: int
    extra: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"{self.point:.3f} [{self.lo:.3f}, {self.hi:.3f}]"

    def to_dict(self) -> dict:
        d = {
            "point": None if not np.isfinite(self.point) else round(self.point, 4),
            "ci_lo": None if not np.isfinite(self.lo) else round(self.lo, 4),
            "ci_hi": None if not np.isfinite(self.hi) else round(self.hi, 4),
            "n_valid_replicates": self.n_valid,
            "n_boot": self.n_boot,
        }
        d.update(self.extra)
        return d


def _threshold(null_stat: np.ndarray, target_far: float) -> float:
    """Threshold admitting ``target_far`` of null trajectories.

    Mirrors :func:`metrics.calibrate_threshold` exactly, on the reduced
    statistic.
    """
    if target_far <= 0.0:
        return float("inf")
    return float(np.quantile(null_stat, 1.0 - target_far, method="higher"))


def bootstrap_rates(
    stats: TriggerStats,
    target_far: float,
    n_boot: int = 4000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, BootstrapResult]:
    """Bootstrap the useful-detection rate and median lead for one trigger."""
    rng = np.random.default_rng(seed)
    n_traj = len(stats.onsets)
    n_null = len(stats.null_stat)

    point_thr = _threshold(stats.null_stat, target_far)
    point_rate, point_lead = stats.detection_and_lead(
        np.arange(n_traj), point_thr
    )

    rates = np.empty(n_boot)
    leads = np.empty(n_boot)
    for b in range(n_boot):
        null_idx = rng.integers(0, n_null, n_null)
        thr = _threshold(stats.null_stat[null_idx], target_far)
        traj_idx = rng.integers(0, n_traj, n_traj)
        rates[b], leads[b] = stats.detection_and_lead(traj_idx, thr)

    rate_lo, rate_hi = percentile_ci(rates, alpha)
    lead_lo, lead_hi = percentile_ci(leads, alpha)
    return {
        "useful_detection_rate": BootstrapResult(
            point_rate, rate_lo, rate_hi, int(np.isfinite(rates).sum()), n_boot
        ),
        "median_useful_lead": BootstrapResult(
            point_lead, lead_lo, lead_hi, int(np.isfinite(leads).sum()), n_boot
        ),
    }


def bootstrap_reversal(
    stats_a_r1: TriggerStats,
    stats_b_r1: TriggerStats,
    stats_a_r2: TriggerStats,
    stats_b_r2: TriggerStats,
    target_far: float,
    n_boot: int = 4000,
    alpha: float = 0.05,
    seed: int = 0,
    shared_trajectories: bool = False,
) -> dict[str, BootstrapResult]:
    """Test whether the ordering of two triggers flips between two conditions.

    ``stats_a_r1`` and ``stats_b_r1`` are triggers A and B on regime 1;
    ``*_r2`` the same two on regime 2.

    Within a replicate the **same resampled null set** is used for both
    regimes, because in deployment one calibration set fixes the threshold and
    the trigger then meets whatever regime arrives. Resampling the nulls
    independently per regime would add variance that does not exist in the
    situation being modelled.

    Trajectory resampling is *paired* across the two triggers within a
    condition, because both triggers scored the same rollouts. Breaking that
    pairing would discard the fact that the comparison is matched and would
    inflate the interval on the difference.

    Across conditions the treatment depends on what varies:

    - ``shared_trajectories=False`` (default): the two conditions are different
      *regimes*, i.e. genuinely separate draws of trajectories, so their
      indices are resampled independently.
    - ``shared_trajectories=True``: the two conditions are two *architectures*
      evaluated on the identical trajectory set. Then the resample must be
      shared, because the comparison is matched on trajectories just as it is
      matched on triggers. Resampling independently would throw that pairing
      away and widen the interval for no reason. Onsets may still differ
      between the two conditions -- different surrogates fail at different
      steps on the same ground truth -- which is handled, since each
      ``TriggerStats`` carries its own onsets.

    Also returns a two-sided bootstrap p-value: twice the smaller tail mass on
    either side of zero, which is the usual percentile-bootstrap analogue of a
    test against no interaction.
    """
    rng = np.random.default_rng(seed)
    n_r1 = len(stats_a_r1.onsets)
    n_r2 = len(stats_a_r2.onsets)
    n_null = len(stats_a_r1.null_stat)

    if len(stats_b_r1.onsets) != n_r1 or len(stats_b_r2.onsets) != n_r2:
        raise ValueError(
            "paired bootstrap requires both triggers to be scored on the same "
            "trajectories within each regime"
        )

    if shared_trajectories and n_r1 != n_r2:
        raise ValueError(
            "shared_trajectories requires both conditions to cover the same "
            f"trajectory set, got {n_r1} and {n_r2}"
        )

    def _rates(idx_null: np.ndarray, idx_r1: np.ndarray, idx_r2: np.ndarray):
        out = []
        for st, idx in (
            (stats_a_r1, idx_r1), (stats_b_r1, idx_r1),
            (stats_a_r2, idx_r2), (stats_b_r2, idx_r2),
        ):
            thr = _threshold(st.null_stat[idx_null], target_far)
            out.append(st.detection_and_lead(idx, thr)[0])
        return out

    a1, b1, a2, b2 = _rates(
        np.arange(n_null), np.arange(n_r1), np.arange(n_r2)
    )
    point_d1, point_d2 = a1 - b1, a2 - b2
    point_rev = point_d1 - point_d2

    d1 = np.empty(n_boot)
    d2 = np.empty(n_boot)
    for b in range(n_boot):
        idx_null = rng.integers(0, n_null, n_null)
        idx_r1 = rng.integers(0, n_r1, n_r1)
        idx_r2 = idx_r1 if shared_trajectories else rng.integers(0, n_r2, n_r2)
        ra1, rb1, ra2, rb2 = _rates(idx_null, idx_r1, idx_r2)
        d1[b] = ra1 - rb1
        d2[b] = ra2 - rb2

    rev = d1 - d2
    finite = rev[np.isfinite(rev)]
    if finite.size:
        tail = min((finite <= 0).mean(), (finite >= 0).mean())
        p_value = float(min(1.0, 2.0 * tail))
    else:
        p_value = float("nan")

    d1_lo, d1_hi = percentile_ci(d1, alpha)
    d2_lo, d2_hi = percentile_ci(d2, alpha)
    rev_lo, rev_hi = percentile_ci(rev, alpha)

    return {
        "diff_regime_1": BootstrapResult(
            point_d1, d1_lo, d1_hi, int(np.isfinite(d1).sum()), n_boot
        ),
        "diff_regime_2": BootstrapResult(
            point_d2, d2_lo, d2_hi, int(np.isfinite(d2).sum()), n_boot
        ),
        "reversal": BootstrapResult(
            point_rev, rev_lo, rev_hi, int(finite.size), n_boot,
            extra={"bootstrap_p_value": round(p_value, 5)},
        ),
    }

"""Detector evaluation: the part of this project that does not exist upstream.

The neural-operator literature evaluates trigger signals, when it evaluates
them at all, by showing that the signal correlates with the true error. That is
not an evaluation of a detector. A detector is defined by what it does at a
decision threshold, and comparing two detectors is only meaningful once both
are held to the same false-alarm budget.

This module implements the standard the benchmark imports from fields that
already learned this -- plasma disruption prediction, robot-policy failure
monitoring, change-point detection:

1. **Calibrate** every trigger's threshold on held-out *null* trajectories, to
   a common false-alarm rate. Nothing is tuned on the test split.
2. **Lead time**: on failing trajectories, how many steps of warning does the
   alarm actually give? Reported as a distribution, since the mean of a
   bimodal "either 40 steps or none at all" is meaningless.
3. **Detection curves**: AUROC and average precision for "will fail within the
   next *h* steps", swept over *h*.
4. **Cost**: measured wall-clock per trigger per step, so accuracy is never
   reported without its price.

A false alarm is counted **per trajectory**, not per step: a detector that
fires once on a healthy trajectory has already cost a spurious solver call, and
counting per step would let a detector that fires constantly on one trajectory
look better than one that fires once on many. This follows the
"false alarms per negative shot" convention from disruption prediction.

AUROC and average precision are implemented here rather than imported, to keep
the dependency list to numpy/torch and to make the tie handling explicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "auroc",
    "average_precision",
    "calibrate_threshold",
    "first_alarm",
    "TriggerEvaluation",
    "evaluate_trigger",
]


# --------------------------------------------------------------------------
# Ranking metrics
# --------------------------------------------------------------------------


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve, via the rank-sum identity.

    Ties receive averaged ranks, which is the correct treatment when a trigger
    saturates (several steps sharing an identical extreme score). Returns NaN
    when one class is absent, since AUROC is undefined there.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(bool)

    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]

    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0  # 1-based averaged rank
        i = j + 1

    rank_sum = ranks[labels].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve).

    Reported alongside AUROC because the positive class here is rare -- only a
    short window before onset counts as positive -- and AUROC is optimistic on
    imbalanced problems.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(bool)

    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]

    tp = np.cumsum(sorted_labels)
    precision = tp / np.arange(1, len(sorted_labels) + 1)
    return float((precision * sorted_labels).sum() / n_pos)


# --------------------------------------------------------------------------
# Threshold calibration
# --------------------------------------------------------------------------


def first_alarm(scores: np.ndarray, threshold: float, persistence: int = 1) -> int:
    """First step at which the score stays above ``threshold`` for
    ``persistence`` consecutive steps. Returns -1 if it never does.

    Requiring persistence is standard practice in deployed alarm systems and
    cheaply suppresses single-step spikes. ``persistence=1`` recovers the plain
    threshold rule.
    """
    scores = np.asarray(scores, dtype=float)
    if persistence <= 1:
        hits = np.flatnonzero(scores > threshold)
        return int(hits[0]) if hits.size else -1

    above = scores > threshold
    run = 0
    for i, flag in enumerate(above):
        run = run + 1 if flag else 0
        if run >= persistence:
            return int(i - persistence + 1)
    return -1


def calibrate_threshold(
    null_scores: list[np.ndarray],
    target_far: float,
    persistence: int = 1,
) -> float:
    """Pick the threshold giving ``target_far`` false alarms per null trajectory.

    ``null_scores`` is one score series per *healthy* trajectory. The threshold
    is the quantile of per-trajectory running maxima such that the desired
    fraction of trajectories raise at least one alarm.

    With ``persistence > 1`` the per-trajectory statistic is the highest level
    sustained for that many consecutive steps, which is the correct dual of the
    alarm rule in :func:`first_alarm`.

    Returns ``+inf`` when ``target_far`` is 0, i.e. never alarm.
    """
    if not 0.0 <= target_far <= 1.0:
        raise ValueError(f"target_far must be in [0, 1], got {target_far}")
    if target_far == 0.0:
        return float("inf")

    statistics = []
    for scores in null_scores:
        scores = np.asarray(scores, dtype=float)
        if persistence <= 1:
            statistics.append(scores.max())
        else:
            # Highest level sustained for `persistence` consecutive steps:
            # the max over windows of the window-minimum.
            if len(scores) < persistence:
                statistics.append(scores.max())
                continue
            windows = np.lib.stride_tricks.sliding_window_view(scores, persistence)
            statistics.append(windows.min(axis=1).max())

    statistics = np.asarray(statistics, dtype=float)
    # Threshold exceeded by exactly `target_far` of trajectories.
    return float(np.quantile(statistics, 1.0 - target_far, method="higher"))


# --------------------------------------------------------------------------
# Full evaluation
# --------------------------------------------------------------------------


@dataclass
class TriggerEvaluation:
    """Scored performance of one trigger at one false-alarm budget."""

    name: str
    target_far: float
    threshold: float

    lead_times: np.ndarray
    """Lead time per failing trajectory. Positive = warning before onset,
    negative = alarm came too late, NaN = never alarmed (a miss)."""

    detection_rate: float
    """Fraction of failing trajectories where an alarm fired at all."""

    useful_detection_rate: float
    """Fraction where an alarm fired *strictly before* onset. This is the
    number that matters: an alarm after the fact buys nothing."""

    empirical_far: float
    """Measured fraction of null trajectories raising an alarm, on the
    evaluation nulls. Should track ``target_far`` if calibration held."""

    auroc_by_horizon: dict[int, float] = field(default_factory=dict)
    ap_by_horizon: dict[int, float] = field(default_factory=dict)
    seconds_per_step: float = 0.0
    n_failing: int = 0

    @property
    def median_lead(self) -> float:
        finite = self.lead_times[np.isfinite(self.lead_times)]
        return float(np.median(finite)) if finite.size else float("nan")

    @property
    def median_useful_lead(self) -> float:
        """Median lead over trajectories warned *before* onset.

        Reported separately from ``median_lead`` because late alarms are
        operationally worthless, and averaging them in flatters a detector
        that is reliably too slow.
        """
        finite = self.lead_times[np.isfinite(self.lead_times)]
        useful = finite[finite > 0]
        return float(np.median(useful)) if useful.size else float("nan")

    def summary_row(self) -> dict:
        row = {
            "trigger": self.name,
            "target_far": self.target_far,
            "threshold": float(self.threshold),
            "empirical_far": round(self.empirical_far, 3),
            "detection_rate": round(self.detection_rate, 3),
            "useful_detection_rate": round(self.useful_detection_rate, 3),
            "median_lead_steps": round(self.median_lead, 1),
            "median_useful_lead_steps": round(self.median_useful_lead, 1),
            "ms_per_step": round(self.seconds_per_step * 1000, 3),
            "n_failing": self.n_failing,
        }
        # Every horizon is kept, not just h=10, so the detection curves can be
        # plotted straight from the summary without re-running the benchmark.
        for horizon, value in self.auroc_by_horizon.items():
            row[f"auroc_h{horizon}"] = round(value, 3)
        for horizon, value in self.ap_by_horizon.items():
            row[f"ap_h{horizon}"] = round(value, 3)
        row.setdefault("auroc_h10", round(self.auroc_by_horizon.get(10, float("nan")), 3))
        row.setdefault("ap_h10", round(self.ap_by_horizon.get(10, float("nan")), 3))
        # Lead-time quantiles: the distribution is often bimodal (either a long
        # warning or none at all), so a median alone understates the spread.
        finite = self.lead_times[np.isfinite(self.lead_times)]
        useful = finite[finite > 0]
        row["lead_p25"] = round(float(np.percentile(useful, 25)), 1) if useful.size else float("nan")
        row["lead_p75"] = round(float(np.percentile(useful, 75)), 1) if useful.size else float("nan")
        return row


def _horizon_labels(onset: int, n_steps: int, horizon: int) -> np.ndarray:
    """Label step *t* positive iff failure occurs within ``horizon`` steps.

    Steps at or after onset are excluded from the pooled comparison (marked
    -1 by the caller): once the trajectory has already failed, classifying it
    is trivial and including those steps would inflate every detector equally
    while hiding the differences that matter.
    """
    labels = np.zeros(n_steps, dtype=np.int8)
    if onset < 0:
        return labels
    start = max(0, onset - horizon)
    labels[start:onset] = 1
    labels[onset:] = -1
    return labels


def evaluate_trigger(
    name: str,
    failing_scores: list[np.ndarray],
    failing_onsets: list[int],
    null_scores_calib: list[np.ndarray],
    null_scores_eval: list[np.ndarray],
    target_far: float = 0.1,
    horizons: tuple[int, ...] = (5, 10, 20, 40),
    persistence: int = 1,
    seconds_per_step: float = 0.0,
) -> TriggerEvaluation:
    """Evaluate one trigger end to end.

    Parameters
    ----------
    failing_scores, failing_onsets
        Score series and ground-truth onset index per failing trajectory.
        Trajectories with onset ``-1`` (never failed) are dropped from the
        lead-time analysis and contribute only to the null statistics.
    null_scores_calib
        Healthy trajectories used **only** to set the threshold.
    null_scores_eval
        Disjoint healthy trajectories used to measure the realised false-alarm
        rate. Keeping these separate is what makes ``empirical_far`` an honest
        estimate rather than a restatement of the calibration target.
    """
    threshold = calibrate_threshold(null_scores_calib, target_far, persistence)

    # --- lead times on failing trajectories ---
    leads: list[float] = []
    detected = 0
    useful = 0
    kept_scores: list[np.ndarray] = []
    kept_onsets: list[int] = []

    for scores, onset in zip(failing_scores, failing_onsets):
        if onset < 0:
            continue
        kept_scores.append(np.asarray(scores, dtype=float))
        kept_onsets.append(onset)

        alarm = first_alarm(scores, threshold, persistence)
        if alarm < 0:
            leads.append(float("nan"))
            continue
        detected += 1
        lead = onset - alarm
        leads.append(float(lead))
        if lead > 0:
            useful += 1

    n_failing = len(kept_onsets)

    # --- realised false-alarm rate on held-out nulls ---
    if null_scores_eval:
        alarms = [
            1.0 if first_alarm(s, threshold, persistence) >= 0 else 0.0
            for s in null_scores_eval
        ]
        empirical_far = float(np.mean(alarms))
    else:
        empirical_far = float("nan")

    # --- horizon detection curves, pooled over failing trajectories ---
    auroc_by_h: dict[int, float] = {}
    ap_by_h: dict[int, float] = {}
    for horizon in horizons:
        pooled_scores: list[np.ndarray] = []
        pooled_labels: list[np.ndarray] = []
        for scores, onset in zip(kept_scores, kept_onsets):
            labels = _horizon_labels(onset, len(scores), horizon)
            keep = labels >= 0
            pooled_scores.append(scores[keep])
            pooled_labels.append(labels[keep])
        # Healthy trajectories contribute pure negatives, which is what makes
        # these numbers reflect discrimination against normal operation rather
        # than only against the early part of a doomed run.
        for scores in null_scores_eval:
            scores = np.asarray(scores, dtype=float)
            pooled_scores.append(scores)
            pooled_labels.append(np.zeros(len(scores), dtype=np.int8))

        if pooled_scores:
            s = np.concatenate(pooled_scores)
            lab = np.concatenate(pooled_labels)
            auroc_by_h[horizon] = auroc(s, lab)
            ap_by_h[horizon] = average_precision(s, lab)

    return TriggerEvaluation(
        name=name,
        target_far=target_far,
        threshold=threshold,
        lead_times=np.asarray(leads, dtype=float),
        detection_rate=detected / max(1, n_failing),
        useful_detection_rate=useful / max(1, n_failing),
        empirical_far=empirical_far,
        auroc_by_horizon=auroc_by_h,
        ap_by_horizon=ap_by_h,
        seconds_per_step=seconds_per_step,
        n_failing=n_failing,
    )

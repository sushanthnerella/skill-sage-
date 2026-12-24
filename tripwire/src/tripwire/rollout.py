"""Autoregressive rollout, ground-truth error measurement, and failure labels.

This module produces the two things the benchmark compares: the **trigger
scores** (what a deployed detector would see) and the **failure-onset labels**
(what actually happened, known only because we kept the solver's answer).

Failure definitions
-------------------
Two are computed, because the literature uses both and they do not always
agree:

1. **Relative L2 threshold.** Failure onset is the first step at which
   ``||w_pred - w_true|| / ||w_true||`` exceeds a tolerance and never recovers
   below it. The "never recovers" clause matters: in a chaotic flow the error
   can cross a threshold transiently, and labelling that as failure would
   generate onset times that no detector could ever be right about.

2. **Correlation time.** Failure onset is the first step at which the Pearson
   correlation between predicted and true vorticity drops below a threshold
   (0.8 is the field convention for 2D vorticity; Kochkov et al. use 0.95).
   This is the metric the neural-operator literature actually reports for
   turbulent flows, because in a chaotic system pointwise L2 saturates at an
   uninformative value once trajectories decorrelate.

Reporting both is a deliberate choice: if the trigger ranking depends on which
definition is used, that is a finding about the benchmark's own fragility and
belongs in the results rather than being quietly resolved by picking one.

A note on what "failure" means in a chaotic system
--------------------------------------------------
Two nearby trajectories of a chaotic flow separate exponentially even when
both are computed exactly. A surrogate that decorrelates from the reference is
therefore not necessarily *wrong* in any physical sense -- it may be on a
different, equally valid trajectory of the same attractor. What the detectors
here are asked to anticipate is departure from *this* reference trajectory,
which is the quantity a hybrid solver actually cares about, since its whole
purpose is to stay on the trajectory it started on. Where a surrogate leaves
the attractor entirely (blow-up, collapse to zero) that is unambiguous failure,
and the spectral and enstrophy diagnostics are the ones designed to catch it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .triggers import Trigger

__all__ = [
    "RolloutResult",
    "relative_l2_error",
    "pearson_correlation",
    "find_onset",
    "rollout_with_triggers",
]


# --------------------------------------------------------------------------
# Error measures
# --------------------------------------------------------------------------


def relative_l2_error(pred: np.ndarray, truth: np.ndarray) -> float:
    """``||pred - truth||_2 / ||truth||_2`` for a single field."""
    denom = np.linalg.norm(truth)
    if denom < 1e-12:
        return float("inf")
    return float(np.linalg.norm(pred - truth) / denom)


def pearson_correlation(pred: np.ndarray, truth: np.ndarray) -> float:
    """Pearson correlation between two fields, flattened.

    Returns 0.0 for a degenerate (constant) prediction, which is the correct
    reading: a collapsed field carries no information about the target.
    """
    a = pred.ravel() - pred.mean()
    b = truth.ravel() - truth.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def find_onset(series: np.ndarray, threshold: float, above: bool) -> int:
    """First index from which ``series`` stays past ``threshold`` forever.

    ``above=True``  -> onset where the series rises above and never returns.
    ``above=False`` -> onset where the series falls below and never returns.

    Returns ``-1`` if the series never settles past the threshold.

    Requiring the crossing to be permanent, rather than merely first, avoids
    labelling transient excursions as failure. A detector cannot reasonably be
    scored against an onset the trajectory itself walked back.
    """
    violating = series > threshold if above else series < threshold
    if not violating.any():
        return -1
    # Walk back from the end while the condition holds continuously.
    onset = len(series)
    for i in range(len(series) - 1, -1, -1):
        if violating[i]:
            onset = i
        else:
            break
    return onset if onset < len(series) else -1


# --------------------------------------------------------------------------
# Rollout
# --------------------------------------------------------------------------


@dataclass
class RolloutResult:
    """Everything observed during one autoregressive rollout."""

    errors: np.ndarray
    """Relative L2 error at each step, shape ``(n_steps,)``."""

    correlations: np.ndarray
    """Pearson correlation at each step, shape ``(n_steps,)``."""

    trigger_scores: dict[str, np.ndarray]
    """Per-step score from each trigger, each shape ``(n_steps,)``."""

    diverged: bool
    """True if the rollout produced non-finite values."""

    diverged_step: int
    """Step at which non-finite values appeared, or -1."""

    enstrophy: np.ndarray
    """Predicted-field enstrophy at each step; a physical sanity trace."""

    wall_time: float
    """Seconds for the surrogate rollout alone, excluding trigger cost."""

    meta: dict = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return len(self.errors)

    def onset_l2(self, tolerance: float) -> int:
        return find_onset(self.errors, tolerance, above=True)

    def onset_corr(self, threshold: float = 0.8) -> int:
        return find_onset(self.correlations, threshold, above=False)


def rollout_with_triggers(
    model,
    normalizer,
    truth: np.ndarray,
    triggers: list[Trigger] | None = None,
    n_steps: int | None = None,
    collect_states: bool = False,
) -> RolloutResult:
    """Roll the surrogate forward and score every trigger as it goes.

    Parameters
    ----------
    model, normalizer
        The surrogate and its input/output scaling.
    truth
        Ground-truth trajectory, shape ``(n_frames, n, n)``. The rollout starts
        from ``truth[0]`` and is compared against ``truth[1:]``.
    triggers
        Detectors to score. Each is reset before the rollout. All see exactly
        the same predicted states, which is what makes the comparison fair.
    n_steps
        Rollout length. Defaults to the full trajectory.
    collect_states
        Store every predicted field. Off by default -- it is only needed for
        making figures, and keeping 200 frames per trajectory for 48
        trajectories would be gigabytes.

    Notes
    -----
    Once the rollout goes non-finite it is **not** stopped. Scores continue to
    be emitted (saturated to a large finite value by :class:`Trigger`) so that
    every trajectory yields an equal-length score series. Truncating here would
    silently bias the detection metrics, because the steps after blow-up are
    precisely the easiest ones to classify.
    """
    triggers = triggers or []
    for trig in triggers:
        trig.reset()

    max_steps = truth.shape[0] - 1
    n_steps = max_steps if n_steps is None else min(n_steps, max_steps)

    errors = np.empty(n_steps)
    correlations = np.empty(n_steps)
    enstrophy = np.empty(n_steps)
    scores: dict[str, list[float]] = {t.name: [] for t in triggers}
    states: list[np.ndarray] = []

    state = truth[0].astype(np.float64).copy()
    diverged = False
    diverged_step = -1
    surrogate_seconds = 0.0

    for step in range(n_steps):
        # --- one surrogate step ---
        t0 = time.perf_counter()
        with torch.no_grad():
            x = torch.from_numpy(normalizer.encode(state)).float().unsqueeze(0)
            y = model(x).squeeze(0).numpy()
        next_state = normalizer.decode(y).astype(np.float64)
        surrogate_seconds += time.perf_counter() - t0

        if not np.all(np.isfinite(next_state)):
            if not diverged:
                diverged = True
                diverged_step = step
            # Replace non-finite values so later steps and all triggers stay
            # well defined; the divergence is recorded in the flags above.
            next_state = np.nan_to_num(
                next_state, nan=0.0, posinf=1e6, neginf=-1e6
            )

        state = next_state
        target = truth[step + 1].astype(np.float64)

        errors[step] = relative_l2_error(state, target)
        correlations[step] = pearson_correlation(state, target)
        enstrophy[step] = 0.5 * float(np.mean(state**2))

        # --- score every trigger on the same state ---
        context = {"step": step, "dt_index": step}
        for trig in triggers:
            scores[trig.name].append(trig(state, step, context))

        if collect_states:
            states.append(state.copy())

    result = RolloutResult(
        errors=errors,
        correlations=correlations,
        trigger_scores={k: np.asarray(v) for k, v in scores.items()},
        diverged=diverged,
        diverged_step=diverged_step,
        enstrophy=enstrophy,
        wall_time=surrogate_seconds,
        meta={
            "seconds_per_surrogate_step": surrogate_seconds / max(1, n_steps),
            "trigger_seconds_per_step": {
                t.name: t.seconds_per_call for t in triggers
            },
            "final_error": float(errors[-1]),
            "final_correlation": float(correlations[-1]),
        },
    )
    if collect_states:
        result.meta["states"] = np.stack(states)
    return result

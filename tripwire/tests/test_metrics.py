"""Correctness tests for the detector-evaluation machinery.

These matter more than the rest of the test suite. The benchmark's entire
claim is that it measures detection properly, so a bug in AUROC, in threshold
calibration or in the onset rule would not merely produce a wrong number -- it
would produce a *plausible* wrong number, and the headline ranking would be
quietly meaningless.

Each test therefore checks against a case whose answer is known analytically,
not against a previous run of the same code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tripwire.metrics import (  # noqa: E402
    auroc,
    average_precision,
    calibrate_threshold,
    evaluate_trigger,
    first_alarm,
)
from tripwire.rollout import find_onset, pearson_correlation, relative_l2_error  # noqa: E402

PASS, FAIL = "PASS", "FAIL"
_results: list[tuple[str, str, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    _results.append((PASS if condition else FAIL, name, detail))
    print(f"[{PASS if condition else FAIL}] {name}" + (f"  -- {detail}" if detail else ""))


# ---------------------------------------------------------------- AUROC ----


def test_auroc_perfect_separation() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.9, 1.0, 1.1])
    labels = np.array([0, 0, 0, 1, 1, 1])
    check("AUROC = 1.0 for perfect separation", abs(auroc(scores, labels) - 1.0) < 1e-12)


def test_auroc_inverted() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.9, 1.0, 1.1])
    labels = np.array([1, 1, 1, 0, 0, 0])
    check("AUROC = 0.0 for perfectly inverted scores",
          abs(auroc(scores, labels) - 0.0) < 1e-12)


def test_auroc_all_ties_is_half() -> None:
    """A detector that outputs a constant has no discriminative power.

    This is the case a naive rank implementation gets wrong, and it occurs in
    practice whenever a trigger saturates.
    """
    scores = np.full(10, 3.0)
    labels = np.array([0, 1] * 5)
    check("AUROC = 0.5 when every score is tied",
          abs(auroc(scores, labels) - 0.5) < 1e-12)


def test_auroc_known_value() -> None:
    """Hand-computable case.

    positives {2, 4}, negatives {1, 3, 5}. Of the 6 pairs, positive beats
    negative in: (2>1), (4>1), (4>3) = 3. So AUROC = 3/6 = 0.5.
    """
    scores = np.array([1, 2, 3, 4, 5], dtype=float)
    labels = np.array([0, 1, 0, 1, 0])
    got = auroc(scores, labels)
    check("AUROC matches hand-computed 0.5", abs(got - 0.5) < 1e-12, f"got {got}")


def test_auroc_undefined_single_class() -> None:
    check("AUROC is NaN when one class is absent",
          np.isnan(auroc(np.array([1.0, 2.0]), np.array([1, 1]))))


# ------------------------------------------------------ average precision ----


def test_average_precision_perfect() -> None:
    scores = np.array([0.9, 0.8, 0.1, 0.05])
    labels = np.array([1, 1, 0, 0])
    check("AP = 1.0 when all positives rank first",
          abs(average_precision(scores, labels) - 1.0) < 1e-12)


def test_average_precision_known_value() -> None:
    """Ranked labels [1, 0, 1, 0]: precision at the hits is 1/1 and 2/3,
    so AP = (1 + 2/3) / 2 = 0.8333..."""
    scores = np.array([4.0, 3.0, 2.0, 1.0])
    labels = np.array([1, 0, 1, 0])
    expected = (1.0 + 2.0 / 3.0) / 2.0
    got = average_precision(scores, labels)
    check("AP matches hand-computed value", abs(got - expected) < 1e-12,
          f"got {got:.6f}, expected {expected:.6f}")


# ------------------------------------------------------------ onset rule ----


def test_onset_requires_permanent_crossing() -> None:
    """A transient excursion must not count as failure onset."""
    series = np.array([0.1, 0.1, 0.9, 0.1, 0.1, 0.1])  # spike at index 2
    check("transient spike does not trigger onset",
          find_onset(series, 0.5, above=True) == -1)


def test_onset_finds_permanent_crossing() -> None:
    series = np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.9, 0.95])
    # Walking back: indices 6,5,4 are above; index 3 (0.3) is not. Onset = 4.
    got = find_onset(series, 0.5, above=True)
    check("onset is the start of the final sustained excursion", got == 4,
          f"got {got}, expected 4")


def test_onset_below_direction() -> None:
    series = np.array([1.0, 0.95, 0.9, 0.5, 0.4, 0.3])
    got = find_onset(series, 0.8, above=False)
    check("onset works in the 'falls below' direction", got == 3,
          f"got {got}, expected 3")


def test_onset_never_crosses() -> None:
    check("onset is -1 when the threshold is never crossed",
          find_onset(np.full(10, 0.1), 0.5, above=True) == -1)


# --------------------------------------------------------------- alarms ----


def test_first_alarm_plain() -> None:
    scores = np.array([0.1, 0.6, 0.2, 0.7])
    check("first_alarm finds the first crossing at persistence 1",
          first_alarm(scores, 0.5, persistence=1) == 1)


def test_first_alarm_persistence_suppresses_spike() -> None:
    """With persistence 2, an isolated spike must not raise an alarm."""
    scores = np.array([0.1, 0.9, 0.1, 0.1, 0.9, 0.9, 0.2])
    got = first_alarm(scores, 0.5, persistence=2)
    check("persistence suppresses single-step spikes", got == 4,
          f"got {got}, expected 4 (the first of two consecutive)")


def test_first_alarm_never() -> None:
    check("first_alarm returns -1 when never exceeded",
          first_alarm(np.zeros(5), 0.5) == -1)


# --------------------------------------------------- threshold calibration ----


def test_calibration_hits_target_far() -> None:
    """With 20 null trajectories whose maxima are 0..19, a 25% false-alarm
    target must admit alarms on roughly the top 5."""
    nulls = [np.array([float(i)]) for i in range(20)]
    thr = calibrate_threshold(nulls, target_far=0.25, persistence=1)
    fired = sum(1 for s in nulls if first_alarm(s, thr) >= 0)
    check("calibration achieves the requested false-alarm rate",
          abs(fired / 20 - 0.25) <= 0.05, f"{fired}/20 fired, threshold {thr}")


def test_calibration_zero_far_never_alarms() -> None:
    nulls = [np.random.rand(50) for _ in range(10)]
    thr = calibrate_threshold(nulls, target_far=0.0)
    fired = sum(1 for s in nulls if first_alarm(s, thr) >= 0)
    check("a zero false-alarm budget never alarms",
          np.isinf(thr) and fired == 0, f"threshold {thr}")


def test_calibration_monotone_in_far() -> None:
    """A looser false-alarm budget must give a lower (more permissive)
    threshold. If this inverts, every comparison across budgets is wrong."""
    rng = np.random.default_rng(0)
    nulls = [rng.normal(size=40) for _ in range(30)]
    t_tight = calibrate_threshold(nulls, 0.05)
    t_loose = calibrate_threshold(nulls, 0.50)
    check("threshold decreases as the false-alarm budget grows",
          t_tight > t_loose, f"FAR 0.05 -> {t_tight:.3f}, FAR 0.50 -> {t_loose:.3f}")


# -------------------------------------------------------- end-to-end case ----


def test_evaluate_trigger_recovers_known_lead() -> None:
    """A synthetic trigger that rises exactly 20 steps before onset must be
    measured as having 20 steps of lead.

    This is the single most important test in the project: it checks that the
    headline metric means what it claims.
    """
    n_steps, onset, true_lead = 100, 60, 20
    rng = np.random.default_rng(7)

    def failing_series() -> np.ndarray:
        s = rng.normal(0.0, 0.05, n_steps)
        s[onset - true_lead:] += 10.0  # unambiguous rise, well clear of noise
        return s

    failing = [failing_series() for _ in range(8)]
    nulls_fit = [rng.normal(0.0, 0.05, n_steps) for _ in range(10)]
    nulls_eval = [rng.normal(0.0, 0.05, n_steps) for _ in range(10)]

    ev = evaluate_trigger(
        name="synthetic",
        failing_scores=failing,
        failing_onsets=[onset] * 8,
        null_scores_calib=nulls_fit,
        null_scores_eval=nulls_eval,
        target_far=0.1,
        horizons=(10, 20),
        persistence=2,
    )
    check("evaluate_trigger recovers the planted lead time",
          abs(ev.median_useful_lead - true_lead) <= 1,
          f"measured {ev.median_useful_lead}, planted {true_lead}")
    check("evaluate_trigger detects all planted failures",
          ev.useful_detection_rate == 1.0,
          f"useful detection rate {ev.useful_detection_rate}")
    check("a strong synthetic trigger scores high AUROC",
          ev.auroc_by_horizon[20] > 0.95,
          f"AUROC@20 = {ev.auroc_by_horizon[20]:.3f}")


def test_useless_trigger_scores_chance() -> None:
    """Pure noise must not look like a detector. If this fails, the benchmark
    would reward randomness."""
    n_steps, onset = 100, 60
    rng = np.random.default_rng(11)
    failing = [rng.normal(size=n_steps) for _ in range(10)]
    nulls_fit = [rng.normal(size=n_steps) for _ in range(10)]
    nulls_eval = [rng.normal(size=n_steps) for _ in range(10)]

    ev = evaluate_trigger(
        name="noise", failing_scores=failing, failing_onsets=[onset] * 10,
        null_scores_calib=nulls_fit, null_scores_eval=nulls_eval,
        target_far=0.1, horizons=(10,), persistence=2,
    )
    check("a pure-noise trigger scores near chance AUROC",
          0.35 < ev.auroc_by_horizon[10] < 0.65,
          f"AUROC {ev.auroc_by_horizon[10]:.3f}")


def test_empirical_far_tracks_target() -> None:
    """The realised false-alarm rate on held-out nulls should land near the
    target. Drawn from the same distribution, so only sampling error separates
    them."""
    rng = np.random.default_rng(3)
    nulls_fit = [rng.normal(size=60) for _ in range(40)]
    nulls_eval = [rng.normal(size=60) for _ in range(40)]
    failing = [rng.normal(size=60) + 5 for _ in range(5)]

    ev = evaluate_trigger(
        name="t", failing_scores=failing, failing_onsets=[40] * 5,
        null_scores_calib=nulls_fit, null_scores_eval=nulls_eval,
        target_far=0.25, horizons=(10,), persistence=1,
    )
    check("empirical false-alarm rate tracks the target",
          abs(ev.empirical_far - 0.25) < 0.20,
          f"target 0.25, empirical {ev.empirical_far:.3f}")


# ------------------------------------------------------------ error measures ----


def test_relative_l2_and_correlation() -> None:
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    check("relative L2 of a field against itself is zero",
          relative_l2_error(a, a) < 1e-15)
    check("correlation of a field with itself is 1",
          abs(pearson_correlation(a, a) - 1.0) < 1e-12)
    check("correlation of a field with its negation is -1",
          abs(pearson_correlation(-a, a) + 1.0) < 1e-12)
    check("correlation with a constant field is 0",
          abs(pearson_correlation(np.ones((2, 2)), a)) < 1e-12)


def main() -> int:
    print("=" * 72)
    print("TRIPWIRE detector-evaluation validation")
    print("=" * 72)
    for fn in [
        test_auroc_perfect_separation,
        test_auroc_inverted,
        test_auroc_all_ties_is_half,
        test_auroc_known_value,
        test_auroc_undefined_single_class,
        test_average_precision_perfect,
        test_average_precision_known_value,
        test_onset_requires_permanent_crossing,
        test_onset_finds_permanent_crossing,
        test_onset_below_direction,
        test_onset_never_crosses,
        test_first_alarm_plain,
        test_first_alarm_persistence_suppresses_spike,
        test_first_alarm_never,
        test_calibration_hits_target_far,
        test_calibration_zero_far_never_alarms,
        test_calibration_monotone_in_far,
        test_evaluate_trigger_recovers_known_lead,
        test_useless_trigger_scores_chance,
        test_empirical_far_tracks_target,
        test_relative_l2_and_correlation,
    ]:
        fn()

    print("=" * 72)
    failures = [r for r in _results if r[0] == FAIL]
    print(f"{len(_results) - len(failures)}/{len(_results)} checks passed")
    for _, name, detail in failures:
        print(f"  FAILED: {name} -- {detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

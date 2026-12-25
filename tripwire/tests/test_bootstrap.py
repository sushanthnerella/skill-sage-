"""Correctness tests for the bootstrap interval machinery.

Two things have to be right here, and a bug in either would be invisible in
the output:

1. **The fast path must agree with the slow reference.** `bootstrap.py`
   reduces each trajectory to sufficient statistics so that a replicate is
   pure array arithmetic. If that reduction disagrees with the
   straightforward implementation in `metrics.py`, every interval is centred
   on the wrong number -- and it would still look perfectly plausible.

2. **The reversal test must not fire when there is no reversal.** A test that
   finds structure in noise is worse than no test, because the whole point of
   adding intervals was to stop trusting a point estimate.

So the suite checks the fast path against the reference on random data,
confirms coverage on a case with a known answer, and -- most importantly --
runs the reversal test on data constructed to contain no reversal at all.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tripwire.bootstrap import (  # noqa: E402
    _sustained,
    bootstrap_rates,
    bootstrap_reversal,
    percentile_ci,
    summarise_trigger,
)
from tripwire.metrics import calibrate_threshold, evaluate_trigger  # noqa: E402

PASS, FAIL = "PASS", "FAIL"
_results: list[tuple[str, str, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    _results.append((PASS if condition else FAIL, name, detail))
    print(f"[{PASS if condition else FAIL}] {name}" + (f"  -- {detail}" if detail else ""))


# ----------------------------------------------------------- sufficient stats


def test_sustained_matches_definition() -> None:
    scores = np.array([1.0, 5.0, 2.0, 4.0, 4.0, 0.0])
    got = _sustained(scores, 2)
    want = np.array([1.0, 2.0, 2.0, 4.0, 0.0])  # min of each adjacent pair
    check("sustained level is the rolling window minimum",
          np.allclose(got, want), f"got {got.tolist()}")


def test_sustained_persistence_one_is_identity() -> None:
    scores = np.array([3.0, 1.0, 2.0])
    check("persistence 1 leaves the series unchanged",
          np.allclose(_sustained(scores, 1), scores))


# --------------------------------------------- agreement with the reference


def test_fast_path_matches_metrics_reference() -> None:
    """The reduced statistics must reproduce `metrics.evaluate_trigger`.

    Random scores, random onsets, several false-alarm budgets. Any
    disagreement in detection rate or median lead means the reduction is
    wrong.
    """
    rng = np.random.default_rng(0)
    n_steps = 120
    n_traj, n_null = 30, 60
    persistence = 2

    failing = [rng.normal(size=n_steps) for _ in range(n_traj)]
    # Give roughly half the trajectories a genuine rise, so both detected and
    # undetected cases are exercised.
    onsets = []
    for i, s in enumerate(failing):
        onset = int(rng.integers(30, 100))
        if i % 2 == 0:
            s[onset - 15:] += 3.0
        onsets.append(onset)
    nulls = [rng.normal(size=n_steps) for _ in range(n_null)]

    st = summarise_trigger("t", failing, onsets, nulls, persistence=persistence)

    worst_rate = 0.0
    worst_lead = 0.0
    for far in (0.05, 0.1, 0.25, 0.5):
        ev = evaluate_trigger(
            name="t", failing_scores=failing, failing_onsets=onsets,
            null_scores_calib=nulls, null_scores_eval=nulls,
            target_far=far, horizons=(10,), persistence=persistence,
        )
        thr_ref = calibrate_threshold(nulls, far, persistence)
        thr_fast = np.quantile(st.null_stat, 1.0 - far, method="higher")
        rate, lead = st.detection_and_lead(np.arange(n_traj), float(thr_fast))

        worst_rate = max(worst_rate, abs(rate - ev.useful_detection_rate))
        if np.isfinite(lead) and np.isfinite(ev.median_useful_lead):
            worst_lead = max(worst_lead, abs(lead - ev.median_useful_lead))
        assert abs(thr_ref - thr_fast) < 1e-12, (thr_ref, thr_fast)

    check("fast path reproduces the reference detection rate",
          worst_rate < 1e-12, f"max |difference| {worst_rate:.2e}")
    check("fast path reproduces the reference median lead",
          worst_lead < 1e-12, f"max |difference| {worst_lead:.2e}")


# ------------------------------------------------------------------ intervals


def test_percentile_ci_on_known_distribution() -> None:
    """For a standard normal sample the 95% percentile interval should sit
    near the known quantiles."""
    rng = np.random.default_rng(1)
    samples = rng.normal(size=200_000)
    lo, hi = percentile_ci(samples, alpha=0.05)
    check("percentile interval recovers normal quantiles",
          abs(lo + 1.96) < 0.05 and abs(hi - 1.96) < 0.05,
          f"[{lo:.3f}, {hi:.3f}] vs [-1.96, 1.96]")


def test_percentile_ci_ignores_non_finite() -> None:
    samples = np.array([1.0, 2.0, 3.0, np.nan, np.inf])
    lo, hi = percentile_ci(samples, alpha=0.05)
    check("percentile interval drops non-finite replicates",
          np.isfinite(lo) and np.isfinite(hi), f"[{lo:.2f}, {hi:.2f}]")


def test_interval_brackets_point_estimate() -> None:
    """A percentile interval should contain its own point estimate for a
    well-behaved statistic."""
    rng = np.random.default_rng(2)
    n_steps = 100
    onsets = [60] * 40
    failing = []
    for i in range(40):
        s = rng.normal(0, 0.3, n_steps)
        if i < 28:  # 70% genuinely detectable
            s[40:] += 5.0
        failing.append(s)
    nulls = [rng.normal(0, 0.3, n_steps) for _ in range(80)]

    st = summarise_trigger("t", failing, onsets, nulls)
    boot = bootstrap_rates(st, target_far=0.1, n_boot=1500, seed=3)
    rate = boot["useful_detection_rate"]
    check("interval brackets the point estimate",
          rate.lo <= rate.point <= rate.hi,
          f"{rate.point:.3f} in [{rate.lo:.3f}, {rate.hi:.3f}]")
    check("detection rate recovers the planted 70%",
          abs(rate.point - 0.70) < 0.10, f"{rate.point:.3f}")


def test_interval_narrows_with_more_data() -> None:
    """More trajectories must give a tighter interval. If this fails the
    resampling is not doing what it claims."""
    rng = np.random.default_rng(4)
    n_steps = 100

    def build(n_traj: int):
        failing, onsets = [], []
        for i in range(n_traj):
            s = rng.normal(0, 0.5, n_steps)
            if i % 2 == 0:
                s[45:] += 4.0
            failing.append(s)
            onsets.append(60)
        nulls = [rng.normal(0, 0.5, n_steps) for _ in range(120)]
        return summarise_trigger("t", failing, onsets, nulls)

    small = bootstrap_rates(build(16), 0.1, n_boot=1500, seed=5)
    large = bootstrap_rates(build(128), 0.1, n_boot=1500, seed=5)
    w_small = small["useful_detection_rate"].hi - small["useful_detection_rate"].lo
    w_large = large["useful_detection_rate"].hi - large["useful_detection_rate"].lo
    check("interval narrows as sample size grows",
          w_large < w_small, f"width {w_small:.3f} (n=16) -> {w_large:.3f} (n=128)")


# ------------------------------------------------------------- reversal test


def _regime(rng, n_traj, n_steps, onset, rise_fraction, rise_at):
    """Build a regime where `rise_fraction` of trajectories are detectable."""
    failing = []
    n_rise = int(round(rise_fraction * n_traj))
    for i in range(n_traj):
        s = rng.normal(0, 0.3, n_steps)
        if i < n_rise:
            s[rise_at:] += 5.0
        failing.append(s)
    return failing, [onset] * n_traj


def test_reversal_detects_planted_reversal() -> None:
    """Trigger A strong on regime 1 and weak on regime 2, trigger B the
    reverse. The interaction interval must exclude zero."""
    rng = np.random.default_rng(6)
    n, steps, onset = 48, 120, 70
    nulls = [rng.normal(0, 0.3, steps) for _ in range(160)]

    a_r1, on_r1 = _regime(rng, n, steps, onset, 0.95, 40)   # A strong on R1
    b_r1, _ = _regime(rng, n, steps, onset, 0.10, 40)       # B weak on R1
    a_r2, on_r2 = _regime(rng, n, steps, onset, 0.10, 40)   # A weak on R2
    b_r2, _ = _regime(rng, n, steps, onset, 0.95, 40)       # B strong on R2

    rev = bootstrap_reversal(
        summarise_trigger("A", a_r1, on_r1, nulls),
        summarise_trigger("B", b_r1, on_r1, nulls),
        summarise_trigger("A", a_r2, on_r2, nulls),
        summarise_trigger("B", b_r2, on_r2, nulls),
        target_far=0.1, n_boot=2000, seed=7,
    )
    r = rev["reversal"]
    check("planted reversal is detected (interval excludes zero)",
          r.lo > 0, f"reversal {r.point:.3f} [{r.lo:.3f}, {r.hi:.3f}], "
                    f"p={r.extra['bootstrap_p_value']}")


def test_reversal_absent_when_there_is_none() -> None:
    """THE critical test. Both triggers behave identically across regimes, so
    the interaction is zero by construction. If the interval excludes zero
    here, the test manufactures findings and must not be trusted."""
    rng = np.random.default_rng(8)
    n, steps, onset = 48, 120, 70
    nulls = [rng.normal(0, 0.3, steps) for _ in range(160)]

    a_r1, on_r1 = _regime(rng, n, steps, onset, 0.60, 40)
    b_r1, _ = _regime(rng, n, steps, onset, 0.40, 40)
    a_r2, on_r2 = _regime(rng, n, steps, onset, 0.60, 40)
    b_r2, _ = _regime(rng, n, steps, onset, 0.40, 40)

    rev = bootstrap_reversal(
        summarise_trigger("A", a_r1, on_r1, nulls),
        summarise_trigger("B", b_r1, on_r1, nulls),
        summarise_trigger("A", a_r2, on_r2, nulls),
        summarise_trigger("B", b_r2, on_r2, nulls),
        target_far=0.1, n_boot=2000, seed=9,
    )
    r = rev["reversal"]
    check("no reversal is reported when none exists",
          r.lo <= 0 <= r.hi,
          f"reversal {r.point:.3f} [{r.lo:.3f}, {r.hi:.3f}], "
          f"p={r.extra['bootstrap_p_value']}")


def test_reversal_false_positive_rate() -> None:
    """Repeat the null case over many seeds and count how often the interval
    wrongly excludes zero. A 95% interval should do so about 5% of the time;
    well above that would mean the intervals are too narrow."""
    n, steps, onset = 32, 100, 60
    false_positives = 0
    trials = 40
    for seed in range(trials):
        rng = np.random.default_rng(100 + seed)
        nulls = [rng.normal(0, 0.3, steps) for _ in range(120)]
        a_r1, on1 = _regime(rng, n, steps, onset, 0.5, 35)
        b_r1, _ = _regime(rng, n, steps, onset, 0.5, 35)
        a_r2, on2 = _regime(rng, n, steps, onset, 0.5, 35)
        b_r2, _ = _regime(rng, n, steps, onset, 0.5, 35)
        rev = bootstrap_reversal(
            summarise_trigger("A", a_r1, on1, nulls),
            summarise_trigger("B", b_r1, on1, nulls),
            summarise_trigger("A", a_r2, on2, nulls),
            summarise_trigger("B", b_r2, on2, nulls),
            target_far=0.1, n_boot=600, seed=seed,
        )
        r = rev["reversal"]
        if np.isfinite(r.lo) and (r.lo > 0 or r.hi < 0):
            false_positives += 1

    rate = false_positives / trials
    check("false-positive rate is near the nominal 5%",
          rate <= 0.20, f"{false_positives}/{trials} = {rate:.1%} "
                        f"(nominal 5%, tolerance 20% at this trial count)")


def main() -> int:
    print("=" * 72)
    print("TRIPWIRE bootstrap validation")
    print("=" * 72)
    for fn in [
        test_sustained_matches_definition,
        test_sustained_persistence_one_is_identity,
        test_fast_path_matches_metrics_reference,
        test_percentile_ci_on_known_distribution,
        test_percentile_ci_ignores_non_finite,
        test_interval_brackets_point_estimate,
        test_interval_narrows_with_more_data,
        test_reversal_detects_planted_reversal,
        test_reversal_absent_when_there_is_none,
        test_reversal_false_positive_rate,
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

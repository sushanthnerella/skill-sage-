"""Bootstrap confidence intervals for the TRIPWIRE detector comparison.

Reads the raw rollout scores saved by `run_benchmark.py` and produces interval
estimates, including a formal test of the headline claim: that the ordering of
two triggers *flips* between failure modes.

This is deliberately a separate script. Rolling out is the expensive step and
is already done; interval estimation on the saved arrays takes seconds, so the
number of replicates, the false-alarm budget and the onset rule can all be
varied freely without re-running the surrogate.

Usage
-----
    PYTHONPATH=src python3 experiments/bootstrap_analysis.py
    PYTHONPATH=src python3 experiments/bootstrap_analysis.py --onset l2 --far 0.25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tripwire.bootstrap import (  # noqa: E402
    bootstrap_rates,
    bootstrap_reversal,
    summarise_trigger,
)

TEST_SPLITS = ["test_R2", "test_R3"]
REGIME_LABEL = {
    "test_R1": "R1 in-distribution",
    "test_R2": "R2 viscosity shift",
    "test_R3": "R3 forcing shift",
}


def load_raw(path: Path) -> tuple[dict, list[str]]:
    """Load the saved rollout arrays and recover the trigger names."""
    data = dict(np.load(path))
    triggers = sorted(
        {
            k.split("/scores/")[1]
            for k in data
            if "/scores/" in k and k.startswith("calib/")
        }
    )
    return data, triggers


def main() -> int:
    p = argparse.ArgumentParser(description="Bootstrap CIs for TRIPWIRE")
    p.add_argument("--raw", type=Path, default=Path("results/rollouts.npz"))
    p.add_argument("--out", type=Path, default=Path("results/bootstrap.json"))
    p.add_argument("--onset", choices=["corr", "l2"], default="corr",
                   help="Which failure definition to use for onset labels.")
    p.add_argument("--far", type=float, default=0.1,
                   help="False-alarm budget the thresholds are calibrated to.")
    p.add_argument("--persistence", type=int, default=2)
    p.add_argument("--n-boot", type=int, default=4000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pair", nargs=2, default=["residual_ema", "ensemble_spread"],
                   help="The two triggers whose reversal is tested.")
    p.add_argument("--all-nulls", dest="match_benchmark", action="store_false",
                   help="Calibrate on the whole null split instead of the half "
                        "run_benchmark uses. Gives a better threshold estimate "
                        "but its point estimates will not match benchmark.json.")
    args = p.parse_args()

    data, triggers = load_raw(args.raw)
    print(f"[boot] triggers: {triggers}")
    print(f"[boot] onset rule: {args.onset}, FAR target: {args.far}, "
          f"{args.n_boot} replicates")

    # Null set: the in-distribution calibration split. Its own onset labels are
    # irrelevant -- these trajectories are healthy by construction and exist
    # only to set thresholds.
    #
    # `run_benchmark.py` fits thresholds on the FIRST HALF of this split and
    # keeps the second half to measure the realised false-alarm rate on data
    # the threshold never saw. The bootstrap has to use the same half, or its
    # point estimates would not match the benchmark's and the two outputs
    # would silently disagree about the same quantity. Using all 160 here
    # instead moved ensemble_spread's detection rate from 0.69 to 0.23 --
    # the same statistic, a different threshold, and no way for a reader to
    # tell which was which.
    all_nulls = {t: list(data[f"calib/scores/{t}"]) for t in triggers}
    n_all = len(next(iter(all_nulls.values())))
    half = max(1, n_all // 2) if args.match_benchmark else n_all
    null_by_trigger = {t: v[:half] for t, v in all_nulls.items()}
    n_null = half
    print(f"[boot] null trajectories: {n_null} of {n_all}"
          + ("  (matching run_benchmark's calibration half)"
             if args.match_benchmark else "  (all)"))

    # ---------------------------------------------------------- per trigger
    stats: dict[str, dict] = {}
    results: dict = {
        "config": {
            "onset_rule": args.onset,
            "target_far": args.far,
            "persistence": args.persistence,
            "n_boot": args.n_boot,
            "alpha": args.alpha,
            "n_null_trajectories": n_null,
            "pair_tested": args.pair,
        },
        "per_trigger": {},
        "reversal": {},
    }

    for split in TEST_SPLITS:
        onsets = list(data[f"{split}/onset_{args.onset}"])
        n_fail = sum(o >= 0 for o in onsets)
        print(f"\n[boot] {split}: {n_fail}/{len(onsets)} trajectories failed")
        if n_fail == 0:
            print(f"[boot]   no failures under the '{args.onset}' rule; skipping")
            continue

        stats[split] = {}
        print(f"{'trigger':24s}{'detection rate':>26s}{'median lead':>24s}")
        for name in triggers:
            st = summarise_trigger(
                name=name,
                failing_scores=list(data[f"{split}/scores/{name}"]),
                failing_onsets=onsets,
                null_scores=null_by_trigger[name],
                persistence=args.persistence,
            )
            stats[split][name] = st

            boot = bootstrap_rates(
                st, target_far=args.far, n_boot=args.n_boot,
                alpha=args.alpha, seed=args.seed,
            )
            rate = boot["useful_detection_rate"]
            lead = boot["median_useful_lead"]
            results["per_trigger"].setdefault(split, {})[name] = {
                k: v.to_dict() for k, v in boot.items()
            }
            rate_s = f"{rate.point:.3f} [{rate.lo:.3f}, {rate.hi:.3f}]"
            lead_s = (
                f"{lead.point:.0f} [{lead.lo:.0f}, {lead.hi:.0f}]"
                if np.isfinite(lead.point) else "-"
            )
            print(f"{name:24s}{rate_s:>26s}{lead_s:>24s}")

    # ------------------------------------------------------------ reversal
    trig_a, trig_b = args.pair
    if all(s in stats for s in TEST_SPLITS) and all(
        t in stats[TEST_SPLITS[0]] for t in (trig_a, trig_b)
    ):
        r1, r2 = TEST_SPLITS
        rev = bootstrap_reversal(
            stats_a_r1=stats[r1][trig_a],
            stats_b_r1=stats[r1][trig_b],
            stats_a_r2=stats[r2][trig_a],
            stats_b_r2=stats[r2][trig_b],
            target_far=args.far,
            n_boot=args.n_boot,
            alpha=args.alpha,
            seed=args.seed + 1,
        )
        results["reversal"] = {
            "trigger_a": trig_a,
            "trigger_b": trig_b,
            "regime_1": r1,
            "regime_2": r2,
            **{k: v.to_dict() for k, v in rev.items()},
        }

        conf = int(round((1 - args.alpha) * 100))
        print(f"\n{'=' * 78}")
        print(f"REVERSAL TEST  ({trig_a} vs {trig_b};  {conf}% percentile CI)")
        print("=" * 78)
        print(f"  d1 = D({trig_a}) - D({trig_b})  on {REGIME_LABEL[r1]}")
        print(f"     = {rev['diff_regime_1']}")
        print(f"  d2 = D({trig_a}) - D({trig_b})  on {REGIME_LABEL[r2]}")
        print(f"     = {rev['diff_regime_2']}")
        print(f"\n  reversal = d1 - d2 = {rev['reversal']}")
        print(f"  bootstrap p-value  = {rev['reversal'].extra['bootstrap_p_value']}")

        lo, hi = rev["reversal"].lo, rev["reversal"].hi
        if np.isfinite(lo) and np.isfinite(hi):
            if lo > 0 or hi < 0:
                print(f"\n  -> The interval EXCLUDES zero. The ordering flip "
                      f"between\n     {REGIME_LABEL[r1]} and {REGIME_LABEL[r2]} "
                      f"is not sampling noise.")
            else:
                print(f"\n  -> The interval INCLUDES zero. At this sample size "
                      f"the flip is\n     NOT distinguishable from sampling "
                      f"noise; the claim is not supported.")
    else:
        print("\n[boot] reversal test skipped: both regimes and both triggers "
              "are required")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\n[boot] written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

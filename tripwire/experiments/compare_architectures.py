"""Cross-architecture comparison, and the architecture x detector interaction.

Two questions, the second of which is the project's strongest open claim.

**Q1. Which architecture is the better surrogate?** Reported on the terms that
matter for rollout -- one-step error, correlation time, when failure starts,
and the fraction of output energy that lands above the solver's dealiasing
cutoff (provable artifact, since the ground truth has none).

**Q2. Does the choice of architecture change which detector works?** If
detector efficacy were a property of the detector, published rankings would
transfer and a practitioner could pick one off the shelf. If it is a property
of the (architecture, detector) *pair*, they cannot.

Q2 is tested as an interaction, the same way the regime reversal was:

    d_arch1  = D(trigger_a, arch1) - D(trigger_b, arch1)
    d_arch2  = D(trigger_a, arch2) - D(trigger_b, arch2)
    interaction = d_arch1 - d_arch2

with one difference from the regime case: every architecture is evaluated on
the **identical trajectory set**, so the bootstrap resamples trajectories once
and shares the indices. The comparison is matched on trajectories as well as on
triggers, and resampling independently would discard that.

A *rank reversal* -- the sign of d flipping between architectures -- is the
result that matters. A magnitude difference is a table; a reversal is a finding.

Usage
-----
    PYTHONPATH=src python3 experiments/compare_architectures.py \\
        --archs fno unet blno --regime test_R2 --onset corr
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tripwire.bootstrap import bootstrap_reversal, summarise_trigger  # noqa: E402


def load_arch(results_dir: Path, arch: str) -> tuple[dict, dict]:
    """Load one architecture's benchmark summary and raw rollout scores."""
    summary = json.loads((results_dir / arch / "benchmark.json").read_text())
    raw = dict(np.load(results_dir / arch / "rollouts.npz"))
    return summary, raw


def main() -> int:
    p = argparse.ArgumentParser(description="Compare architectures")
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--archs", nargs="+", default=["fno", "unet", "blno"])
    p.add_argument("--regime", default="test_R2")
    p.add_argument("--onset", choices=["corr", "l2"], default="corr")
    p.add_argument("--far", type=float, default=0.1)
    p.add_argument("--persistence", type=int, default=2)
    p.add_argument("--n-boot", type=int, default=4000)
    p.add_argument("--out", type=Path, default=Path("results/architecture_comparison.json"))
    args = p.parse_args()

    loaded: dict[str, tuple[dict, dict]] = {}
    for arch in args.archs:
        try:
            loaded[arch] = load_arch(args.results, arch)
        except FileNotFoundError:
            print(f"[arch] {arch}: no results found; skipping")
    if len(loaded) < 2:
        print("[arch] need at least two architectures with results")
        return 1

    out: dict = {
        "config": {
            "archs": list(loaded),
            "regime": args.regime,
            "onset_rule": args.onset,
            "target_far": args.far,
            "n_boot": args.n_boot,
        },
        "surrogate_quality": {},
        "detector_rates": {},
        "interactions": [],
    }

    # ------------------------------------------------- Q1: surrogate quality
    print(f"\n{'=' * 86}")
    print("Q1  SURROGATE QUALITY")
    print("=" * 86)
    print(f"{'arch':8s}{'params':>11s}{'1-step L2':>12s}{'ms/step':>9s}"
          f"{'corr@200':>10s}{'fail R2':>9s}{'fail R3':>9s}{'onset R2':>10s}")
    for arch, (summary, raw) in loaded.items():
        s = summary["rollout_summary"]
        row = {
            "n_parameters": summary["surrogate"].get("n_parameters"),
            "one_step_relative_l2": summary["surrogate"]["best_val_relative_l2"],
            "ms_per_step": summary["surrogate"]["seconds_per_step"] * 1000,
            "final_correlation_R1": s["test_R1"]["final_correlation_mean"],
            "final_correlation_R2": s["test_R2"]["final_correlation_mean"],
            "final_correlation_R3": s["test_R3"]["final_correlation_mean"],
            "n_failed_R1_corr": s["test_R1"]["n_failed_corr"],
            "n_failed_R2_corr": s["test_R2"]["n_failed_corr"],
            "n_failed_R3_corr": s["test_R3"]["n_failed_corr"],
            "median_onset_R2_corr": s["test_R2"]["median_onset_corr"],
            "median_onset_R3_corr": s["test_R3"]["median_onset_corr"],
        }
        out["surrogate_quality"][arch] = row
        params = row["n_parameters"]
        print(f"{arch:8s}{(f'{params:,}' if params else '-'):>11s}"
              f"{row['one_step_relative_l2']:>12.5f}{row['ms_per_step']:>9.1f}"
              f"{row['final_correlation_R1']:>10.3f}"
              f"{row['n_failed_R2_corr']:>9d}{row['n_failed_R3_corr']:>9d}"
              f"{row['median_onset_R2_corr']:>10.0f}")

    print("\nHigher correlation on R1 and later onset on R2/R3 are better: the "
          "surrogate\nstays accurate longer. Failure counts are out of the "
          "trajectories in each split.")

    # --------------------------------------- Q2: detector rates per architecture
    triggers = sorted({
        k.split("/scores/")[1] for k in next(iter(loaded.values()))[1]
        if k.startswith("calib/scores/")
    })

    stats: dict[str, dict] = {}
    print(f"\n{'=' * 86}")
    print(f"Q2  DETECTOR EFFICACY BY ARCHITECTURE  ({args.regime}, "
          f"{args.onset} onset, FAR {args.far})")
    print("=" * 86)
    header = f"{'trigger':24s}" + "".join(f"{a:>14s}" for a in loaded)
    print(header)

    for name in triggers:
        cells = []
        for arch, (_, raw) in loaded.items():
            onsets = list(raw[f"{args.regime}/onset_{args.onset}"])
            if not any(o >= 0 for o in onsets):
                cells.append("  no failures")
                continue
            nulls = list(raw[f"calib/scores/{name}"])
            half = max(1, len(nulls) // 2)  # match run_benchmark's calibration half
            st = summarise_trigger(
                name=name,
                failing_scores=list(raw[f"{args.regime}/scores/{name}"]),
                failing_onsets=onsets,
                null_scores=nulls[:half],
                persistence=args.persistence,
            )
            stats.setdefault(arch, {})[name] = st
            thr = float(np.quantile(st.null_stat, 1.0 - args.far, method="higher"))
            rate, _ = st.detection_and_lead(np.arange(len(st.onsets)), thr)
            out["detector_rates"].setdefault(arch, {})[name] = round(float(rate), 4)
            cells.append(f"{rate:>13.3f}")
        print(f"{name:24s}" + "".join(cells))

    # ------------------------------------------------ the interaction itself
    print(f"\n{'=' * 86}")
    print("Q2  ARCHITECTURE x DETECTOR INTERACTION")
    print("=" * 86)
    print("Tests whether the ordering of two detectors flips between two")
    print("architectures. A sign flip in d is a rank reversal.\n")

    archs = [a for a in loaded if a in stats]
    found_reversal = False
    for arch1, arch2 in itertools.combinations(archs, 2):
        common = [t for t in triggers if t in stats[arch1] and t in stats[arch2]]
        for trig_a, trig_b in itertools.combinations(common, 2):
            try:
                rev = bootstrap_reversal(
                    stats_a_r1=stats[arch1][trig_a],
                    stats_b_r1=stats[arch1][trig_b],
                    stats_a_r2=stats[arch2][trig_a],
                    stats_b_r2=stats[arch2][trig_b],
                    target_far=args.far,
                    n_boot=args.n_boot,
                    seed=0,
                    shared_trajectories=True,
                )
            except ValueError:
                continue

            d1, d2, it = rev["diff_regime_1"], rev["diff_regime_2"], rev["reversal"]
            significant = np.isfinite(it.lo) and (it.lo > 0 or it.hi < 0)
            # A rank reversal needs the two differences to have opposite signs
            # AND each to be individually distinguishable from zero. A flip
            # between two intervals that both straddle zero is not a reversal.
            flip = (
                np.sign(d1.point) != np.sign(d2.point)
                and (d1.lo > 0 or d1.hi < 0)
                and (d2.lo > 0 or d2.hi < 0)
            )
            record = {
                "arch_1": arch1, "arch_2": arch2,
                "trigger_a": trig_a, "trigger_b": trig_b,
                "d_arch1": d1.to_dict(), "d_arch2": d2.to_dict(),
                "interaction": it.to_dict(),
                "significant": bool(significant),
                "rank_reversal": bool(flip),
            }
            out["interactions"].append(record)

            if flip:
                found_reversal = True
                print(f"  RANK REVERSAL  {arch1} vs {arch2}:  "
                      f"{trig_a} vs {trig_b}")
                print(f"     d({arch1}) = {d1}   d({arch2}) = {d2}")
                print(f"     interaction = {it}  "
                      f"p = {it.extra['bootstrap_p_value']}\n")

    n_sig = sum(r["significant"] for r in out["interactions"])
    print(f"  {len(out['interactions'])} detector pairs x architecture pairs tested")
    print(f"  {n_sig} interactions significant at the 95% level")
    if not found_reversal:
        print("\n  No rank reversal found. Detector ordering is stable across")
        print("  these architectures, which does NOT support the claim that")
        print("  detector efficacy is a property of the (architecture, detector)")
        print("  pair. Magnitude differences alone are a table, not a finding.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\n[arch] written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

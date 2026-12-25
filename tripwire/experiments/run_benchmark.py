"""Run the TRIPWIRE benchmark end to end.

Pipeline
--------
1. Fit training-state statistics (on training data only).
2. Build the trigger suite.
3. Roll the surrogate out on every evaluation trajectory, scoring all triggers
   on identical states.
4. Derive ground-truth failure onsets from the solver's answer.
5. Calibrate each trigger to a common false-alarm budget on held-out healthy
   trajectories, then measure lead time and detection curves.
6. Write results to JSON.

The calibration split is divided in half: one half sets the threshold, the
other measures the realised false-alarm rate. Measuring the false-alarm rate on
the same trajectories that set the threshold would merely restate the target.

Usage
-----
    PYTHONPATH=src python3 experiments/run_benchmark.py --quick
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tripwire.datagen import REGIMES, load_split  # noqa: E402
from tripwire.metrics import evaluate_trigger  # noqa: E402
from tripwire.rollout import rollout_with_triggers  # noqa: E402
from tripwire.train import load_model, make_pairs  # noqa: E402
from tripwire.triggers import TrainingStatistics, build_triggers  # noqa: E402

TEST_SPLITS = ["test_R1", "test_R2", "test_R3"]


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(args.threads)
    data_dir = Path(args.data)
    ckpt_dir = Path(args.checkpoints)

    # ---------------------------------------------------------------- model
    model, normalizer, history = load_model(ckpt_dir / "surrogate.pt")
    arch = history.get("arch", "fno")
    print(f"[bench] surrogate: {arch}, {type(model).__name__}, "
          f"best val relative L2 {history.get('best_val_loss', float('nan')):.5f}")

    ensemble = []
    for path in sorted(ckpt_dir.glob("ensemble_*.pt")):
        member, _, _ = load_model(path)
        ensemble.append(member)
    if ensemble:
        # The ensemble_spread trigger needs disagreement among *peers*; the
        # primary surrogate is one of them.
        ensemble = [model] + ensemble
        print(f"[bench] ensemble of {len(ensemble)} members available")
    else:
        print("[bench] no ensemble members found; ensemble_spread disabled")

    # ------------------------------------------------------ training stats
    train_traj, times = load_split("train", data_dir)
    dt = float(times[1] - times[0])
    x_train, _ = make_pairs(train_traj)
    # Subsample: statistics converge quickly and fitting on 6400 states is
    # needlessly slow for the spectral descriptors.
    idx = np.linspace(0, len(x_train) - 1, min(800, len(x_train))).astype(int)
    stats = TrainingStatistics(x_train[idx].astype(np.float64))
    print(f"[bench] training stats: enstrophy {stats.enstrophy_mean:.4f} "
          f"+/- {stats.enstrophy_std:.4f}, tail {stats.tail_mean:.3e}")

    base_regime = REGIMES["R1"]
    forcing = base_regime.forcing(train_traj.shape[-1])

    triggers = build_triggers(
        stats=stats,
        model=model,
        normalizer=normalizer,
        ensemble_models=ensemble if ensemble else None,
        viscosity=base_regime.viscosity,
        forcing=forcing,
        dt=dt,
    )
    print(f"[bench] triggers: {[t.name for t in triggers]}")

    # ------------------------------------------------------------- rollouts
    n_steps = args.steps
    rollouts: dict[str, list] = {}
    all_splits = ["calib"] + TEST_SPLITS

    for split in all_splits:
        traj, _ = load_split(split, data_dir)
        if args.quick:
            traj = traj[: args.quick_trajectories]
        print(f"[bench] rolling out {split}: {traj.shape[0]} trajectories "
              f"x {n_steps} steps")
        results = []
        t0 = time.perf_counter()
        for i in range(traj.shape[0]):
            res = rollout_with_triggers(
                model, normalizer, traj[i], triggers=triggers, n_steps=n_steps
            )
            results.append(res)
            if (i + 1) % 4 == 0 or i == traj.shape[0] - 1:
                print(f"[bench]   {i + 1}/{traj.shape[0]}  "
                      f"final err {res.errors[-1]:.3f}  "
                      f"final corr {res.correlations[-1]:.3f}")
        rollouts[split] = results
        print(f"[bench]   {split} done in {time.perf_counter() - t0:.1f}s")

    # --------------------------------------------------------- cost per step
    trigger_costs = {t.name: t.seconds_per_call for t in triggers}
    surrogate_cost = float(
        np.mean([r.meta["seconds_per_surrogate_step"] for r in rollouts["calib"]])
    )

    # ------------------------------------------------------------- analysis
    output: dict = {
        "config": {
            "n_steps": n_steps,
            "l2_tolerance": args.tolerance,
            "corr_threshold": args.corr_threshold,
            "target_fars": args.fars,
            "persistence": args.persistence,
            "horizons": args.horizons,
            "quick": args.quick,
        },
        "surrogate": {
            "arch": arch,
            "class": type(model).__name__,
            "best_val_relative_l2": history.get("best_val_loss"),
            "n_parameters": history.get("n_parameters"),
            "seconds_per_step": surrogate_cost,
            "ensemble_size": len(ensemble),
        },
        "trigger_costs_seconds_per_step": trigger_costs,
        "rollout_summary": {},
        "evaluations": {},
    }

    # Per-split rollout summary and onset extraction.
    onsets: dict[str, dict[str, list[int]]] = {}
    for split in all_splits:
        res_list = rollouts[split]
        errs = np.stack([r.errors for r in res_list])
        corrs = np.stack([r.correlations for r in res_list])
        onset_l2 = [r.onset_l2(args.tolerance) for r in res_list]
        onset_corr = [r.onset_corr(args.corr_threshold) for r in res_list]
        onsets[split] = {"l2": onset_l2, "corr": onset_corr}

        output["rollout_summary"][split] = {
            "n_trajectories": len(res_list),
            "mean_error_curve": errs.mean(axis=0).tolist(),
            "mean_correlation_curve": corrs.mean(axis=0).tolist(),
            "final_error_mean": float(errs[:, -1].mean()),
            "final_correlation_mean": float(corrs[:, -1].mean()),
            "n_diverged": int(sum(r.diverged for r in res_list)),
            "n_failed_l2": int(sum(o >= 0 for o in onset_l2)),
            "n_failed_corr": int(sum(o >= 0 for o in onset_corr)),
            "median_onset_l2": float(
                np.median([o for o in onset_l2 if o >= 0]) if any(o >= 0 for o in onset_l2) else -1
            ),
            "median_onset_corr": float(
                np.median([o for o in onset_corr if o >= 0]) if any(o >= 0 for o in onset_corr) else -1
            ),
        }
        print(
            f"[bench] {split}: failed(L2)={output['rollout_summary'][split]['n_failed_l2']}"
            f"/{len(res_list)}  failed(corr)="
            f"{output['rollout_summary'][split]['n_failed_corr']}/{len(res_list)}"
            f"  final corr {errs.shape and corrs[:, -1].mean():.3f}"
        )

    # Split the calibration set: first half sets thresholds, second half
    # measures the realised false-alarm rate.
    calib_results = rollouts["calib"]
    half = max(1, len(calib_results) // 2)
    calib_fit = calib_results[:half]
    calib_eval = calib_results[half:]
    print(f"[bench] calibration: {len(calib_fit)} fit / {len(calib_eval)} eval")

    # ------------------------------------------------- evaluate per regime
    for onset_kind in ("l2", "corr"):
        for split in TEST_SPLITS:
            res_list = rollouts[split]
            split_onsets = onsets[split][onset_kind]
            n_fail = sum(o >= 0 for o in split_onsets)
            if n_fail == 0:
                print(f"[bench] {split}/{onset_kind}: no failures, skipping")
                continue

            for far in args.fars:
                for trig in triggers:
                    name = trig.name
                    ev = evaluate_trigger(
                        name=name,
                        failing_scores=[r.trigger_scores[name] for r in res_list],
                        failing_onsets=split_onsets,
                        null_scores_calib=[
                            r.trigger_scores[name] for r in calib_fit
                        ],
                        null_scores_eval=[
                            r.trigger_scores[name] for r in calib_eval
                        ],
                        target_far=far,
                        horizons=tuple(args.horizons),
                        persistence=args.persistence,
                        seconds_per_step=trigger_costs[name],
                    )
                    key = f"{onset_kind}/{split}/far{far}"
                    output["evaluations"].setdefault(key, []).append(
                        ev.summary_row()
                    )

    # ------------------------------------------------------------- write out
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"[bench] results written to {out_path}")

    # Dump the raw per-trajectory score series alongside the summary. Rolling
    # out is the expensive part of this pipeline and the bootstrap analysis
    # needs only these arrays, so saving them lets interval estimation be
    # re-run in seconds -- and lets anyone re-analyse the same rollouts under a
    # different false-alarm budget or onset rule without touching the surrogate.
    raw_path = out_path.with_name("rollouts.npz")
    raw: dict[str, np.ndarray] = {}
    for split in all_splits:
        for trig in triggers:
            raw[f"{split}/scores/{trig.name}"] = np.stack(
                [r.trigger_scores[trig.name] for r in rollouts[split]]
            )
        raw[f"{split}/onset_l2"] = np.array(onsets[split]["l2"])
        raw[f"{split}/onset_corr"] = np.array(onsets[split]["corr"])
        raw[f"{split}/errors"] = np.stack([r.errors for r in rollouts[split]])
        raw[f"{split}/correlations"] = np.stack(
            [r.correlations for r in rollouts[split]]
        )
    np.savez_compressed(raw_path, **raw)
    print(f"[bench] raw rollout scores written to {raw_path} "
          f"({raw_path.stat().st_size / 1e6:.1f} MB)")

    # Console summary of the headline table.
    headline = f"corr/test_R2/far{args.fars[0]}"
    if headline in output["evaluations"]:
        print(f"\n{'=' * 78}\nHEADLINE: {headline}\n{'=' * 78}")
        rows = sorted(
            output["evaluations"][headline],
            key=lambda r: (-(r["median_useful_lead_steps"] if r["median_useful_lead_steps"] == r["median_useful_lead_steps"] else -1)),
        )
        print(f"{'trigger':24s} {'lead':>6s} {'useful%':>8s} {'AUROC':>7s} "
              f"{'AP':>6s} {'ms/step':>8s}")
        for r in rows:
            print(
                f"{r['trigger']:24s} {r['median_useful_lead_steps']:>6} "
                f"{r['useful_detection_rate']:>8} {r['auroc_h10']:>7} "
                f"{r['ap_h10']:>6} {r['ms_per_step']:>8}"
            )
    return output


def main() -> int:
    p = argparse.ArgumentParser(description="Run the TRIPWIRE benchmark")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--tolerance", type=float, default=0.3,
                   help="Relative L2 above which a rollout counts as failed.")
    p.add_argument("--corr-threshold", type=float, default=0.8,
                   help="Vorticity correlation below which a rollout counts as failed.")
    p.add_argument("--fars", type=float, nargs="+", default=[0.1, 0.25])
    p.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 20, 40])
    p.add_argument("--persistence", type=int, default=2)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--quick", action="store_true",
                   help="Use few trajectories, for a fast smoke run.")
    p.add_argument("--quick-trajectories", type=int, default=4)
    args = p.parse_args()

    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

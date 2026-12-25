#!/usr/bin/env bash
# Reproduce the TRIPWIRE benchmark end to end on CPU.
#
# Roughly 1h45m on 4 cores, dominated by data generation (~13 min) and the
# rollouts (~45 min). Each stage is skipped if its output already exists, so
# the script is safe to re-run after an interruption; pass --force to redo
# everything.
#
#   ./run_all.sh            # full pipeline, resuming where it left off
#   ./run_all.sh --force    # ignore existing outputs and redo every stage
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src"
FORCE="${1:-}"

step() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }
have() { [ -e "$1" ] && [ "$FORCE" != "--force" ]; }

step "1/6  Validating the solver's physics"
python3 tests/test_solver.py

step "2/6  Validating the evaluation metrics and bootstrap"
python3 tests/test_metrics.py
python3 tests/test_bootstrap.py

step "3/6  Generating ground-truth trajectories (~13 min)"
if have data/manifest.json && have data/test_R3.npz; then
  echo "data/ already populated; skipping (use --force to regenerate)"
else
  python3 -m tripwire.datagen --out data
fi

step "4/6  Training the surrogate and ensemble (~20 min)"
if have checkpoints/surrogate.pt && have checkpoints/ensemble_2.pt; then
  echo "checkpoints/ already populated; skipping"
else
  python3 -m tripwire.train --data data --out checkpoints \
    --epochs 8 --ensemble 3 --target-val-error 0.0006
fi

step "5/6  Running the benchmark (~45 min)"
if have results/benchmark.json && have results/rollouts.npz; then
  echo "results/ already populated; skipping"
else
  python3 experiments/run_benchmark.py --out results/benchmark.json \
    --steps 200 --fars 0.05 0.1 0.25
fi

step "6/6  Bootstrap intervals and figures"
# Both onset rules: the reversal has a different character under each, so
# reporting only one would understate the result.
python3 experiments/bootstrap_analysis.py --onset corr --far 0.1 \
  --out results/bootstrap.json
python3 experiments/bootstrap_analysis.py --onset l2 --far 0.1 \
  --out results/bootstrap_l2.json
python3 experiments/make_figures.py --regime test_R2 --far 0.1

printf '\n\033[1mDone.\033[0m  Results in results/, figures in figures/.\n'
printf 'Read docs/05-results.md for the write-up.\n'

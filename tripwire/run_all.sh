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

step "1/7  Validating the solver's physics"
python3 tests/test_solver.py

step "2/7  Validating the evaluation metrics and bootstrap"
python3 tests/test_metrics.py
python3 tests/test_bootstrap.py

step "3/7  Generating ground-truth trajectories (~13 min)"
if have data/manifest.json && have data/test_R3.npz; then
  echo "data/ already populated; skipping (use --force to regenerate)"
else
  python3 -m tripwire.datagen --out data
fi

ARCHS="${ARCHS:-fno unet blno}"

step "4/7  Training surrogates and ensembles (~25 min per architecture)"
for arch in $ARCHS; do
  if have "checkpoints/$arch/surrogate.pt" && have "checkpoints/$arch/ensemble_2.pt"; then
    echo "checkpoints/$arch/ already populated; skipping"
  else
    python3 -m tripwire.train --data data --arch "$arch" \
      --epochs 8 --ensemble 3 --target-val-error 0.0006
  fi
done

step "5/7  Running the benchmark (~45 min per architecture)"
for arch in $ARCHS; do
  if have "results/$arch/benchmark.json" && have "results/$arch/rollouts.npz"; then
    echo "results/$arch/ already populated; skipping"
  else
    mkdir -p "results/$arch"
    python3 experiments/run_benchmark.py \
      --checkpoints "checkpoints/$arch" \
      --out "results/$arch/benchmark.json" \
      --steps 200 --fars 0.05 0.1 0.25
  fi
done

step "6/7  Bootstrap intervals, per architecture"
# Both onset rules: the regime reversal has a different character under each,
# so reporting only one would understate the result.
for arch in $ARCHS; do
  python3 experiments/bootstrap_analysis.py --raw "results/$arch/rollouts.npz" \
    --onset corr --far 0.1 --out "results/$arch/bootstrap.json"
  python3 experiments/bootstrap_analysis.py --raw "results/$arch/rollouts.npz" \
    --onset l2 --far 0.1 --out "results/$arch/bootstrap_l2.json"
done

step "7/7  Architecture comparison and figures"
python3 experiments/compare_architectures.py --archs $ARCHS \
  --regime test_R2 --onset corr --far 0.1
python3 experiments/make_figures.py \
  --results results/fno/benchmark.json --checkpoints checkpoints/fno \
  --regime test_R2 --far 0.1

printf '\n\033[1mDone.\033[0m  Results in results/, figures in figures/.\n'
printf 'Read docs/05-results.md and docs/07-architectures.md.\n'

#!/bin/sh
# Plan item A1: wait for the main spline grid to exit, then retrain the FAST models with
# --save-model into a separate folder and score each under the three decode policies.
# Usage, from the repository root: sh experiments/spline/run_decoding_after_grid.sh <grid PID>
set -u
GRID_PID="$1"
OUT=outputs/spline-decoding
mkdir -p "$OUT"

echo "$(date '+%F %T') waiting for grid PID $GRID_PID"
while kill -0 "$GRID_PID" 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') grid finished; starting FAST retrains"

# Same seeds as the grid for T <= 200, plus seeds 1-2 at T = 400 and 800 (FAST runs are cheap).
caffeinate -i .venv-spline/bin/python -m experiments.spline.sweep --tokenizers fast \
    --timesteps 25 50 100 200 400 800 --seeds 0 1 2 --output-root "$OUT" -- --save-model

for run in "$OUT"/fast-T*-seed*; do
    if [ -f "$run/model.pt" ] && [ ! -f "$run/decoding.json" ]; then
        .venv-spline/bin/python -m experiments.spline.decode_eval "$run"
    fi
done
echo "$(date '+%F %T') done"

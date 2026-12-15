#!/bin/sh
# Stage 4 evaluation on the GPU, for every finished Stage 4 run: per-story test NLL at 1-6 and 8
# passes, per-pass state statistics, dev loss on training's dev windows, and batch-1 timings
# (wants a GPU nothing else is using). Rounding is scripts/stage3.sh.
set -e
cd "$(dirname "$0")/.."
ev="uv run python -m schleife.evaluate --device mps"
for run in runs/stage4/*-s*; do
  [ -f "$run/done" ] || continue
  $ev "$run" --passes 1 2 3 4 5 6 8
  $ev "$run" --diag 8
  $ev "$run" --dev-windows 2048 --passes 1 2 3 4 5 6 8
  $ev "$run" --latency --passes 1 2 3 4 5 6 8
done

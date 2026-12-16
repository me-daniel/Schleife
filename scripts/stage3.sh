#!/bin/sh
# Stage 3: weight-only int4/int8 rounding through the passes, on every checkpoint
# from stages 1, 2 and 4. Dev first to check the pipeline, then test once:
#   sh scripts/stage3.sh dev 500
#   sh scripts/stage3.sh test 2000
# Checkpoints already measured are skipped. RUNNER, if set, is put in front of
# every command, one checkpoint each.
set -e
cd "$(dirname "$0")/.."
split=${1:-dev} n=${2:-500}
for run in runs/stage1/*-s* runs/stage2/[BCD]-s* runs/stage4/[EFGH]-s*; do
  [ -f "$run/done" ] || continue
  [ -f "$run/eval/quant-$split$n.json" ] && continue
  $RUNNER uv run python -m schleife.quant "$run" --split "$split" --stories "$n"
done

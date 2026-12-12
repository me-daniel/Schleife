#!/bin/sh
# Stage 2 evaluation: per-story test NLL on the CPU for every finished Stage 2 run at
# 1-6 and 8 passes, plus per-pass state statistics. Stage 1's looped runs (arm A) get
# the 5- and 8-pass scores eval1.sh left out. Five jobs at a time, as in eval1.sh.
# Finished parts are skipped, so it can be re-run as more seeds finish.
set -e
cd "$(dirname "$0")/.."
ev="uv run python -m schleife.evaluate"
runs=$(for d in runs/stage2/[BCD]-s*/; do if [ -f "$d/done" ]; then echo "${d%/}"; fi; done)
{
  for p in 3 6 1 2 4 5 8; do for run in $runs; do echo "$run --passes $p"; done; done
  for p in 5 8; do for s in 17 29 43; do echo "runs/stage1/looped-s$s --passes $p"; done; done
  for run in $runs; do [ -f "$run/eval/diag.json" ] || echo "$run --diag 8"; done
} | xargs -P 5 -L 1 $ev --device cpu --threads 2

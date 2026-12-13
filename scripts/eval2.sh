#!/bin/sh
# Stage 2 evaluation.
#   eval2.sh score    per-story test NLL on the CPU for every finished Stage 2 run at 1-6 and 8
#                     passes, plus per-pass state statistics; Stage 1's looped runs (arm A) get the
#                     5- and 8-pass scores eval1.sh left out. Dev loss at the same pass counts on
#                     training's 2,048 dev windows, for the same runs. Five jobs at a time, as in eval1.sh.
#   eval2.sh latency  batch-1 prefill and decode timings at 1-6 and 8 passes for the Stage 2 runs and,
#                     again, for arm A, whose 4- and 6-pass timings were taken on a busy machine;
#                     wants a GPU nothing else is using
# Finished scores are skipped, so it can be re-run as more seeds finish.
set -e
cd "$(dirname "$0")/.."
ev="uv run python -m schleife.evaluate"
runs=$(for d in runs/stage2/[BCD]-s*/; do if [ -f "$d/done" ]; then echo "${d%/}"; fi; done)
case ${1:-} in
score)
  {
    for p in 3 6 1 2 4 5 8; do for run in $runs; do echo "$run --passes $p"; done; done
    for p in 5 8; do for s in 17 29 43; do echo "runs/stage1/looped-s$s --passes $p"; done; done
    for run in $runs; do [ -f "$run/eval/diag.json" ] || echo "$run --diag 8"; done
    for run in runs/stage1/looped-s17 runs/stage1/looped-s29 runs/stage1/looped-s43 $runs; do
      [ -f "$run/eval/dev-windows.json" ] || echo "$run --dev-windows 2048 --passes 1 2 3 4 5 6 8"
    done
  } | xargs -P 5 -L 1 $ev --device cpu --threads 2
  ;;
latency)
  for run in runs/stage1/looped-s17 runs/stage1/looped-s29 runs/stage1/looped-s43 $runs; do
    $ev "$run" --latency --passes 1 2 3 4 5 6 8
  done
  ;;
*) echo "usage: $0 score|latency" >&2; exit 2 ;;
esac

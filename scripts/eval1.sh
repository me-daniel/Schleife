#!/bin/sh
# Stage 1 evaluation.
#   eval1.sh score    per-story test NLL on the CPU, every run at its own pass count and the
#                     looped runs also at 1, 2, 4 and 6 passes; five jobs at a time, since one
#                     small model does not use more than about two cores
#   eval1.sh latency  batch-1 prefill and decode timings; wants a GPU nothing else is using
# Finished parts are skipped, so it can be stopped and re-run.
set -e
cd "$(dirname "$0")/.."
ev="uv run python -m schleife.evaluate"
case ${1:-} in
score)
  {
    for s in 17 29 43; do echo "runs/stage1/looped-s$s --passes 6"; done
    for run in runs/stage1/*/; do echo "$run"; done
    for p in 4 2 1; do for s in 17 29 43; do echo "runs/stage1/looped-s$s --passes $p"; done; done
  } | xargs -P 5 -L 1 $ev --device cpu --threads 2
  ;;
latency)
  for run in runs/stage1/*/; do
    [ -f "$run/eval/latency.json" ] && continue
    case $run in *looped*) $ev "$run" --latency --passes 1 2 3 4 6 ;; *) $ev "$run" --latency ;; esac
  done
  ;;
*) echo "usage: $0 score|latency" >&2; exit 2 ;;
esac

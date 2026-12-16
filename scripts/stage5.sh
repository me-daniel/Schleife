#!/bin/sh
# Stage 5: sink chasing from scratch. RUNNER as in stage2.sh.
set -e
cd "$(dirname "$0")/.."
for seed in ${*:-17 29 43}; do
  for arm in ${ARMS:-deep A B E F}; do
    case $arm in
    deep) model=deep passes=1 lr=${LR_DEEP:-2.4e-3} ;;
    A) model=looped passes=3 lr=${LR_LOOP:-2.4e-3} ;;
    B) model=looped passes=1-5 lr=${LR_LOOP:-2.4e-3} ;;
    E) model=looped-inject-res passes=1-5 lr=${LR_INJ:-2.4e-3} ;;
    F) model=looped-inject-renorm passes=1-5 lr=${LR_INJ:-2.4e-3} ;;
    *) echo "unknown arm: $arm" >&2; exit 1 ;;
    esac
    out=runs/stage5/$arm-s$seed
    [ -f "$out/done" ] && continue
    min_lr=$(python3 -c 'import sys; print(float(sys.argv[1]) / 10)' "$lr")
    cmd="uv run python -m schleife.pointer train --model $model --passes $passes --seed $seed
      --lr $lr --min-lr $min_lr --steps ${STEPS:-6000} --warmup 256 --batch 64 --hops 1-8
      --dtype bf16 --eval-every 500 --ckpt-every 500 --log-every 10 --out $out"
    $RUNNER $cmd
    touch "$out/done"
  done
done

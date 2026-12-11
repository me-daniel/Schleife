#!/bin/sh
# Stage 2: the looped model trained with 1-5 passes per micro-batch (B), with the
# injection adapter at a fixed 3 passes (C), and with both (D), three seeds each.
# The fixed-3 plain loop (A) is Stage 1's looped run. Same recipe as Stage 1 looped.
# Re-running skips finished runs and resumes unfinished ones from their checkpoint.
# Seeds come from the arguments (default 17 29 43), so one seed can be run and looked at first.
# RUNNER, if set, is put in front of every training command.
set -e
cd "$(dirname "$0")/.."
lr=${LR:-2.4e-3}
min_lr=$(python3 -c "print($lr / 10)")
for seed in ${*:-17 29 43}; do
  for arm in B C D; do
    case $arm in
    B) model=looped passes=1-5 ;;
    C) model=looped-inject passes=3 ;;
    D) model=looped-inject passes=1-5 ;;
    esac
    out=runs/stage2/$arm-s$seed
    [ -f "$out/done" ] && continue
    cmd="uv run python -m schleife.train --model $model --passes $passes --seed $seed --dtype bf16
      --lr $lr --min-lr $min_lr --steps 12288 --warmup 512
      --eval-every 1024 --eval-windows 2048 --ckpt-every 1024 --log-every 64 --out $out"
    $RUNNER $cmd
    touch "$out/done"
  done
done

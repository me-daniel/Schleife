#!/bin/sh
# Stage 1: four models x three seeds, 12,288 updates of 8,192 tokens (~100M tokens) each.
# Learning rates come from the sweep (1,024 updates, seed 17): deep 1.2e-3, the rest 2.4e-3.
# Re-running skips finished runs and resumes unfinished ones from their checkpoint.
# Set LOCK to a file to hold it (with lockf) while each run trains.
set -e
cd "$(dirname "$0")/.."

lr_for() {
  case $1 in
    deep) echo 1.2e-3 ;;
    *) echo 2.4e-3 ;;
  esac
}

for seed in 17 29 43; do
  for model in shallow thin looped deep; do
    out=runs/stage1/$model-s$seed
    [ -f "$out/done" ] && continue
    lr=$(lr_for $model)
    min_lr=$(python3 -c "print($lr / 10)")
    cmd="uv run python -m schleife.train --model $model --seed $seed --dtype bf16
      --lr $lr --min-lr $min_lr --steps 12288 --warmup 512
      --eval-every 1024 --eval-windows 2048 --ckpt-every 1024 --log-every 64 --out $out"
    if [ -n "$LOCK" ]; then
      lockf "$LOCK" $cmd
    else
      $cmd
    fi
    touch "$out/done"
  done
done

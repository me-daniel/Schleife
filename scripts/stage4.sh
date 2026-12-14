#!/bin/sh
# Arm E trains the looped model with a zero-initialised residual injection
# adapter and 1-5 passes per micro-batch.
set -e
cd "$(dirname "$0")/.."
lr=${LR:-2.4e-3}
min_lr=$(python3 -c "print($lr / 10)")
for seed in ${*:-17 29 43}; do
  out=runs/stage4/E-s$seed
  [ -f "$out/done" ] && continue
  cmd="uv run python -m schleife.train --model looped-inject-res --passes 1-5 --seed $seed --dtype bf16
    --lr $lr --min-lr $min_lr --steps 12288 --warmup 512
    --eval-every 1024 --eval-windows 2048 --ckpt-every 1024 --log-every 64 --out $out"
  $RUNNER $cmd
  touch "$out/done"
done

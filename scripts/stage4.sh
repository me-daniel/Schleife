#!/bin/sh
# Stage 4: the injection adapter with the identity taken out of its weights, 1-5 passes,
# three seeds each. E adds the adapter to the state, h + W[rms(h); rms(e)]; F to the
# normalised state, rms(h) + W[rms(h); rms(e)]; G as F with a learned gain on rms(h)
# (a norm weight, so it stays FP when rounding); H as G with weight decay on W, so the
# gain, which is not decayed, takes the diagonal. W starts at 0 in all four.
# Re-running skips finished runs and resumes unfinished ones; RUNNER as in stage2.sh.
set -e
cd "$(dirname "$0")/.."
lr=${LR:-2.4e-3}
min_lr=$(python3 -c "print($lr / 10)")
for seed in ${*:-17 29 43}; do
  for arm in ${ARMS:-E F G H}; do
    case $arm in
    E) model=looped-inject-res ;;
    F) model=looped-inject-renorm ;;
    G) model=looped-inject-gain ;;
    H) model="looped-inject-gain --decay-adapter" ;;
    esac
    out=runs/stage4/$arm-s$seed
    [ -f "$out/done" ] && continue
    cmd="uv run python -m schleife.train --model $model --passes 1-5 --seed $seed --dtype bf16
      --lr $lr --min-lr $min_lr --steps 12288 --warmup 512
      --eval-every 1024 --eval-windows 2048 --ckpt-every 1024 --log-every 64 --out $out"
    $RUNNER $cmd
    touch "$out/done"
  done
done

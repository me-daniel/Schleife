#!/bin/sh
# Stage 5: sink chasing, curriculum 8 -> 20 -> 36 -> 68 edges, trained on k 1-4.
# Each step resumes from its checkpoint, so a killed run can simply be started again.
# RUNNER as in stage2.sh.
set -e
cd "$(dirname "$0")/.."
run() {
  tries=0
  until $RUNNER "$@"; do
    tries=$((tries + 1))
    [ $tries -lt 5 ] || exit 1
    sleep 60
  done
}
for seed in ${*:-17 29}; do
  for arm in ${ARMS:-looped deep shallow}; do
    case $arm in
    looped) p1=3 p2=5-9 ;;
    deep | shallow) p1=1 p2=1 ;;
    *) echo "unknown arm: $arm" >&2; exit 1 ;;
    esac
    out=runs/stage5/$arm-s$seed
    [ -f "$out/done" ] && continue
    c="--model $arm --seed $seed --batch 32 --wd 0 --residual-scale .1 --warmup 50 --log-every 100 --ckpt-every 200"
    tail="--lr 2e-4 --min-lr 6e-5 --guide 500"
    train="uv run python -m schleife.pointer train"
    run $train $c --passes $p1 --edges 8 --hops 1 --lr 5e-4 --min-lr 2e-4 --steps 1000 --guide 800 \
      --eval-every 500 --out $out/e8
    run $train $c --passes $p1 --init-from $out/e8 --edges 20 --hops 1-2 $tail --steps 1000 \
      --eval-every 500 --out $out/e20
    run $train $c --passes $p2 --init-from $out/e20 --edges 36 --hops 1-4 $tail --steps 1000 \
      --eval-every 500 --out $out/e36
    run $train $c --passes $p2 --init-from $out/e36 --edges 68 --hops 1-4 $tail --steps 1400 \
      --eval-every 700 --out $out/e68
    run uv run python -m schleife.pointer eval $out/e68 --passes 16 --per-k 512
    touch "$out/done"
  done
done

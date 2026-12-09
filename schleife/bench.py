"""Time training updates for each model on this machine.

    uv run python -m schleife.bench --out runs/bench.jsonl

Uses random tokens (speed does not depend on the data) and the same update
as train.py: micro x accum sequences of ctx tokens per optimizer step.
"""

import argparse
import json
import platform
import time
from contextlib import nullcontext

import torch

from schleife.model import PRESETS, Config, Model
from schleife.train import make_optimizer, pick_device, sync, train_step


def peak_mib(device):
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    return float("nan")


def bench(name, dtype, device, ctx, micro, accum, warmup, max_steps, max_seconds):
    torch.manual_seed(0)
    model = Model(Config(ctx=ctx, **PRESETS[name])).to(device)
    opt = make_optimizer(model, 3e-4, 0.1)
    autocast = (
        torch.autocast(device.type, dtype=torch.bfloat16) if dtype == "bf16" else nullcontext()
    )
    batches = []
    for _ in range(accum):
        x = torch.randint(0, model.cfg.vocab, (micro, ctx + 1), device=device)
        batches.append((x[:, :-1], x[:, 1:]))

    for _ in range(warmup):
        loss, _ = train_step(model, opt, batches, 1.0, autocast)
    loss.item()
    sync(device)

    peak, steps, t0 = 0.0, 0, time.perf_counter()
    while steps < max_steps and time.perf_counter() - t0 < max_seconds:
        loss, _ = train_step(model, opt, batches, 1.0, autocast)
        steps += 1
        if steps % 5 == 0:
            sync(device)
            peak = max(peak, peak_mib(device))
    sync(device)
    dt = time.perf_counter() - t0
    assert torch.isfinite(loss)
    tokens = steps * micro * accum * ctx
    return {
        "model": name,
        "dtype": dtype,
        "params": model.n_params(),
        "ctx": ctx,
        "micro": micro,
        "accum": accum,
        "steps": steps,
        "seconds": round(dt, 2),
        "tok_s": round(tokens / dt),
        "peak_mib": round(max(peak, peak_mib(device))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(PRESETS))
    ap.add_argument("--dtypes", nargs="+", default=["fp32", "bf16"])
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out")
    args = ap.parse_args()

    device = pick_device(args.device)
    info = {"device": str(device), "torch": torch.__version__, "machine": platform.platform()}
    print(info)
    for dtype in args.dtypes:
        for name in args.models:
            r = bench(
                name,
                dtype,
                device,
                args.ctx,
                args.micro,
                args.accum,
                args.warmup,
                args.steps,
                args.seconds,
            )
            r |= info
            print(
                f"{name:8s} {dtype}  {r['tok_s']:>8,} tok/s  peak {r['peak_mib']:>6,} MiB"
                f"  ({r['steps']} steps, {r['seconds']} s)"
            )
            if args.out:
                with open(args.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
            del r
            if device.type == "mps":
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()

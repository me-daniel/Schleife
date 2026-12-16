"""Train one model.

    uv run python -m schleife.train --model looped --seed 17 --out runs/looped-s17

The data order depends only on --seed, so deep/looped/shallow runs with the
same seed see the same batches in the same order, and a resumed run continues
exactly where it stopped.
"""

import argparse
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from schleife.model import PRESETS, Config, Model


class Batches:
    """Non-overlapping windows of ctx+1 tokens from a packed token file, in a
    fixed random order."""

    def __init__(self, path, ctx, seed):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.ctx = ctx
        n = (len(self.data) - 1) // ctx
        self.order = np.random.default_rng(seed).permutation(n)

    def __len__(self):
        return len(self.order)

    def get(self, first, count):
        idx = self.order[first : first + count]
        assert len(idx) == count, "ran out of training windows"
        rows = [self.data[i * self.ctx : i * self.ctx + self.ctx + 1] for i in idx]
        x = torch.from_numpy(np.stack(rows).astype(np.int64))
        return x[:, :-1], x[:, 1:]


def lr_at(step, steps, lr, min_lr, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * t))


def make_optimizer(model, lr, wd, decay_adapter=False):
    def decayed(n, p):
        return p.ndim == 2 and (
            n.startswith("blocks.") or (decay_adapter and n == "adapter.weight")
        )

    decay = [p for n, p in model.named_parameters() if decayed(n, p)]
    other = [p for n, p in model.named_parameters() if not decayed(n, p)]
    groups = [{"params": decay, "weight_decay": wd}, {"params": other, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def upcast(logits):
    # bf16 logits are summed in fp32; fp32 and fp64 stay as they are
    return logits.float() if logits.dtype in (torch.bfloat16, torch.float16) else logits


def loss_fn(model, x, y, passes=None):
    logits = model(x, passes=passes)
    return F.cross_entropy(upcast(logits).flatten(0, 1), y.flatten())


def pass_schedule(spec, n, seed):
    """Pass count for each of n micro-batches. "3" is fixed. A range like "1-5"
    is a shuffled multiset with equal counts and the leftovers on the midpoint,
    so the mean is exactly 3 and total compute matches the fixed run. It has its
    own generator, so weight init and batch order stay as in a fixed run."""
    lo, _, hi = spec.partition("-")
    lo, hi = int(lo), int(hi or lo)
    assert (lo + hi) % 2 == 0, "the range needs a whole-number midpoint"
    k = hi - lo + 1
    counts = torch.full((k,), n // k)
    counts[k // 2] += n - counts.sum()
    values = torch.repeat_interleave(torch.arange(lo, hi + 1), counts)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return values[perm].tolist()


def train_step(model, opt, micro_batches, clip, autocast, passes=None):
    """One optimizer update over a list of (x, y) micro-batches, with an optional
    pass count for each. Returns the mean loss and the gradient norm before clipping."""
    opt.zero_grad(set_to_none=True)
    total = 0.0
    passes = passes or [None] * len(micro_batches)
    for (x, y), p in zip(micro_batches, passes, strict=True):
        with autocast:
            loss = loss_fn(model, x, y, p) / len(micro_batches)
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return total, norm


@torch.no_grad()
def evaluate(model, batches, n_windows, micro, device, autocast, passes=None):
    model.eval()
    total, count = 0.0, 0
    for first in range(0, n_windows, micro):
        x, y = batches.get(first, min(micro, n_windows - first))
        with autocast:
            logits = model(x.to(device), passes=passes)
        total += F.cross_entropy(
            upcast(logits).flatten(0, 1), y.to(device).flatten(), reduction="sum"
        ).item()
        count += y.numel()
    model.train()
    return total / count


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=PRESETS, required=True)
    ap.add_argument("--passes", help='training passes, "3" or a range like "1-5" (per micro-batch)')
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--steps", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, help="stop early, schedule still uses --steps")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=128)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--decay-adapter", action="store_true", help="weight decay on the adapter too")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--eval-every", type=int, default=256)
    ap.add_argument("--eval-windows", type=int, default=512)
    ap.add_argument("--ckpt-every", type=int, default=512)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    meta = json.loads((Path(args.data) / "meta.json").read_text())
    cfg = Config(vocab=meta["vocab"], ctx=args.ctx, **PRESETS[args.model])

    torch.manual_seed(args.seed)
    model = Model(cfg).to(device)
    opt = make_optimizer(model, args.lr, args.wd, args.decay_adapter)
    train = Batches(Path(args.data) / "train.bin", cfg.ctx, args.seed)
    dev = Batches(Path(args.data) / "dev.bin", cfg.ctx, seed=0)
    autocast = (
        torch.autocast(device.type, dtype=torch.bfloat16) if args.dtype == "bf16" else nullcontext()
    )

    step = 0
    ckpt = out / "ckpt.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
        print(f"resumed at step {step}")
    else:
        run = {"args": vars(args), "config": asdict(cfg), "params": model.n_params()}
        run["device"] = str(device)
        run["torch"] = torch.__version__
        (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"{args.model}: {model.n_params():,} params on {device}")

    def save():
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step}
        torch.save(state, out / "ckpt.tmp")
        (out / "ckpt.tmp").replace(ckpt)

    schedule = pass_schedule(args.passes or str(cfg.n_passes), args.steps * args.accum, args.seed)
    seqs_per_step = args.micro * args.accum
    tokens_per_step = seqs_per_step * cfg.ctx
    stop = min(args.steps, args.max_steps or args.steps)
    log = open(out / "log.jsonl", "a")
    sync(device)
    t0, t_last, step_last = time.perf_counter(), time.perf_counter(), step

    while step < stop:
        lr = lr_at(step, args.steps, args.lr, args.min_lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        first = step * seqs_per_step
        micro = []
        for m in range(args.accum):
            x, y = train.get(first + m * args.micro, args.micro)
            micro.append((x.to(device), y.to(device)))
        passes = schedule[step * args.accum : (step + 1) * args.accum]
        loss, norm = train_step(model, opt, micro, args.clip, autocast, passes)
        step += 1

        if step % args.log_every == 0 or step == stop:
            loss, norm = loss.item(), norm.item()
            sync(device)
            now = time.perf_counter()
            tps = (step - step_last) * tokens_per_step / (now - t_last)
            t_last, step_last = now, step
            rec = {"step": step, "tokens": step * tokens_per_step, "loss": loss}
            rec |= {"grad_norm": norm, "lr": lr, "tok_s": round(tps), "time": now - t0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"step {step:5d}  loss {loss:.4f}  gnorm {norm:.3f}  {tps:,.0f} tok/s")

        if step % args.eval_every == 0 or step == stop:
            dev_loss = evaluate(model, dev, args.eval_windows, args.micro * 4, device, autocast)
            rec = {"step": step, "tokens": step * tokens_per_step, "dev_loss": dev_loss}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"step {step:5d}  dev {dev_loss:.4f}")
            # don't count eval time as training time
            t_last, step_last = time.perf_counter(), step

        if step % args.ckpt_every == 0 or step == stop:
            save()


if __name__ == "__main__":
    main()

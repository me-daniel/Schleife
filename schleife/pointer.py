"""Train and score sink chasing on shuffled edge tables."""

import argparse
import json
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from schleife.evaluate import load
from schleife.model import PRESETS, apply_rope, build
from schleife.train import (
    loss_fn,
    lr_at,
    make_optimizer,
    pass_schedule,
    pick_device,
    sync,
    train_step,
)

NODES, ARROW, QUERY, EQUAL, V = 128, 128, 129, 130, 132
CHAINS, EDGES = 4, 68
DEV = [1, 2, 4, 8]
TEST = [1, 2, 4, 6, 8, 10, 12, 14, 16]


def batch(rng, size, lo, hi, edges=EDGES):
    """Lay out four chains then a cycle, before relabelling and shuffling."""
    if not 1 <= lo <= hi <= 16:
        raise ValueError("hops must be in 1..16")
    rest = edges - CHAINS * (hi + 1)
    # a one-node cycle would be a fifth sink
    if rest < 0 or rest == 1 or edges > NODES:
        raise ValueError(f"{edges} edges do not fit four chains of {hi} hops")
    width = torch.randint(lo, hi + 1, (size, 1), generator=rng) + 1
    labels = torch.stack([torch.randperm(NODES, generator=rng)[:edges] for _ in range(size)])
    src = torch.stack([torch.randperm(edges, generator=rng) for _ in range(size)])
    end = CHAINS * width
    sink = (src < end) & ((src + 1) % width == 0)
    dst = torch.where(sink, src, torch.where(src == edges - 1, end, src + 1))
    start = torch.randint(CHAINS, (size, 1), generator=rng) * width

    x = torch.full((size, edges * 3 + 3), ARROW)
    x[:, 0:-3:3] = labels.gather(1, src)
    x[:, 2:-3:3] = labels.gather(1, dst)
    x[:, -3] = QUERY
    x[:, -2:-1] = labels.gather(1, start)
    x[:, -1] = EQUAL
    y = torch.full_like(x, -100)
    y[:, -1:] = labels.gather(1, start + width - 1)
    return x, y


def source_loss(model, x):
    """Teach block one where to read the source in each triple, including '? s ='."""
    block = model.blocks[0]
    b, t = x.shape
    heads = block.attn.n_heads
    qkv = block.attn.qkv(block.norm1(model.embed(x)))
    q, k, _ = qkv.view(b, t, 3, heads, -1).permute(2, 0, 3, 1, 4)
    q, k = [apply_rope(a, model.cos[:t], model.sin[:t]) for a in (q, k)]
    pos = torch.arange(2, t, 3, device=x.device)
    logits = (q[:, :, 2::3] @ k.transpose(-1, -2)) / q.size(-1) ** 0.5
    logits.masked_fill_(torch.arange(t, device=x.device) > pos[:, None], -torch.inf)
    target = pos - 2
    target[-1] = t - 2
    return F.cross_entropy(logits.flatten(0, 2), target.repeat(b * heads))


@torch.no_grad()
def predict(model, x, passes):
    trace = []
    model(x, passes=max(passes), trace=trace)
    h = torch.stack([trace[p - 1][:, -1] for p in passes])
    return F.linear(model.norm(h), model.embed.weight).argmax(-1)


def score(model, hops, passes, per_k, seed, device, deadline=None, edges=EDGES):
    rng = torch.Generator().manual_seed(seed)
    correct = torch.empty(len(hops), len(passes), per_k, dtype=torch.bool, device=device)
    training = model.training
    model.eval()
    for i, k in enumerate(hops):
        for j in range(0, per_k, 64):
            if deadline is not None:
                sync(device)
                if time.perf_counter() >= deadline:
                    model.train(training)
                    return None
            x, y = batch(rng, min(64, per_k - j), k, k, edges)
            pred = predict(model, x.to(device), passes)
            correct[i, :, j : j + len(x)] = pred == y[:, -1].to(device)
    model.train(training)
    return correct.cpu().numpy()


def evaluate(args):
    device = pick_device(args.device)
    model, _ = load(args.run, device)
    passes = list(range(1, args.passes + 1)) if model.cfg.n_passes > 1 else [1]
    correct = score(model, TEST, passes, args.per_k, 123, device)
    acc = correct.mean(-1)
    out = Path(args.run) / "eval"
    out.mkdir(exist_ok=True)
    np.savez(out / "pointer.npz", hops=TEST, passes=passes, correct=correct, acc=acc)
    result = {"hops": TEST, "passes": passes, "per_k": args.per_k, "acc": acc.tolist()}
    (out / "pointer.json").write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def pointer_optimizer(model, lr, wd, residual_scale):
    """Scale both the initial residual projections and their AdamW step size."""
    if not 0 < residual_scale <= 1:
        raise ValueError("residual scale must be in (0, 1]")
    opt = make_optimizer(model, lr, wd)
    if residual_scale != 1:
        outputs = [
            proj.weight for block in model.blocks for proj in (block.attn.out, block.mlp.down)
        ]
        for weight in outputs:
            weight.mul_(residual_scale)
        scaled = set(outputs)
        decay = opt.param_groups[0]
        decay["params"] = [p for p in decay["params"] if p not in scaled]
        opt.add_param_group(
            dict(params=outputs, weight_decay=wd, lr=lr * residual_scale, lr_scale=residual_scale)
        )
    return opt


def train(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    model = build(args.model, vocab=V, ctx=256).to(device)
    opt = pointer_optimizer(model, args.lr, args.wd, args.residual_scale)
    rng = torch.Generator().manual_seed(args.seed)
    lo, _, hi = args.hops.partition("-")
    hops = int(lo), int(hi or lo)
    schedule = pass_schedule(args.passes or str(model.cfg.n_passes), args.steps, args.seed)
    autocast = (
        torch.autocast(device.type, dtype=torch.bfloat16) if args.dtype == "bf16" else nullcontext()
    )

    step = 0
    ckpt = out / "ckpt.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.set_state(state["rng"])
        step = state["step"]
        print(f"resumed at step {step}")
    else:
        if args.init_from:
            # Load after residual scaling so trained projections are not scaled twice.
            state = torch.load(Path(args.init_from) / "ckpt.pt", map_location="cpu")
            model.load_state_dict(state["model"])
            del state
        run = {"args": vars(args), "config": asdict(model.cfg), "params": model.n_params()}
        run |= {"device": str(device), "torch": torch.__version__}
        (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"{args.model}: {model.n_params():,} params on {device}")

    def save():
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step}
        torch.save(state | {"rng": rng.get_state()}, out / "ckpt.tmp")
        (out / "ckpt.tmp").replace(ckpt)

    tokens = args.batch * (args.edges * 3 + 3)
    sync(device)
    t0 = t_last = time.perf_counter()
    step_last = step
    deadline = t0 + args.minutes * 60 if args.minutes is not None else None
    with open(out / "log.jsonl", "a") as log:
        while step < args.steps:
            lr = lr_at(step, args.steps, args.lr, args.min_lr, args.warmup)
            for g in opt.param_groups:
                g["lr"] = lr * g.get("lr_scale", 1.0)
            x, y = batch(rng, args.batch, *hops, args.edges)
            x, y = x.to(device), y.to(device)
            if step < args.guide:
                # answer-only training stalls on the four sinks, which counting alone finds
                opt.zero_grad(set_to_none=True)
                with autocast:
                    loss = loss_fn(model, x, y, schedule[step]) + source_loss(model, x)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            else:
                loss, norm = train_step(model, opt, [(x, y)], 1.0, autocast, [schedule[step]])
            step += 1
            if deadline is not None:
                sync(device)
            stop = step == args.steps or (deadline is not None and time.perf_counter() >= deadline)
            rec = {"step": step, "tokens": step * tokens}
            if step % args.log_every == 0 or stop:
                loss, norm = loss.item(), norm.item()
                sync(device)
                now = time.perf_counter()
                tps = (step - step_last) * tokens / (now - t_last)
                t_last, step_last = now, step
                stats = {"loss": loss, "grad_norm": norm, "lr": lr, "tok_s": round(tps)}
                print(json.dumps(rec | stats | {"time": now - t0}), file=log, flush=True)
                print(f"step {step:5d}  loss {loss:.4f}  gnorm {norm:.3f}  {tps:,.0f} tok/s")

            if step % args.eval_every == 0 or step == args.steps:
                passes = [1, 3, 5]
                dev = [k for k in DEV if CHAINS * (k + 1) <= args.edges]
                seed = 10_000 + args.seed
                correct = score(model, dev, passes, 512, seed, device, deadline, args.edges)
                if correct is None:
                    save()
                    break
                acc = correct.mean(-1).tolist()
                scores = {
                    f"k{k}p{p}": acc[i][j] for i, k in enumerate(dev) for j, p in enumerate(passes)
                }
                print(json.dumps(rec | {"acc": scores}), file=log, flush=True)
                print(f"step {step:5d}  dev {scores}")
                t_last, step_last = time.perf_counter(), step
                stop |= deadline is not None and t_last >= deadline

            if step % args.ckpt_every == 0 or stop:
                save()
            if stop:
                break


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--model", choices=PRESETS, required=True)
    tr.add_argument("--passes")
    tr.add_argument("--seed", type=int, default=17)
    tr.add_argument("--lr", type=float, default=2.4e-3)
    tr.add_argument("--min-lr", type=float, default=2.4e-4)
    tr.add_argument("--steps", type=int, default=6000)
    tr.add_argument("--warmup", type=int, default=256)
    tr.add_argument("--batch", type=int, default=64)
    tr.add_argument("--hops", default="1-8")
    tr.add_argument("--edges", type=int, default=EDGES)
    tr.add_argument("--wd", type=float, default=0.1)
    tr.add_argument("--guide", type=int, default=0)
    tr.add_argument(
        "--residual-scale",
        type=float,
        default=1.0,
        help="multiply initialization and learning rate of attention and MLP output weights",
    )
    tr.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    tr.add_argument("--eval-every", type=int, default=500)
    tr.add_argument("--ckpt-every", type=int, default=500)
    tr.add_argument("--log-every", type=int, default=10)
    tr.add_argument("--out", required=True)
    tr.add_argument("--init-from", help="start a fresh run with weights from this run directory")
    tr.add_argument("--minutes", type=float)
    ev = sub.add_parser("eval")
    ev.add_argument("run")
    ev.add_argument("--passes", type=int, default=12)
    ev.add_argument("--per-k", type=int, default=1000)
    for parser in (tr, ev):
        parser.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

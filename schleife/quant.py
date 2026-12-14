"""Weight-only round-to-nearest quantization, simulated in fp32, and how its
error moves through the passes of a looped model.

    uv run python -m schleife.quant runs/stage2/D-s17 --split dev --stories 500

Conditions, all against one FP run: int8 or int4 on every pass, int4 with the
adapter left in FP, and int4 on one pass only (a pulse). Per story and pass end
it saves KL(FP || Q), the NLL difference and the squared state error, raw
and between RMS-normalised states (what the readout and every sublayer see). For int4
on every pass it also splits the error after every adapter and block visit into
the module's own rounding on the clean FP input (local) and the incoming error
pushed through the quantized module (propagated).
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from schleife.evaluate import load, story_windows
from schleife.train import pick_device


def rtn(w, bits, group=64):
    """Symmetric round-to-nearest in groups of one output row along the input
    dim, levels -(2^(b-1) - 1) .. 2^(b-1) - 1, returned dequantized."""
    top = 2 ** (bits - 1) - 1
    g = w.float().reshape(w.shape[0], -1, group)
    scale = (g.abs().amax(-1, keepdim=True) / top).clamp(min=1e-12)  # all-zero groups stay 0
    return ((g / scale).round().clamp(-top, top) * scale).reshape(w.shape)


def quantized(model, bits, group=64, keep=(), diag=()):
    """A copy with every nn.Linear rounded (attention, MLP, adapter) except
    the names in keep. The tied embedding is an nn.Embedding and stays FP.
    For the names in diag, the diagonal of the leading square block is kept
    in FP and only the rest is rounded."""
    q = copy.deepcopy(model)
    for name, m in q.named_modules():
        if isinstance(m, nn.Linear) and name not in keep:
            w = m.weight.data
            d = w.diagonal().clone() if name in diag else None
            if d is not None:
                w = w.clone()
                w.diagonal().zero_()
            w = rtn(w, bits, group)
            if d is not None:
                w.diagonal().copy_(d)
            m.weight.data = w
    return q


def run(models, idx, record=None):
    """Model.forward with models[p] (copies of one model) supplying the
    adapter and blocks of pass p. Returns the state after every pass. record,
    if a list, gets (module, input, output) of every adapter and block visit."""
    m0 = models[0]
    T = idx.shape[1]
    cos, sin = m0.cos[:T], m0.sin[:T]
    e = m0.embed(idx)
    h, states = e, []
    for p, m in enumerate(models):
        if p and m.cfg.inject:
            x = torch.cat([m.rms(h), m.rms(e)], dim=-1)
            h = m.adapter(x)
            if record is not None:
                record.append((("adapter", p), x, h))
        for i, block in enumerate(m.blocks):
            x, h = h, block(h, cos, sin)
            if record is not None:
                record.append((("block", i), x, h))
        states.append(h)
    return states


def apply(model, key, x):
    kind, i = key
    if kind == "adapter":
        return model.adapter(x)
    T = x.shape[1]
    return model.blocks[i](x, model.cos[:T], model.sin[:T])


def visit_names(cfg, passes):
    names = []
    for p in range(passes):
        if p and cfg.inject:
            names.append(f"p{p + 1}.adapter")
        names += [f"p{p + 1}.b{i + 1}" for i in range(cfg.n_blocks)]
    return names


def sq(d):
    return d.pow(2).sum(-1)


@torch.no_grad()
def measure(fp, conds, X, Y, passes):
    """One batch. Returns {key: (passes, B, T)} token values and {key: (visits,)}
    sums over scored tokens for the "int4" condition."""
    m = (Y != -100).float()
    Yc = Y.clamp(min=0)

    def logp(h):
        return F.log_softmax(F.linear(fp.norm(h), fp.embed.weight).float(), -1)

    rec_f, rec_q = [], []
    hf = run([fp] * passes, X, rec_f)
    lf = [logp(h) for h in hf]
    nll_f = [-lp.gather(-1, Yc[..., None])[..., 0] for lp in lf]
    out = {"fp/nll": torch.stack(nll_f), "fp/sq": torch.stack([sq(h) for h in hf])}
    out["fp/step_sq"] = torch.stack(
        [sq(hf[0] - fp.embed(X))] + [sq(hf[r] - hf[r - 1]) for r in range(1, passes)]
    )

    for name, models in conds.items():
        hq = run(models, X, rec_q if name == "int4" else None)
        kl, dnll, err, nerr = [], [], [], []
        for r in range(passes):
            lq = logp(hq[r])
            kl.append((lf[r].exp() * (lf[r] - lq)).sum(-1))
            dnll.append(-lq.gather(-1, Yc[..., None])[..., 0] - nll_f[r])
            err.append(sq(hq[r] - hf[r]))
            nerr.append(sq(fp.rms(hq[r]) - fp.rms(hf[r])))
        out |= {
            f"{name}/kl": torch.stack(kl),
            f"{name}/dnll": torch.stack(dnll),
            f"{name}/sq": torch.stack(err),
            f"{name}/nsq": torch.stack(nerr),
        }

    # Q(x_Q) - F(x_F) = [Q(x_F) - F(x_F)] + [Q(x_Q) - Q(x_F)], i.e. local + propagated
    q4 = conds["int4"][0]
    vis = {k: [] for k in ("fp_sq", "total_sq", "local_sq", "prop_sq", "dot")}
    for (key, xf, yf), (_, _, yq) in zip(rec_f, rec_q, strict=True):
        qf = apply(q4, key, xf)
        local, prop = qf - yf, yq - qf
        for k, v in (
            ("fp_sq", sq(yf)),
            ("total_sq", sq(yq - yf)),
            ("local_sq", sq(local)),
            ("prop_sq", sq(prop)),
            ("dot", (local * prop).sum(-1)),
        ):
            vis[k].append((v * m).sum())
    return out, {k: torch.stack(v) for k, v in vis.items()}


def weight_stats(fp, q, group=64):
    """Per nn.Linear: relative rounding error ||W_q - W|| / ||W|| and the
    mean crest factor (absmax / rms) of its groups."""
    qm = dict(q.named_modules())
    out = {}
    for n, m in fp.named_modules():
        if isinstance(m, nn.Linear):
            w = m.weight.float()
            g = w.reshape(w.shape[0], -1, group)
            crest = g.abs().amax(-1) / g.pow(2).mean(-1).sqrt().clamp(min=1e-12)
            out[n] = {
                "err": ((qm[n].weight - w).norm() / w.norm()).item(),
                "crest": crest.mean().item(),
            }
    return out


def sample_stories(tokens, starts, n, seed=0):
    """n stories drawn at random (test is in its original order), joined
    into one token stream. Returns (ids, tokens, starts)."""
    ends = np.append(starts[1:], len(tokens))
    ids = np.sort(np.random.default_rng(seed).choice(len(starts), n, replace=False))
    parts = [np.asarray(tokens[starts[i] : ends[i]]) for i in ids]
    sub_starts = np.cumsum([0] + [len(p) for p in parts[:-1]])
    return ids, np.concatenate(parts), sub_starts


def batches(tokens, starts, eos, ctx, batch):
    buf = []
    for item in story_windows(tokens, starts, eos, ctx):
        buf.append(item)
        if len(buf) == batch:
            yield pad(buf)
            buf = []
    if buf:
        yield pad(buf)


def pad(buf):
    T = max(len(x) for _, x, _ in buf)
    X = torch.zeros(len(buf), T, dtype=torch.long)
    Y = torch.full((len(buf), T), -100, dtype=torch.long)
    for j, (_, x, y) in enumerate(buf):
        X[j, : len(x)] = torch.from_numpy(x)
        Y[j, : len(y)] = torch.from_numpy(y)
    return np.array([i for i, _, _ in buf]), X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--stories", type=int, default=2000, help="N stories drawn with a fixed seed")
    ap.add_argument(
        "--passes", type=int, help="default: 8 for a looped model, its own depth otherwise"
    )
    ap.add_argument(
        "--pulses", type=int, nargs="*", default=[1, 2, 6], help="passes to run in int4 alone"
    )
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    fp, _ = load(args.run, device)
    cfg = fp.cfg
    looped = cfg.n_passes > 1
    passes = args.passes or (8 if looped else 1)
    q4, q8 = quantized(fp, 4), quantized(fp, 8)
    conds = {"int8": [q8] * passes, "int4": [q4] * passes}
    if cfg.inject:
        conds["int4-fpW"] = [quantized(fp, 4, keep=("adapter",))] * passes
        conds["int4-diag"] = [quantized(fp, 4, diag=("adapter",))] * passes
    for k in args.pulses if looped else []:
        if k <= passes:
            conds[f"int4@{k}"] = [q4 if r == k - 1 else fp for r in range(passes)]
    if looped and 2 in args.pulses:
        # a small pulse, to see whether the int4 one is past the linear range
        conds["int8@2"] = [q8 if r == 1 else fp for r in range(passes)]

    meta = json.loads((Path(args.data) / "meta.json").read_text())
    tokens = np.memmap(Path(args.data) / f"{args.split}.bin", dtype=np.uint16, mode="r")
    ids, tokens, starts = sample_stories(
        tokens, np.load(Path(args.data) / f"{args.split}.idx.npy"), args.stories
    )

    n = len(starts)
    per_story, vis_sum, cnt = {}, {}, np.zeros(n, dtype=np.int64)
    for rows, X, Y in batches(tokens, starts, meta["eos_id"], cfg.ctx, args.batch):
        X, Y = X.to(device), Y.to(device)
        out, vis = measure(fp, conds, X, Y, passes)
        m = (Y != -100).float()
        np.add.at(cnt, rows, m.sum(1).long().cpu().numpy())
        for k, v in out.items():
            np.add.at(
                per_story.setdefault(k, np.zeros((n, passes))),
                rows,
                (v * m).sum(-1).cpu().numpy().T,
            )
        for k, v in vis.items():
            vis_sum[k] = vis_sum.get(k, 0) + v.cpu().numpy()

    tag = f"quant-{args.split}{args.stories}"
    out_dir = Path(args.run) / "eval"
    out_dir.mkdir(exist_ok=True)
    np.savez(
        out_dir / f"{tag}.npz",
        ids=ids,
        cnt=cnt,
        **{k.replace("/", "."): v for k, v in per_story.items()},
    )
    total = int(cnt.sum())
    summary = {"split": args.split, "stories": n, "tokens": total, "passes": passes, "dim": cfg.dim}
    summary["mean"] = {k: (v.sum(0) / total).tolist() for k, v in per_story.items()}
    summary["visits"] = visit_names(cfg, passes)
    summary["visit_mean"] = {k: (v / total).tolist() for k, v in vis_sum.items()}
    summary["weights"] = {"int4": weight_stats(fp, q4), "int8": weight_stats(fp, q8)}
    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=1) + "\n")
    for k in ("fp/nll", "int4/kl", "int8/kl"):
        print(k, " ".join(f"{x:.4f}" for x in summary["mean"][k]))


if __name__ == "__main__":
    main()

"""Score a trained model on the test stories, at one or more pass counts.

    uv run python -m schleife.evaluate runs/looped-s17 --passes 1 2 3 4 6

Every story is scored on its own, starting after an <|eos|> token, in
non-overlapping windows of ctx tokens. Per-story NLL sums are saved, so two
models can be compared story by story. Pass counts already scored are skipped
(not with --limit, which saves nothing).
"""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from schleife.model import Config, Model
from schleife.train import Batches, evaluate, pick_device, sync


def load(run_dir, device):
    run = json.loads((Path(run_dir) / "run.json").read_text())
    model = Model(Config(**run["config"]))
    state = torch.load(Path(run_dir) / "ckpt.pt", map_location="cpu")
    model.load_state_dict(state["model"])
    return model.to(device).eval(), run


def story_windows(tokens, starts, eos, ctx):
    """Yield (story index, input, target) for every window of every story."""
    ends = np.append(starts[1:], len(tokens))
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        seq = np.concatenate([[eos], tokens[a:b]]).astype(np.int64)
        for w in range(0, len(seq) - 1, ctx):
            chunk = seq[w : w + ctx + 1]
            yield i, chunk[:-1], chunk[1:]


@torch.no_grad()
def score(model, tokens, starts, eos, passes, device, batch=64, limit=None):
    """Returns per-story (nll sum, token count) arrays."""
    if limit:
        starts = starts[:limit]
        tokens = tokens[: starts[-1] + np.diff(starts).max()]
    n = len(starts)
    nll, cnt = np.zeros(n), np.zeros(n, dtype=np.int64)
    ctx = model.cfg.ctx
    buf = []

    def flush():
        T = max(len(x) for _, x, _ in buf)
        X = torch.zeros(len(buf), T, dtype=torch.long)
        Y = torch.full((len(buf), T), -100, dtype=torch.long)
        for j, (_, x, y) in enumerate(buf):
            X[j, : len(x)] = torch.from_numpy(x)
            Y[j, : len(y)] = torch.from_numpy(y)
        logits = model(X.to(device), passes=passes).float()
        loss = F.cross_entropy(logits.transpose(1, 2), Y.to(device), reduction="none")
        loss = loss.sum(1).cpu().numpy()
        for j, (i, _, y) in enumerate(buf):
            nll[i] += loss[j]
            cnt[i] += len(y)
        buf.clear()

    for item in story_windows(tokens, starts, eos, ctx):
        buf.append(item)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return nll, cnt


@torch.no_grad()
def latency(model, device, passes, prefill=128, decode=64, reps=5):
    """Median ms for a batch-1 prefill and for one cached decode step."""
    x = torch.randint(0, model.cfg.vocab, (1, prefill + decode), device=device)
    pre, dec = [], []
    for r in range(reps + 1):
        cache = Model.new_cache(model.cfg, passes)
        sync(device)
        t0 = time.perf_counter()
        model(x[:, :prefill], passes=passes, cache=cache)
        sync(device)
        t1 = time.perf_counter()
        for t in range(prefill, prefill + decode):
            model(x[:, t : t + 1], passes=passes, cache=cache, pos=t)
        sync(device)
        t2 = time.perf_counter()
        if r:  # first round is warm-up
            pre.append(1e3 * (t1 - t0))
            dec.append(1e3 * (t2 - t1) / decode)
    return float(np.median(pre)), float(np.median(dec))


@torch.no_grad()
def pass_stats(model, x, passes):
    """Per pass: RMS of the residual stream, and its relative step and cosine
    to the previous pass, averaged over positions."""
    trace = []
    model(x, passes=passes, trace=trace)
    out = []
    for k, h in enumerate(trace):
        r = {"pass": k + 1, "rms": h.pow(2).mean().sqrt().item()}
        if k:
            prev = trace[k - 1]
            r["step"] = ((h - prev).norm(dim=-1) / h.norm(dim=-1)).mean().item()
            r["cos"] = F.cosine_similarity(h, prev, dim=-1).mean().item()
        out.append(r)
    return out


def sizes(cfg, n_params, passes, bytes_per=2):
    """Weight MiB and KV-cache MiB for one full context, both in bf16."""
    weights = n_params * bytes_per / 2**20
    kv = 2 * cfg.n_blocks * passes * cfg.ctx * cfg.dim * bytes_per / 2**20
    return weights, kv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--passes", type=int, nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, help="only the first N stories")
    ap.add_argument("--latency", action="store_true", help="only time prefill and decode")
    ap.add_argument("--threads", type=int, help="CPU threads")
    ap.add_argument("--diag", type=int, metavar="PASSES", help="only per-pass state statistics")
    ap.add_argument(
        "--dev-windows", type=int, metavar="N", help="only dev loss on training's first N windows"
    )
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    model, run = load(args.run, device)
    cfg = model.cfg
    meta = json.loads((Path(args.data) / "meta.json").read_text())
    tokens = np.memmap(Path(args.data) / f"{args.split}.bin", dtype=np.uint16, mode="r")
    starts = np.load(Path(args.data) / f"{args.split}.idx.npy")
    out = Path(args.run) / "eval"
    out.mkdir(exist_ok=True)

    if args.diag:
        x, _ = Batches(Path(args.data) / "dev.bin", cfg.ctx, seed=0).get(0, 64)
        stats = pass_stats(model, x.to(device), args.diag)
        (out / "diag.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(json.dumps(stats))
        return

    if args.dev_windows:
        # The windows training logged its dev loss on, so the 3-pass value can be
        # checked against the log.
        dev = Batches(Path(args.data) / "dev.bin", cfg.ctx, seed=0)
        results = []
        for passes in args.passes or [cfg.n_passes]:
            loss = evaluate(model, dev, args.dev_windows, 64, device, nullcontext(), passes=passes)
            results.append({"passes": passes, "windows": args.dev_windows, "nats": loss})
            print(json.dumps(results[-1]))
        (out / "dev-windows.json").write_text(json.dumps(results, indent=2) + "\n")
        return

    if args.latency:
        # Latency only, on its own so it can get a quiet GPU while scoring runs elsewhere.
        results = []
        for passes in args.passes or [cfg.n_passes]:
            prefill_ms, decode_ms = latency(model, device, passes)
            r = {"passes": passes, "device": str(device), "prefill_ms": prefill_ms}
            results.append(r | {"decode_ms": decode_ms})
            print(json.dumps(results[-1]))
        (out / "latency.json").write_text(json.dumps(results, indent=2) + "\n")
        return

    for passes in args.passes or [cfg.n_passes]:
        path = out / f"{args.split}-p{passes}.json"
        if path.exists() and not args.limit:
            continue
        nll, cnt = score(model, tokens, starts, meta["eos_id"], passes, device, limit=args.limit)
        if not args.limit:
            np.savez(out / f"{args.split}-p{passes}.npz", nll=nll, cnt=cnt)
        weights, kv = sizes(cfg, model.n_params(), passes)
        r = {"split": args.split, "passes": passes, "nats": nll.sum() / cnt.sum()}
        r |= {"stories": len(nll), "tokens": int(cnt.sum()), "weight_mib": weights, "kv_mib": kv}
        print(json.dumps(r))
        if not args.limit:
            path.write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    main()

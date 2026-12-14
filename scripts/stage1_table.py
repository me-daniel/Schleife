"""Stage 1 tables from runs/stage1/*/eval: test nats per seed, paired differences, pass sweep.

    uv run python scripts/stage1_table.py

Differences are taken within a seed, story by story, so the story-level noise
is shared. The interval is a bootstrap over stories (2,000 resamples), per seed.
"""

import json
from pathlib import Path

import numpy as np

RUNS = Path("runs/stage1")
SEEDS = [17, 29, 43]
MODELS = {"deep": 1, "looped": 3, "thin": 1, "shallow": 1}


def per_story(model, seed, passes):
    d = np.load(RUNS / f"{model}-s{seed}" / "eval" / f"test-p{passes}.npz")
    return d["nll"], d["cnt"]


def nats(nll, cnt):
    return nll.sum() / cnt.sum()


def paired(a, b, cnt, rng, reps=2000):
    """Mean token-level difference a - b, with a 95% bootstrap interval over stories."""
    diff = a - b
    idx = rng.integers(0, len(diff), (reps, len(diff)))
    boot = diff[idx].sum(1) / cnt[idx].sum(1)
    return nats(diff, cnt), *np.percentile(boot, [2.5, 97.5])


def decode_ms(model, passes):
    """Mean over seeds of the batch-1 cached decode time."""
    vals = []
    for s in SEEDS:
        lat = json.loads((RUNS / f"{model}-s{s}" / "eval" / "latency.json").read_text())
        vals += [r["decode_ms"] for r in lat if r["passes"] == passes]
    return np.mean(vals)


def main():
    rng = np.random.default_rng(0)
    cnt0 = per_story("deep", 17, 1)[1]
    for m, p in MODELS.items():
        for s in SEEDS:
            assert np.array_equal(per_story(m, s, p)[1], cnt0), f"{m}-s{s}: different stories"
    print(f"test: {len(cnt0):,} stories, {cnt0.sum():,} tokens\n")

    print("| model | params | " + " | ".join(f"s{s}" for s in SEEDS) + " | mean | decode ms |")
    print("|---|---|" + "---|" * (len(SEEDS) + 2))
    for m, p in MODELS.items():
        vals = [nats(*per_story(m, s, p)) for s in SEEDS]
        params = json.loads((RUNS / f"{m}-s17" / "run.json").read_text())["params"]
        cells = " | ".join(f"{v:.4f}" for v in vals)
        ms = decode_ms(m, p)
        print(f"| {m} | {params / 1e6:.2f}M | {cells} | {np.mean(vals):.4f} | {ms:.2f} |")

    print("\nlooped minus other, per seed (95% bootstrap over stories):\n")
    print("| vs | " + " | ".join(f"s{s}" for s in SEEDS) + " |")
    print("|---|" + "---|" * len(SEEDS))
    for other in ["shallow", "thin", "deep"]:
        cells = []
        for s in SEEDS:
            a, cnt = per_story("looped", s, 3)
            b, _ = per_story(other, s, MODELS[other])
            d, lo, hi = paired(a, b, cnt, rng)
            cells.append(f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        print(f"| {other} | " + " | ".join(cells) + " |")

    print("\nlooped at other pass counts (trained with 3):\n")
    print("| passes | " + " | ".join(f"s{s}" for s in SEEDS) + " | decode ms |")
    print("|---|" + "---|" * (len(SEEDS) + 1))
    for p in [1, 2, 3, 4, 5, 6, 8]:
        cells = " | ".join(f"{nats(*per_story('looped', s, p)):.4f}" for s in SEEDS)
        print(f"| {p} | {cells} | {decode_ms('looped', p):.2f} |")


if __name__ == "__main__":
    main()

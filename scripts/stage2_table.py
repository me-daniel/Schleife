"""Stage 2 tables: test nats per arm and seed, differences to A, pass sweeps, and the
criteria fixed before training, checked per seed on test and on dev.

    uv run python scripts/stage2_table.py

A is Stage 1's looped run. Differences are taken within a seed, story by story, with
a 2,000-resample bootstrap over stories. The seed is the unit of inference; the
bootstrap only describes test-set noise. Dev is training's 2,048 dev windows
(eval2.sh), so its 3-pass value can be checked against the training log.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

SEEDS = [17, 29, 43]
ARMS = {"A": "looped, 3 passes", "B": "looped, 1-5", "C": "adapter, 3", "D": "adapter, 1-5"}
PASSES = [1, 2, 3, 4, 5, 6, 8]
MARGIN = 0.010


def run_dir(arm, seed):
    return Path(f"runs/stage1/looped-s{seed}" if arm == "A" else f"runs/stage2/{arm}-s{seed}")


def per_story(arm, seed, passes):
    d = np.load(run_dir(arm, seed) / "eval" / f"test-p{passes}.npz")
    return d["nll"], d["cnt"]


def nats(nll, cnt):
    return nll.sum() / cnt.sum()


def paired(a, b, cnt, rng, reps=2000):
    diff = a - b
    idx = rng.integers(0, len(diff), (reps, len(diff)))
    boot = diff[idx].sum(1) / cnt[idx].sum(1)
    return nats(diff, cnt), *np.percentile(boot, [2.5, 97.5])


def test(arm, seed, passes):
    return nats(*per_story(arm, seed, passes))


def dev(arm, seed, passes):
    f = run_dir(arm, seed) / "eval" / "dev-windows.json"
    if not f.exists():
        return None
    return next((r["nats"] for r in json.loads(f.read_text()) if r["passes"] == passes), None)


def logged_dev(arm, seed):
    rows = [json.loads(line) for line in open(run_dir(arm, seed) / "log.jsonl")]
    return [r["dev_loss"] for r in rows if "dev_loss" in r][-1]


def decode_ms(arm, passes):
    vals = []
    for s in SEEDS:
        lat = json.loads((run_dir(arm, s) / "eval" / "latency.json").read_text())
        vals += [r["decode_ms"] for r in lat if r["passes"] == passes]
    return np.mean(vals)


def criteria(score):
    """score(arm, seed, passes) -> nats or None. One row per criterion, one cell per seed."""
    rows = []
    for arm in "BD":
        cells = []
        for s in SEEDS:
            a, x = score("A", s, 3), score(arm, s, 3)
            cells.append(None if None in (a, x) else (x - a <= MARGIN, f"{x - a:+.4f}"))
        rows.append((f"{arm} at 3 within {MARGIN:.3f} of A", cells))
    for arm in "BD":
        cells = []
        for s in SEEDS:
            v = [score(arm, s, p) for p in range(1, 6)]
            ok = None if None in v else all(b < a for a, b in pairwise(v))
            cells.append(None if ok is None else (ok, f"best at {1 + int(np.argmin(v))}"))
        rows.append((f"{arm} improves 1 -> 5", cells))
    for arm, label in [("D", "primary"), ("B", "secondary")]:
        cells = []
        for s in SEEDS:
            v = [score(arm, s, p) for p in range(1, 7)]
            cells.append(None if None in v else (v[5] < min(v[:5]), f"{v[5] - min(v[:5]):+.4f}"))
        rows.append((f"{arm} at 6 below 1..5 ({label})", cells))
    return rows


def print_criteria(title, score):
    print(f"\n{title} (cell: pass/fail and the margin):\n")
    print("| criterion | " + " | ".join(f"s{s}" for s in SEEDS) + " |")
    print("|---|" + "---|" * len(SEEDS))
    for name, cells in criteria(score):
        out = ["n/a" if c is None else f"{'pass' if c[0] else 'fail'} ({c[1]})" for c in cells]
        print(f"| {name} | " + " | ".join(out) + " |")


def main():
    rng = np.random.default_rng(0)
    cnt0 = per_story("A", 17, 3)[1]
    for arm in ARMS:
        for s in SEEDS:
            for p in PASSES:
                assert np.array_equal(per_story(arm, s, p)[1], cnt0), (
                    f"{arm}-s{s} p{p}: different stories"
                )
    print(f"test: {len(cnt0):,} stories, {cnt0.sum():,} tokens")

    print("\ntest nats at 3 passes, logged dev at the end of training, decode ms:\n")
    print("| arm | " + " | ".join(f"s{s}" for s in SEEDS) + " | mean | dev mean | decode ms |")
    print("|---|" + "---|" * (len(SEEDS) + 3))
    for arm, desc in ARMS.items():
        vals = [test(arm, s, 3) for s in SEEDS]
        devs = [logged_dev(arm, s) for s in SEEDS]
        cells = " | ".join(f"{v:.4f}" for v in vals)
        print(
            f"| {arm} ({desc}) | {cells} | {np.mean(vals):.4f} | "
            f"{np.mean(devs):.4f} | {decode_ms(arm, 3):.2f} |"
        )

    print("\narm minus A at 3 passes, per seed (95% bootstrap over stories):\n")
    print("| arm | " + " | ".join(f"s{s}" for s in SEEDS) + " |")
    print("|---|" + "---|" * len(SEEDS))
    for arm in "BCD":
        cells = []
        for s in SEEDS:
            a, cnt = per_story("A", s, 3)
            b, _ = per_story(arm, s, 3)
            d, lo, hi = paired(b, a, cnt, rng)
            cells.append(f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        print(f"| {arm} | " + " | ".join(cells) + " |")

    print("\ntest nats by pass count, mean of 3 seeds (min-max over seeds), and A's decode ms:\n")
    print("| passes | " + " | ".join(ARMS) + " | A decode ms |")
    print("|---|" + "---|" * (len(ARMS) + 1))
    for p in PASSES:
        cells = []
        for arm in ARMS:
            v = [test(arm, s, p) for s in SEEDS]
            cells.append(f"{np.mean(v):.4f} ({min(v):.3f}-{max(v):.3f})")
        print(f"| {p} | " + " | ".join(cells) + f" | {decode_ms('A', p):.2f} |")

    print_criteria("criteria on test", test)
    print_criteria("criteria on dev", dev)

    print("\ndev windows at 3 passes vs the training log (fp32 here, bf16 in training):\n")
    for arm in ARMS:
        diffs = [dev(arm, s, 3) - logged_dev(arm, s) for s in SEEDS if dev(arm, s, 3) is not None]
        if diffs:
            print(f"{arm}: " + ", ".join(f"{d:+.4f}" for d in diffs))


if __name__ == "__main__":
    main()

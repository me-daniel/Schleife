"""Stage 3 tables: int4/int8 rounding through the passes, per arm and seed, and the
contrasts fixed before test was read (reviews are local; the rule is in the README).

    uv run python scripts/stage3_table.py            # test, 2,000 stories
    uv run python scripts/stage3_table.py dev 500

Contrasts are taken within a seed on the same stories, with a 2,000-resample story
bootstrap; the statistic is recomputed on every draw. The seed is the unit.
"""

import json
import sys
from pathlib import Path

import numpy as np

SEEDS = [17, 29, 43]
ARMS = ["A", "B", "C", "D", "E", "F", "G", "H"]
REFS = ["deep", "thin", "shallow"]
CONTRASTS = {
    "P1 int4 KL at 3 passes": (["B", "A"], ["D", "C"]),
    "P2 int4 KL8 - KL3": (["B", "A"], ["D", "C"], ["D", "B"]),
    "P3 pulse at 2, normalised gain 2->3": (["B", "A"], ["D", "C"]),
}
# E, F, G (Stage 4) came after Stage 3, so its contrasts with D are a follow-up
FOLLOW_UP = {
    "P1 int4 KL at 3 passes": (
        ["E", "D"],
        ["F", "D"],
        ["F", "E"],
        ["G", "D"],
        ["G", "E"],
        ["H", "D"],
        ["H", "E"],
        ["H", "G"],
    ),
    "P2 int4 KL8 - KL3": (
        ["E", "D"],
        ["F", "D"],
        ["F", "E"],
        ["G", "D"],
        ["G", "E"],
        ["H", "D"],
        ["H", "E"],
        ["H", "G"],
    ),
    "P3 pulse at 2, normalised gain 2->3": (
        ["E", "D"],
        ["F", "D"],
        ["F", "E"],
        ["G", "D"],
        ["G", "E"],
    ),
}


def run_dir(arm, seed):
    if arm == "A":
        return Path(f"runs/stage1/looped-s{seed}")
    if arm in REFS:
        return Path(f"runs/stage1/{arm}-s{seed}")
    if arm in ("E", "F", "G", "H"):
        return Path(f"runs/stage4/{arm}-s{seed}")
    return Path(f"runs/stage2/{arm}-s{seed}")


def load(arm, seed, tag):
    d = np.load(run_dir(arm, seed) / "eval" / f"{tag}.npz")
    return {k: d[k] for k in d.files}


# Statistics of the per-story sums. w weights the stories: ones for the point value,
# bootstrap counts otherwise (one row per draw).
def mean(d, key, r, w):
    return (w @ d[key][:, r - 1]) / (w @ d["cnt"])


def gain(d, cond, a, b, w, err="nsq"):
    return np.sqrt((w @ d[f"{cond}.{err}"][:, b - 1]) / (w @ d[f"{cond}.{err}"][:, a - 1]))


STAT = {
    "P1 int4 KL at 3 passes": lambda d, w: mean(d, "int4.kl", 3, w),
    "P2 int4 KL8 - KL3": lambda d, w: mean(d, "int4.kl", 8, w) - mean(d, "int4.kl", 3, w),
    "P3 pulse at 2, normalised gain 2->3": lambda d, w: gain(d, "int4@2", 2, 3, w),
}


def blocks(tag):
    """Where the int4 error comes from, at the last block of each pass (mean of seeds):
    relative state error, the shares of the squared error that are the block's own
    rounding (local) and the incoming error pushed through it (propagated), and the
    cosine between the two. Then rounding error and crest factor of the weights."""
    print("\nint4 error at the last block of a pass: relative, local / propagated share, cos")
    for a in ARMS:
        js = [json.loads((run_dir(a, s) / "eval" / f"{tag}.json").read_text()) for s in SEEDS]
        names = js[0]["visits"]
        v = {k: np.mean([j["visit_mean"][k] for j in js], 0) for k in js[0]["visit_mean"]}
        cells = []
        for r in (1, 2, 3, 4, 8):
            i = max(k for k, n in enumerate(names) if n.startswith(f"p{r}."))
            t = v["total_sq"][i]
            cos = (
                v["dot"][i] / np.sqrt(v["local_sq"][i] * v["prop_sq"][i]) if v["prop_sq"][i] else 0
            )
            rel = np.sqrt(t / v["fp_sq"][i])
            cells.append(
                f"p{r} {rel:.3f} {v['local_sq'][i] / t:.2f}/{v['prop_sq'][i] / t:.2f} {cos:+.2f}"
            )
        print(f"  {a}  " + "  ".join(cells))
    print("\nint4 weight rounding error and crest factor, mean of matrices and seeds")
    for a in ARMS:
        w = [
            json.loads((run_dir(a, s) / "eval" / f"{tag}.json").read_text())["weights"]["int4"]
            for s in SEEDS
        ]
        for kind in ("blocks", "adapter"):
            ks = [k for k in w[0] if k.startswith(kind)]
            if ks:
                err = np.mean([x[k]["err"] for x in w for k in ks])
                crest = np.mean([x[k]["crest"] for x in w for k in ks])
                print(f"  {a} {kind:8s} {err:.4f} {crest:.3f}")


def fmt(xs, f="%.4f"):
    return " ".join(f % x for x in xs)


def main():
    split, n = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("test", "2000")
    tag = f"quant-{split}{n}"
    data = {(a, s): load(a, s, tag) for a in ARMS + REFS for s in SEEDS}
    ids = data["A", 17]["ids"]
    assert all(
        np.array_equal(d["ids"], ids) and np.array_equal(d["cnt"], data["A", 17]["cnt"])
        for d in data.values()
    )
    one = np.ones(len(ids))
    rng = np.random.default_rng(0)
    W = np.stack(
        [np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(2000)]
    )

    print(f"{split}, {len(ids)} stories, {int(data['A', 17]['cnt'].sum())} tokens\n")
    print("Mean of 3 seeds by pass 1..8 (A, C trained at 3; B, D at 1-5)")
    rows = [
        ("FP nats", "fp.nll"),
        ("int4 KL", "int4.kl"),
        ("int4 dNLL", "int4.dnll"),
        ("int8 KL", "int8.kl"),
        ("int4 adapter-FP KL", "int4-fpW.kl"),
        ("int4 diagonal-FP KL", "int4-diag.kl"),
    ]
    for label, key in rows:
        for a in ARMS:
            if f"{key.split('.')[0]}.kl" in data[a, 17] or key.startswith("fp"):
                vals = np.mean(
                    [[mean(data[a, s], key, r, one) for r in range(1, 9)] for s in SEEDS], 0
                )
                print(f"  {label:20s} {a}  {fmt(vals)}")
    print("\nPulse gain, mean of seeds: normalised (raw)")
    for cond, spans in (
        ("int4@1", [(1, 2), (1, 3)]),
        ("int4@2", [(2, 3), (2, 4)]),
        ("int8@2", [(2, 3)]),
        ("int4@6", [(6, 7), (6, 8)]),
    ):
        for a in ARMS:
            g = [
                np.mean([gain(data[a, s], cond, x, y, one, e) for s in SEEDS])
                for x, y in spans
                for e in ("nsq", "sq")
            ]
            print(
                f"  {cond} {a}  "
                + "  ".join(
                    f"{x}->{y} {g[2 * i]:.3f} ({g[2 * i + 1]:.3f})"
                    for i, (x, y) in enumerate(spans)
                )
            )
    print("\nReferences at native depth, mean of seeds: FP nats, int4 KL, int4 dNLL, int8 KL")
    for a in REFS + ["A", "C"]:
        r = 1 if a in REFS else 3
        v = [
            np.mean([mean(data[a, s], k, r, one) for s in SEEDS])
            for k in ("fp.nll", "int4.kl", "int4.dnll", "int8.kl")
        ]
        print(f"  {a:8s} {fmt(v)}")
    blocks(tag)

    for title, table in (("Predeclared contrasts", CONTRASTS), ("Follow-up contrasts", FOLLOW_UP)):
        contrasts(title, table, data, one, W)


def contrasts(title, table, data, one, W):
    print(f"\n{title}, per seed: value [95% story bootstrap]")
    for name, pairs in table.items():
        f = STAT[name]
        print(f"  {name}")
        for x, y in pairs:
            signs, sig = [], []
            for s in SEEDS:
                dx, dy = data[x, s], data[y, s]
                pt = f(dx, one) - f(dy, one)
                boot = f(dx, W) - f(dy, W)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                signs.append(np.sign(pt))
                sig.append(lo > 0 or hi < 0)
                print(
                    f"    {x}-{y} s{s}: {pt:+.5f} [{lo:+.5f}, {hi:+.5f}]"
                    f"  ({x} {f(dx, one):.5f}, {y} {f(dy, one):.5f})"
                )
            holds = len(set(signs)) == 1 and all(sig)
            print(
                f"    {x}-{y}: "
                + (
                    ("positive" if signs[0] > 0 else "negative") + " effect"
                    if holds
                    else "no effect by the rule"
                )
            )


if __name__ == "__main__":
    main()

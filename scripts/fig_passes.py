"""Test loss against passes for the Stage 1 loop (A), arm H and deep, as an SVG.

uv run --with matplotlib python scripts/fig_passes.py docs/passes.svg
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")
matplotlib.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"]
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt  # noqa: E402

PASSES = [1, 2, 3, 4, 5, 6, 8]
SEEDS = [17, 29, 43]


def nats(run, p):
    return json.loads((Path(run) / "eval" / f"test-p{p}.json").read_text())["nats"]


fig, ax = plt.subplots(figsize=(6.4, 3.8))
for label, base, color in [
    ("fixed 3 passes (Stage 1)", "runs/stage1/looped-s{}", "#c0504d"),
    ("1 to 5 passes, H (Stage 4)", "runs/stage4/H-s{}", "#2f6db3"),
]:
    for i, s in enumerate(SEEDS):
        ys = [nats(base.format(s), p) for p in PASSES]
        ax.plot(
            PASSES,
            ys,
            "o-",
            color=color,
            lw=1.4,
            ms=3.5,
            alpha=0.85,
            label=label if i == 0 else None,
        )
deep = sum(nats(f"runs/stage1/deep-s{s}", 1) for s in SEEDS) / len(SEEDS)
ax.axhline(deep, color="0.4", ls="--", lw=1)
ax.text(
    8,
    deep + 0.008,
    "deep, 12 blocks, 2.6x the parameters",
    ha="right",
    va="bottom",
    fontsize=8,
    color="0.3",
)
ax.set_ylim(1.45, 2.25)
ax.annotate("2.8 to 3.1 at 1 pass", (1, 2.25), xytext=(1.8, 2.2), fontsize=8, color="#c0504d")
ax.set_xticks(PASSES)
ax.set_xlabel("passes through the 4 shared blocks at test time")
ax.set_ylabel("test loss, nats per token")
ax.set_title("Same 8.65M weights, run 1 to 8 times (3 seeds each)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.22, 0.86))
fig.tight_layout()
fig.savefig(sys.argv[1])

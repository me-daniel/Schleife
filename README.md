# Schleife

Small transformers trained from scratch to see what you get from running the same blocks more than once.

A looped model stores 4 transformer blocks and runs them 3 times (ABCD ABCD ABCD), so it applies 12 blocks per token with a third of the block weights. Compared against:

| model   | blocks stored | blocks applied | params |
|---------|--------------:|---------------:|-------:|
| deep    | 12            | 12             | 22.8M  |
| looped  | 4             | 12             | 8.65M  |
| shallow | 4             | 4              | 8.65M  |
| thin    | 12 (d=256)    | 12             | 8.92M  |

Looped vs deep is the price of sharing weights at the same compute. Looped vs shallow is what the extra passes buy at the same size. Thin is the obvious alternative use of the same parameter budget: more depth, no sharing.

Everything else is the same (apart from thin's width): width 384, 6 heads, SwiGLU, RoPE, RMSNorm, tied embeddings, context 256, a 4096-token BPE trained on TinyStories, AdamW. Runs with the same seed see the same batches in the same order.

Status: code, tests and the learning-rate sweep done; Stage 1 not run yet.

## Learning rate

Each model gets the learning rate that was best in a short sweep (1,024 updates, 8.4M tokens, seed 17, bf16). Dev loss in nats per token:

| model   | 3e-4  | 6e-4  | 1.2e-3    | 2.4e-3    | 4.8e-3 |
|---------|------:|------:|----------:|----------:|-------:|
| deep    | 2.486 | 2.300 | **2.221** | 2.263     | 3.158  |
| shallow | 2.609 | 2.372 | 2.250     | **2.231** | 2.520  |
| looped  | 2.575 | 2.365 | 2.258     | **2.245** | 2.829  |
| thin    | 2.769 | 2.495 | 2.345     | **2.301** | 2.664  |

Stage 1 (`scripts/stage1.sh`) then trains every model for 12,288 updates (about 100M tokens) with three seeds.

## Setup

```sh
uv sync
uv run python -m schleife.data        # download TinyStories, fit the tokenizer, write data/
uv run pytest -q
```

## Train

```sh
uv run python -m schleife.train --model looped --seed 17 --out runs/looped-s17
uv run python -m schleife.bench       # tokens/s and memory for each model on this machine
```

A run resumes from `runs/<name>/ckpt.pt` if it exists. Logs go to `runs/<name>/log.jsonl`.

## Notes

- Stories are packed into one stream with an end-of-story token and cut into non-overlapping windows. There is no attention mask between stories, as in nanoGPT.
- The dev set is 20k stories taken out of the training split. The official validation split is kept as the test set. Training stories that repeat a dev or test story (after normalizing whitespace and case) are dropped.
- The looped model's KV cache has one slot per block application, not per stored block. Sharing weights does not shrink the cache.
- The residual output projections are initialised with std 0.02 / sqrt(2 × blocks applied), so deep and looped start at the same scale.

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

Status: Stage 1 done (results below); Stage 2 not started.

## Learning rate

Each model gets the learning rate that was best in a short sweep (1,024 updates, 8.4M tokens, seed 17, bf16). Dev loss in nats per token:

| model   | 3e-4  | 6e-4  | 1.2e-3    | 2.4e-3    | 4.8e-3 |
|---------|------:|------:|----------:|----------:|-------:|
| deep    | 2.486 | 2.300 | **2.221** | 2.263     | 3.158  |
| shallow | 2.609 | 2.372 | 2.250     | **2.231** | 2.520  |
| looped  | 2.575 | 2.365 | 2.258     | **2.245** | 2.829  |
| thin    | 2.769 | 2.495 | 2.345     | **2.301** | 2.664  |

Stage 1 (`scripts/stage1.sh`) then trains every model for 12,288 updates (about 100M tokens) with three seeds.

## Stage 1 results

Test set: the 21,990 stories of the official validation split (4.9M tokens), each scored on its own, starting after an end-of-story token. Nats per token:

| model   | params | seed 17 | seed 29 | seed 43 | decode ms/token |
|---------|-------:|--------:|--------:|--------:|----------------:|
| deep    | 22.8M  | 1.4811  | 1.4847  | 1.4840  | 2.58            |
| looped  | 8.65M  | 1.5431  | 1.5491  | 1.5426  | 2.72            |
| thin    | 8.92M  | 1.5787  | 1.5843  | 1.5796  | 2.21            |
| shallow | 8.65M  | 1.5982  | 1.5990  | 1.5955  | 0.89            |

The looped model beats both models of its size on every seed, by 0.050 to 0.055 over shallow and 0.035 to 0.037 over thin. Deep, with 2.6 times the parameters, is 0.059 to 0.064 ahead of it. Within one seed a bootstrap over stories gives these gaps an interval of about ±0.0007, smaller than the spread between seeds, so the spread between seeds is the error bar that matters.

Sharing weights does not make the model faster. Decode time follows the number of blocks applied, not the parameter count: the looped model is as slow as deep. Timings are batch 1 on an Apple M5 Pro (MPS), one cached step after a 128-token prefill, median of 5 repeats, taken while other jobs kept the CPU busy.

The looped model was trained with 3 passes. Run with a different number at test time (seed 17 decode times):

| passes | seed 17 | seed 29 | seed 43 | decode ms/token |
|-------:|--------:|--------:|--------:|----------------:|
| 1      | 2.8064  | 3.0298  | 3.0616  | 0.89            |
| 2      | 1.6987  | 1.7050  | 1.7280  | 1.71            |
| 3      | 1.5431  | 1.5491  | 1.5426  | 2.72            |
| 4      | 1.5908  | 1.6002  | 1.5956  | 4.15            |
| 6      | 1.8452  | 1.8530  | 1.8489  | 6.16            |

A fourth pass already makes it worse. Trained this way, the loop is a fixed-depth network that happens to reuse its weights; it cannot spend more compute for a better answer. Whether training with a varying number of passes changes that is the next stage.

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

## Evaluate

```sh
sh scripts/eval1.sh score             # per-story test NLL for every Stage 1 run (CPU)
sh scripts/eval1.sh latency           # prefill and decode timings (wants a quiet GPU)
uv run python scripts/stage1_table.py # the tables above
```

## Notes

- Stories are packed into one stream with an end-of-story token and cut into non-overlapping windows. There is no attention mask between stories, as in nanoGPT.
- The dev set is 20k stories taken out of the training split. The official validation split is kept as the test set. Training stories that repeat a dev or test story (after normalizing whitespace and case) are dropped.
- The looped model's KV cache has one slot per block application, not per stored block. Sharing weights does not shrink the cache.
- The residual output projections are initialised with std 0.02 / sqrt(2 × blocks applied), so deep and looped start at the same scale.

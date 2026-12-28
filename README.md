# Schleife

Small transformers trained from scratch to see what you get from running the same blocks more than once.

![Schleife Preview: 4 stored blocks run in a loop, with the number of passes chosen at run time](docs/hero.svg)

A looped model stores 4 transformer blocks and runs them 3 times (ABCD ABCD ABCD), so it applies 12 blocks per token with a third of the block weights. Compared against:

| model   | blocks stored | blocks applied | params |
|---------|--------------:|---------------:|-------:|
| deep    | 12            | 12             | 22.8M  |
| looped  | 4             | 12             | 8.65M  |
| shallow | 4             | 4              | 8.65M  |
| thin    | 12 (d=256)    | 12             | 8.92M  |

Looped vs deep is the price of sharing weights at the same compute. Looped vs shallow is what the extra passes buy at the same size. Thin is the obvious alternative use of the same parameter budget: more depth, no sharing.

Everything else is the same (apart from thin's width): width 384, 6 heads, SwiGLU, RoPE, RMSNorm, tied embeddings, context 256, a 4096-token BPE trained on TinyStories, AdamW. Runs with the same seed see the same batches in the same order.

Status: Stages 1 to 5 done (results below). Arm H of Stage 4 (seed 17), the looped model that works at any number of passes, is on Hugging Face as [Schleife-Preview](https://huggingface.co/Me-Daniel/Schleife-Preview).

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
| deep    | 22.8M  | 1.4811  | 1.4847  | 1.4840  | 1.99            |
| looped  | 8.65M  | 1.5431  | 1.5491  | 1.5426  | 2.12            |
| thin    | 8.92M  | 1.5787  | 1.5843  | 1.5796  | 1.74            |
| shallow | 8.65M  | 1.5982  | 1.5990  | 1.5955  | 0.70            |

The looped model beats both models of its size on every seed, by 0.050 to 0.055 over shallow and 0.035 to 0.037 over thin. Deep, with 2.6 times the parameters, is 0.059 to 0.064 ahead of it. Within one seed a bootstrap over stories gives these gaps an interval of about ±0.0007, smaller than the spread between seeds, so the spread between seeds is the error bar that matters.

Sharing weights does not make the model faster. Decode time follows the number of blocks applied, not the parameter count: the looped model is a little slower than deep. Timings are batch 1 on an Apple M5 Pro (MPS), one cached step after a 128-token prefill, median of 5 repeats, mean of the three seeds, with nothing else on the GPU. (A first set, taken while other jobs kept the machine busy, came out 20-30% slower in the same order.)

The looped model was trained with 3 passes. Run with a different number at test time:

| passes | seed 17 | seed 29 | seed 43 | decode ms/token |
|-------:|--------:|--------:|--------:|----------------:|
| 1      | 2.8064  | 3.0298  | 3.0616  | 0.71            |
| 2      | 1.6987  | 1.7050  | 1.7280  | 1.39            |
| 3      | 1.5431  | 1.5491  | 1.5426  | 2.12            |
| 4      | 1.5908  | 1.6002  | 1.5956  | 3.18            |
| 5      | 1.7029  | 1.7119  | 1.7089  | 3.97            |
| 6      | 1.8452  | 1.8530  | 1.8489  | 4.69            |
| 8      | 2.1644  | 2.1696  | 2.1610  | 6.44            |

A fourth pass already makes it worse. Trained this way, the loop is a fixed-depth network that happens to reuse its weights; it cannot spend more compute for a better answer. Whether training with a varying number of passes changes that is Stage 2.

![Test loss against passes: the Stage 1 loop breaks away from 3 passes, arm H of Stage 4 stays flat](docs/passes.svg)

## Stage 2: a varying number of passes

Two changes to the looped model, crossed, three seeds each, with the same data, budget and learning rate as Stage 1 (`scripts/stage2.sh`):

- **Sampled passes.** Each micro-batch runs between 1 and 5 passes. The counts are balanced so their mean is exactly 3, which keeps training compute equal to the fixed-3 run.
- **Input injection.** Before every pass after the first, an adapter mixes the state with the token embeddings, `h = W [rms(h); rms(e)]`. W starts as `[I, 0]`, so the model starts out as the plain loop. The SwiGLU hidden size drops from 1024 to 960 to pay for W, so the parameter count (8,654,208) and the FLOPs per pass stay the same.

| arm | passes in training | injection |
|-----|--------------------|-----------|
| A   | 3 (the Stage 1 looped runs) | no |
| B   | 1-5                | no        |
| C   | 3                  | yes       |
| D   | 1-5                | yes       |

Before training I wrote down what would count as success, with the seed as the unit: B and D at 3 passes within 0.010 nats of A on every seed; B and D getting better with every pass from 1 to 5; and the main test, D at 6 passes below D at every count from 1 to 5, on all three seeds.

Test nats at 3 passes:

| arm | seed 17 | seed 29 | seed 43 | decode ms/token |
|-----|--------:|--------:|--------:|----------------:|
| A   | 1.5431  | 1.5491  | 1.5426  | 2.12            |
| B   | 1.5737  | 1.5745  | 1.5691  | 2.07            |
| C   | 1.5284  | 1.5321  | 1.5266  | 2.10            |
| D   | 1.5770  | 1.5672  | 1.5761  | 2.11            |

At other pass counts (mean of the three seeds; `scripts/stage2_table.py` prints the range):

| passes | A      | B      | C      | D      |
|-------:|-------:|-------:|-------:|-------:|
| 1      | 2.9659 | 1.6677 | 5.4752 | 1.6874 |
| 2      | 1.7105 | 1.5853 | 2.2428 | 1.5864 |
| 3      | 1.5449 | 1.5725 | 1.5290 | 1.5735 |
| 4      | 1.5955 | 1.5732 | 1.7144 | 1.5729 |
| 5      | 1.7079 | 1.5792 | 1.9613 | 1.5741 |
| 6      | 1.8490 | 1.5875 | 2.1339 | 1.5752 |
| 8      | 2.1650 | 1.6077 | 2.3189 | 1.5765 |

Every criterion fails, on every seed, on test and on dev (the 2,048 dev windows training logged its loss on). B misses A by 0.025 to 0.031 and D by 0.018 to 0.034, against the 0.010 allowed. The other two fail narrowly: the curves flatten instead of falling. D is best at 4 passes on every seed and is 0.002 to 0.003 worse at 6; B is best at 3.

What sampled passes do buy is a model that works at any depth. D at 8 passes is within 0.005 of its best on every seed, where A has lost 0.62. But extra passes stop helping after about 4, and the flat part of the curve sits 0.017 to 0.034 above A at 3 passes. B is stable too, but drifts up more: 0.035 worse at 8 than at 3.

Injection on its own (C) gives the best model of the stage at its trained depth: 0.015 to 0.017 below A on every seed, at the same size and decode time. Off that depth it breaks even faster than A.

The residual stream rules out one explanation for why a loop breaks beyond its depth. Measured on 64 dev windows, the RMS of the state grows every pass without injection (A from 5 to about 42 over 8 passes, B from 6 to 35) and stays flat with it (C and D between 10 and 13). Yet B is stable and C is not, so a growing state is not the cause. What the two stable arms share is training at more than one depth. In D the state also settles: the relative change from one pass to the next falls from about 0.3 at pass 2 to below 0.005 at pass 8. D converges to a fixed point, and that point is no better than 4 passes.

## Stage 3: rounding the weights

Does the way a loop is trained change what happens to rounding error as it goes round? Every checkpoint from Stages 1 and 2 is rounded to 4 and 8 bits and run next to its full-precision self on the same tokens (`scripts/stage3.sh`). The rounding is plain round-to-nearest: symmetric, 64 weights per scale along each row, levels -7..7 for 4 bits and -127..127 for 8, applied to every linear layer, including the adapter. Embeddings, norms and activations stay in full precision. The rounded weights are put back as floats, so this measures error only, not size or speed. Each stored block is rounded once and reused on every pass.

Each checkpoint is measured three ways, at every pass count from 1 to 8:

- **Rounded throughout:** the mean KL divergence from the full-precision predictions, per token.
- **One rounded pass:** only pass 1, 2 or 6 uses the rounded weights, then the model goes back to full precision. How fast the difference in the state dies out shows whether the loop damps an error or keeps it. The state is RMS-normalised before comparing, because that is all the readout and every block see.
- **Per block:** the error after each block is split exactly into the block's own rounding, measured on the clean input, and the incoming error pushed through the rounded block.

Before looking at test, I fixed three comparisons, each within a seed: B against A and D against C, plus D against B for the second.

- **P1:** KL at 3 passes.
- **P2:** how much KL grows from 3 to 8 passes.
- **P3:** how much of a one-pass error at pass 2 survives pass 3.

An effect counts only if all three seeds agree in sign and each seed's 95% story-bootstrap interval excludes zero. The numbers below come from 2,000 test stories (451k tokens) drawn at random, the same stories for every model. The pipeline was checked on 500 dev stories first.

KL per token, rounded to 4 bits throughout (mean of the three seeds):

| passes | A      | B      | C      | D      | C, adapter kept | D, adapter kept |
|-------:|-------:|-------:|-------:|-------:|----------------:|----------------:|
| 1      | 0.0168 | 0.0167 | 0.0269 | 0.0175 | 0.0269          | 0.0175          |
| 2      | 0.0163 | 0.0149 | 0.0348 | 0.0206 | 0.0190          | 0.0131          |
| 3      | 0.0172 | 0.0159 | 0.0288 | 0.0254 | 0.0127          | 0.0130          |
| 4      | 0.0196 | 0.0172 | 0.0447 | 0.0284 | 0.0175          | 0.0133          |
| 6      | 0.0265 | 0.0200 | 0.0778 | 0.0311 | 0.0275          | 0.0137          |
| 8      | 0.0342 | 0.0229 | 0.1006 | 0.0321 | 0.0347          | 0.0140          |

At their own depth, the references give deep 0.0097, thin 0.0171 and shallow 0.0183. With 8 bits, every model stays below 0.0004.

How much of a one-pass error is left one pass later (normalised state, mean of seeds; the seeds differ by at most 0.03):

| rounded pass | A    | B    | C    | D    |
|--------------|-----:|-----:|-----:|-----:|
| 1, at pass 2 | 0.82 | 0.73 | 0.52 | 0.39 |
| 2, at pass 3 | 0.75 | 0.78 | 0.47 | 0.38 |
| 6, at pass 7 | 0.86 | 0.88 | 0.52 | 0.38 |

Results of the three comparisons:

| comparison | B - A | D - C | D - B |
|------------|-------|-------|-------|
| P1, KL at 3 | -0.0010 to -0.0016, effect | -0.0025 to -0.0043, effect | |
| P2, KL growth 3 to 8 | -0.0093 to -0.0110, effect | -0.061 to -0.071, effect | -0.0010 to +0.0007, none |
| P3, error left after one pass | +0.023 to +0.040, effect | -0.076 to -0.093, effect | |

Training at mixed depths makes the rounded model a little closer to its full-precision self at 3 passes in both pairs. It also slows the growth of the error with more passes, by a lot. For D against C most of that is C breaking down beyond 3 passes rather than D being robust. Between the two models that stay stable at every depth, D and B, the growth is the same within 0.001 and changes sign across seeds.

The damping comparison splits the two pairs. With injection, mixed-depth training makes the loop forget a disturbance faster: D keeps 0.38 of it per pass, C 0.47. Without injection it is the other way round: B keeps 0.78, A 0.75. So damping comes with injection, not from how the depth was trained. (Stage 4 narrows this down: it comes from the adapter reading a normalised state.) A rounded pass at 8 bits decays at the same rate as one at 4 bits (within 0.002), so these numbers describe the loop, not the size of the push. In D the push is almost gone after a few passes: a rounded pass 1 leaves a KL of 0.00004 at pass 8, where in A it leaves 0.0066.

Damping does not stop the error when every pass is rounded. D forgets each push, but it settles on a slightly different point, and its KL levels off at 0.032 instead of falling. The per-block split shows why the plain loop grows instead. Without injection, the rounding a block adds lines up with the error it receives (cosine +0.34 in A and +0.42 in B at pass 8), so the same mistake piles up pass after pass. With injection the two are close to orthogonal (cosine about +0.05).

The weakest part is the adapter. Rounding costs its weights 0.175 of their norm, against 0.108 for the blocks. The identity it starts from grows to 1.75 to 1.90 on the diagonal (mean per checkpoint), and in all six checkpoints the diagonal entry is the largest weight in every group of 64 that holds it. The other 63 weights in such a group get a step of about 0.26, while the RMS of the whole matrix is 0.14. Keeping just the adapter in full precision (3.4% of the parameters) halves the KL of C and D at 3 passes. D with the adapter kept is the most robust looped model: 0.013 at 3 passes and 0.014 at 8, flat, and below A and B at every depth from 2 on. Blocks round equally in every arm (error 0.108 to 0.109, crest factor 2.61 to 2.62), so the differences come from the dynamics, not from different weights.

At the trained depth, looping does not multiply the rounding error. A, which runs each rounded block three times, ends up with the same KL as thin and shallow, which run each once (0.017 to 0.018), and about twice deep's. Without injection it grows past that depth.

## Stage 4: the adapter without the identity in its weights

Stage 3 left two questions about D's adapter, `h = W [rms(h); rms(e)]`. Its rounding is poor because the identity it starts from sits inside W. And it is not clear which part of it damps the loop. Three new arms, all trained like D (1 to 5 passes, three seeds, same data, budget and learning rate), each start from W = 0 (`scripts/stage4.sh`):

- **E** adds the adapter to the state: `h + W [rms(h); rms(e)]`. It starts as the plain loop.
- **F** adds it to the normalised state: `rms(h) + W [rms(h); rms(e)]`. It starts as the plain loop with the state renormalised between passes.
- **G** is F with a learned per-channel gain on `rms(h)`. The gain is a norm weight, so it stays in full precision when the rest is rounded, and it adds 384 parameters (0.004%).

Test nats per token (all 21,990 stories, mean of the three seeds), and the Stage 3 measures on the same 2,000 stories:

| arm | 3 passes | 5 | 8 | int4 KL at 3 | at 8 | pulse kept per pass | adapter rounding error |
|---|---|---|---|---|---|---|---|
| D | 1.5735 | 1.5741 | 1.5765 | 0.0254 | 0.0321 | 0.38 | 0.176 |
| E | 1.5666 | 1.5718 | 1.5897 | 0.0154 | 0.0190 | 0.74 | 0.109 |
| F | 1.5713 | 1.5719 | 1.5742 | 0.0184 | 0.0218 | 0.37 | 0.130 |
| G | 1.5707 | 1.5717 | 1.5751 | 0.0176 | 0.0211 | 0.39 | 0.123 |
| H | 1.5653 | 1.5664 | 1.5698 | 0.0162 | 0.0188 | 0.39 | 0.114 |

"Pulse kept per pass" is the normalised gain from pass 2 to 3 after rounding pass 2 alone, as in Stage 3. At 3 passes the four arms are within the spread of the seeds in full precision (E is best on two seeds and worst on the third). Decode time is the same within 10%, about the timing noise.

Damping comes from the renormalisation. E keeps 0.74 of a push per pass, as the plain loops do (A 0.75, B 0.78), and its rounding error lines up with the error it inherits (cosine +0.42 at pass 8, as in B). F and G keep 0.37 to 0.39, as D does, and their full-precision loss stays flat to 8 passes while E's rises past the 5 it was trained on. Mixing the embedding back in is the same in all four. What differs is whether the next pass sees the state at its own scale or normalised.

Taking the identity out of W fixes the rounding only where nothing needs a large diagonal. E's adapter rounds like a block (error 0.109) and E has the lowest KL of any looped model with nothing kept in full precision: 0.015 at 3 passes, against 0.025 for D, with all three seeds agreeing. F's adapter grows a diagonal of +0.75 to +0.89 on its own (mean per checkpoint), which brings the total gain on the normalised state back to 1.75 to 1.89, the same as D's diagonal (1.75 to 1.90). G was meant to take that gain out of W, but its learned gain (1.61 to 1.75) and W's diagonal (0.61 to 0.75) both grow: the loss cannot tell them apart and neither is decayed, so the split is arbitrary. F and G land between D and E (0.0184 and 0.0176 at 3 passes).

H is G with weight decay on the adapter (`--decay-adapter`); the gain is not decayed, so the loss now prefers to keep the gain there. It does: the adapter's diagonal stays at 0.17 to 0.23 and the gain takes 1.60 to 1.74. H keeps D's damping (0.39), has the lowest full-precision loss of any looped arm from 3 passes on (E is lower at 1 and 2), flat from 3 to 8, and rounds to 0.016 at 3 passes and 0.019 at 8 with nothing kept in full precision. E is 0.001 lower at 3 passes but grows faster and does not damp. All three seeds agree on H against D, E and G for the KL at 3 passes and its growth to 8.

The diagonal can also be moved after training, for free. The diagonal of the state half of W multiplies `rms(h)` channel by channel, so it can be folded into a full-precision gain without changing the model, and only the rest of W rounded. That is the "diagonal kept" condition in `quant.py`, and it gives the same 0.016 to 0.017 at 3 passes for D, F and G. Keeping the whole adapter in full precision gives 0.013 for all three, and at most 0.014 at 8 passes. The loops that damp are the most robust to rounding once their adapter is spared, and E, which does not damp, is the best one if nothing is.

## Stage 5: following pointers

Stages 1 to 4 measure loss on stories, where depth helps a little everywhere. Stage 5 asks for something that needs a fixed number of sequential steps. A prompt lists 68 edges `a > b` in random order over random node labels: four chains that end in a node pointing to itself, plus a cycle that uses up the remaining nodes. It ends with `? s =`, and the answer is the node reached from s after k hops (`schleife/pointer.py`). The answer is always one of the four ends, so guessing gets 25%.

Trained on the answer alone, every model stays at 25%. The four ends are easy to find by counting (each appears three times), and the gradient never gets past that. Three changes make the task learnable, and every arm gets all three (`scripts/stage5.sh`):

- for the first few hundred steps, an extra loss teaches the heads of block one to look from each `b` back to its `a`, and from `=` back to s (`--guide`). It says nothing about which edge matches the query.
- the attention and MLP output weights start 10 times smaller and learn at a tenth of the rate (`--residual-scale 0.1`). Without this no model learns even one hop.
- a curriculum: 8 edges with one hop, then 20 edges with 1 to 2, 36 with 1 to 4, and 68 with 1 to 4, each stage starting from the last (`--init-from`).

The looped model trains at 3 passes on the first two stages and at 5 to 9 (drawn per batch) on the last two. Accuracy on fresh prompts with 68 edges, 256 per cell, seeds 17 and 29 for looped and 17 for deep. Seed 29 and deep followed the script's path; seed 17 took a detour through a fixed 5 passes before the same last stage.

| model | block applications | k = 1 | 2 | 4 | 6 | 8 to 16 |
|---|---|---|---|---|---|---|
| deep, 12 blocks | 12 | 1.00 | 0.99 | 0.29 | 0.23 | 0.22 to 0.30 |
| looped, 3 passes | 12 | 0.99 to 1.00 | 0.99 to 1.00 | 0.00 to 0.01 | 0.00 to 0.01 | 0.00 to 0.02 |
| looped, 7 passes | 28 | 0.99 to 1.00 | 1.00 | 0.95 to 0.97 | 0.39 to 0.51 | 0.15 to 0.23 |
| looped, 14 passes | 56 | 0.98 to 0.99 | 0.99 | 0.93 to 0.95 | 0.36 to 0.52 | 0.19 to 0.27 |

The looped model takes one hop per pass. At four hops the answer is at 0% after 3 passes and above 90% from pass 4 on, in both seeds, and once found it stays put through 14 passes. Read pass by pass on two hops (20 edges), the output after pass 1 is the middle node in all of 1,024 prompts, and the end node after pass 2 in 981.

Hops follow block applications, not distinct weights. The shallow model (the looped model's 4 blocks, trained to run once) fails at two hops on 20 edges (0.19 to 0.22) where the looped model at 3 passes gets 0.98. At 12 block applications the looped and the deep model are equal: both solve two hops and neither solves four. Only the looped model can be run longer, and with 4 or more passes it solves four hops at a third of deep's parameters.

It does not reach further than it was trained. Past four hops, extra passes buy one or two hops at most (k = 6 at 0.39 and 0.52 for the two seeds) and nothing from 8 on. Training at a fixed 5 passes gave the same picture (0.31 at k = 6, seed 17). Training on 1 to 8 hops at 9 to 13 passes did not get past chance at k = 8 in 665 steps (22 minutes), and k = 4 fell to 0.45 to 0.68 meanwhile, so whether more training gets there is open.

Limits. Deep does not learn four hops under this recipe, and a sweep did not change that: learning rate 5e-4 or 1e-3 (which diverges), no guide, a 1-to-3-hop step, and residual scales 1 and 0.3 from scratch (which do not learn one hop). The recipe was found on the looped model, so deep's failure may be the recipe's and not depth's. Two seeds for looped and one for deep and shallow, all short runs. Like for like, looped and deep tie; the looped advantage on four hops is bought with more compute.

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

## Sample

```sh
uv run python -m schleife.sample Me-Daniel/Schleife-Preview --passes 8 --prompt "Once upon a time"
uv run python -m schleife.sample runs/looped-s17 --passes 4   # a local run, with a fourth pass
uv run python scripts/export_hf.py runs/looped-s17 out/looped # config.json, model.safetensors, tokenizer.json
uv run --with matplotlib python scripts/fig_passes.py docs/passes.svg  # test loss against passes, Stage 1 loop and arm H
```

## Evaluate

```sh
sh scripts/eval1.sh score             # per-story test NLL for every Stage 1 run (CPU)
sh scripts/eval1.sh latency           # prefill and decode timings (wants a quiet GPU)
uv run python scripts/stage1_table.py # the Stage 1 tables
sh scripts/eval2.sh score             # the same for Stage 2, plus dev loss by pass count
sh scripts/eval2.sh latency
uv run python scripts/stage2_table.py # the Stage 2 tables and the criteria, seed by seed
sh scripts/stage3.sh test 2000        # 4- and 8-bit rounding through the passes (GPU)
uv run python scripts/stage3_table.py # the Stage 3 tables and comparisons, Stage 4 arms included
sh scripts/stage4.sh                  # train arms E to H
sh scripts/eval4.sh                   # test NLL, dev loss and timings for Stage 4 (GPU)
sh scripts/stage5.sh                  # pointer curriculum for looped, deep and shallow, then accuracy by hops and passes
```

## Notes

- Stories are packed into one stream with an end-of-story token and cut into non-overlapping windows. There is no attention mask between stories, as in nanoGPT.
- The dev set is 20k stories taken out of the training split. The official validation split is kept as the test set. Training stories that repeat a dev or test story (after normalizing whitespace and case) are dropped.
- The looped model's KV cache has one slot per block application, not per stored block. Sharing weights does not shrink the cache.
- The residual output projections are initialised with std 0.02 / sqrt(2 × blocks applied), so deep and looped start at the same scale.

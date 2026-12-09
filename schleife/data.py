"""Download TinyStories, split it by story, fit a small BPE and write token files.

    uv run python -m schleife.data

Writes to data/: the raw parquet files, tokenizer.json, and for each split a
uint16 token stream ({split}.bin, stories joined by <|eos|>) plus the start
offset of every story ({split}.idx.npy).
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

REPO = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TRAIN_FILES = [
    "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
    "data/train-00001-of-00004-5852b56a2bd28fd9.parquet",
    "data/train-00002-of-00004-a26307300439e943.parquet",
    "data/train-00003-of-00004-d243063613e5a057.parquet",
]
VALID_FILE = "data/validation-00000-of-00001-869c898b519ad725.parquet"
EOS = "<|eos|>"


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def text_hash(text):
    return hashlib.sha1(normalize(text).encode()).hexdigest()


def read_stories(paths):
    stories = []
    for p in paths:
        stories += pq.read_table(p, columns=["text"]).column("text").to_pylist()
    return [s.strip() for s in stories if s and s.strip()]


def split_stories(train, test, dev_size, seed):
    """Carve a dev set out of train, then drop train/dev stories that also occur
    (after normalizing whitespace and case) in a held-out split."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train))
    dev = [train[i] for i in perm[:dev_size]]
    train = [train[i] for i in perm[dev_size:]]

    test_h = {text_hash(s) for s in test}
    dev = [s for s in dev if text_hash(s) not in test_h]
    held_h = test_h | {text_hash(s) for s in dev}
    n_before = len(train)
    train = [s for s in train if text_hash(s) not in held_h]
    return train, dev, test, n_before - len(train)


def fit_tokenizer(stories, vocab_size):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(stories, trainer=trainer)
    return tok


def encode_split(tok, stories, out, name):
    eos = tok.token_to_id(EOS)
    ids, starts, n = [], [], 0
    for i in range(0, len(stories), 10_000):
        for enc in tok.encode_batch(stories[i : i + 10_000]):
            starts.append(n)
            ids.append(np.asarray(enc.ids + [eos], dtype=np.uint16))
            n += len(enc.ids) + 1
    np.concatenate(ids).tofile(out / f"{name}.bin")
    np.save(out / f"{name}.idx.npy", np.asarray(starts, dtype=np.int64))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--tok-stories", type=int, default=50_000)
    ap.add_argument("--dev-stories", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    raw = out / "raw"

    def fetch(f):
        return hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION, local_dir=raw)

    train = read_stories([fetch(f) for f in TRAIN_FILES])
    test = read_stories([fetch(VALID_FILE)])
    train, dev, test, dropped = split_stories(train, test, args.dev_stories, args.seed)
    print(f"stories: train {len(train):,}  dev {len(dev):,}  test {len(test):,}")
    print(f"dropped {dropped:,} train stories that repeat a dev or test story")

    rng = np.random.default_rng(args.seed + 1)
    sample = [train[i] for i in rng.choice(len(train), args.tok_stories, replace=False)]
    tok = fit_tokenizer(sample, args.vocab)
    tok.save(str(out / "tokenizer.json"))
    assert tok.get_vocab_size() == args.vocab, tok.get_vocab_size()

    meta = {
        "repo": REPO,
        "revision": REVISION,
        "vocab": args.vocab,
        "eos_id": tok.token_to_id(EOS),
        "seed": args.seed,
        "dropped_train_duplicates": dropped,
    }
    for name, stories in [("train", train), ("dev", dev), ("test", test)]:
        n = encode_split(tok, stories, out, name)
        meta[name] = {"stories": len(stories), "tokens": n}
        print(f"{name}: {n:,} tokens")
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Write stories with a trained model.

    python -m schleife.sample runs/stage1/looped-s17 --prompt "Once upon a time"

The model is a Hugging Face repo id or a directory: a training run (run.json,
ckpt.pt) or an export (config.json, model.safetensors, tokenizer.json) written
by scripts/export_hf.py.
"""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

from schleife.data import EOS
from schleife.model import Config, Model
from schleife.train import pick_device


def load(path, device="cpu"):
    if not Path(path).exists():
        path = snapshot_download(str(path))  # a Hugging Face repo id
    path = Path(path)
    if (path / "model.safetensors").exists():
        cfg = json.loads((path / "config.json").read_text())
        state = load_file(path / "model.safetensors")
        tok = path / "tokenizer.json"
    else:
        cfg = json.loads((path / "run.json").read_text())["config"]
        state = torch.load(path / "ckpt.pt", map_location="cpu")["model"]
        tok = Path(json.loads((path / "run.json").read_text())["args"]["data"]) / "tokenizer.json"
    model = Model(Config(**cfg))
    model.load_state_dict(state)
    return model.to(device).eval(), Tokenizer.from_file(str(tok))


@torch.no_grad()
def generate(model, ids, n, passes=None, temperature=0.8, top_k=40, eos=None, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    device = model.embed.weight.device
    n = min(n, model.cfg.ctx - len(ids))
    cache = Model.new_cache(model.cfg, passes)
    logits = model(torch.tensor([ids], device=device), passes=passes, cache=cache)[0, -1]
    out = []
    for t in range(len(ids), len(ids) + n):
        logits = logits.float().cpu() / temperature
        if top_k:
            logits[logits < logits.topk(top_k).values[-1]] = -float("inf")
        nxt = int(torch.multinomial(logits.softmax(-1), 1, generator=g))
        if nxt == eos:
            break
        out.append(nxt)
        x = torch.tensor([[nxt]], device=device)
        logits = model(x, passes=passes, cache=cache, pos=t)[0, -1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--passes", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    model, tok = load(args.model, pick_device(args.device))
    eos = tok.token_to_id(EOS)
    ids = [eos] + tok.encode(args.prompt).ids  # training windows start after an end-of-story
    out = generate(
        model, ids, args.tokens, args.passes, args.temperature, args.top_k, eos, args.seed
    )
    print(args.prompt + tok.decode(out))


if __name__ == "__main__":
    main()

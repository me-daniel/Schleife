"""Export a training run as config.json, model.safetensors and tokenizer.json.

python scripts/export_hf.py runs/stage1/looped-s17 out/looped
"""

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

run, out = Path(sys.argv[1]), Path(sys.argv[2])
meta = json.loads((run / "run.json").read_text())
state = torch.load(run / "ckpt.pt", map_location="cpu")["model"]
out.mkdir(parents=True, exist_ok=True)
save_file(state, out / "model.safetensors")
(out / "config.json").write_text(json.dumps(meta["config"], indent=2) + "\n")
shutil.copy(Path(meta["args"]["data"]) / "tokenizer.json", out / "tokenizer.json")
print(out, sum(v.numel() for v in state.values()), "params")

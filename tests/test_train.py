import json
import subprocess
import sys

import numpy as np
import torch

from schleife.model import Config, Model, build
from schleife.train import Batches, lr_at, make_optimizer, pass_schedule, train_step

TINY = dict(vocab=64, dim=32, n_heads=4, ffn=64, ctx=16, n_blocks=2, n_passes=2)


def test_accumulation_matches_one_big_batch():
    x = torch.randint(0, 64, (8, 17))
    batches = []
    for accum in (1, 4):
        torch.manual_seed(0)
        m = Model(Config(**TINY)).double()
        opt = make_optimizer(m, 1e-3, 0.1)
        micro = [(c[:, :-1], c[:, 1:]) for c in x.chunk(accum)]
        loss, norm = train_step(
            m, opt, micro, clip=1e9, autocast=torch.autocast("cpu", enabled=False)
        )
        batches.append((loss.item(), norm.item(), [p.detach().clone() for p in m.parameters()]))
    (l1, n1, p1), (l4, n4, p4) = batches
    assert abs(l1 - l4) < 1e-12 and abs(n1 - n4) < 1e-10
    assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(p1, p4, strict=True))


def test_no_weight_decay_on_norms_and_embedding():
    m = Model(Config(**TINY))
    decay, other = make_optimizer(m, 1e-3, 0.1).param_groups
    assert decay["weight_decay"] == 0.1 and other["weight_decay"] == 0.0
    assert len(decay["params"]) == 2 * 5  # qkv, out, gate, up, down per block
    assert any(p is m.embed.weight for p in other["params"])


def test_lr_schedule():
    assert lr_at(0, 100, 1.0, 0.1, 10) == 0.1
    assert lr_at(9, 100, 1.0, 0.1, 10) == 1.0
    assert abs(lr_at(100, 100, 1.0, 0.1, 10) - 0.1) < 1e-12


def test_batches_are_fixed_by_seed(tmp_path):
    np.arange(1000, dtype=np.uint16).tofile(tmp_path / "t.bin")
    a, b = Batches(tmp_path / "t.bin", 16, 3), Batches(tmp_path / "t.bin", 16, 3)
    assert torch.equal(a.get(5, 4)[0], b.get(5, 4)[0])
    x, y = a.get(0, 2)
    assert torch.equal(x[:, 1:], y[:, :-1])


def fake_data(path, vocab=4096):
    path.mkdir()
    rng = np.random.default_rng(0)
    for name, n in [("train", 200_000), ("dev", 20_000)]:
        rng.integers(0, vocab, n, dtype=np.uint16).tofile(path / f"{name}.bin")
    (path / "meta.json").write_text(json.dumps({"vocab": vocab}))


def run(data, out, *extra):
    cmd = [sys.executable, "-m", "schleife.train", "--model", "shallow", "--data", str(data)]
    cmd += ["--out", str(out), "--device", "cpu", "--steps", "6", "--micro", "2", "--accum", "2"]
    cmd += ["--log-every", "1", "--eval-every", "3", "--eval-windows", "8", "--ckpt-every", "3"]
    subprocess.run(cmd + list(extra), check=True, capture_output=True)
    return [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]


def test_resume_is_exact(tmp_path):
    fake_data(tmp_path / "data")
    straight = run(tmp_path / "data", tmp_path / "a")
    run(tmp_path / "data", tmp_path / "b", "--max-steps", "3")
    resumed = run(tmp_path / "data", tmp_path / "b")

    def losses(log):
        return [(r["step"], r.get("loss"), r.get("dev_loss")) for r in log]

    assert losses(straight) == losses(resumed)


def test_pass_schedule_matches_fixed_compute():
    torch.manual_seed(0)
    before = torch.get_rng_state()
    s = pass_schedule("1-5", 12288 * 4, seed=17)
    assert torch.equal(torch.get_rng_state(), before)  # init and batch order untouched
    assert sum(s) == 3 * len(s)
    assert sorted(set(s)) == [1, 2, 3, 4, 5]
    assert min(s.count(k) for k in range(1, 6)) == len(s) // 5
    assert s == pass_schedule("1-5", 12288 * 4, seed=17)
    assert s != pass_schedule("1-5", 12288 * 4, seed=29)
    assert pass_schedule("3", 8, seed=17) == [3] * 8


def test_adapter_decay_is_opt_in():
    m = build("looped-inject-gain", vocab=64, dim=32, n_heads=4, ffn=64, ctx=32)
    for flag in (False, True):
        decay, _ = make_optimizer(m, 1e-3, 0.1, flag).param_groups
        assert any(p is m.adapter.weight for p in decay["params"]) == flag
        assert not any(p is m.state_norm.weight for p in decay["params"])

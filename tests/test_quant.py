import pytest
import torch

from schleife.model import Config, Model
from schleife.quant import measure, quantized, rtn, run


def tiny(inject, residual=False, renorm=False, gain=False):
    torch.manual_seed(0)
    cfg = Config(
        vocab=32,
        dim=64,
        n_heads=2,
        ffn=128,
        ctx=16,
        n_blocks=2,
        n_passes=3,
        inject=inject,
        residual=residual,
        renorm=renorm,
        gain=gain,
    )
    m = Model(cfg).eval()
    if residual:
        torch.nn.init.normal_(m.adapter.weight, std=0.05)
    return m


def test_rtn_levels_and_error():
    torch.manual_seed(0)
    w = torch.randn(8, 128)
    w[0, :64] = 0
    q = rtn(w, 4)
    g, gq = w.reshape(8, 2, 64), q.reshape(8, 2, 64)
    scale = g.abs().amax(-1, keepdim=True) / 7
    assert (gq[0, 0] == 0).all()
    assert ((gq - g).abs() <= scale / 2 + 1e-6).all()
    assert all(
        len(set((gq[i, j] / scale[i, j]).round().tolist())) <= 15
        for i in range(1, 8)
        for j in range(2)
    )
    assert torch.allclose(rtn(w, 24), w, atol=1e-5)


KINDS = [
    (False, False, False, False),
    (True, False, False, False),
    (True, True, False, False),
    (True, True, True, False),
    (True, True, True, True),
]


@pytest.mark.parametrize("inject,residual,renorm,gain", KINDS)
def test_run_matches_model_forward(inject, residual, renorm, gain):
    m = tiny(inject, residual, renorm, gain)
    x = torch.randint(0, 32, (2, 16))
    trace = []
    m(x, passes=5, trace=trace)
    states = run([m] * 5, x)
    assert all(torch.equal(a, b) for a, b in zip(states, trace, strict=True))
    # pass r of a longer run is an r-pass run
    assert torch.equal(readout(m, states[1]), m(x, passes=2))


def readout(m, h):
    return torch.nn.functional.linear(m.norm(h), m.embed.weight)


@pytest.mark.parametrize("inject,residual,renorm,gain", KINDS[1:])
def test_measure_no_rounding_is_zero_and_split_adds_up(inject, residual, renorm, gain):
    m = tiny(inject, residual, renorm, gain)
    x = torch.randint(0, 32, (2, 16))
    y = torch.randint(0, 32, (2, 16))
    y[1, 10:] = -100
    q4 = quantized(m, 4)
    conds = {"int4": [q4] * 4, "none": [quantized(m, 24)] * 4, "int4@2": [m, q4, m, m]}
    out, vis = measure(m, conds, x, y, 4)
    assert out["none/kl"].abs().max() < 1e-6
    assert out["int4@2/sq"][0].abs().max() == 0  # nothing differs before the pulse
    assert out["int4/kl"].min() > -1e-6 and out["int4/kl"].max() > 0
    lhs = vis["total_sq"]
    rhs = vis["local_sq"] + vis["prop_sq"] + 2 * vis["dot"]
    assert torch.allclose(lhs, rhs, rtol=1e-4, atol=1e-6)
    assert vis["prop_sq"][0] == 0  # the first visit has a clean input


def test_quantized_keeps_adapter_diagonal():
    torch.manual_seed(0)
    m = Model(Config(n_blocks=1, n_passes=2, inject=True, dim=64, n_heads=2, ffn=128, vocab=50))
    w = m.adapter.weight.data
    w.add_(0.05 * torch.randn_like(w))
    q = quantized(m, 4, diag=("adapter",)).adapter.weight.data
    assert torch.equal(q.diagonal(), w.diagonal())
    rest = w.clone()
    rest.diagonal().zero_()
    off = ~torch.eye(*w.shape, dtype=torch.bool)
    assert torch.equal(q[off], rtn(rest, 4)[off])

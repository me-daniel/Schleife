import pytest
import torch
import torch.nn.functional as F

from schleife.model import Config, Model, build

TINY = dict(vocab=64, dim=32, n_heads=4, ffn=64, ctx=32)


def tiny(n_blocks, n_passes, inject=False, seed=0):
    torch.manual_seed(seed)
    return Model(Config(**TINY, n_blocks=n_blocks, n_passes=n_passes, inject=inject)).double()


def test_param_counts():
    block = 4 * 384 * 384 + 3 * 384 * 1024 + 2 * 384
    shared = 4096 * 384 + 384  # tied embedding + final norm
    assert block == 1_770_240
    assert build("deep").n_params() == 12 * block + shared == 22_816_128
    assert build("looped").n_params() == 4 * block + shared == 8_654_208
    assert build("shallow").n_params() == 8_654_208
    thin = 4 * 256 * 256 + 3 * 256 * 512 + 2 * 256
    assert build("thin").n_params() == 12 * thin + 4096 * 256 + 256 == 8_919_296
    for name in ("looped-inject", "looped-inject-res", "looped-inject-renorm"):
        assert build(name).n_params() == 8_654_208
    assert build("looped-inject-gain").n_params() == 8_654_208 + 384


def test_residual_injection_starts_as_plain_loop():
    plain = build("looped", **TINY)
    m = build("looped-inject-res", **TINY)
    m.load_state_dict(plain.state_dict(), strict=False)
    assert torch.count_nonzero(m.adapter.weight) == 0
    x = torch.randint(0, 64, (2, 16))
    for passes in (1, 2, 3, 5):
        assert torch.equal(m(x, passes=passes), plain(x, passes=passes))


@pytest.mark.parametrize("name", ["looped-inject-renorm", "looped-inject-gain"])
def test_renorm_injection_starts_as_normalised_loop(name):
    plain = build("looped", **TINY)
    m = build(name, **TINY)
    m.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randint(0, 64, (2, 16))
    T = x.shape[1]
    h = plain.embed(x)
    for p in range(3):
        if p:
            h = plain.rms(h)
        for b in plain.blocks:
            h = b(h, plain.cos[:T], plain.sin[:T])
    assert torch.allclose(m(x, passes=3), F.linear(plain.norm(h), plain.embed.weight))


def test_deep_blocks_are_independent():
    m = build("deep")
    ptrs = {b.attn.qkv.weight.data_ptr() for b in m.blocks}
    assert len(ptrs) == 12


@pytest.mark.parametrize("n_blocks,n_passes,inject", [(3, 1, False), (2, 3, False), (2, 3, True)])
def test_causal(n_blocks, n_passes, inject):
    m = tiny(n_blocks, n_passes, inject)
    x = torch.randint(0, 64, (2, 20))
    y = x.clone()
    y[:, 12] = (y[:, 12] + 1) % 64
    a, b = m(x), m(y)
    assert torch.allclose(a[:, :12], b[:, :12])
    assert not torch.allclose(a[:, 12:], b[:, 12:])


@pytest.mark.parametrize("inject", [False, True])
def test_looped_equals_unrolled_copy(inject):
    looped = tiny(2, 3, inject)
    unrolled = tiny(6, 1, inject=False)
    for i, block in enumerate(unrolled.blocks):
        block.load_state_dict(looped.blocks[i % 2].state_dict())
    unrolled.embed.load_state_dict(looped.embed.state_dict())
    unrolled.norm.load_state_dict(looped.norm.state_dict())

    x = torch.randint(0, 64, (2, 16))
    if inject:
        # injection is not a block, so compare against the loop written out by hand
        torch.nn.init.normal_(looped.adapter.weight, std=0.1)
        rms = looped.rms
        e = looped.embed(x)
        h = e
        for p in range(3):
            if p:
                w = looped.adapter.weight
                h = rms(h) @ w[:, :32].T + rms(e) @ w[:, 32:].T
            for blk in looped.blocks:
                h = blk(h, looped.cos[:16], looped.sin[:16])
        ref = torch.nn.functional.linear(looped.norm(h), looped.embed.weight)
        assert torch.allclose(looped(x), ref)
        return

    la, lb = looped(x), unrolled(x)
    assert torch.allclose(la, lb, atol=1e-10)

    t = torch.randint(0, 64, (2, 16))
    torch.nn.functional.cross_entropy(la.flatten(0, 1), t.flatten()).backward()
    torch.nn.functional.cross_entropy(lb.flatten(0, 1), t.flatten()).backward()
    for j, block in enumerate(looped.blocks):
        for name, p in block.named_parameters():
            copies = [
                dict(unrolled.blocks[k].named_parameters())[name].grad for k in (j, j + 2, j + 4)
            ]
            assert torch.allclose(p.grad, sum(copies), atol=1e-10), name


@pytest.mark.parametrize("passes", [1, 3, 6])
@pytest.mark.parametrize("inject", [False, True])
def test_kv_cache_matches_full_forward(passes, inject):
    m = tiny(2, 3, inject).eval()
    x = torch.randint(0, 64, (1, 24))
    full = m(x, passes=passes)
    cache = Model.new_cache(m.cfg, passes)
    out = [m(x[:, :10], passes=passes, cache=cache)]
    for t in range(10, 24):
        out.append(m(x[:, t : t + 1], passes=passes, cache=cache, pos=t))
    assert len(cache) == passes * 2
    assert torch.allclose(torch.cat(out, dim=1), full, atol=1e-10)


def test_adapter_starts_as_identity_but_learns_from_e():
    m = tiny(2, 3, inject=True)
    x = torch.randint(0, 64, (2, 16))
    trace = []
    m(x, trace=trace)
    assert len(trace) == 3
    m.zero_grad()
    m(x).sum().backward()
    w = m.adapter.weight
    assert torch.equal(w[:, :32], torch.eye(32, dtype=w.dtype))
    assert w.grad[:, 32:].abs().sum() > 0


def test_overfits_one_batch():
    torch.manual_seed(0)
    m = Model(Config(**TINY, n_blocks=2, n_passes=2))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(0, 64, (4, 33))
    for _ in range(300):
        loss = torch.nn.functional.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05

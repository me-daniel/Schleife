from contextlib import nullcontext

import numpy as np
import pytest
import torch

from schleife.model import build
from schleife.pointer import V, batch, predict, score
from schleife.train import make_optimizer, train_step


def tiny():
    return build("looped", vocab=V, dim=32, n_heads=4, ffn=64, n_blocks=1)


@pytest.mark.parametrize("n", [68, 20, 8])
def test_chains(n):
    rng = torch.Generator().manual_seed(17)
    for k in range(1, (n - 2) // 4):
        x, y = batch(rng, 8, k, k, n)
        assert x.shape == y.shape == (8, 3 * n + 3)
        assert (y[:, :-1] == -100).all()
        tokens = torch.cat([x, y[:, -1:]], dim=1)
        assert tokens.shape == (8, 3 * n + 4)
        for row in tokens.tolist():
            query, start, equal, answer = row[-4:]
            assert (query, equal) == (129, 130)
            assert row[1:-4:3] == [128] * n
            edges = dict(zip(row[:-4:3], row[2:-4:3], strict=True))
            assert len(edges) == n
            assert edges.keys() <= set(range(128))
            assert set(edges.values()) <= edges.keys()
            sinks = {a for a, b in edges.items() if a == b}
            assert len(sinks) == 4
            starts = edges.keys() - set(edges.values())
            assert len(starts) == 4 and start in starts
            seen = set()
            for node in starts:
                queried = node == start
                for _ in range(k):
                    assert node not in seen and node not in sinks
                    seen.add(node)
                    node = edges[node]
                assert node in sinks and node not in seen
                seen.add(node)
                if queried:
                    assert node == answer
            cycle = edges.keys() - seen
            if cycle:
                node = first = next(iter(cycle))
                while node in cycle:
                    cycle.remove(node)
                    node = edges[node]
                assert not cycle and node == first


def test_train():
    model = tiny()
    opt = make_optimizer(model, 1e-3, 0.1)
    rng = torch.Generator().manual_seed(17)
    for p in (1, 3, 2):
        loss, norm = train_step(model, opt, [batch(rng, 4, 1, 8)], 1.0, nullcontext(), [p])
        assert torch.isfinite(loss) and torch.isfinite(norm)


@torch.no_grad()
def test_pass_ends():
    torch.manual_seed(17)
    model = tiny().eval()
    passes = [1, 2, 3]
    x, y = batch(torch.Generator().manual_seed(123), 8, 4, 4)
    separate = torch.stack([model(x, passes=p)[:, -1].argmax(-1) for p in passes])
    assert torch.equal(predict(model, x, passes), separate)
    correct = score(model, [4], passes, 8, 123, "cpu")
    assert correct.shape == (1, 3, 8) and correct.dtype == np.bool_
    np.testing.assert_array_equal(correct[0], (separate == y[:, -1]).numpy())


def test_too_few_edges():
    rng = torch.Generator().manual_seed(17)
    for n, k in ((7, 1), (9, 1), (21, 4)):
        with pytest.raises(ValueError):
            batch(rng, 2, k, k, n)

import torch

from schleife.model import build
from schleife.sample import generate


def test_cached_generation_matches_full_forward():
    torch.manual_seed(0)
    model = build("looped", dim=64, n_heads=2, ffn=128, ctx=32, vocab=50).eval()
    ids = [1, 2, 3]
    out = generate(model, ids, 20, temperature=1e-6, top_k=1)
    seq = list(ids)
    with torch.no_grad():
        for _ in range(20):
            seq.append(int(model(torch.tensor([seq]))[0, -1].argmax()))
    assert out == seq[len(ids) :]


def test_generation_stops_at_context():
    model = build("shallow", dim=32, n_heads=2, ffn=64, ctx=16, vocab=20).eval()
    assert len(generate(model, [0] * 10, 100, top_k=0)) == 6

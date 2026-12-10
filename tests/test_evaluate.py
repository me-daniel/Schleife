import numpy as np
import torch
import torch.nn.functional as F

from schleife.evaluate import score, sizes, story_windows
from schleife.model import Config, Model


def test_windows_cover_every_token_once():
    tokens = np.array([5, 6, 7, 0, 8, 9, 0, 1, 2, 3, 4, 5, 6, 0], dtype=np.uint16)
    starts = np.array([0, 4, 7])
    wins = list(story_windows(tokens, starts, eos=0, ctx=4))
    targets = np.concatenate([y for _, _, y in wins])
    assert targets.tolist() == tokens.tolist()
    assert wins[0][1].tolist() == [0, 5, 6, 7]  # each story starts after an eos
    assert [i for i, _, _ in wins] == [0, 1, 2, 2]


def test_score_matches_plain_cross_entropy():
    torch.manual_seed(0)
    m = Model(Config(vocab=16, dim=16, n_heads=2, ffn=32, ctx=8, n_blocks=1, n_passes=2)).eval()
    rng = np.random.default_rng(0)
    stories = [rng.integers(1, 16, n).tolist() + [0] for n in (3, 6, 2)]
    tokens = np.array(sum(stories, []), dtype=np.uint16)
    starts = np.cumsum([0] + [len(s) for s in stories[:-1]])
    nll, cnt = score(m, tokens, starts, eos=0, passes=2, device="cpu", batch=2)
    for i, s in enumerate(stories):
        x = torch.tensor([[0] + s[:-1]])
        ref = F.cross_entropy(m(x, passes=2)[0], torch.tensor(s), reduction="sum")
        assert cnt[i] == len(s)
        assert abs(nll[i] - ref.item()) < 1e-4


def test_kv_size_counts_every_pass():
    cfg = Config(n_blocks=4, n_passes=3)
    _, kv3 = sizes(cfg, 0, passes=3)
    _, kv1 = sizes(cfg, 0, passes=1)
    assert kv3 == 3 * kv1 == 4.5

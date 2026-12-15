"""A small decoder-only transformer whose blocks can be run in a loop.

`n_blocks` is the number of distinct blocks, `n_passes` how often the whole
stack is applied. deep = 12 x 1, looped = 4 x 3, shallow = 4 x 1.
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 4096
    dim: int = 384
    n_heads: int = 6
    ffn: int = 1024
    ctx: int = 256
    n_blocks: int = 12
    n_passes: int = 1
    inject: bool = False  # mix the token embedding back in before every pass after the first
    residual: bool = False  # h + adapter(...), adapter starting at 0
    renorm: bool = False  # with residual: rms(h) + adapter(...)
    gain: bool = False  # with renorm: a learned gain on rms(h), an FP norm weight
    rope_base: float = 10000.0
    eps: float = 1e-6

    @property
    def depth(self):
        return self.n_blocks * self.n_passes


PRESETS = {
    "deep": dict(n_blocks=12, n_passes=1),
    "looped": dict(n_blocks=4, n_passes=3),
    "shallow": dict(n_blocks=4, n_passes=1),
    # same depth as deep, about the same parameter count as looped, no sharing
    "thin": dict(n_blocks=12, n_passes=1, dim=256, n_heads=4, ffn=512),
    # the adapter adds 2 x 384 x 384 weights; ffn 960 takes 4 x 3 x 384 x 64 out again,
    # so parameters and multiply-adds per pass match looped exactly
    "looped-inject": dict(n_blocks=4, n_passes=3, inject=True, ffn=960),
    "looped-inject-res": dict(n_blocks=4, n_passes=3, inject=True, residual=True, ffn=960),
    "looped-inject-renorm": dict(
        n_blocks=4, n_passes=3, inject=True, residual=True, renorm=True, ffn=960
    ),
    "looped-inject-gain": dict(
        n_blocks=4, n_passes=3, inject=True, residual=True, renorm=True, gain=True, ffn=960
    ),
}


def rope_tables(head_dim, ctx, base):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    ang = torch.outer(torch.arange(ctx).float(), inv)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, D); rotate the two halves of the head dim
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if cache.get("k") is not None:
                assert T == 1, "only single-token steps after the prefill"
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        # with a filled cache and one new query, every cached key is in the past
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.dim, cfg.ffn, bias=False)
        self.up = nn.Linear(cfg.dim, cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, cfg.dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim, cfg.eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.dim, cfg.eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, cache)
        return x + self.mlp(self.norm2(x))


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_blocks))
        self.norm = RMSNorm(cfg.dim, cfg.eps)
        if cfg.gain:
            self.state_norm = RMSNorm(cfg.dim, cfg.eps)
        if cfg.inject:
            self.adapter = nn.Linear(2 * cfg.dim, cfg.dim, bias=False)
        cos, sin = rope_tables(cfg.dim // cfg.n_heads, cfg.ctx, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        # GPT-2 style: residual output projections shrink with the number of
        # block applications, so deep and looped start with the same scale.
        std = 0.02
        nn.init.normal_(self.embed.weight, std=std)
        for name, p in self.blocks.named_parameters():
            if name.endswith("norm1.weight") or name.endswith("norm2.weight"):
                nn.init.ones_(p)
            elif name.endswith("attn.out.weight") or name.endswith("mlp.down.weight"):
                nn.init.normal_(p, std=std / math.sqrt(2 * self.cfg.depth))
            else:
                nn.init.normal_(p, std=std)
        if self.cfg.inject:
            if self.cfg.residual:
                nn.init.zeros_(self.adapter.weight)
            else:
                nn.init.eye_(self.adapter.weight)

    def inject(self, h, e):
        # one adapter for all passes, so any pass count is defined; both inputs
        # are normalised, so e cannot pile up the way h + e does
        y = self.adapter(torch.cat([self.rms(h), self.rms(e)], dim=-1))
        if not self.cfg.residual:
            return y
        if not self.cfg.renorm:
            return h + y
        return (self.state_norm(h) if self.cfg.gain else self.rms(h)) + y

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, passes=None, cache=None, pos=0, trace=None):
        """idx: (B, T) token ids. passes overrides cfg.n_passes. cache is a list
        with one dict per logical block visit, filled in place. pos is the
        position of idx[:, 0], needed when decoding with a cache. trace, if a
        list, gets the residual stream after every pass."""
        passes = self.cfg.n_passes if passes is None else passes
        T = idx.shape[1]
        cos, sin = self.cos[pos : pos + T], self.sin[pos : pos + T]
        e = self.embed(idx)
        h = e
        for p in range(passes):
            if p and self.cfg.inject:
                h = self.inject(h, e)
            for i, block in enumerate(self.blocks):
                c = None if cache is None else cache[p * len(self.blocks) + i]
                h = block(h, cos, sin, c)
            if trace is not None:
                trace.append(h)
        return F.linear(self.norm(h), self.embed.weight)

    def rms(self, x):
        return F.rms_norm(x, (x.shape[-1],), eps=self.cfg.eps)

    @staticmethod
    def new_cache(cfg, passes=None):
        passes = cfg.n_passes if passes is None else passes
        return [{} for _ in range(passes * cfg.n_blocks)]


def build(name, **overrides):
    return Model(Config(**{**PRESETS[name], **overrides}))


def config_dict(cfg):
    return asdict(cfg)

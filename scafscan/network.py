"""Set Transformer used by ScafScan.

The attribute names (encoder, blocks, S, pma, lib, trunk, sc, pw, cl, share) are the keys of the released checkpoints.
Training implementation: pipeline/train_stage1.py (class ScafScanNet).
"""
import torch
import torch.nn as nn

from .encoding import N_FEATURES


class MAB(nn.Module):
    """Multihead attention block (pre-layer-norm)."""

    def __init__(self, d, h):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d); self.lnk = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q, k, mk=None):
        a, _ = self.att(self.ln1(q), self.lnk(k), self.lnk(k), key_padding_mask=mk, need_weights=False)
        q = q + a
        return q + self.ff(self.ln2(q))


class ISAB(nn.Module):
    """Induced set attention block."""

    def __init__(self, d, h, m):
        super().__init__()
        self.I = nn.Parameter(torch.randn(1, m, d) * 0.02); self.m1 = MAB(d, h); self.m2 = MAB(d, h)

    def forward(self, x, mk):
        H = self.m1(self.I.expand(x.size(0), -1, -1), x, mk)
        return self.m2(x, H)


class ScafScanNet(nn.Module):
    """Peak encoder (2-layer MLP), 4 ISABs, attention pooling with one seed, optional library-score input, four heads.

    Heads: superclass logits (36), pathway logits (7), class logits (119), intensity share logits (36 superclasses,
    background, other).
    """

    def __init__(self, n_sc, n_pw, n_cl, n_lib=0, d=256, h=8, L=4, m=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(N_FEATURES, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([ISAB(d, h, m) for _ in range(L)])
        self.S = nn.Parameter(torch.randn(1, 1, d) * 0.02); self.pma = MAB(d, h)
        self.lib = nn.Sequential(nn.Linear(n_lib, d), nn.GELU()) if n_lib else None
        self.trunk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.sc = nn.Linear(d, n_sc); self.pw = nn.Linear(d, n_pw); self.cl = nn.Linear(d, n_cl); self.share = nn.Linear(d, n_sc + 2)

    def forward(self, x, mk, lib=None):
        z = self.encoder(x)
        for l in self.blocks:
            z = l(z, mk)
        p = self.pma(self.S.expand(z.size(0), -1, -1), z, mk)[:, 0]
        if self.lib is not None:
            p = p + self.lib(lib)
        p = self.trunk(p)
        return self.sc(p), self.pw(p), self.cl(p), self.share(p)

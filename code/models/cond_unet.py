"""Second architecture for the cross-architecture check.

The conditional backbone of the main study is a conditional VAE that decodes a
latent into the contrast. This network replaces the generative decoder with a
deterministic U-Net on the same back-projection input, so the check asks
whether the attribution survives a different reconstruction paradigm rather
than a different set of weights. The semantic vector enters through feature-wise
linear modulation at the bottleneck and at each decoder stage. A constant
condition is the zero vector through the same modulation, which matches the
null embedding of the conditional backbone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
    )


class FiLM(nn.Module):
    def __init__(self, d_cond, ch, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_cond, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2 * ch))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h, c):
        g, b = self.mlp(c).chunk(2, dim=-1)
        return h * (1.0 + g[..., None, None]) + b[..., None, None]


class CondUNet(nn.Module):
    """Back-projection image and a semantic vector in, complex contrast out."""

    def __init__(self, d_cond=32, base=32):
        super().__init__()
        self.e1 = block(2, base)                 # 64
        self.e2 = block(base, base * 2)          # 32
        self.e3 = block(base * 2, base * 4)      # 16
        self.bott = block(base * 4, base * 8)    # 8
        self.f_b = FiLM(d_cond, base * 8)
        self.f3 = FiLM(d_cond, base * 4)
        self.f2 = FiLM(d_cond, base * 2)
        self.f1 = FiLM(d_cond, base)
        self.d3 = block(base * 8 + base * 4, base * 4)
        self.d2 = block(base * 4 + base * 2, base * 2)
        self.d1 = block(base * 2 + base, base)
        self.head = nn.Conv2d(base, 2, 1)

    def forward(self, bp, c):
        s1 = self.e1(bp)
        s2 = self.e2(F.avg_pool2d(s1, 2))
        s3 = self.e3(F.avg_pool2d(s2, 2))
        b = self.f_b(self.bott(F.avg_pool2d(s3, 2)), c)
        u3 = self.f3(self.d3(torch.cat(
            [F.interpolate(b, size=s3.shape[-2:], mode="nearest"), s3], 1)), c)
        u2 = self.f2(self.d2(torch.cat(
            [F.interpolate(u3, size=s2.shape[-2:], mode="nearest"), s2], 1)), c)
        u1 = self.f1(self.d1(torch.cat(
            [F.interpolate(u2, size=s1.shape[-2:], mode="nearest"), s1], 1)), c)
        u0 = F.interpolate(u1, size=(64, 64), mode="bilinear", align_corners=False)
        return self.head(u0)

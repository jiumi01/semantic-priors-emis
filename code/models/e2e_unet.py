"""End-to-end baseline: measurements straight to the complex contrast.

No back-projection image and no semantic condition enter the network, so what
it reaches on the shared split is the level a standard supervised
reconstruction network attains on this dataset. The parameter count is kept
below the conditional backbone so the comparison cannot turn on capacity.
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


class E2EUNet(nn.Module):
    """Two-channel measurement field in, two-channel contrast out."""

    def __init__(self, base=32):
        super().__init__()
        self.e1 = block(2, base)                    # 16 x 32
        self.e2 = block(base, base * 2)             # 8 x 16
        self.e3 = block(base * 2, base * 4)         # 4 x 8
        self.bott = block(base * 4, base * 8)       # 2 x 4
        self.d3 = block(base * 8 + base * 4, base * 4)
        self.d2 = block(base * 4 + base * 2, base * 2)
        self.d1 = block(base * 2 + base, base)
        self.head = nn.Conv2d(base, 2, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(F.avg_pool2d(s1, 2))
        s3 = self.e3(F.avg_pool2d(s2, 2))
        b = self.bott(F.avg_pool2d(s3, 2))
        u3 = self.d3(torch.cat(
            [F.interpolate(b, size=s3.shape[-2:], mode="nearest"), s3], 1))
        u2 = self.d2(torch.cat(
            [F.interpolate(u3, size=s2.shape[-2:], mode="nearest"), s2], 1))
        u1 = self.d1(torch.cat(
            [F.interpolate(u2, size=s1.shape[-2:], mode="nearest"), s1], 1))
        u0 = F.interpolate(u1, size=(64, 64), mode="bilinear",
                           align_corners=False)
        return self.head(u0)

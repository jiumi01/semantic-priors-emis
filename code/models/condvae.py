"""Conditional VAE for complex-contrast reconstruction.

Design decisions that matter for the ablation:

1. One shared conditioner with two adapters, text and image, plus a spatial
   head that turns the 128-d condition vector into a coarse layout map added
   to the back-projection channels. The prior therefore acts where it can
   actually help, on the spatial starting point, instead of nudging features
   through FiLM alone.

2. Null embeddings are frozen at zero, not learned. A learned null would give
   the no-prior baseline a free constant condition to optimise, which the real
   conditions cannot match at fifty samples; freezing it makes A genuinely
   unconditioned and keeps A, B, C, D parameter-identical.

3. The spatial starting point is the linear back-projection image, not a
   pooled measurement vector. A 128-d vector cannot carry the geometry of a
   target that occupies a few percent of the grid.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def gn(c):
    return nn.GroupNorm(min(8, c), c)


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), gn(cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1), gn(cout), nn.SiLU(),
        )

    def forward(self, x):
        return self.b(x)


class FiLMBlock(nn.Module):
    def __init__(self, cin, cout, ccond):
        super().__init__()
        self.conv = DoubleConv(cin, cout)
        self.film = nn.Linear(ccond, 2 * cout)

    def forward(self, x, c):
        h = self.conv(x)
        g, b = self.film(c).chunk(2, dim=1)
        return h * (1.0 + g[:, :, None, None]) + b[:, :, None, None]


class MeasEncoder(nn.Module):
    """(2, 16, 32) measurement -> 128-d global feature."""

    def __init__(self, c=32, d=128):
        super().__init__()
        self.b = nn.Sequential(
            DoubleConv(2, c), nn.AvgPool2d(2),
            DoubleConv(c, c * 2), nn.AvgPool2d(2),
            DoubleConv(c * 2, c * 4), nn.AvgPool2d(2),
        )
        self.out = nn.Linear(c * 4, d)

    def forward(self, x):
        h = self.b(x)
        return self.out(h.mean(dim=(2, 3)))


class TargetEncoder(nn.Module):
    """(2, 64, 64) target -> latent mean and log-variance."""

    def __init__(self, c=32, z=32):
        super().__init__()
        self.b = nn.Sequential(
            DoubleConv(2, c), nn.AvgPool2d(2),
            DoubleConv(c, c * 2), nn.AvgPool2d(2),
            DoubleConv(c * 2, c * 4), nn.AvgPool2d(2),
            DoubleConv(c * 4, c * 4), nn.AvgPool2d(2),
        )
        self.mu = nn.Linear(c * 4, z)
        self.lv = nn.Linear(c * 4, z)

    def forward(self, x):
        h = self.b(x).mean(dim=(2, 3))
        return self.mu(h), self.lv(h)


class Conditioner(nn.Module):
    """Two adapters, frozen null tokens, and a coarse layout head."""

    def __init__(self, d_text=512, d_img=384, d=128, side=16):
        super().__init__()
        self.register_buffer("null_t", torch.zeros(1, d_text))
        self.register_buffer("null_i", torch.zeros(1, d_img))
        self.adapt_t = nn.Sequential(nn.Linear(d_text, d), nn.SiLU(), nn.Linear(d, d))
        self.adapt_i = nn.Sequential(nn.Linear(d_img, d), nn.SiLU(), nn.Linear(d, d))
        self.spatial = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, side * side))
        self.side = side
        for m in (self.adapt_t[-1], self.adapt_i[-1], self.spatial[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, e_text=None, e_img=None, batch=None):
        if e_text is not None:
            B = e_text.shape[0]
        elif e_img is not None:
            B = e_img.shape[0]
        else:
            B = batch
        if B is None:
            raise ValueError("conditioner needs an embedding or an explicit batch size")
        et = self.null_t.expand(B, -1) if e_text is None else e_text
        ei = self.null_i.expand(B, -1) if e_img is None else e_img
        c = self.adapt_t(et) + self.adapt_i(ei)
        s = self.spatial(c).reshape(B, 1, self.side, self.side)
        return c, s


class UNetDecoder(nn.Module):
    """back-projection + latent + measurement feature + condition -> (2, 64, 64)."""

    def __init__(self, z=32, d=128, c=32, side=16):
        super().__init__()
        cc = 2 * d
        self.enc1 = FiLMBlock(3, c, cc)
        self.enc2 = FiLMBlock(c, 2 * c, cc)
        self.enc3 = FiLMBlock(2 * c, 4 * c, cc)
        self.btn = DoubleConv(4 * c, 4 * c)
        self.up1 = FiLMBlock(8 * c, 4 * c, cc)
        self.up2 = FiLMBlock(6 * c, 2 * c, cc)
        self.up3 = FiLMBlock(3 * c, c, cc)
        self.head = nn.Conv2d(c, 2, 3, padding=1)
        self.mlp = nn.Sequential(nn.Linear(cc, cc), nn.SiLU(), nn.Linear(cc, cc))
        self.zproj = nn.Linear(z, 4 * c)
        self.pool = nn.AvgPool2d(2)
        self.side = side

    @staticmethod
    def up(h):
        return F.interpolate(h, scale_factor=2, mode="nearest")

    def forward(self, bp, z, mf, cond, sprior):
        c = self.mlp(torch.cat([mf, cond], dim=1))
        bpl = F.interpolate(F.avg_pool2d(bp, 4), size=bp.shape[-1],
                            mode="bilinear", align_corners=False)
        x = torch.cat([bpl, F.interpolate(sprior, size=bp.shape[-1],
                                         mode="bilinear", align_corners=False)], dim=1)
        h1 = self.enc1(x, c)                        # 64, c
        h2 = self.enc2(self.pool(h1), c)            # 32, 2c
        h3 = self.enc3(self.pool(h2), c)            # 16, 4c
        hb = self.btn(self.pool(h3)) + self.zproj(z)[:, :, None, None]   # 8, 4c
        u1 = self.up1(torch.cat([self.up(hb), h3], dim=1), c)            # 16, 4c
        u2 = self.up2(torch.cat([self.up(u1), h2], dim=1), c)            # 32, 2c
        u3 = self.up3(torch.cat([self.up(u2), h1], dim=1), c)            # 64, c
        return self.head(u3)


class CondVAE(nn.Module):
    def __init__(self, z=32, d=128, c=32, d_text=512, d_img=384, side=16):
        super().__init__()
        self.z = z
        self.meas = MeasEncoder(c=c, d=d)
        self.tgt = TargetEncoder(c=c, z=z)
        self.cond = Conditioner(d_text, d_img, d, side)
        self.dec = UNetDecoder(z=z, d=d, c=c, side=side)

    def forward(self, es, bp, e_text=None, e_img=None, chi=None, sprior=None):
        cond, s = self.cond(e_text, e_img, batch=es.shape[0])
        if sprior is not None:
            s = sprior
        mf = self.meas(es)
        if chi is not None:
            mu, lv = self.tgt(chi)
            std = torch.exp(0.5 * lv)
            zz = mu + std * torch.randn_like(std)
        else:
            mu = lv = None
            zz = torch.zeros(es.shape[0], self.z, device=es.device)
        out = self.dec(bp, zz, mf, cond, s)
        return out, mu, lv

    def infer(self, es, bp, e_text=None, e_img=None, sprior=None):
        return self.forward(es, bp, e_text, e_img, chi=None, sprior=sprior)[0]


def vae_loss(out, chi, mu, lv, beta=1e-3):
    """Per-sample normalised error plus KL.

    A plain L1 or MSE objective on such sparse targets collapses to the
    zero prediction, because most pixels are background. Dividing by the
    sample's own complex energy makes giving up energy strictly worse than
    predicting something, which is what the reconstruction needs.
    """
    d2 = (out - chi).pow(2).sum(dim=(1, 2, 3))
    e2 = chi.pow(2).sum(dim=(1, 2, 3)) + 1e-6
    rec = (d2 / e2).mean()
    kl = (-0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(1).mean()
          if mu is not None else out.new_zeros(()))
    return rec + beta * kl, dict(rec=float(rec.detach()), kl=float(kl.detach()))

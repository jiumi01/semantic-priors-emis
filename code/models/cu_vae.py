"""Second architecture: the same conditional VAE with a jump-free decoder.

The conditional backbone is already a three-stage U-Net: encoder stages at 64,
32 and 16 cells, a bottleneck at 8, and three decoder stages that concatenate
the matching encoder feature before modulation. Replacing it with another U-Net
would change depth and width but not the inductive bias, so the cross-architecture
check here removes the one structure that the semantic condition could be riding
on, the skip connection that carries spatial detail from the measurement to the
reconstruction. Everything else is held fixed and imported from the backbone:
the measurement encoder, the target encoder, the shared conditioner with its
coarse layout head, the latent dimension, the loss and the training schedule.

The decoder starts at the bottleneck scale, adds the latent through a linear
projection, and refines at 16, 32 and 64 cells by nearest-neighbour upsampling.
The condition enters at every scale through feature-wise linear modulation, so
the semantic vector still reaches all resolutions. A plain convolutional decoder
therefore tests whether the attribution depends on the skip path rather than on
the conditioning pathway.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.condvae import (Conditioner, DoubleConv, FiLMBlock, MeasEncoder,
                            TargetEncoder)


class SeqDecoder(nn.Module):
    """Bottleneck start, no skips, condition modulation at every scale."""

    def __init__(self, z=32, d=128, c=48):
        super().__init__()
        cc = 2 * d
        self.mlp = nn.Sequential(nn.Linear(cc, cc), nn.SiLU(), nn.Linear(cc, cc))
        self.enc = DoubleConv(3, 4 * c)
        self.zp = nn.Linear(z, 4 * c)
        self.b1 = FiLMBlock(4 * c, 4 * c, cc)
        self.b2 = FiLMBlock(4 * c, 2 * c, cc)
        self.b3 = FiLMBlock(2 * c, c, cc)
        self.head = nn.Conv2d(c, 2, 3, padding=1)

    def forward(self, bp, z, mf, cond, sprior):
        c = self.mlp(torch.cat([mf, cond], dim=1))
        x = torch.cat([F.avg_pool2d(bp, 8), F.avg_pool2d(sprior, 2)], dim=1)
        h = self.enc(x) + self.zp(z)[:, :, None, None]
        h = self.b1(F.interpolate(h, scale_factor=2, mode="nearest"), c)
        h = self.b2(F.interpolate(h, scale_factor=2, mode="nearest"), c)
        h = self.b3(F.interpolate(h, scale_factor=2, mode="nearest"), c)
        return self.head(h)


class UNet4Decoder(nn.Module):
    """Four stages instead of three, wider channels, same modulation scheme."""

    def __init__(self, z=32, d=128, c=24):
        super().__init__()
        cc = 2 * d
        self.mlp = nn.Sequential(nn.Linear(cc, cc), nn.SiLU(), nn.Linear(cc, cc))
        self.enc1 = FiLMBlock(3, c, cc)
        self.enc2 = FiLMBlock(c, 2 * c, cc)
        self.enc3 = FiLMBlock(2 * c, 4 * c, cc)
        self.enc4 = FiLMBlock(4 * c, 4 * c, cc)
        self.btn = DoubleConv(4 * c, 4 * c)
        self.zp = nn.Linear(z, 4 * c)
        self.up1 = FiLMBlock(8 * c, 4 * c, cc)
        self.up2 = FiLMBlock(8 * c, 2 * c, cc)
        self.up3 = FiLMBlock(4 * c, c, cc)
        self.up4 = FiLMBlock(2 * c, c, cc)
        self.head = nn.Conv2d(c, 2, 3, padding=1)

    @staticmethod
    def up(h):
        return F.interpolate(h, scale_factor=2, mode="nearest")

    def forward(self, bp, z, mf, cond, sprior):
        c = self.mlp(torch.cat([mf, cond], dim=1))
        bpl = F.interpolate(F.avg_pool2d(bp, 4), size=bp.shape[-1],
                            mode="bilinear", align_corners=False)
        x = torch.cat([bpl, F.interpolate(sprior, size=bp.shape[-1],
                                         mode="bilinear", align_corners=False)], dim=1)
        h1 = self.enc1(x, c)
        h2 = self.enc2(F.avg_pool2d(h1, 2), c)
        h3 = self.enc3(F.avg_pool2d(h2, 2), c)
        h4 = self.enc4(F.avg_pool2d(h3, 2), c)
        hb = self.btn(F.avg_pool2d(h4, 2)) + self.zp(z)[:, :, None, None]
        u1 = self.up1(torch.cat([self.up(hb), h4], dim=1), c)
        u2 = self.up2(torch.cat([self.up(u1), h3], dim=1), c)
        u3 = self.up3(torch.cat([self.up(u2), h2], dim=1), c)
        u4 = self.up4(torch.cat([self.up(u3), h1], dim=1), c)
        return self.head(u4)


class CuVAE(nn.Module):
    """Same shell as CondVAE, jump-free or four-stage decoder."""

    def __init__(self, z=32, d=128, c=48, d_text=512, d_img=384, side=16,
                 arch="seq"):
        super().__init__()
        self.z = z
        self.meas = MeasEncoder(c=32, d=d)
        self.tgt = TargetEncoder(c=32, z=z)
        self.cond = Conditioner(d_text, d_img, d, side)
        self.dec = (SeqDecoder(z=z, d=d, c=c) if arch == "seq"
                    else UNet4Decoder(z=z, d=d, c=c))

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

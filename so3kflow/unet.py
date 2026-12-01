"""The denoiser: an attention U-Net on 2 x 2 patches, conditioned on the noise level only (FiLM in every block).

Residual blocks, self-attention at 16 x 16 and 8 x 8 and in the middle, a skip from every encoder stage, nres + 1
decoder blocks per level. Group normalisation takes its statistics in float32 and applies them in the activation's
dtype (bf16 under autocast), with FiLM folded into the same multiply-add. Nothing in it refers to orientations.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbed(nn.Module):
    """Fourier features of c_noise, then an MLP."""

    def __init__(self, emb):
        super().__init__()
        self.freqs = nn.Parameter(torch.exp(torch.linspace(0, math.log(1000), 32)), requires_grad=False)
        self.emb_noise = nn.Sequential(nn.Linear(64, emb), nn.SiLU(), nn.Linear(emb, emb))

    def forward(self, c_noise):
        f = c_noise.float()[:, None] * self.freqs[None]
        return F.silu(self.emb_noise(torch.cat([f.sin(), f.cos()], 1)))


class GN(nn.Module):
    """Group normalisation with float32 statistics; optional FiLM (scale, shift) folded in."""

    def __init__(self, c, groups=8, eps=1e-5):
        super().__init__()
        self.g, self.eps = min(groups, c), eps
        self.weight, self.bias = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))

    def forward(self, x, film=None):
        B, C = x.shape[:2]
        m = x.mean((2, 3), dtype=torch.float32).view(B, self.g, -1).mean(-1, keepdim=True)
        s = (x * x).mean((2, 3), dtype=torch.float32).view(B, self.g, -1).mean(-1, keepdim=True)
        r = (s - m * m).clamp_min(0).add(self.eps).rsqrt()
        scale = (r.expand(B, self.g, C // self.g).reshape(B, C) * self.weight)
        shift = self.bias - m.expand(B, self.g, C // self.g).reshape(B, C) * scale
        if film is not None:
            sc, sh = film.float().chunk(2, 1)
            scale, shift = scale * (1 + sc), shift * (1 + sc) + sh
        return torch.addcmul(shift.to(x.dtype)[:, :, None, None], x, scale.to(x.dtype)[:, :, None, None])


class Block(nn.Module):
    def __init__(self, cin, cout, emb):
        super().__init__()
        self.n1, self.c1 = GN(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.film = nn.Linear(emb, 2 * cout)
        self.n2, self.c2 = GN(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        return self.skip(x) + self.c2(F.silu(self.n2(h, self.film(e))))


class Attention(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.heads = heads
        self.norm = GN(c)
        self.qkv, self.proj = nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).transpose(-1, -2).unbind(1)
        h = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj(h.transpose(-1, -2).reshape(B, C, H, W))


class Level(nn.Module):
    def __init__(self, cin, cout, emb, attn, head_ch=64):
        super().__init__()
        self.block = Block(cin, cout, emb)
        self.attn = Attention(cout, max(1, cout // head_ch)) if attn else None

    def forward(self, x, e):
        x = self.block(x, e)
        return x if self.attn is None else self.attn(x)


class UNet(nn.Module):
    def __init__(self, ch=9, width=128, mult=(1, 2, 2), nres=2, attn_res=(16, 8), size=64, patch=2, emb=256, cout=None,
                 fp32_out=False):
        """fp32_out: the last normalisation and convolution run in float32 (for the mixture head, whose output is
        not scaled down by a skip connection, so bf16 rounding of the output would show)."""
        super().__init__()
        cout = cout or ch
        self.fp32_out = fp32_out
        self.patch = patch
        self.embed = TimeEmbed(emb)
        chs = [width * m for m in mult]
        self.stem = nn.Conv2d(ch * patch * patch, chs[0], 3, padding=1)
        self.enc, self.dec = nn.ModuleList(), nn.ModuleList()
        c, res, skips = chs[0], size // patch, [chs[0]]
        for i, co in enumerate(chs):
            for _ in range(nres):
                self.enc.append(Level(c, co, emb, res in attn_res))
                c = co
                skips.append(c)
            if i < len(chs) - 1:
                self.enc.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                res //= 2
                skips.append(c)
        self.mid = nn.ModuleList([Level(c, c, emb, True), Level(c, c, emb, False)])
        for i, co in reversed(list(enumerate(chs))):
            for _ in range(nres + 1):
                self.dec.append(Level(c + skips.pop(), co, emb, res in attn_res))
                c = co
            if i > 0:
                self.dec.append(nn.Conv2d(c, c, 3, padding=1))
                res *= 2
        self.out_norm, self.out = GN(c), nn.Conv2d(c, cout * patch * patch, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, c_noise):
        e = self.embed(c_noise)
        h = self.stem(F.pixel_unshuffle(x, self.patch).contiguous(memory_format=torch.channels_last))
        hs = [h]
        for m in self.enc:
            h = m(h, e) if isinstance(m, Level) else m(h)
            hs.append(h)
        for m in self.mid:
            h = m(h, e)
        for m in self.dec:
            if isinstance(m, Level):
                h = m(torch.cat((h, hs.pop()), 1), e)
            else:
                h = m(F.interpolate(h, scale_factor=2, mode='nearest'))
        if self.fp32_out:
            with torch.autocast('cuda', enabled=False):
                return F.pixel_shuffle(self.out(F.silu(self.out_norm(h.float()))), self.patch)
        return F.pixel_shuffle(self.out(F.silu(self.out_norm(h))), self.patch)

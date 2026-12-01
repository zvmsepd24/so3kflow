"""Synthetic training fields: flat-grained cubic polycrystals with exact Sigma 3 twin lamellae, 64 x 64 pixels.

Voronoi parents, 6 to 14 per field. A share `textured` of the parents lies near Goss {110}<001> or brass {110}<112>
(Bunge (0, 45, 0) and (35, 45, 0), 8 deg RMS spread about the sample axes), the rest uniform. A parent is twinned
with probability p_twin: one of its {111} planes, among those whose normal has an in-plane part over 0.6, carries 1 to
3 parallel lamellae 3 to 8 px wide. A lamella is the parent rotated 60 deg about that plane normal, so the boundary
is coherent, runs along the plane's trace, and the misorientation is exactly 60 deg about <111>.

Sample axes: x along columns, y against rows. Every call draws new fields from the generator it is given.
"""
import math

import torch
import torch.nn.functional as F

from .so3 import RAD, axes, qexp, qmul

HELD_OUT_SEED = 1234 + 99991 + 1000            # the held-out fields every evaluation compares against


def bunge(p1, P, p2):
    """Bunge angles in degrees -> the crystal-to-sample quaternion qz(p1) qx(P) qz(p2)."""
    a, b, c = (math.radians(v) / 2 for v in (p1, P, p2))
    return torch.tensor([math.cos(b) * math.cos(a + c), math.sin(b) * math.cos(a - c),
                         math.sin(b) * math.sin(a - c), math.cos(b) * math.sin(a + c)])


class Twins:
    PLANES = torch.tensor([[1., 1., 1.], [-1., 1., 1.], [1., -1., 1.], [1., 1., -1.]]) / 3 ** .5
    COMPONENTS = (bunge(0, 45, 0), bunge(35, 45, 0))

    def __init__(self, S=64, kmin=6, kmax=14, p_twin=.7, textured=.6, spread=8.0):
        self.S, self.kmin, self.kmax, self.p_twin, self.textured, self.spread = S, kmin, kmax, p_twin, textured, spread

    def draw(self, B, gen):
        """B new fields (B, S, S, 4), unit quaternions, on the generator's device."""
        S, KM, dev = self.S, self.kmax, gen.device
        seeds = torch.rand(B, KM, 2, generator=gen, device=dev) * S                       # (row, column)
        nk = torch.randint(self.kmin, KM + 1, (B,), generator=gen, device=dev)
        g = torch.arange(S, device=dev, dtype=torch.float32) + 0.5
        pts = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(1, -1, 2).expand(B, -1, -1)
        d = torch.cdist(pts, seeds)
        d = torch.where((torch.arange(KM, device=dev)[None] < nk[:, None])[:, None, :], d, torch.inf)
        lab = d.argmin(-1)                                                                  # (B, S * S)
        # parent orientations
        comp = torch.stack(self.COMPONENTS).to(dev)[torch.randint(0, 2, (B, KM), generator=gen, device=dev)]
        comp = F.normalize(qmul(qexp(torch.randn(B, KM, 3, generator=gen, device=dev) * self.spread / RAD), comp), dim=-1)
        uni = F.normalize(torch.randn(B, KM, 4, generator=gen, device=dev), dim=-1)
        q = torch.where(torch.rand(B, KM, 1, generator=gen, device=dev) < self.textured, comp, uni)
        # twin plane: sample-frame normals of the four {111} planes, one with a well-defined trace
        a, b, c = axes(q)
        m = self.PLANES.to(dev)
        n = m[:, 0, None] * a[..., None, :] + m[:, 1, None] * b[..., None, :] + m[:, 2, None] * c[..., None, :]
        rho = n[..., :2].norm(dim=-1)
        k = (torch.rand(B, KM, 4, generator=gen, device=dev) + 10 * (rho > .6)).argmax(-1)
        twinned = (rho.gather(-1, k[..., None])[..., 0] > .6) & (torch.rand(B, KM, generator=gen, device=dev) < self.p_twin)
        nh = F.normalize(n.gather(-2, k[..., None, None].expand(-1, -1, 1, 3))[..., 0, :2], dim=-1)
        dq = torch.cat([torch.full((B, KM, 1), math.cos(math.pi / 6), device=dev), math.sin(math.pi / 6) * m[k]], -1)
        qt = qmul(q, dq)
        # lamellae: bands in u = (p - seed) . n, with p in sample coordinates (column, -row)
        rel = pts - torch.gather(seeds, 1, lab[..., None].expand(-1, -1, 2))
        u = (torch.stack([rel[..., 1], -rel[..., 0]], -1) * torch.gather(nh, 1, lab[..., None].expand(-1, -1, 2))).sum(-1)
        centre = (torch.rand(B, KM, 3, generator=gen, device=dev) - .5) * 20
        width = 3 + 5 * torch.rand(B, KM, 3, generator=gen, device=dev)
        nb = torch.randint(1, 4, (B, KM), generator=gen, device=dev)
        on = ((u[..., None] - torch.gather(centre, 1, lab[..., None].expand(-1, -1, 3))).abs()
              < torch.gather(width, 1, lab[..., None].expand(-1, -1, 3)) / 2)
        on = (on & (torch.arange(3, device=dev) < torch.gather(nb, 1, lab)[..., None])).any(-1) & torch.gather(twinned, 1, lab)
        qp = torch.where(on[..., None], torch.gather(qt, 1, lab[..., None].expand(-1, -1, 4)),
                         torch.gather(q, 1, lab[..., None].expand(-1, -1, 4)))
        return F.normalize(qp.view(B, S, S, 4).float(), dim=-1)


def held_out(n, device):
    """The held-out fields: drawn from their own seed, never used in training."""
    return Twins().draw(n, torch.Generator(device=device).manual_seed(HELD_OUT_SEED))

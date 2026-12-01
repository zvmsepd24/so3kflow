"""Bunge Euler angles in the cubic fundamental zone as the diffusion state (three channels), the representation of
Fernandez-Zelaia et al. (2024), who map every orientation to the cubic fundamental zone and diffuse the three angles.

Angles from the quaternion with q = Rz(phi1) Rx(Phi) Rz(phi2), crystal symmetry acting on the right:
phi1 = s + d, Phi = 2 atan2(|(x, y)|, |(w, z)|), phi2 = s - d, with s = atan2(z, w), d = atan2(y, x).

Fundamental zone: of the 24 symmetric copies exactly three fall in the usual cubic Euler box, phi1 in [0, 2 pi),
Phi in [0, pi / 2], phi2 in [0, pi / 2); they are related by the three-fold axis. Here the zone is the copy with
the largest Phi, which gives one representative per orientation.

Each angle is scaled linearly from the zone's bounding box (phi1 [0, 2 pi], Phi [acos(1 / sqrt 3), pi / 2],
phi2 [0, pi / 2]) to [-1, 1], then by sqrt(3) / 2 so that a uniform channel has standard deviation 0.5 (EDM's
sigma_data). Decoding clamps to the box and reads the angles back. Nothing projects onto the zone: its edges are
discontinuities of the representation.
"""
import math

import torch

from .so3 import qmul

LO = (0., math.acos(1 / math.sqrt(3)), 0.)
HI = (2 * math.pi, math.pi / 2, math.pi / 2)
GAIN = math.sqrt(3) / 2


def angles(q):
    w, x, y, z = q.unbind(-1)
    s, d = torch.atan2(z, w), torch.atan2(y, x)
    two = 2 * math.pi
    return torch.stack(((s + d) % two, 2 * torch.atan2((x * x + y * y).sqrt(), (w * w + z * z).sqrt()), (s - d) % two), -1)


def reduce(q, K, chunk=1 << 18):
    """(..., 4) orientations -> (..., 3) Bunge angles of the copy in the zone (of the three in the box, the one with
    the largest Phi). K: the 24 group quaternions."""
    shape = q.shape[:-1]
    flat = q.reshape(-1, 4)
    out = []
    for c in flat.split(chunk):
        a = angles(qmul(c[:, None], K.to(c)[None]))                       # (N, 24, 3)
        box = (a[..., 2] < math.pi / 2) & (a[..., 1] <= math.pi / 2 + 1e-6)
        score = torch.where(box, a[..., 1], torch.full_like(a[..., 1], -9.))
        out.append(a[torch.arange(len(c), device=c.device), score.argmax(1)])
    return torch.cat(out).reshape(*shape, 3)


def encode(q, K):
    """(..., 4) -> (..., 3) scaled channels."""
    a = reduce(q, K)
    lo, hi = a.new_tensor(LO), a.new_tensor(HI)
    return ((a - lo) / (hi - lo) * 2 - 1) * GAIN


def decode(e):
    """(..., 3) scaled channels -> (..., 4) orientations (clamped to the zone's box)."""
    lo, hi = e.new_tensor(LO), e.new_tensor(HI)
    p1, P, p2 = ((e / GAIN).clamp(-1, 1) + 1).div(2).mul(hi - lo).add(lo).unbind(-1)
    return torch.stack((torch.cos(P / 2) * torch.cos((p1 + p2) / 2), torch.sin(P / 2) * torch.cos((p1 - p2) / 2),
                        torch.sin(P / 2) * torch.sin((p1 - p2) / 2), torch.cos(P / 2) * torch.sin((p1 + p2) / 2)), -1)

"""Unit quaternions, the cubic rotation group O (432) and the K-invariant embedding of SO(3)/O.

A unit quaternion q = (w, x, y, z) is the rotation from the crystal frame to the sample frame. Crystal symmetry acts
on the right: q h, h in O, is the same orientation.

The embedding f (quat_to_gsh) is the nine-component degree-4 part of the cubic harmonic h_R(n) = sum_i (r_i . n)^4,
r_i the crystal axes in the sample frame. Its stabiliser is exactly O, so f is continuous and injective on SO(3)/O.
It is scaled so that each channel has unit RMS over uniform orientations (|f| = 3).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAD = 180 / math.pi
BRANDON = 15 / math.sqrt(3)                     # Brandon's criterion for Sigma 3, degrees
_R2 = 0.70710678118654752440

# the 24 rotations of 432, scalar first
_O = np.array([
    [1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0],
    [0.5, 0.5, -0.5, 0.5], [0.5, 0.5, 0.5, -0.5], [0.5, 0.5, -0.5, -0.5], [0.5, -0.5, -0.5, -0.5],
    [0.5, -0.5, 0.5, 0.5], [0.5, -0.5, 0.5, -0.5], [0.5, -0.5, -0.5, 0.5], [0.5, 0.5, 0.5, 0.5],
    [_R2, 0, 0, _R2], [_R2, 0, 0, -_R2], [0, _R2, _R2, 0], [0, -_R2, _R2, 0],
    [_R2, _R2, 0, 0], [_R2, -_R2, 0, 0], [_R2, 0, _R2, 0], [_R2, 0, -_R2, 0],
    [0, _R2, 0, _R2], [0, -_R2, 0, _R2], [0, 0, _R2, _R2], [0, 0, -_R2, _R2],
], float)


def qmul(a, b):
    """Hamilton product, scalar first."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qconj(q):
    return q * q.new_tensor((1., -1., -1., -1.))


def qexp(v):
    """Rotation vector (..., 3) -> unit quaternion (..., 4)."""
    th = v.norm(dim=-1, keepdim=True)
    small = th < 1e-4
    k = torch.where(small, 0.5 - th ** 2 / 48, torch.sin(th / 2) / th.where(~small, torch.ones_like(th)))
    return torch.cat([torch.cos(th / 2), v * k], -1)


def axes(q):
    """Sample-frame images of the crystal x, y, z axes, each (..., 3)."""
    w, x, y, z = q.unbind(-1)
    a = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    b = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    c = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    return a, b, c


def cubic_nearness(b):
    """max over the 24 rotations k of 432 of |<b, k>|, b (..., 4): the cosine of half the distance from b to O. The
    candidates are the largest |component|, the two largest over sqrt 2, and half the sum of all four."""
    a0, a1, a2, a3 = b.abs().unbind(-1)
    hi1, lo1 = torch.maximum(a0, a1), torch.minimum(a0, a1)
    hi2, lo2 = torch.maximum(a2, a3), torch.minimum(a2, a3)
    top = torch.maximum(hi1, hi2)
    second = torch.maximum(torch.minimum(hi1, hi2), torch.maximum(lo1, lo2))
    return torch.maximum(torch.maximum(top, (top + second) * _R2), (a0 + a1 + a2 + a3) * .5)


def angle_of(cos_half):
    """Rotation angle (radians) from the cosine of half the angle."""
    c = cos_half.clamp(0, 1)
    return 2 * torch.atan2((1 - c * c).clamp_min(0).sqrt(), c)


# ----------------------------------------------------------------------------------------------- the embedding
_DEG4 = [(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]          # 15 monomials of degree 4
_MULTI = torch.tensor([math.factorial(4) / (math.factorial(a) * math.factorial(b) * math.factorial(c))
                       for a, b, c in _DEG4], dtype=torch.float64)
_EXP = torch.tensor(_DEG4, dtype=torch.float64)


def _real_sh_l4(n):
    """The 9 real orthonormal l = 4 spherical harmonics at unit vectors n (..., 3)."""
    x, y, z = n.unbind(-1)
    c = [3 / 16 * math.sqrt(35 / math.pi), 3 / 8 * math.sqrt(70 / math.pi), 3 / 8 * math.sqrt(5 / math.pi),
         3 / 4 * math.sqrt(5 / (2 * math.pi)), 3 / 16 / math.sqrt(math.pi)]
    return torch.stack([
        c[0] * 4 * x * y * (x * x - y * y),
        c[1] * y * z * (3 * x * x - y * y),
        c[2] * 2 * x * y * (7 * z * z - 1),
        c[3] * y * z * (7 * z * z - 3),
        c[4] * (35 * z ** 4 - 30 * z * z + 3),
        c[3] * x * z * (7 * z * z - 3),
        c[2] * (x * x - y * y) * (7 * z * z - 1),
        c[1] * x * z * (x * x - 3 * y * y),
        c[0] * (x * x * (x * x - 3 * y * y) - y * y * (3 * x * x - y * y)),
    ], -1)


def _projection_matrix():
    """M (9, 15): l = 4 coefficients of the monomial n^alpha, by least squares on the sphere (exact: degree-4
    polynomials on S^2 span l = 0, 2, 4 only)."""
    g = torch.Generator().manual_seed(0)
    n = torch.randn(4000, 3, generator=g, dtype=torch.float64)
    n /= n.norm(dim=1, keepdim=True)
    x, y, z = n.unbind(-1)
    z2 = x * x + y * y + z * z
    basis = torch.cat([torch.ones_like(x)[:, None],
                       torch.stack([x * y, y * z, x * z, x * x - y * y, 3 * z * z - z2], -1),
                       _real_sh_l4(n)], 1)
    mono = (n[:, None, :] ** _EXP[None]).prod(-1)
    coef = torch.linalg.lstsq(basis, mono).solution
    return coef[6:]


_M = _projection_matrix()
_NORM = float((((torch.eye(3, dtype=torch.float64)[:, None, :] ** _EXP[None]).prod(-1) * _MULTI).sum(0)
               @ _M.T).norm())                                    # |f| before scaling, the same for every R


def quat_to_matrix(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def quat_to_gsh(q):
    """Unit quaternions (..., 4) -> the embedding f (..., 9), |f| = 3."""
    R = quat_to_matrix(q)
    cols = R.transpose(-1, -2)                                     # (..., 3 axes, 3 components)
    mono = (cols[..., None, :] ** _EXP.to(R)).prod(-1) * _MULTI.to(R)
    return (mono.sum(-2) @ _M.to(R).T) * (3.0 / _NORM)


def _features(q):
    """The 36 products of the degree-2 monomials of each crystal axis, summed over the three axes."""
    w, x, y, z = q.unbind(-1)
    cols = ((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
            (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
            (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)))
    acc = 0
    for a, b, c in cols:
        m = torch.stack((a * a, b * b, c * c, a * b, a * c, b * c), -1)
        acc = acc + (m[..., :, None] * m[..., None, :]).flatten(-2)
    return acc


class FastEmbed(nn.Module):
    """quat_to_gsh as one linear map of 36 quadratic features: the same values for much less work under autograd.
    The map is the minimum-norm least-squares fit against quat_to_gsh (the features are linearly dependent)."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        q = F.normalize(torch.randn(2000, 4, generator=g, dtype=torch.float64), dim=-1)
        A = torch.linalg.pinv(_features(q), rtol=1e-10) @ quat_to_gsh(q)          # (36, 9)
        self.register_buffer('A', A.float(), persistent=False)

    def forward(self, q):
        return _features(q) @ self.A


# ----------------------------------------------------------------------------------------------- the group
class Cubic:
    """The rotation group 432 on a device: its 24 quaternions (q64 float64, q float32), the embedding, nearest
    symmetric copies and disorientations."""

    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        e = F.normalize(torch.tensor(_O, dtype=torch.float64), dim=-1)
        e = torch.where(e[..., :1] < 0, -e, e)
        self.q64 = e.to(self.device)
        self.q = self.q64.float()

    def elements(self, dtype):
        return self.q64 if dtype == torch.float64 else self.q.to(dtype)

    def embed(self, q):
        """(..., 4) -> (..., 9), unit RMS per channel."""
        return quat_to_gsh(q).to(q.dtype)

    def nearest_copy(self, target, reference):
        """target h, h in O, nearest to reference; shapes (..., 4)."""
        K = self.elements(target.dtype)
        rel = qmul(qconj(reference), target)
        idx = (rel @ qconj(K).T).abs().argmax(-1)
        return qmul(target, K[idx])

    def disorientation(self, a, b):
        """Angle in degrees between orientations a and b (..., 4) on SO(3)/O."""
        K = self.elements(a.dtype)
        rel = qmul(qconj(a), b)
        d = (rel @ qconj(K).T).abs().max(-1).values.clamp_max(1.0)
        return 2 * torch.atan2((1 - d * d).clamp_min(0).sqrt(), d) * RAD


SIGMA3 = torch.tensor([math.cos(math.pi / 6)] + [math.sin(math.pi / 6) / math.sqrt(3)] * 3, dtype=torch.float64)


def sigma3_deviation(m, chunk=1 << 16):
    """Misorientations m (N, 4), crystal frame, float64 -> distance in degrees to the Sigma 3 double coset
    O s O (s: 60 deg about <111>; s^-1 is in the same coset), as min over k in O of the distance from s^-1 k^-1 m
    to O."""
    K = torch.tensor(_O, dtype=m.dtype, device=m.device)
    K = torch.where(K[..., :1] < 0, -K, K)
    s = SIGMA3.to(m)
    p = qmul(qconj(torch.stack((s, qconj(s))))[:, None], qconj(K)[None]).reshape(-1, 4)    # (48, 4)
    out = [angle_of(cubic_nearness(qmul(p[None], c[:, None])).max(-1).values) for c in m.split(chunk)]
    return torch.cat(out) * RAD if out else m.new_zeros(0)

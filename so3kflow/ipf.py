"""Inverse pole figure colours for cubic orientations: the key of Nolze and Hielscher (2016), "Orientations - perfectly
colored", on the m-3m triangle [001], [101], [111]. The colour is that of the crystal direction along one sample
axis, so a rotation about that axis leaves it unchanged.
"""
import math

import numpy as np

HUE_N = 256
LAMBDA_L, LAMBDA_S = .25, .25


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class _Triangle:
    """The triangle's inward normals and centre, and the hue tabulated against the azimuth about the centre."""

    def __init__(self):
        c = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1]], float)
        self.corners = _unit(c)
        n = []
        for i in range(3):
            m = _unit(np.cross(self.corners[i], self.corners[(i + 1) % 3]))
            n.append(-m if m @ self.corners[(i + 2) % 3] < 0 else m)
        self.normals = np.stack(n)
        self.center = _unit(self.corners.sum(0))
        ref = self.corners[0]
        self.e1 = _unit(ref - self.center * (ref @ self.center))
        self.e2 = np.cross(self.center, self.e1)
        if self.azimuth(self.corners[1]) > self.azimuth(self.corners[2]):
            self.e2 = -self.e2
        self.seg = np.array([0, self.azimuth(self.corners[1]), self.azimuth(self.corners[2]), 2 * math.pi])
        two_pi = 2 * math.pi
        self.hue = np.zeros((3, HUE_N + 1))
        for i in range(3):
            x = (np.arange(1, HUE_N + 1) - .5) / HUE_N
            rho = self.seg[i] + (self.seg[i + 1] - self.seg[i]) * x
            f = np.cos(rho)[:, None] * self.e1 + np.sin(rho)[:, None] * self.e2
            along = two_pi / 3 * (i + x)
            bump = .5 + sum(np.exp(-4 / 7 * (np.mod(along - c_ + math.pi, two_pi) - math.pi) ** 2)
                            for c_ in (0, two_pi / 3, -two_pi / 3))
            acc = np.concatenate([[0], np.cumsum(self.reach(f) * bump)])
            self.hue[i] = (i + acc / acc[-1]) / 3

    def azimuth(self, v):
        a = np.arctan2(v @ self.e2, v @ self.e1)
        return np.where(a < 0, a + 2 * math.pi, a)

    def reach(self, f):
        """Angle from the centre, along the great circle leaving it in tangent direction f (..., 3), at which it
        meets the border."""
        n = np.cross(self.center, f)
        bound = np.full(f.shape[:-1], math.pi)
        for nrm in self.normals:
            p = np.cross(n, nrm)
            ln = np.linalg.norm(p, axis=-1)
            ok = ln > 1e-12
            p = p * (np.where((p * f).sum(-1) < 0, -1.0, 1.0) / np.where(ok, ln, 1))[..., None]
            bound = np.where(ok, np.minimum(bound, np.arccos(np.clip(p @ self.center, -1, 1))), bound)
        return bound


_TRI = None


def _hsl(h, l):
    ch = 1 - np.abs(2 * l - 1)
    hp = 6 * (h - np.floor(h))
    x = ch * (1 - np.abs(np.mod(hp, 2) - 1))
    z = np.zeros_like(ch)
    k = np.clip(np.floor(hp).astype(int), 0, 5)
    c = np.stack([np.choose(k, [ch, x, z, z, x, ch]), np.choose(k, [x, ch, ch, x, z, z]),
                  np.choose(k, [z, z, x, ch, ch, x])], -1)
    return c + (l - ch / 2)[..., None]


def color(d):
    """Colour (..., 3) in [0, 1] of unit crystal directions d (..., 3)."""
    global _TRI
    _TRI = _TRI or _Triangle()
    s = _TRI
    a = np.abs(d)
    order = np.argsort(a, axis=-1, kind="stable")
    sa = np.take_along_axis(a, order, -1)
    v = np.stack([sa[..., 1], sa[..., 0], sa[..., 2]], -1)
    cos_a = np.clip(v @ s.center, -1, 1)
    ang = np.arccos(cos_a)
    some = ang > 1e-9
    f = v - cos_a[..., None] * s.center
    f = f / np.where(some, np.linalg.norm(f, axis=-1), 1)[..., None]
    r = np.where(some, np.clip(ang / s.reach(f), 0, 1), 0)
    az = s.azimuth(f)
    i = (az >= s.seg[1]).astype(int) + (az >= s.seg[2])
    x = np.clip((az - s.seg[i]) / (s.seg[i + 1] - s.seg[i]), 0, 1) * HUE_N
    m = np.minimum(np.floor(x).astype(int), HUE_N - 1)
    w = x - m
    hue = np.where(some, (1 - w) * s.hue[i, m] + w * s.hue[i, m + 1], 0)
    t = 1 - .5 * r
    sn = np.sin(.5 * math.pi * t)
    l = LAMBDA_L * t + (1 - LAMBDA_L) * sn * sn
    sat = (1 - 2 * LAMBDA_S * np.abs(l - .5))[..., None]
    return sat * _hsl(hue, l) + (1 - sat) * .5


def ipf_rgb(q, axis=2):
    """Quaternions (..., 4) -> colours (..., 3) in [0, 1] of the crystal direction along sample axis 0, 1 or 2."""
    q = _unit(np.asarray(q, float))
    w, x, y, z = np.moveaxis(q, -1, 0)
    rows = [np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)]
    return np.clip(color(_unit(rows[axis])), 0, 1)

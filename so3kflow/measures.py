"""Measures of orientation fields, from true disorientations on SO(3)/O (float64, CPU).

Grains are connected components of 4-neighbour pairs closer than 5 deg.

  grains          grains of at least 4 px per field
  kam             median kernel average misorientation (deg): per pixel, the mean disorientation to its 4-neighbours
                  in the same grain, pooled over pixels of those grains
  nbr             mean disorientation of all neighbour pairs (deg)
  brandon, rel2   over neighbour pairs above 15 deg: share within Brandon (8.66 deg) and within 2 deg of Sigma 3
  lam_per_field   lamellae per field: grains of at least 12 px whose second-moment width sqrt(12 lambda_min) is at
                  most 9 px and whose length sqrt(12 lambda_max) is at least 3 times that
  sigma3          share of lamellae whose mean orientation is within Brandon of Sigma 3 to its parent's (the grain
                  sharing the longest boundary with it)
  lam_within2     the same within 2 deg: exact twins
  dev_median      median deviation of lamellae from Sigma 3 (deg)
  same_grain      share of lamellae whose two largest neighbours have the same orientation (within 2 deg): a band
                  cut through one grain, as a twin lamella is, and not a sliver between two grains
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .so3 import BRANDON, Cubic, qconj, qmul, sigma3_deviation

G = Cubic('cpu')


def labels(join0, join1):
    """join0 (H-1, W), join1 (H, W-1) bool: neighbour pairs in the same grain -> grain labels (H, W)."""
    H, W = join1.shape[0], join0.shape[1]
    idx = np.arange(H * W).reshape(H, W)
    i = np.concatenate((idx[:-1][join0], idx[:, :-1][join1]))
    j = np.concatenate((idx[1:][join0], idx[:, 1:][join1]))
    g = coo_matrix((np.ones(len(i)), (i, j)), shape=(H * W, H * W))
    return connected_components(g, directed=False)[1].reshape(H, W)


def grain_mean(q):
    """Mean orientation of pixels q (P, 4) of one grain: each aligned to the first pixel modulo O and in sign."""
    a = G.nearest_copy(q, q[:1].expand_as(q))
    a = a * torch.sign((a * a[:1]).sum(-1, keepdim=True))
    return F.normalize(a.mean(0), dim=-1)


def kam_pixels(lab, a0, a1, min_size=4):
    """Per-pixel KAM of the pixels in grains of at least min_size px; and the number of such grains."""
    _, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    inv = inv.reshape(lab.shape)
    big = cnt >= min_size
    same0, same1 = inv[:-1] == inv[1:], inv[:, :-1] == inv[:, 1:]
    s, n = np.zeros(lab.shape), np.zeros(lab.shape)
    s[:-1] += a0 * same0
    n[:-1] += same0
    s[1:] += a0 * same0
    n[1:] += same0
    s[:, :-1] += a1 * same1
    n[:, :-1] += same1
    s[:, 1:] += a1 * same1
    n[:, 1:] += same1
    keep = big[inv] & (n > 0)
    return (s / np.maximum(n, 1))[keep], int(big.sum())


def lamellae(q, lab):
    """Lamellae of one field q (H, W, 4) float64 with grain labels lab -> list of (label, parent label, deviation
    from Sigma 3 in deg, label of the second neighbour or None)."""
    out = []
    for k in np.unique(lab):
        rr, cc = np.nonzero(lab == k)
        if len(rr) < 12:
            continue
        ev = np.linalg.eigvalsh(np.cov(np.stack((rr, cc)).astype(float)))
        width, length = math.sqrt(12 * max(ev[0], 0)), math.sqrt(12 * max(ev[1], 0))
        if not (width <= 9 and length >= 3 * max(width, 1.)):
            continue
        mask = lab == k
        nb = np.concatenate((lab[1:][mask[:-1]], lab[:-1][mask[1:]], lab[:, 1:][mask[:, :-1]], lab[:, :-1][mask[:, 1:]]))
        nb = nb[nb != k]
        if len(nb) == 0:
            continue
        cnt = np.bincount(nb)
        par = cnt.argmax()
        ql = grain_mean(q[torch.from_numpy(mask)])
        qp = grain_mean(q[torch.from_numpy(lab == par)])
        dev = float(sigma3_deviation(qmul(qconj(qp), ql)[None])[0])
        order = np.argsort(cnt)[::-1]
        second = int(order[1]) if len(order) >= 2 and cnt[order[1]] >= 3 else None
        out.append((int(k), int(order[0]), dev, second))
    return out


def analyse(x):
    """x (n, H, W, 4) -> per-field rows: grains, KAM values, neighbour angles, Sigma 3 deviations of high-angle pairs,
    and the lamellae (deviation, two-sided disorientation or None)."""
    q = F.normalize(x.double().cpu(), dim=-1)
    rows = []
    for f in range(len(q)):
        a0 = G.disorientation(q[f, :-1], q[f, 1:]).numpy()             # vertical pairs (H-1, W)
        a1 = G.disorientation(q[f, :, :-1], q[f, :, 1:]).numpy()       # horizontal pairs (H, W-1)
        lab = labels(a0 < 5, a1 < 5)
        kam, grains = kam_pixels(lab, a0, a1)
        a = torch.cat((q[f, :, :-1].reshape(-1, 4), q[f, :-1].reshape(-1, 4)))
        b = torch.cat((q[f, :, 1:].reshape(-1, 4), q[f, 1:].reshape(-1, 4)))
        ang = np.concatenate((a1.ravel(), a0.ravel()))
        high = torch.from_numpy(ang > 15)
        pair_dev = sigma3_deviation(qmul(qconj(a[high]), b[high])).numpy()
        lam = []
        for k, first, dev, second in lamellae(q[f], lab):
            side = None
            if second is not None:
                ga = grain_mean(q[f][torch.from_numpy(lab == first)])
                gb = grain_mean(q[f][torch.from_numpy(lab == second)])
                side = float(G.disorientation(ga[None], gb[None])[0])
            lam.append((dev, side))
        rows.append(dict(grains=grains, kam=kam, nbr=ang, pair_dev=pair_dev, lamellae=lam))
    return rows


def summarise(rows):
    """Per-field rows (analyse) -> the measures of the set."""
    dev = np.array([d for r in rows for d, _ in r['lamellae']])
    side = np.array([s for r in rows for _, s in r['lamellae'] if s is not None])
    pd = np.concatenate([r['pair_dev'] for r in rows])
    kam = np.concatenate([r['kam'] for r in rows if len(r['kam'])]) if any(len(r['kam']) for r in rows) else np.zeros(1)
    return dict(grains=float(np.mean([r['grains'] for r in rows])), kam=float(np.median(kam)),
                nbr=float(np.concatenate([r['nbr'] for r in rows]).mean()),
                brandon=float((pd < BRANDON).mean()) if len(pd) else 0., rel2=float((pd < 2).mean()) if len(pd) else 0.,
                lam_per_field=len(dev) / len(rows), sigma3=float((dev < BRANDON).mean()) if len(dev) else 0.,
                lam_within2=float((dev < 2).mean()) if len(dev) else 0.,
                dev_median=float(np.median(dev)) if len(dev) else float('nan'),
                same_grain=float((side < 2).mean()) if len(side) else 0.)


def measures(x):
    """Fields (n, H, W, 4) -> dict of the measures above."""
    return summarise(analyse(x))

"""The three-coefficient ROGSH state of Buzzy et al. (2024, 2025) as a diffusion state, with their inversion and
their cleaning.

Encode: Bunge angles (q = Rz(phi1) Rx(Phi) Rz(phi2), symmetry on the right, as in euler.py) -> the three cubic ROGSH
values, Buzzy et al. (2024) Appendix B, Eqs. 13-15 as printed. Each channel is scaled to unit RMS over uniform
orientations and then by SCALE (0.5, EDM's sigma_data).

Decode, their inversion: each pixel becomes the table orientation whose ROGSH values are nearest (KD-tree). The table
is the one distributed with the PolyMicros code (GSHTrees/rogsh_432.npy and euler_432.npy, 65,097 orientations at
2 deg); put both files in the tables/ folder (or set ROGSH_TABLES).

Clean (optional), their post-processing before the inversion (rogsh_clean.py): HDBSCAN on the pixels' ROGSH
values, a 5 x 5 mode filter, then the nearest orientation of an orix table at 1.5 deg
(scripts/make_rogsh_table.py builds it). Needs scikit-learn and, for the table, orix.
"""
import math
import os
from pathlib import Path

import numpy as np
import torch

from . import euler

SCALE = .5
TABLES = Path(os.environ.get('ROGSH_TABLES', Path(__file__).resolve().parents[1] / 'tables'))


def values(e):
    """Bunge angles (..., 3) in radians -> raw ROGSH values (..., 3), Eqs. 13, 14, 15."""
    p1, P, p2 = e.unbind(-1)
    c, s = torch.cos(P), torch.sin(P)
    t13 = math.sqrt(30) / 192 * ((14 * (c - 1) ** 2 * torch.cos(4 * p1) + (c + 1) ** 2 * torch.cos(4 * p1 + 4 * p2))
                                 * (c + 1) ** 2 + (c - 1) ** 4 * torch.cos(4 * p1 - 4 * p2))
    t14 = math.sqrt(21) / 48 * (5 * s ** 4 * torch.cos(4 * p2) + 35 * c ** 4 - 30 * c ** 2 + 3)
    t15 = math.sqrt(166305594) / 40304640 * (
        1025 * (c - 1) ** 6 * (c + 1) ** 6 * torch.cos(12 * p2)
        + 66 * (c - 1) ** 4 * (c + 1) ** 4 * (161 * s ** 4 - 280 * s ** 2 + 120) * torch.cos(8 * p2)
        + 99 * (c - 1) ** 2 * (c + 1) ** 2 * (7429 * c ** 8 - 9044 * c ** 6 + 3230 * c ** 4 - 340 * c ** 2 + 5) * torch.cos(4 * p2)
        + 1352078 * c ** 12 - 3879876 * c ** 10 + 4157010 * c ** 8 - 2042040 * c ** 6 + 450450 * c ** 4 - 36036 * c ** 2 + 462)
    return torch.stack([t13, t14, t15], -1)


def to_q(e):
    """Bunge angles (..., 3) -> quaternions (..., 4)."""
    p1, P, p2 = e.unbind(-1)
    return torch.stack((torch.cos(P / 2) * torch.cos((p1 + p2) / 2), torch.sin(P / 2) * torch.cos((p1 - p2) / 2),
                        torch.sin(P / 2) * torch.sin((p1 - p2) / 2), torch.cos(P / 2) * torch.sin((p1 + p2) / 2)), -1)


def _rms():
    q = torch.randn(200000, 4, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    return values(euler.angles(q / q.norm(dim=-1, keepdim=True))).pow(2).mean(0).sqrt()


RMS = _rms()                    # per channel over uniform orientations (fixed seed): a constant of the state


def encode(q):
    """(..., 4) -> (..., 3) scaled channels."""
    v = values(euler.angles(q.double()))
    return (v / RMS.to(v.device) * SCALE).to(q.dtype)


def raw(d):
    """Scaled channels (..., 3) -> raw ROGSH values (numpy float64)."""
    return (d.double().cpu() / SCALE * RMS).numpy()


_TREES = {}


def table(res=2.):
    """res 2: the PolyMicros table (their inversion); 1.5: the orix table of their cleaning pipeline."""
    if res not in _TREES:
        from scipy.spatial import cKDTree
        if res == 2.:
            files = TABLES / 'rogsh_432.npy', TABLES / 'euler_432.npy'
            if not all(f.exists() for f in files):
                raise FileNotFoundError(f'{files[0].name} and {files[1].name} (PolyMicros, GSHTrees/) are needed '
                                        f'in {TABLES} for the ROGSH inversion')
            r, e = (np.load(f, allow_pickle=False) for f in files)
        else:
            f = TABLES / 'orix_O_cubochoric_1p5.npz'
            if not f.exists():
                raise FileNotFoundError(f'{f} missing: run scripts/make_rogsh_table.py')
            z = np.load(f, allow_pickle=False)
            r, e = z['rogsh'], z['euler']
        _TREES[res] = (cKDTree(r), r, e)
    return _TREES[res]


def invert(v, res=2.):
    """Raw ROGSH values (..., 3) -> (..., 4) quaternions of the nearest table entries."""
    tree, _, e = table(res)
    _, i = tree.query(v.reshape(-1, 3), workers=2)
    return to_q(torch.from_numpy(e[i])).reshape(*v.shape[:-1], 4)


def decode(d, clean=False):
    """Scaled channels (B, H, W, 3) -> (B, H, W, 4) orientations. Plain: their KD-tree inversion on the 2 deg
    table. clean: their pipeline, field by field: HDBSCAN cleaning, mode filter, projection on the 1.5 deg table."""
    v = raw(d)
    if clean:
        return invert(cleaned(v), 1.5).float()
    return invert(v).float()


def cleaned(v):
    """Raw ROGSH fields (B, H, W, 3) -> the same after their cleaning. With ROGSH_CLEAN_PYTHON set, rogsh_clean.py
    runs in that interpreter (scikit-learn's HDBSCAN can fail under the newest numpy)."""
    py = os.environ.get('ROGSH_CLEAN_PYTHON')
    if not py:
        import warnings
        from .rogsh_clean import clean
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            return np.stack([clean(f) for f in v])
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / 'in.npy', Path(t) / 'out.npy'
        np.save(src, np.ascontiguousarray(v, dtype=np.float64))
        subprocess.run([py, str(Path(__file__).with_name('rogsh_clean.py')), str(src), str(dst)], check=True)
        return np.load(dst, allow_pickle=False)


if __name__ == '__main__':                     # checks: symmetry invariance; the table against the formula
    from .so3 import Cubic, qmul
    G = Cubic()
    q = torch.randn(20000, 4, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    q = q / q.norm(dim=-1, keepdim=True)
    v = values(euler.angles(q))
    worst = max(float((values(euler.angles(qmul(q, s.expand(len(q), 4)))) - v).abs().max()) for s in G.q64)
    _, r, e = table()
    print(dict(symmetry_max_diff=worst, table_vs_formula=float(np.abs(values(torch.from_numpy(e)).numpy() - r).max())))

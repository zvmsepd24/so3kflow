"""Field-level bootstrap of the lamella measures of an evaluation (CPU only).

Lamellae in one field are not independent, so fields are resampled, not lamellae. The intervals cover the sampling
of fields only, not the training seed.

    python scripts/bootstrap.py runs/eval.samples.pt --base runs/mixture

Writes bootstrap.json next to the samples: per set the share within 2 deg and within Brandon of Sigma 3 with 95 %
intervals, lamellae per field, the per-lamella deviations from Sigma 3, and the differences between the base run
and every other run with the same sampler.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so3kflow.measures import analyse                    # noqa: E402
from so3kflow.so3 import BRANDON                         # noqa: E402

B = 4000


def per_field(x):
    rows = analyse(x)
    lam = np.array([len(r['lamellae']) for r in rows], float)
    w2 = np.array([sum(d < 2 for d, _ in r['lamellae']) for r in rows], float)
    wb = np.array([sum(d < BRANDON for d, _ in r['lamellae']) for r in rows], float)
    return lam, w2, wb, [round(d, 4) for r in rows for d, _ in r['lamellae']]


def boot(lam, w2, wb, rng):
    i = rng.integers(0, len(lam), (B, len(lam)))
    L = lam[i].sum(1)
    return w2[i].sum(1) / L, wb[i].sum(1) / L, L / len(lam)


def ci(a):
    return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('samples', type=Path)
    p.add_argument('--base', default='', help='run whose sets every other run is compared with')
    a = p.parse_args()
    torch.set_num_threads(2)
    s = torch.load(a.samples, map_location='cpu', weights_only=False)
    keys = ['reference'] + [k for k in s if k not in ('reference', 'seen')]
    rng = np.random.default_rng(0)
    res, draws = {}, {}
    for k in keys:
        lam, w2, wb, dev = per_field(s[k])
        a2, ab, lp = boot(lam, w2, wb, rng)
        draws[k] = a2
        res[k] = dict(fields=len(lam), lamellae=int(lam.sum()), within2=round(float(w2.sum() / lam.sum()), 4),
                      within2_ci=ci(a2), brandon=round(float(wb.sum() / lam.sum()), 4), brandon_ci=ci(ab),
                      lam_per_field=round(float(lam.mean()), 3), lam_per_field_ci=ci(lp), dev=dev)
        print(k, {m: v for m, v in res[k].items() if m != 'dev'}, flush=True)
    diffs = {}
    for k in keys:
        run, _, preset = k.rpartition(':')
        if not a.base or run != a.base:
            continue
        for other in keys:
            orun, _, opreset = other.rpartition(':')
            if orun and orun != a.base and opreset.removesuffix('_clean') == preset:
                d = draws[k] - draws[other]
                diffs[f'{k} - {other}'] = dict(within2=round(res[k]['within2'] - res[other]['within2'], 4), ci=ci(d),
                                               share_above_0=round(float((d > 0).mean()), 4))
                print(f'{k} - {other}', diffs[f'{k} - {other}'], flush=True)
    out = a.samples.with_name('bootstrap.json')
    out.write_text(json.dumps(dict(B=B, note='fields resampled', sets=res, differences=diffs), indent=1))
    print('wrote', out)


if __name__ == '__main__':
    main()

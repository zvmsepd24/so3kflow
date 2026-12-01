"""Build the 1.5 deg orientation table of the ROGSH cleaning pipeline (tables/orix_O_cubochoric_1p5.npz): orix's
cubochoric sample of the cubic fundamental zone at 1.5 deg (243,129 orientations, orix 0.15), as Bunge angles, with
their ROGSH values. Also checks that the 2 deg table of the plain inversion is in place.

    python scripts/make_rogsh_table.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so3kflow import rogsh                               # noqa: E402


def main():
    from orix.quaternion import symmetry
    from orix.sampling import get_sample_fundamental
    e = get_sample_fundamental(point_group=symmetry.O, resolution=1.5, method='cubochoric').to_euler()
    r = rogsh.values(torch.from_numpy(e)).numpy()
    rogsh.TABLES.mkdir(parents=True, exist_ok=True)
    np.savez(rogsh.TABLES / 'orix_O_cubochoric_1p5.npz', euler=e, rogsh=r)
    print(f'{len(e):,} orientations -> {rogsh.TABLES / "orix_O_cubochoric_1p5.npz"}')
    missing = [f for f in ('rogsh_432.npy', 'euler_432.npy') if not (rogsh.TABLES / f).exists()]
    if missing:
        print(f'still needed for the plain inversion: {", ".join(missing)} (PolyMicros code, GSHTrees/) in {rogsh.TABLES}')


if __name__ == '__main__':
    main()

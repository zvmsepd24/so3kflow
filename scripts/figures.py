"""Figures and the results table from saved results only (no training; roundtrip runs the ROGSH inversion).

    python scripts/figures.py --eval runs/eval.json --runs runs/mixture:mixture runs/rogsh:ROGSH runs/euler:Euler

what (default: all): table, curves, samples, roundtrip. Inputs missing for a part are reported and that part is
skipped. Outputs in --out (default figures/):
  table.csv          the evaluation's measures per run and preset, with half the 95 % interval of the share
                     within 2 deg (scripts/bootstrap.py) where it exists
  curves.pdf/.png    milestone measures (log.json, 64 fields each) against training fields
  samples.pdf/.png   held-out fields and generated fields, IPF colours along sample z (--axis)
  roundtrip.json     held-out fields encoded and decoded per state, with no model: what each state can carry
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so3kflow.ipf import ipf_rgb                         # noqa: E402

COLORS = ('tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple')
MEASURES = (('lam_within2', 'within 2 deg of Sigma 3'), ('sigma3', 'within Brandon of Sigma 3'),
            ('same_grain', 'same grain'), ('lam_per_field', 'lamellae per field'), ('grains', 'grains per field'),
            ('kam', 'KAM (deg)'))
PRESET = {'heun': 'Heun', 'churn': 'churn', 'guide': 'guided', 'both': 'guided + churn', 'heun_clean': 'Heun, cleaned',
          'churn_clean': 'churn, cleaned'}

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'savefig.bbox': 'tight'})


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{ext}', dpi=200)
    plt.close(fig)
    print(f'{name}: {out / name}.pdf')


def table(a, runs):
    if not a.eval.exists():
        return print(f'table: skipped ({a.eval} missing)')
    res = json.loads(a.eval.read_text())
    bs = a.eval.with_name('bootstrap.json')
    bs = json.loads(bs.read_text())['sets'] if bs.exists() else {}
    names = dict(runs)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / 'table.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'fields seen (M)', 'sampler'] + [label for _, label in MEASURES] + ['within 2 deg, +/-'])
        ref = res['reference']
        half = (lambda k: round((bs[k]['within2_ci'][1] - bs[k]['within2_ci'][0]) / 2, 4) if k in bs else '')
        w.writerow(['held-out data', '', ''] + [ref[k] for k, _ in MEASURES] + [half('reference')])
        for row in res['rows']:
            w.writerow([names.get(row['run'], row['run']), round(row['seen'] / 1e6, 2), PRESET.get(row['preset'], row['preset'])]
                       + [row[k] for k, _ in MEASURES] + [half(f'{row["run"]}:{row["preset"]}')])
    print(f'table: {a.out / "table.csv"}')


def curves(a, runs):
    logs = [(name, c, json.loads((Path(r) / 'log.json').read_text())) for (r, name), c in zip(runs, COLORS)
            if (Path(r) / 'log.json').exists()]
    if not logs:
        return print('curves: skipped (no log.json)')
    ref = json.loads(a.eval.read_text())['reference'] if a.eval.exists() else None
    keys = (('lam_within2', 'lamellae within 2° of Σ3'), ('sigma3', 'lamellae within Brandon of Σ3'),
            ('same_grain', 'same grain on both sides'), ('grains', 'grains per field'))
    fig, ax = plt.subplots(1, len(keys), figsize=(7.2, 1.9))
    for x, (k, label) in zip(ax, keys):
        for name, c, log in logs:
            x.plot([r['seen'] / 1e6 for r in log if k in r], [r[k] for r in log if k in r], '-o', ms=2.5, lw=1,
                   color=c, label=name)
        if ref is not None:
            x.axhline(ref[k], color='dimgray', ls='--', lw=.8, label='held-out data')
        x.set_xlabel('training fields (M)')
        x.set_title(label, fontsize=8)
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, a.out, 'curves')


def samples(a, runs, n=6):
    path = a.eval.with_suffix('.samples.pt')
    if not path.exists():
        return print(f'samples: skipped ({path} missing)')
    s = torch.load(path, map_location='cpu', weights_only=False)
    rows = [('held-out data', s['reference'])]
    for r, name in runs:
        for p in a.presets:
            if f'{r}:{p}' in s:
                rows.append((f'{name}, {PRESET.get(p, p)}', s[f'{r}:{p}']))
    fig, ax = plt.subplots(len(rows), n, figsize=(n * 1.1, len(rows) * 1.15), squeeze=False)
    for i, (label, x) in enumerate(rows):
        im = ipf_rgb(x[:n].double().numpy(), axis=a.axis)
        for j in range(n):
            ax[i, j].imshow(im[j], interpolation='nearest')
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            for sp in ax[i, j].spines.values():
                sp.set_visible(True)
                sp.set_color('silver')
        ax[i, 0].set_ylabel(label, fontsize=7)
    fig.tight_layout(pad=.3)
    save(fig, a.out, 'samples')


def roundtrip(a, runs, n=64):
    from so3kflow import euler, rogsh
    from so3kflow.measures import measures
    from so3kflow.so3 import Cubic
    from so3kflow.synth import held_out
    q = held_out(n, 'cpu')
    out = {'data': measures(q), 'Euler': measures(euler.decode(euler.encode(q, Cubic().q)))}
    try:
        r = rogsh.encode(q)
        out['ROGSH'] = measures(rogsh.decode(r))
        out['ROGSH, cleaned'] = measures(rogsh.decode(r, clean=True))
    except (FileNotFoundError, ImportError) as err:
        print(f'roundtrip: ROGSH skipped ({err})')
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'roundtrip.json').write_text(json.dumps({k: {m: round(float(v), 4) for m, v in d.items()} for k, d in out.items()}, indent=1))
    print(f'roundtrip: {a.out / "roundtrip.json"}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', nargs='*', default=['table', 'curves', 'samples', 'roundtrip'])
    p.add_argument('--eval', type=Path, default=Path('runs/eval.json'))
    p.add_argument('--runs', nargs='+', default=['runs/mixture:mixture', 'runs/rogsh:ROGSH', 'runs/euler:Euler'],
                   help='RUN:label, in plotting order')
    p.add_argument('--presets', nargs='+', default=['heun', 'churn', 'churn_clean'], help='samplers in the samples figure')
    p.add_argument('--axis', type=int, default=2, help='IPF sample axis of the samples figure (0 x, 1 y, 2 z)')
    p.add_argument('--out', type=Path, default=Path('figures'))
    a = p.parse_args()
    torch.set_num_threads(2)
    runs = [tuple(s.rsplit(':', 1)) for s in a.runs]
    for w in a.what:
        globals()[w](a, runs)


if __name__ == '__main__':
    main()

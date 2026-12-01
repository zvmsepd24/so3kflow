"""Sample trained models with named sampler presets and measure the fields against held-out data.

Presets (40 Heun steps each, the same starting noise for every model and preset):
  heun         deterministic Heun
  churn        EDM churn 40 for sigma in [0.05, 10]
  guide        autoguidance, weight 2 for sigma >= 0.28 (needs --guide: a small, short-trained mixture model)
  both         guide + churn
  heun_clean, churn_clean   ROGSH models: as heun and churn, with Buzzy et al.'s cleaning before the inversion

    python -m so3kflow.evaluate runs/eval.json runs/mixture:heun,churn,both runs/euler:heun,churn \\
        runs/rogsh:heun,churn,heun_clean,churn_clean --guide runs/guide

Writes OUT.json (measures per run and preset, and of the held-out fields) and OUT.samples.pt (every field).
"""
import argparse
import json
from pathlib import Path

import torch

from . import edm
from .measures import measures
from .synth import held_out

CHURN = dict(churn=40, tmin=.05, tmax=10.)
GUIDE = dict(wg=2., lo=.28)
PRESETS = dict(heun={}, churn=CHURN, guide=GUIDE, both=dict(GUIDE, **CHURN), heun_clean={}, churn_clean=CHURN)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('specs', nargs='+', help='RUN:preset,preset,...')
    p.add_argument('--guide', default='', help='run directory of the guide model (presets guide and both)')
    p.add_argument('--n', type=int, default=256, help='fields per run and preset (a multiple of 32)')
    a = p.parse_args()
    torch.set_num_threads(2)
    edm.cap_memory('cuda')
    ref = held_out(256, 'cuda').cpu()
    res = dict(n=a.n, reference={k: round(float(v), 4) for k, v in measures(ref).items()}, rows=[])
    print('held-out data', json.dumps(res['reference']), flush=True)
    guide = edm.load(a.guide)[0] if a.guide else None
    saved, seen = {}, {}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for spec in a.specs:
        run, presets = spec.split(':')
        model, ck = edm.load(run)
        seen[run] = ck['seen']
        for name in presets.split(','):
            kw = PRESETS[name]
            if 'wg' in kw and guide is None:
                raise SystemExit(f'preset {name} needs --guide')
            model.clean = name.endswith('_clean')
            sgen = torch.Generator(device='cuda').manual_seed(777)
            x = torch.cat([edm.sample(model, 32, sgen, guide=guide, **kw).cpu() for _ in range(a.n // 32)])
            m = {k: round(float(v), 4) for k, v in measures(x).items()}
            res['rows'].append(dict(run=run, seen=ck['seen'], preset=name, **m))
            print(f'{run} ({ck["seen"] / 1e6:.1f} M fields) {name}', json.dumps(m), flush=True)
            saved[f'{run}:{name}'] = x
            torch.save(dict(reference=ref, seen=seen, **saved), out.with_suffix('.samples.pt'))
            out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

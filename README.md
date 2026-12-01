# so3kflow

Diffusion models for 2-D orientation fields of cubic crystals (EBSD-like maps), compared on synthetic polycrystals
with exact Σ3 twin lamellae. All three models use the same U-Net, the same EDM recipe and the same stream of fresh
synthetic fields (7.0 M each, every field used once). Only the diffusion state differs:

| state | `--head` / `--rep` | read-out |
|---|---|---|
| nine degree-4 cubic harmonics, mixture head (k orientations per pixel) | `mix` / `harm` | the winning component's orientation |
| Bunge angles in the cubic fundamental zone (Fernandez-Zelaia et al. 2024) | `plain` / `euler` | angles read back |
| three ROGSH coefficients (Buzzy et al. 2024, 2025) | `plain` / `rogsh` | their KD-tree inversion, optionally after their cleaning |

## Setup

```
pip install -r requirements.txt
```

Training and sampling need a CUDA GPU. The ROGSH baseline needs two more things:

- The 2° table of the plain inversion, `rogsh_432.npy` and `euler_432.npy`, ships with the PolyMicros code
  (folder `GSHTrees/`). Copy both files into `tables/`.
- `python scripts/make_rogsh_table.py` builds the 1.5° table that the cleaning projects onto (needs orix).

Their cleaning uses scikit-learn's HDBSCAN, which can fail under the newest numpy. If it does, set
`ROGSH_CLEAN_PYTHON` to an interpreter that has numpy < 2.4, scipy and scikit-learn. `so3kflow/rogsh_clean.py`
then runs there on its own.

## Run

`bash scripts/run_all.sh` runs everything in order:

1. Train the three models and a small guide model (used for autoguidance).
2. Evaluate 256 fields per model and sampler against held-out fields.
3. Bootstrap the lamella measures over fields.
4. Make the figures.

Single steps:

```
python -m so3kflow.edm train --out runs/mixture --head mix --rep harm --k 4
python -m so3kflow.edm train --out runs/euler --head plain --rep euler
python -m so3kflow.evaluate runs/eval.json runs/mixture:heun,churn runs/euler:heun,churn
python scripts/figures.py --eval runs/eval.json --runs runs/mixture:mixture runs/euler:Euler
```

Training writes `log.json` (measures of 64 sampled fields at milestones), `samples_*.pt`, `model.pt` (EMA weights)
and `ckpt.pt` (resume with `--resume`) to its run directory.

## Code

| file | contents |
|---|---|
| `so3kflow/so3.py` | quaternions, the cubic group, the harmonic embedding, disorientation, deviation from Σ3 |
| `so3kflow/synth.py` | synthetic twinned polycrystals |
| `so3kflow/unet.py` | the denoiser network |
| `so3kflow/edm.py` | the model with its plain and mixture heads, the sampler, training |
| `so3kflow/euler.py`, `rogsh.py`, `rogsh_clean.py` | the two coordinate states, with ROGSH inversion and cleaning |
| `so3kflow/measures.py` | grains, KAM, lamellae and their Σ3 relation to the parent grain |
| `so3kflow/evaluate.py` | sampler presets and evaluation |
| `so3kflow/ipf.py` | IPF colours (Nolze and Hielscher 2016) |
| `scripts/` | the full run, ROGSH table, bootstrap, figures |

#!/usr/bin/env bash
# The whole comparison, in order: three models on the same synthetic fields (7.0 M each, seed 0), the guide model
# for autoguidance, the evaluation, the bootstrap, and the figures. One GPU; run from the repository root.
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/make_rogsh_table.py

python -m so3kflow.edm train --out runs/mixture --head mix --rep harm --k 4
python -m so3kflow.edm train --out runs/euler --head plain --rep euler
python -m so3kflow.edm train --out runs/rogsh --head plain --rep rogsh
python -m so3kflow.edm train --out runs/guide --head mix --rep harm --width 48 --depth 1 --images 1e6

python -m so3kflow.evaluate runs/eval.json runs/mixture:heun,churn,both runs/euler:heun,churn \
    runs/rogsh:heun,churn,heun_clean,churn_clean --guide runs/guide
python scripts/bootstrap.py runs/eval.samples.pt --base runs/mixture
python scripts/figures.py --eval runs/eval.json --runs runs/mixture:mixture runs/rogsh:ROGSH runs/euler:Euler

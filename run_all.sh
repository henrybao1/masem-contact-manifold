#!/usr/bin/env bash
# Compute the per-tool cache from DATA_ROOT, then draw the four figures.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
DATA_ROOT=${1:?usage: run_all.sh DATA_ROOT}
PY=${PYTHON:-python3}
"$PY" -m common.compute --data-root "$DATA_ROOT"
for i in 1 2 3 4; do
	"$PY" -m "image$i.make_image$i"
done

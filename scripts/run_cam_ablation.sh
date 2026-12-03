#!/usr/bin/env bash
# Separate code copy, original data root read only; validation maps, no training.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
CAM_ROOT=$(realpath "${1:-$HOME/TESIS-2}")
if [[ $# -gt 0 ]]; then shift; fi
CAM_PYTHON=${CAM_PYTHON:-$CAM_ROOT/.venv-ia/bin/python}
"$CAM_PYTHON" -m unittest tests.test_pipeline tests.test_cam_ablation -v
exec "$CAM_PYTHON" -u -m src.pipeline.cam_ablation --root "$CAM_ROOT" "$@"

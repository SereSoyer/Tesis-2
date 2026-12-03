#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
DIAG_ROOT=$(realpath "${1:-$HOME/TESIS-2}")
if [[ $# -gt 0 ]]; then shift; fi
DIAG_SOURCE=$(realpath "${1:-$HOME/TESIS-2-cam-ablation/results/ablations/l4s_roy_14_v1_cam_methods_seed42}")
if [[ $# -gt 0 ]]; then shift; fi
DIAG_PYTHON=${DIAG_PYTHON:-$DIAG_ROOT/.venv-ia/bin/python}
"$DIAG_PYTHON" -m unittest tests.test_cam_diagnostics -v
exec "$DIAG_PYTHON" -u -m src.pipeline.cam_diagnostics --root "$DIAG_ROOT" --source-run "$DIAG_SOURCE" "$@"

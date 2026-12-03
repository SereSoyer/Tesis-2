#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
STD_ROOT=${STD_ROOT:-$HOME/TESIS-2}
STD_SOURCE_RUN=${STD_SOURCE_RUN:-$HOME/TESIS-2-cam-ablation/results/ablations/l4s_roy_14_v1_cam_methods_seed42}
STD_PYTHON=${STD_PYTHON:-$STD_ROOT/.venv-ia/bin/python}
"$STD_PYTHON" -m unittest tests.test_standardize_balance -v
exec "$STD_PYTHON" -u -m src.pipeline.standardize_balance \
  --root "$STD_ROOT" --source-run "$STD_SOURCE_RUN" "$@"

#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
TEST_ROOT=${TEST_ROOT:-$HOME/TESIS-2}
TEST_VARIANT_RUN=${TEST_VARIANT_RUN:-$HOME/TESIS-2-std-balance/results/ablations/l4s_roy_14_v1_standardize_class_balance_seed42}
TEST_PYTHON=${TEST_PYTHON:-$TEST_ROOT/.venv-ia/bin/python}
"$TEST_PYTHON" -m unittest tests.test_final_test -v
exec "$TEST_PYTHON" -u -m src.pipeline.final_test \
  --root "$TEST_ROOT" --variant-run "$TEST_VARIANT_RUN" "$@"

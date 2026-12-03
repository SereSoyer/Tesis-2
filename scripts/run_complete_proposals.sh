#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PROPOSAL_ROOT=${PROPOSAL_ROOT:-$HOME/TESIS-2}
PROPOSAL_LABEL_RUN=${PROPOSAL_LABEL_RUN:-$HOME/TESIS-2-train-labels/results/joint/l4s_roy_14_v1_50ep_seed42_train_image_labels}
PROPOSAL_CAM_RUN=${PROPOSAL_CAM_RUN:-$HOME/TESIS-2-cam-ablation/results/ablations/l4s_roy_14_v1_cam_methods_seed42}
PROPOSAL_VARIANT_RUN=${PROPOSAL_VARIANT_RUN:-$HOME/TESIS-2-std-balance/results/ablations/l4s_roy_14_v1_standardize_class_balance_seed42}
PROPOSAL_PREVIOUS_TEST=${PROPOSAL_PREVIOUS_TEST:-$HOME/TESIS-2-test-final/results/final_evaluations/l4s_roy_14_v1_standardize_class_balance_seed42_test_v1}
PROPOSAL_PYTHON=${PROPOSAL_PYTHON:-$PROPOSAL_ROOT/.venv-ia/bin/python}
"$PROPOSAL_PYTHON" -m unittest tests.test_complete_proposals -v
exec "$PROPOSAL_PYTHON" -u -m src.pipeline.complete_proposals \
  --root "$PROPOSAL_ROOT" --label-run "$PROPOSAL_LABEL_RUN" \
  --cam-run "$PROPOSAL_CAM_RUN" --variant-run "$PROPOSAL_VARIANT_RUN" \
  --previous-test "$PROPOSAL_PREVIOUS_TEST" "$@"

#!/usr/bin/env bash
# Run from an isolated code copy; read baseline/data from the original root.
# Usage: bash scripts/run_train_label_ablation.sh /path/to/original/TESIS-2
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

ABLATION_ROOT=$(realpath "${1:-$HOME/TESIS-2}")
ABLATION_PYTHON=${ABLATION_PYTHON:-$ABLATION_ROOT/.venv-ia/bin/python}
ABLATION_CONFIG=configs/experiments/l4s_roy_14_v1/pipeline_train_image_labels.json
BASELINE_RUN="$ABLATION_ROOT/results/joint/l4s_roy_14_v1_50ep_seed42"
ABLATION_RUN=results/joint/l4s_roy_14_v1_50ep_seed42_train_image_labels
BRANCHES=(resnet18 resnet50 deit_small mit_b1)

if [[ ! -x "$ABLATION_PYTHON" ]]; then
    echo "No existe el Python del servidor: $ABLATION_PYTHON" >&2
    exit 1
fi
if [[ -e "$ABLATION_RUN" || -L "$ABLATION_RUN" ]]; then
    echo "La salida ya existe; se conserva sin sobrescribir: $ABLATION_RUN" >&2
    echo 'Para continuar un segmentador interrumpido, consultar docs/REPRODUCIBILIDAD.md.' >&2
    exit 1
fi
for BRANCH in "${BRANCHES[@]}"; do
    for ARTIFACT in maps_train/metadata.json maps_train/manifest.csv \
                    calibration/threshold.json segmentation_val/summary.json; do
        if [[ ! -f "$BASELINE_RUN/$BRANCH/$ARTIFACT" ]]; then
            echo "Falta un artefacto del baseline: $BASELINE_RUN/$BRANCH/$ARTIFACT" >&2
            exit 1
        fi
    done
done
"$ABLATION_PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA no disponible en este entorno o asignación de GPU.')
print('GPU visible:', torch.cuda.get_device_name(0), flush=True)
PY

mkdir -p "$(dirname "$ABLATION_RUN")"
mkdir "$ABLATION_RUN"
{
    "$ABLATION_PYTHON" -m unittest tests.test_pipeline -v
    # Materialize all branches before spending GPU time on segmentation training.
    for BRANCH in "${BRANCHES[@]}"; do
        "$ABLATION_PYTHON" -u -m src.pipeline.pseudo generate \
            --config "$ABLATION_CONFIG" --root "$ABLATION_ROOT" \
            --maps "$BASELINE_RUN/$BRANCH/maps_train" \
            --calibration "$BASELINE_RUN/$BRANCH/calibration/threshold.json" \
            --output "$ABLATION_RUN/$BRANCH/pseudo_train"
    done
    for BRANCH in "${BRANCHES[@]}"; do
        echo "Entrenando segmentador: $BRANCH"
        "$ABLATION_PYTHON" -u -m src.segmentation.train train \
            --config "$ABLATION_CONFIG" --root "$ABLATION_ROOT" \
            --pseudo "$ABLATION_RUN/$BRANCH/pseudo_train" \
            --output "$ABLATION_RUN/$BRANCH/segmenter"
        "$ABLATION_PYTHON" -u -m src.segmentation.train evaluate \
            --root "$ABLATION_ROOT" --split val \
            --checkpoint "$ABLATION_RUN/$BRANCH/segmenter/best.pt" \
            --output "$ABLATION_RUN/$BRANCH/segmentation_val"
    done
    "$ABLATION_PYTHON" - "$BASELINE_RUN" "$ABLATION_RUN" <<'PY'
import csv
import json
import sys
from pathlib import Path

baseline, variant = map(Path, sys.argv[1:])
metrics = ('macro_iou_positive', 'micro_iou', 'macro_dice_positive',
           'pixel_precision', 'pixel_recall', 'pixel_f1', 'negative_false_region_rate')
records = []
print('\nVALIDACIÓN: IoU macro positivo (%) y diferencia (puntos porcentuales)')
print(f'{"Rama":12s} {"Baseline":>10s} {"Variante":>10s} {"Diferencia":>12s}')
for branch in ('resnet18', 'resnet50', 'deit_small', 'mit_b1'):
    old = json.loads((baseline/branch/'segmentation_val/summary.json').read_text())
    new = json.loads((variant/branch/'segmentation_val/summary.json').read_text())
    if (old['split'] != 'val' or new['split'] != 'val'
            or old['branch'] != branch or new['branch'] != branch
            or old['evaluation_manifest_sha256'] != new['evaluation_manifest_sha256']):
        raise ValueError(f'Evaluaciones no comparables: {branch}')
    for key in ('segmentation', 'preprocessing', 'image_size', 'seed', 'manifests',
                'classification_threshold', 'dataset', 'source_datasets'):
        if old['config'].get(key) != new['config'].get(key):
            raise ValueError(f'El protocolo del baseline difiere: {branch}/{key}')
    old_pseudo, new_pseudo = (dict(x['config']['pseudo_labels']) for x in (old, new))
    if (old_pseudo.pop('train_gate', 'predicted_presence') != 'predicted_presence'
            or new_pseudo.pop('train_gate', None) != 'image_label' or old_pseudo != new_pseudo):
        raise ValueError(f'La comparación debe aislar la compuerta de train: {branch}')
    old_sources, new_sources = old.get('by_dataset', {}), new.get('by_dataset', {})
    if set(old_sources) != set(new_sources):
        raise ValueError(f'Fuentes de evaluación diferentes: {branch}')
    populations = [('all', old, new)] + [
        (name, old_sources[name], new_sources[name]) for name in sorted(old_sources)]
    for source, a, b in populations:
        for metric in metrics:
            before, after = a[metric], b[metric]
            records.append(dict(branch=branch, dataset=source, metric=metric,
                baseline=before, variant=after,
                delta_pp=None if before is None or after is None else 100*(after-before)))
    a, b = old['macro_iou_positive'], new['macro_iou_positive']
    print(f'{branch:12s} {100*a:10.3f} {100*b:10.3f} {100*(b-a):+12.3f}')
with (variant/'comparison_val_baseline.csv').open('x', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
print('CSV completo:', variant/'comparison_val_baseline.csv')
print('Comparación descriptiva con una semilla; no se ha evaluado test.')
PY
    echo 'Ablación y comparación en validación completadas.'
} 2>&1 | tee -a "$ABLATION_RUN/run.log"

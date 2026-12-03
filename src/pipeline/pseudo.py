"""Calibrate on validation only; materialize pseudo-masks without opening GT."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from src.pseudo_labels.masks import pseudo_mask, training_pseudo_mask, training_gate
from src.pipeline.artifacts import (load_artifact, load_arrays, ground_truth, sha256,
                                    read_rows, write_rows, spatial_record, aggregate_spatial)
from src.training.train import write_json
from src.datasets.protocol import check_rows, check_manifest_integrity


def calibrate(maps, root, output):
    maps, output = Path(maps), Path(output)
    meta, rows = load_artifact(maps, 'maps')
    if meta['split'] != 'val':
        raise ValueError('Threshold calibration requires validation; train/test prohibited')
    cfg = meta['config']
    check_rows(cfg, rows, 'val')
    grid = cfg['pseudo_labels']['threshold_grid']
    if not grid or len(set(grid)) != len(grid) or any(not 0 < t < 1 for t in grid):
        raise ValueError('Invalid threshold grid')
    positives = [r for r in rows if int(r['label']) == 1]
    if not positives:
        raise ValueError('Calibration requires positive validation samples')
    totals = {t: [] for t in grid}
    nonconstant = 0
    for row in positives:
        arrays = load_arrays(maps, row)
        m = arrays['normalized']
        nonconstant += int(m.max() != m.min())
        gt = ground_truth(root, row)
        for t in grid:
            pred = pseudo_mask(m, float(row['probability']), t, cfg['classification_threshold'])
            totals[t].append(spatial_record(row, gt, pred)['iou'])
    if not nonconstant:
        raise ValueError('All positive validation maps are degenerate; calibration failed')
    curve = [{'threshold': t, 'macro_iou_positive': float(np.mean(totals[t]))} for t in sorted(grid)]
    best = max(curve, key=lambda r: (r['macro_iou_positive'], r['threshold']))
    if cfg['pseudo_labels']['refinement'] != 'none':
        raise ValueError('Refinement not implemented; choose none explicitly')
    result = dict(stage='calibration', branch=meta['branch'], threshold=best['threshold'],
                  criterion='macro_iou_positive_validation', tie_break='largest_threshold',
                  validation_gt_used=True, positive_samples=len(positives), curve=curve,
                  checkpoint_sha256=meta['checkpoint_sha256'],
                  validation_manifest_sha256=meta['source_manifest_sha256'],
                  maps_manifest_sha256=meta['manifest_sha256'],
                  classification_threshold=cfg['classification_threshold'],
                  preprocessing=cfg['preprocessing'], method=meta['method'],
                  target_layer=meta['target_layer'], refinement='none')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'threshold.json', result)
    return result


def materialize(maps, calibration, output, cfg=None, root='.'):
    maps, calibration, output = Path(maps), Path(calibration), Path(output)
    meta, rows = load_artifact(maps, 'maps')
    source_cfg = meta['config']
    cfg = copy.deepcopy(source_cfg if cfg is None else cfg)
    # Existing maps may be reused by an ablation, but not with changed inputs/CAM.
    for key in ('dataset', 'source_datasets', 'preprocessing', 'image_size',
                'manifests', 'manifest_sha256', 'classification_threshold'):
        if cfg.get(key) != source_cfg.get(key):
            raise ValueError(f'Map/config mismatch: {key}')
    if cfg['branches'][meta['branch']] != source_cfg['branches'][meta['branch']]:
        raise ValueError('Map/config classifier or attribution mismatch')
    configured_gate = training_gate(cfg)
    gate = configured_gate if meta['split'] == 'train' else 'predicted_presence'
    check_rows(cfg, rows, meta['split'])
    if gate == 'image_label':
        # Labels must be those in the immutable training manifest, not edited map rows.
        check_manifest_integrity(cfg, root, 'train')
        manifest = Path(root) / cfg['manifests']['train']
        if sha256(manifest) != meta['source_manifest_sha256']:
            raise ValueError('Training manifest differs from map source')
        original = read_rows(manifest)
        if (len(rows) != len(original) or any(
                any(row.get(k) != value for k, value in source.items())
                for row, source in zip(rows, original))):
            raise ValueError('Training map rows differ from original manifest')
        if any(row['label'] not in ('0', '1') for row in rows):
            raise ValueError('Expected binary training image labels')
    selected = json.loads(calibration.read_text())
    if selected['stage'] != 'calibration' or selected['branch'] != meta['branch']:
        raise ValueError('Wrong calibration branch/stage')
    for key in ('checkpoint_sha256', 'method', 'target_layer'):
        if selected[key] != meta[key]:
            raise ValueError('Calibration belongs to a different classifier or attribution method')
    for key in ('classification_threshold', 'preprocessing'):
        if selected[key] != cfg[key]:
            raise ValueError('Calibration and map preprocessing differ')
    if selected['refinement'] != 'none' or cfg['pseudo_labels']['refinement'] != 'none':
        raise ValueError('Unsupported refinement')
    output.mkdir(parents=True, exist_ok=False)
    (output/'masks').mkdir()
    result = []
    stats = dict(samples=len(rows), changed_from_predicted_gate=0,
                 positive_label_predicted_negative=0, negative_label_predicted_positive=0,
                 positive_labels_with_empty_mask=0)
    for i, row in enumerate(rows):
        arrays = load_arrays(maps, row)
        predicted = pseudo_mask(arrays['normalized'], float(row['probability']),
                                selected['threshold'], selected['classification_threshold'])
        binary = (training_pseudo_mask(arrays['normalized'], int(row['label']),
                  selected['threshold'], split=meta['split']) if gate == 'image_label' else predicted)
        stats['changed_from_predicted_gate'] += int(not np.array_equal(binary, predicted))
        if meta['split'] == 'train':
            positive = row['label'] == '1'
            predicted_positive = float(row['probability']) >= selected['classification_threshold']
            stats['positive_label_predicted_negative'] += int(positive and not predicted_positive)
            stats['negative_label_predicted_positive'] += int(not positive and predicted_positive)
            stats['positive_labels_with_empty_mask'] += int(positive and not binary.any())
        path = f'masks/{i:06d}.npz'
        # Keep ungated mask; pseudo_mask uses the explicitly recorded split policy.
        thresholded = (arrays['normalized'] >= selected['threshold']).astype(np.uint8)
        np.savez_compressed(output/path, raw=arrays['raw'], normalized=arrays['normalized'],
                            thresholded=thresholded, pseudo_mask=binary)
        result.append(dict(row, artifact_path=path, artifact_sha256=sha256(output/path),
                           pseudo_threshold=selected['threshold'], refinement='none', presence_gate=gate))
    write_rows(output/'manifest.csv', result)
    write_json(output/'metadata.json', dict(meta, stage='pseudo_labels',
        experiment_id=str(output), config=cfg, presence_gate=gate, gate_statistics=stats,
        maps_metadata_sha256=sha256(maps/'metadata.json'),
        maps_manifest_sha256=meta['manifest_sha256'],
        manifest_sha256=sha256(output/'manifest.csv'), calibration=selected,
        calibration_sha256=sha256(calibration), masks_opened=False))
    return output


def evaluate(pseudo, root, output):
    meta, rows = load_artifact(pseudo, 'pseudo_labels')
    if meta['split'] not in ('val', 'test'):
        raise ValueError('Spatial evaluation accepts val or explicit final test only')
    if meta.get('presence_gate', 'predicted_presence') != 'predicted_presence':
        raise ValueError('Validation/test pseudo-labels must use predicted presence')
    records, ungated = [], []
    for row in rows:
        target, arrays = ground_truth(root, row), load_arrays(pseudo, row)
        records.append(spatial_record(row, target, arrays['pseudo_mask']))
        ungated.append(spatial_record(row, target, arrays['thresholded']))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'per_sample.json', records)
    write_json(output/'ungated_per_sample.json', ungated)
    write_json(output/'summary.json', dict(aggregate_spatial(records), split=meta['split'],
        branch=meta['branch'], threshold=meta['calibration']['threshold'],
        ungated_ablation=aggregate_spatial(ungated),
        source_manifest_sha256=meta['source_manifest_sha256'],
        manifest_sha256=meta['manifest_sha256']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['calibrate', 'generate', 'evaluate'])
    p.add_argument('--maps', help='Completed map directory for calibrate/generate')
    p.add_argument('--pseudo', help='Completed pseudo-label directory for evaluate')
    p.add_argument('--calibration', help='threshold.json for generate')
    p.add_argument('--config', help='Explicit pseudo-label experiment config for generate; may reuse baseline maps')
    p.add_argument('--root', default='.')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.action == 'calibrate':
        if not a.maps: p.error('--maps required')
        calibrate(a.maps, a.root, a.output)
    elif a.action == 'generate':
        if not a.maps or not a.calibration: p.error('--maps and --calibration required')
        cfg = json.loads(Path(a.config).read_text()) if a.config else None
        materialize(a.maps, a.calibration, a.output, cfg=cfg, root=a.root)
    else:
        if not a.pseudo: p.error('--pseudo required')
        evaluate(a.pseudo, a.root, a.output)


if __name__ == '__main__':
    main()

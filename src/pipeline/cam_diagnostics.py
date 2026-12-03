"""Validation-only inspection of saved CAMs, native gradients and occlusion."""
import argparse
import contextlib
import fcntl
import html
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from src.evaluation.spatial import spatial_metrics
from src.localization.diagnostics import empty_map_reason, occlusion, probe, state_digest
from src.models.classifiers import build_model
from src.pipeline.artifacts import (aggregate_spatial, check_checkpoint_data, dataset, environment,
    ground_truth, load_arrays, load_artifact, relative_file, setup, sha256, spatial_record, write_rows)
from src.pipeline.cam_ablation import CODE_ROOT, Stages, Tee, log_errors, read_json, tree_hashes
from src.pipeline.cam_diagnostic_plots import probe_figure, occlusion_figure
from src.pseudo_labels.masks import normalize_map, pseudo_mask
from src.training.train import write_json

CONDITIONS = ('gradcam_original', 'layercam_original', 'gradcam_intermediate', 'layercam_intermediate')


def validate_plan(plan, base, source_plan):
    if (plan['experiment_type'] != 'validation_cam_diagnostics' or plan['split'] != 'val'
            or plan['training_enabled'] is not False or plan['threshold_selection_enabled'] is not False
            or plan['audit_all_validation'] is not True or source_plan['split'] != 'val'
            or source_plan['experiment_type'] != 'validation_localization_ablation'
            or source_plan['experiment_id'] != plan['source_experiment_id']
            or tuple(c['id'] for c in source_plan['conditions']) != CONDITIONS):
        raise ValueError('Expected validation-only diagnostics of the existing CAM ablation')
    ids = plan['probe_sample_ids']
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Provide unique explicit validation sample IDs')
    identifier = plan['experiment_id']
    if (Path(identifier).name != identifier or identifier in ('', '.', '..')
            or plan['run_directory'] != f'results/diagnostics/{identifier}'):
        raise ValueError('Use a unique diagnostic experiment directory')
    for key in ('probability_tolerance', 'map_atol', 'map_rtol'):
        if not np.isfinite(plan[key]) or not 0 <= plan[key] <= 1e-4:
            raise ValueError('Invalid reproduction tolerance')
    o = plan['occlusion']
    if (o['fills'] != ['channel_mean', 'channel_median'] or o['stride_divisor'] != 2
            or type(o['batch_size']) is not int or o['batch_size'] < 1
            or o['score'] != 'original_positive_logit_minus_occluded_positive_logit'
            or o['input_space'] != 'after_original_preprocessing_no_renormalization'
            or o['channels'] != 'all_simultaneously'
            or not o['patch_sizes'] or len(set(o['patch_sizes'])) != len(o['patch_sizes'])
            or any(type(p) is not int or p < 2 or p % 2 or p > base['image_size'] for p in o['patch_sizes'])):
        raise ValueError('Invalid common occlusion protocol')


def preflight(plan, root, source):
    source_experiment = read_json(source/'experiment.json')
    base = source_experiment['signature']['base']
    source_plan = source_experiment['signature']['plan']
    validate_plan(plan, base, source_plan)
    ds = dataset(base, root, 'val')
    if not set(plan['probe_sample_ids']) <= {r['sample_id'] for r in ds.rows}:
        raise ValueError('Diagnostic sample IDs must belong to the original validation manifest')
    files = {}
    def remember(path):
        key = str(path.resolve())
        if key not in files:
            files[key] = sha256(path)
        return files[key]
    remember(source/'experiment.json')
    # Require the original ablation to have finished; do not consume an active partial run.
    completed = source/'completed/comparison.json'
    if read_json(completed)['files'] != tree_hashes(source/'comparison_val'):
        raise ValueError('Source ablation comparison is incomplete or modified')
    remember(completed)
    for file in (source/'comparison_val').iterdir():
        if file.is_file(): remember(file)
    manifest_hash = remember(root/base['manifests']['val'])
    for row in ds.rows:
        for key in ('image_path', 'mask_path'):
            remember(relative_file(root, row[key]))
    references = {}
    for branch, specification in base['branches'].items():
        checkpoint_hash = remember(relative_file(root, specification['checkpoint']))
        for condition in CONDITIONS:
            directory = source/branch/condition
            maps, pseudo = directory/'maps_val', directory/'pseudo_val'
            mm, mr = load_artifact(maps, 'maps')
            pm, pr = load_artifact(pseudo, 'pseudo_labels')
            expected_method = condition.split('_')[0]
            expected_layer = (specification['target_layer'] if condition.endswith('_original')
                              else source_plan['intermediate_layers'][branch])
            for meta, rows in ((mm, mr), (pm, pr)):
                if (meta['split'] != 'val' or meta['branch'] != branch
                        or meta['checkpoint_sha256'] != checkpoint_hash
                        or meta['source_manifest_sha256'] != manifest_hash
                        or meta['method'] != expected_method or meta['target_layer'] != expected_layer
                        or len(rows) != len(ds.rows) or any(
                            any(row.get(k) != v for k, v in original.items())
                            for row, original in zip(rows, ds.rows))):
                    raise ValueError(f'Source identity/checkpoint mismatch: {branch}/{condition}')
                for key in ('dataset', 'preprocessing', 'source_datasets', 'classification_threshold', 'image_size'):
                    if meta['config'].get(key) != base.get(key):
                        raise ValueError('Source preprocessing/classification protocol changed')
            if (pm.get('presence_gate') != 'predicted_presence'
                    or pm['maps_metadata_sha256'] != remember(maps/'metadata.json')
                    or pm['maps_manifest_sha256'] != mm['manifest_sha256']
                    or pm['calibration_sha256'] != remember(directory/'calibration/threshold.json')):
                raise ValueError('Source pseudo-label provenance changed')
            for folder, rows in ((maps, mr), (pseudo, pr)):
                for name in ('metadata.json', 'manifest.csv'): remember(folder/name)
                for row in rows:
                    if remember(relative_file(folder, row['artifact_path'])) != row['artifact_sha256']:
                        raise ValueError('Source spatial artifact changed')
            references[branch, condition] = dict(maps=maps, pseudo=pseudo, metadata=mm,
                pseudo_metadata=pm, map_rows={r['sample_id']: r for r in mr},
                pseudo_rows={r['sample_id']: r for r in pr})
    return base, ds, references, files


def audit_branch(branch, rows, references, root, output):
    output.mkdir(parents=True)
    records = []
    for row in rows:
        target = ground_truth(root, row)
        for condition in CONDITIONS:
            ref = references[branch, condition]
            mr, pr = ref['map_rows'][row['sample_id']], ref['pseudo_rows'][row['sample_id']]
            ma, pa = load_arrays(ref['maps'], mr), load_arrays(ref['pseudo'], pr)
            normalized, constant = normalize_map(ma['raw'])
            if not np.array_equal(normalized, ma['normalized']) or not np.array_equal(normalized, pa['normalized']):
                raise ValueError('Source normalization differs from stored maps/pseudo-labels')
            p, threshold = float(mr['probability']), float(pr['pseudo_threshold'])
            cut = ref['metadata']['config']['classification_threshold']
            expected = pseudo_mask(normalized, p, threshold, cut)
            ungated = pseudo_mask(normalized, 1., threshold, cut)
            if not np.array_equal(expected, pa['pseudo_mask']) or not np.array_equal(ungated, pa['thresholded']):
                raise ValueError('Stored masks do not reproduce their recorded thresholds/gate')
            record = dict(branch=branch, condition=condition, **spatial_record(row, target, expected))
            record.pop('undefined_metrics')
            record['pixel_f1'] = record['dice']
            records.append(dict(record, probability=p, classification_threshold=cut, threshold=threshold,
                gt_area_fraction=float(target.mean()), pseudo_area_fraction=float(expected.mean()),
                ungated_area_fraction=float(ungated.mean()), gated_out=p < cut,
                normalized_constant=constant, pseudo_empty=not bool(expected.any()),
                empty_cam_reason=empty_map_reason(ma['signed_native'], ma['raw'], normalized),
                signed_min=float(ma['signed_native'].min()), signed_max=float(ma['signed_native'].max()),
                ungated_iou=spatial_metrics(target, ungated)['iou']))
    write_rows(output/'per_sample.csv', records)
    write_json(output/'per_sample.json', records)
    return records


def check_reproduction(arrays, info, reference, row, method, plan):
    original = load_arrays(reference['maps'], row)
    delta = abs(info['probability']-float(row['probability']))
    cut = reference['metadata']['config']['classification_threshold']
    if (delta > plan['probability_tolerance']
            or (info['probability'] >= cut) != (float(row['probability']) >= cut)):
        raise ValueError('Diagnostic classifier predictions changed')
    errors = {}
    for key in ('signed_native', 'raw', 'normalized'):
        a, b = arrays[method+'_'+key], original[key]
        if a.shape != b.shape or not np.allclose(a, b, atol=plan['map_atol'], rtol=plan['map_rtol']):
            raise ValueError(f'Diagnostic did not reproduce saved {method}/{key}')
        errors[key] = float(np.max(np.abs(a-b)))
    return dict(probability_difference=delta, max_abs_map_difference=errors)


def probe_sample(model, branch, sample, row, references, root, plan, output):
    output.mkdir(parents=True)
    image = sample['image'][None].to(next(model.parameters()).device)
    panels, reports = [], []
    for layer_set in ('original', 'intermediate'):
        ref = references[branch, 'gradcam_'+layer_set]
        arrays, info = probe(model, branch, image, ref['metadata']['target_layer'])
        for method in ('gradcam', 'layercam'):
            condition = method+'_'+layer_set
            ref = references[branch, condition]
            mr, pr = ref['map_rows'][row['sample_id']], ref['pseudo_rows'][row['sample_id']]
            info['methods'][method]['reproduction'] = check_reproduction(arrays, info, ref, mr, method, plan)
            pa = load_arrays(ref['pseudo'], pr)
            panels.append(dict(condition=condition, signed_native=arrays[method+'_signed_native'],
                gradient_l1_map=arrays['gradient_l1_map'], normalized=pa['normalized'],
                pseudo_mask=pa['pseudo_mask'], threshold=float(pr['pseudo_threshold']),
                empty_reason=info['methods'][method]['empty_reason']))
        np.savez_compressed(output/(layer_set+'.npz'), **arrays)
        reports.append(dict(layer_set=layer_set, **info))
    write_json(output/'probe.json', dict(sample_id=row['sample_id'], branch=branch, layers=reports))
    target = ground_truth(root, row)
    panels.sort(key=lambda p: CONDITIONS.index(p['condition']))
    probe_figure(output/'native_maps.png', sample['image'].numpy(), target, panels,
                 f'{branch} | {row["sample_id"]} | p={reports[0]["probability"]:.3f} | diagnóstico nativo')


def occlusion_sample(model, branch, sample, row, reference, root, plan, output):
    output.mkdir(parents=True)
    image = sample['image'][None].to(next(model.parameters()).device)
    results, summaries = [], []
    # GT is opened only after each mask-independent inference procedure.
    for size in plan['occlusion']['patch_sizes']:
        for fill in plan['occlusion']['fills']:
            arrays, info = occlusion(model, image, size, size//plan['occlusion']['stride_divisor'],
                                     fill, plan['occlusion']['batch_size'])
            if abs(info['original_probability']-float(reference['probability'])) > plan['probability_tolerance']:
                raise ValueError('Occlusion baseline differs from the saved classifier')
            np.savez_compressed(output/f'{size}_{fill}.npz', **arrays)
            target = ground_truth(root, row).astype(bool)
            heat = arrays['mean_logit_drop']
            info.update(mean_logit_drop_inside_gt=float(heat[target].mean()) if target.any() else None,
                        mean_logit_drop_outside_gt=float(heat[~target].mean()) if (~target).any() else None)
            summaries.append(info)
            results.append(dict(info, mean_logit_drop=heat))
    write_json(output/'occlusion.json', dict(sample_id=row['sample_id'], branch=branch, results=summaries,
        interpretation='Signed response to artificial occlusion, not a pseudo-mask or causal proof.'))
    occlusion_figure(output/'occlusion.png', sample['image'].numpy(), target, results,
                     f'{branch} | {row["sample_id"]} | sensibilidad a oclusión | solo validación')


def summarize(output, branches, plan):
    summaries, probes, occlusions = [], [], []
    for branch in branches:
        records = read_json(output/branch/'audit/per_sample.json')
        sources = ['all'] + sorted({r['dataset'] for r in records})
        for condition in CONDITIONS:
            for source in sources:
                group = [r for r in records if r['condition'] == condition and (source == 'all' or r['dataset'] == source)]
                positive = [r for r in group if r['label'] == 1]
                negative = [r for r in group if r['label'] == 0]
                metrics = aggregate_spatial(group)
                row = dict(branch=branch, condition=condition, dataset=source, samples=len(group),
                    positives=len(positive), negatives=len(negative),
                    positive_cam_empty=sum(r['empty_cam_reason'] != 'nonempty_cam' for r in positive),
                    positive_gated_out=sum(r['gated_out'] for r in positive),
                    positive_pseudo_empty=sum(r['pseudo_empty'] for r in positive),
                    negative_false_regions=sum(not r['pseudo_empty'] for r in negative),
                    **{k: metrics[k] for k in ('macro_iou_positive', 'macro_dice_positive', 'micro_iou',
                        'micro_dice', 'pixel_precision', 'pixel_recall', 'pixel_f1', 'negative_false_region_rate')},
                    mean_positive_gt_area=float(np.mean([r['gt_area_fraction'] for r in positive])) if positive else None,
                    mean_positive_pseudo_area=float(np.mean([r['pseudo_area_fraction'] for r in positive])) if positive else None)
                summaries.append(row)
        for index, sid in enumerate(plan['probe_sample_ids']):
            folder = output/branch/f'sample_{index:03d}'
            details = read_json(folder/'probe/probe.json')
            for layer in details['layers']:
                parity = layer['gradient_parity_mass']
                for method, values in layer['methods'].items():
                    reproduction = values['reproduction']
                    probes.append(dict(branch=branch, sample_id=sid, layer_set=layer['layer_set'], method=method,
                        probability=layer['probability'], target_layer=layer['target_layer'],
                        gradient_l1=layer['gradient_l1'],
                        dominant_gradient_parity_share=max(parity) if parity[0] is not None else None,
                        prefix_gradient_l1=layer.get('prefix_gradient_l1'),
                        empty_reason=values['empty_reason'], signed_min=values['signed_min'], signed_max=values['signed_max'],
                        cancellation_fraction=values['cancellation_fraction'],
                        probability_difference=reproduction['probability_difference'],
                        max_normalized_difference=reproduction['max_abs_map_difference']['normalized']))
            for r in read_json(folder/'occlusion/occlusion.json')['results']:
                occlusions.append(dict(branch=branch, sample_id=sid, **r))
    destination = output/'report'; destination.mkdir()
    write_rows(destination/'summary.csv', summaries)
    write_rows(destination/'probes.csv', probes)
    write_rows(destination/'occlusion.csv', occlusions)
    write_json(destination/'summary.json', dict(validation=summaries, probes=probes, occlusion=occlusions,
        interpretation=plan['interpretation'], masks_used_for_training=False, test_evaluated=False))
    body = ['<!doctype html><html lang="es"><meta charset="utf-8"><title>Diagnóstico CAM</title>',
        '<style>body{font-family:system-ui;margin:24px}img{max-width:100%}summary{cursor:pointer;padding:12px}details{border:1px solid #ccc;margin:12px 0}td,th{padding:6px;border:1px solid #ccc}table{border-collapse:collapse}</style>',
        '<h1>Diagnóstico de mapas · validación</h1><p>Auditoría de toda validación; gradientes y oclusión en los ocho casos configurados. '
        'Los recuentos de mapas vacíos y descartes pueden solaparse. Esta prueba no entrena ni cambia umbrales.</p>',
        '<p>Paridad dominante: fracción de magnitud del gradiente en una de cuatro posiciones alternas; '
        'una distribución uniforme en una malla par da 0,25. Un valor alto no demuestra un error. '
        'Oclusión: rojo significa que tapar reduce el logit, azul que lo aumenta; depende del relleno y del tamaño.</p>',
        '<p><a href="summary.csv">Recuentos de validación</a> · <a href="probes.csv">Diagnósticos nativos</a> · '
        '<a href="occlusion.csv">Oclusión</a> · <a href="summary.json">Datos completos</a></p>',
        '<table><tr><th>Rama</th><th>Condición</th><th>Positivos</th><th>CAM vacío</th><th>Descartados</th><th>Pseudo vacía</th></tr>']
    for r in summaries:
        if r['dataset'] == 'all':
            body.append('<tr>'+''.join(f'<td>{html.escape(str(r[k]))}</td>' for k in
                ('branch','condition','positives','positive_cam_empty','positive_gated_out','positive_pseudo_empty'))+'</tr>')
    body.append('</table>')
    for index, sid in enumerate(plan['probe_sample_ids']):
        for branch in branches:
            title = html.escape(f'{sid} | {branch}')
            prefix = f'../{branch}/sample_{index:03d}'
            body.append(f'<details><summary>{title}</summary><h2>Mapas nativos</h2>'
                f'<img loading="lazy" src="{prefix}/probe/native_maps.png" alt="Mapas nativos {title}">'
                f'<h2>Oclusión</h2><img loading="lazy" src="{prefix}/occlusion/occlusion.png" alt="Oclusión {title}"></details>')
    (destination/'index.html').write_text('\n'.join(body)+'\n</html>\n', encoding='utf-8')


def run(plan_path, root, source, output=None, resume=False):
    plan_path, root, source = Path(plan_path).resolve(), Path(root).resolve(), Path(source).resolve()
    plan = read_json(plan_path)
    output = Path(output or plan['run_directory']).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output) or output == root:
        raise ValueError('Diagnostics must be separate from source artifacts and data root')
    if output.exists() and not resume:
        raise FileExistsError(f'Salida conservada: {output}; use --resume for this exact run')
    if resume and not (output/'experiment.json').is_file():
        raise ValueError('Resume requires an initialized diagnostic experiment')
    base, ds, references, files = preflight(plan, root, source)
    device = setup(base['seed'], base['threads'], base['device'])
    env = environment(device)
    implementation = (sorted((CODE_ROOT/'src').rglob('*.py')) + sorted((CODE_ROOT/'tests').rglob('*.py'))
                      + sorted((CODE_ROOT/'configs').rglob('*.json'))
                      + [CODE_ROOT/'scripts/run_cam_diagnostics.sh', CODE_ROOT/'requirements.txt'])
    signature = dict(plan=plan, base=base, source_run=str(source), source_files=files,
        code={str(p.relative_to(CODE_ROOT)): sha256(p) for p in implementation},
        runtime={k: env[k] for k in ('device', 'cuda', 'hardware', 'versions')})
    if not resume: output.mkdir(parents=True, exist_ok=False)
    with (output/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if read_json(output/'experiment.json')['signature'] != signature:
                raise ValueError('Code/config/data/checkpoints/environment changed; use a new experiment')
        else:
            write_json(output/'experiment.json', dict(signature=signature, environment=env, data_root=str(root),
                experiment_id=plan['experiment_id'], networks_trained=False, test_evaluated=False))
            for path in implementation:
                target = output/'implementation'/path.relative_to(CODE_ROOT)
                target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, target)
            shutil.copy2(plan_path, output/'implementation/diagnostic_plan.json')
        with (output/'run.log').open('a', buffering=1) as log, contextlib.redirect_stdout(Tee(sys.stdout, log)), \
             contextlib.redirect_stderr(Tee(sys.stderr, log)), log_errors():
            stages = Stages(output, resume)
            indices = {r['sample_id']: i for i, r in enumerate(ds.rows)}
            for branch, specification in base['branches'].items():
                print(f'\n{branch}: auditoría de {len(ds)} muestras de validación', flush=True)
                stages.execute(branch+'_audit', output/branch/'audit',
                    lambda: audit_branch(branch, ds.rows, references, root, output/branch/'audit'))
                checkpoint = root/specification['checkpoint']
                state = torch.load(checkpoint, map_location='cpu', weights_only=False)
                check_checkpoint_data(state, dict(base, _root=str(root)), 'val')
                if state['config']['model'] != branch:
                    raise ValueError('Checkpoint model differs from selected branch')
                model = build_model(branch, len(base['preprocessing']['channels']), base['image_size']).to(device).eval()
                model.load_state_dict(state['model']); del state
                before = state_digest(model)
                for index, sid in enumerate(plan['probe_sample_ids']):
                    print(f'{branch}: diagnóstico {index+1}/{len(plan["probe_sample_ids"])} | {sid}', flush=True)
                    sample, row = ds[indices[sid]], ds.rows[indices[sid]]
                    folder = output/branch/f'sample_{index:03d}'
                    stages.execute(f'{branch}_{index}_probe', folder/'probe',
                        lambda: probe_sample(model, branch, sample, row, references, root, plan, folder/'probe'))
                    ref = references[branch, 'gradcam_original']['map_rows'][sid]
                    stages.execute(f'{branch}_{index}_occlusion', folder/'occlusion',
                        lambda: occlusion_sample(model, branch, sample, row, ref, root, plan, folder/'occlusion'))
                after = state_digest(model)
                if before != after or any(p.grad is not None for p in model.parameters()):
                    raise ValueError('Diagnostic modified model state/parameter gradients')
                integrity = dict(state_before=before, state_after=after,
                                 checkpoint_sha256=sha256(checkpoint), parameters_updated=False)
                path = output/branch/'model_integrity.json'
                if path.exists() and read_json(path) != integrity:
                    raise ValueError('Model integrity report changed')
                if not path.exists(): write_json(path, integrity)
                del model
            stages.execute('report', output/'report', lambda: summarize(output, base['branches'], plan))
            print('\nDIAGNÓSTICO: positivos / CAM vacío / descartados por clasificador / pseudo vacía')
            for r in read_json(output/'report/summary.json')['validation']:
                if r['dataset'] == 'all':
                    print(f'{r["branch"]:12} {r["condition"]:23} {r["positives"]:4} / '
                          f'{r["positive_cam_empty"]:4} / {r["positive_gated_out"]:4} / {r["positive_pseudo_empty"]:4}')
            print(f'Informe y figuras: {output}/report/index.html. No se entrenó ni se evaluó test.')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/l4s_roy_14_v1/cam_diagnostics.json')
    parser.add_argument('--root', required=True, help='Original data and checkpoints, read only')
    parser.add_argument('--source-run', required=True, help='Completed CAM ablation directory, read only')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.config, args.root, args.source_run, resume=args.resume)


if __name__ == '__main__':
    main()

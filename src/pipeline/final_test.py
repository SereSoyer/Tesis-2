"""Final test of frozen baseline and standardization variant; no fitting or training."""
import argparse
import contextlib
import fcntl
import html
import shutil
import sys
from pathlib import Path

import torch

from src.datasets.protocol import check_partitions
from src.evaluation.classification import classification_metrics
from src.pipeline import cam_ablation as cam
from src.pipeline.artifacts import (aggregate_spatial, check_checkpoint_data, dataset,
    environment, load_artifact, relative_file, setup, sha256, write_rows)
from src.pipeline.maps import generate
from src.pipeline.pseudo import materialize, evaluate
from src.pipeline.standardize_balance import CLASS_METRICS, comparison_rows
from src.segmentation.train import evaluate_checkpoint
from src.training.train import write_json

CODE_ROOT = Path(__file__).resolve().parents[2]
REPORT_FILES = ('maps_test/metadata.json', 'maps_test/manifest.csv', 'maps_test/classification.json',
    'pseudo_test/metadata.json', 'pseudo_test/manifest.csv', 'localization_test/summary.json',
    'localization_test/per_sample.json', 'segmentation_test/summary.json', 'segmentation_test/per_sample.json')


def preflight(root, variant):
    saved = cam.read_json(variant/'experiment.json')['signature']
    base, protocol = saved['base'], saved['cam_protocol']
    files = {}

    def pin(path):
        path = Path(path).resolve()
        files[str(path)] = sha256(path)
        return cam.read_json(path) if path.suffix == '.json' else None

    def completed(key, directory, wanted=None):
        record = pin(variant/'completed'/f'{key}.json')['files']
        if wanted is None:
            if record != cam.tree_hashes(directory):
                raise ValueError(f'Completed source stage changed: {key}')
            for name in record:
                pin(directory/name)
        else:
            pin(directory/wanted)
            if record.get(wanted) != sha256(directory/wanted):
                raise ValueError(f'Completed source artifact changed: {key}/{wanted}')

    pin(variant/'experiment.json')
    # Only new entrypoints may be added; existing numerical/data code must match the trained run.
    for name, digest in saved['code'].items():
        if name.startswith('src/') and sha256(CODE_ROOT/name) != digest:
            raise ValueError(f'Implementation changed since training: {name}')
    completed('report_full', variant/'report')
    completed('report_localization', variant/'report_localization')
    selection = cam.read_json(variant/'report/selection.json')
    if selection != cam.read_json(variant/'report_localization/selection.json'):
        raise ValueError('Saved validation selections differ')
    if (selection['criterion'] != 'macro_iou_positive_validation'
            or set(selection['branches']) != set(base['branches'])):
        raise ValueError('Use the completed validation-selected branches')
    rows = {split: dataset(base, root, split).rows for split in ('train', 'val', 'test')}
    check_partitions(rows)
    for split in rows:
        pin(root/base['manifests'][split])
    if base.get('data_admission'):
        pin(root/base['data_admission']['path'])
    for row in rows['test']:
        for kind in ('image', 'mask'):
            path = relative_file(root, row[kind+'_path'])
            pin(path)
            if row.get(kind+'_file_sha256') and sha256(path) != row[kind+'_file_sha256']:
                raise ValueError(f'Test {kind} differs from admission: {row["sample_id"]}')
    frozen = {'baseline': {}, 'variant': {}}
    for branch in base['branches']:
        chosen = selection['branches'][branch]
        condition = chosen['condition']
        if condition not in {c['id'] for c in protocol['conditions']}:
            raise ValueError('Unknown saved CAM selection')
        selected = variant/branch/condition
        cfg = pin(selected/'config.json')
        completed(branch+'_'+condition+'_calibration', selected/'calibration')
        completed(branch+'_classifier', variant/branch/'classifier', 'best.pt')
        completed(branch+'_segmenter', variant/branch/'segmenter', 'best.pt')
        # Bind classifier weights to the maps that actually determined this selection.
        completed(branch+'_'+condition+'_maps', selected/'maps_val', 'metadata.json')
        if (Path(cfg['branches'][branch]['checkpoint']).resolve() != (variant/branch/'classifier/best.pt').resolve()
                or pin(selected/'maps_val/metadata.json')['checkpoint_sha256'] != sha256(variant/branch/'classifier/best.pt')):
            raise ValueError('Classifier differs from validation-selected checkpoint')
        for name, config, directory, calibration, segmenter in (
            ('baseline', base, root/protocol['baseline_run']/branch,
             root/protocol['baseline_run']/branch/'calibration/threshold.json',
             root/protocol['baseline_run']/branch/'segmenter/best.pt'),
            ('variant', cfg, variant/branch, selected/'calibration/threshold.json', variant/branch/'segmenter/best.pt')):
            for key in ('dataset', 'source_datasets', 'manifests', 'manifest_sha256', 'image_size',
                        'seed', 'classification_threshold', 'segmentation', 'pseudo_labels'):
                if config.get(key) != base.get(key):
                    raise ValueError(f'Comparison protocol differs: {name}/{branch}/{key}')
            threshold = pin(calibration)
            checkpoint = (root/config['branches'][branch]['checkpoint']).resolve()
            pin(checkpoint); pin(segmenter)
            spec = config['branches'][branch]
            if (threshold['stage'] != 'calibration' or threshold['branch'] != branch
                    or threshold['validation_manifest_sha256'] != sha256(root/base['manifests']['val'])
                    or threshold['criterion'] != 'macro_iou_positive_validation'
                    or threshold['checkpoint_sha256'] != sha256(checkpoint)
                    or threshold['preprocessing'] != config['preprocessing']
                    or threshold['classification_threshold'] != config['classification_threshold']
                    or threshold['method'] != spec['method'] or threshold['target_layer'] != spec['target_layer']):
                raise ValueError('Calibration differs from frozen validation settings')
            if name == 'variant' and threshold['threshold'] != chosen['threshold']:
                raise ValueError('Selected threshold changed')
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
            for split in ('train', 'val'):
                check_checkpoint_data(state, dict(config, _root=str(root)), split)
            if state['config']['model'] != branch:
                raise ValueError('Wrong classifier branch')
            del state
            state = torch.load(segmenter, map_location='cpu', weights_only=False)
            if state['kind'] != 'pseudo_segmentation' or state['branch'] != branch or state['config'] != config:
                raise ValueError('Segmenter differs from its pseudo-label pipeline')
            for split in ('train', 'val'):
                if state['provenance'][split] != sha256(root/base['manifests'][split]):
                    raise ValueError('Segmenter training/validation population changed')
            del state
            frozen[name][branch] = dict(config=config, calibration=str(calibration), segmenter=str(segmenter),
                condition='gradcam_original' if name == 'baseline' else condition,
                threshold=threshold['threshold'], source_directory=str(directory), cached_test=False)
            if name == 'baseline' and all((directory/f).is_file() for f in REPORT_FILES):
                verify_cached(directory, config, branch, threshold, checkpoint, segmenter, rows['test'], root)
                for f in REPORT_FILES:
                    pin(directory/f)
                if config.get('source_datasets'):
                    pin(directory/'maps_test/classification_by_dataset.json')
                frozen[name][branch]['cached_test'] = True
    return base, frozen, files


def verify_cached(directory, cfg, branch, calibration, checkpoint, segmenter, test_rows, root):
    for stage, final in [('maps_test','metadata.json'),('pseudo_test','metadata.json'),
                         ('localization_test','summary.json'),('segmentation_test','summary.json')]:
        marker = directory.parent/'completed'/f'{branch}_{stage}.json'
        if marker.exists() and cam.read_json(marker)['final_sha256'] != sha256(directory/stage/final):
            raise ValueError('Original baseline completion marker differs from saved artifact')
    maps, rows = load_artifact(directory/'maps_test', 'maps')
    pseudo, prows = load_artifact(directory/'pseudo_test', 'pseudo_labels')
    digest = sha256(root/cfg['manifests']['test'])
    for meta, samples in ((maps, rows), (pseudo, prows)):
        if (meta['split'] != 'test' or meta['branch'] != branch or meta['source_manifest_sha256'] != digest
                or meta['config'] != cfg or len(samples) != len(test_rows)
                or any(any(r.get(k) != v for k, v in t.items()) for r,t in zip(samples,test_rows))):
            raise ValueError('Cached baseline population/configuration differs')
    if (maps['checkpoint_sha256'] != sha256(checkpoint) or pseudo['calibration'] != calibration
            or pseudo['calibration_sha256'] != sha256(directory/'calibration/threshold.json')
            or pseudo['maps_manifest_sha256'] != maps['manifest_sha256']
            or any(pseudo[k] != maps[k] for k in ('checkpoint_sha256', 'method', 'target_layer'))):
        raise ValueError('Cached baseline checkpoint/calibration differs')
    # Historical baseline metadata predates the separate map-metadata digest.
    # Its inherited provenance and source-manifest digest are checked above.
    if ('maps_metadata_sha256' in pseudo
            and pseudo['maps_metadata_sha256'] != sha256(directory/'maps_test/metadata.json')):
        raise ValueError('Cached baseline map metadata changed')
    def classification(source_rows):
        return classification_metrics([int(r['label']) for r in source_rows],
            [float(r['probability']) for r in source_rows], threshold=cfg['classification_threshold'])
    if classification(rows) != cam.read_json(directory/'maps_test/classification.json'):
        raise ValueError('Cached classifier metrics differ from saved predictions')
    if cfg.get('source_datasets'):
        expected = {s: classification([r for r in rows if r['dataset'] == s]) for s in cfg['source_datasets']}
        if expected != cam.read_json(directory/'maps_test/classification_by_dataset.json'):
            raise ValueError('Cached per-source classifier metrics differ')
    for stage, key in [('localization_test', 'source_manifest_sha256'), ('segmentation_test', 'evaluation_manifest_sha256')]:
        summary = cam.read_json(directory/stage/'summary.json')
        records = cam.read_json(directory/stage/'per_sample.json')
        if (summary['split'] != 'test' or summary['branch'] != branch or summary[key] != digest
                or len(records) != len(test_rows) or any(any(r[k] != t[k] for k in ('sample_id','dataset'))
                    or int(r['label']) != int(t['label']) for r,t in zip(records,test_rows))):
            raise ValueError('Cached spatial report differs from test population')
        cam.assert_reproduced(summary, aggregate_spatial(records), 1e-12)
        if stage == 'localization_test' and (summary['threshold'] != calibration['threshold']
                or summary['manifest_sha256'] != pseudo['manifest_sha256']):
            raise ValueError('Cached localization threshold changed')
        if stage == 'segmentation_test' and (summary['checkpoint_sha256'] != sha256(segmenter)
                or summary['config'] != cfg):
            raise ValueError('Cached segmentation checkpoint changed')


def copy_cached(source, destination):
    destination.mkdir(parents=True)
    for name in REPORT_FILES + ('maps_test/classification_by_dataset.json',):
        original = source/name
        if original.exists():
            target = destination/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
    write_json(destination/'reused_reports.json', dict(source=str(source),
        note='Verified existing test reports; full arrays remain at the immutable source location.'))


def report(output, frozen):
    rows = []
    for branch in frozen['variant']:
        for stage, path, metrics in [('classification','maps_test/classification.json',CLASS_METRICS),
                ('pseudo_labels','localization_test/summary.json',cam.METRICS),
                ('segmentation','segmentation_test/summary.json',cam.METRICS)]:
            values = []
            for side in ('baseline','variant'):
                value = cam.read_json(output/side/branch/path)
                if stage == 'classification' and frozen[side][branch]['config'].get('source_datasets'):
                    value['by_dataset'] = cam.read_json(output/side/branch/'maps_test/classification_by_dataset.json')
                values.append(value)
            rows += comparison_rows(branch, frozen['variant'][branch]['condition'], stage, *values, metrics)
    destination = output/'report'; destination.mkdir()
    write_rows(destination/'comparison.csv', rows)
    write_json(destination/'comparison.json', dict(split='test', results=rows, test_evaluated=True,
        training_performed=False, calibration_performed=False, baseline_test_previously_observed=True,
        selection='Frozen validation-selected best.pt, CAM and thresholds', combined_intervention=True,
        seed=next(iter(frozen['variant'].values()))['config']['seed']))
    write_json(destination/'frozen_protocol.json', frozen)
    body = ['<!doctype html><html lang="es"><meta charset="utf-8"><title>Evaluación final en test</title>',
        '<style>body{font-family:system-ui;margin:24px}td,th{padding:8px;border:1px solid #ccc}table{border-collapse:collapse}</style>',
        '<h1>Baseline y variante: test</h1><p>Modelos, CAM y umbrales fijados en validación. Sin entrenamiento ni recalibración. '
        'El test ya había sido observado con el baseline. Una semilla; intervención conjunta.</p>',
        '<p><a href="comparison.csv">Todas las métricas y resultados por fuente</a> · '
        '<a href="comparison.json">JSON</a> · <a href="frozen_protocol.json">Configuraciones congeladas</a></p>']
    for stage, metric in [('classification','f1'),('pseudo_labels','macro_iou_positive'),
                          ('segmentation','macro_iou_positive'),('segmentation','negative_false_region_rate')]:
        body.append(f'<h2>{stage}: {metric} (%)</h2><table><tr><th>Rama</th><th>Baseline</th><th>Variante</th><th>Cambio (pp)</th></tr>')
        print(f'\nTEST {stage}: {metric} (%) — baseline / variante / cambio (pp)', flush=True)
        for r in rows:
            if (r['stage'],r['metric'],r['dataset']) != (stage,metric,'all'):
                continue
            display = ['—' if r[k] is None else f'{100*r[k]:.3f}' for k in ('baseline','variant','delta')]
            body.append('<tr><td>'+html.escape(r['branch'])+'</td>'+''.join(f'<td>{v}</td>' for v in display)+'</tr>')
            print(f'{r["branch"]:12} '+ ' / '.join(display), flush=True)
        body.append('</table>')
    (destination/'index.html').write_text('\n'.join(body+['</html>']))


def run(root, variant, output=None, resume=False):
    root, variant = Path(root).resolve(), Path(variant).resolve()
    output = Path(output or CODE_ROOT/'results/final_evaluations'/(variant.name+'_test_v1')).resolve()
    if output.exists() and not resume:
        raise FileExistsError(f'Salida conservada: {output}. Use --resume para continuar.')
    if resume and not (output/'experiment.json').is_file():
        raise ValueError('Resume requires an initialized final evaluation')
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in [root,variant]):
        raise ValueError('Use a separate code/output directory from original and trained runs')
    print('Comprobando modelos, selección de validación y referencias de test...', flush=True)
    base, frozen, sources = preflight(root, variant)
    env = environment(setup(base['seed'],base['threads'],base['device']))
    signature = dict(data_root=str(root), variant_run=str(variant), frozen=frozen, source_sha256=sources,
        code_sha256=env['code_sha256'], runtime={k:env[k] for k in ('device','cuda','hardware','versions')})
    if not resume:
        output.mkdir(parents=True)
    with (output/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if resume:
            if cam.read_json(output/'experiment.json')['signature'] != signature:
                raise ValueError('Final evaluation inputs/code/runtime changed')
        else:
            write_json(output/'experiment.json', dict(experiment_id=output.name, signature=signature,
                environment=env, split='test', training_enabled=False, calibration_enabled=False,
                baseline_test_previously_observed=True))
            for name in env['code_sha256']:
                target=output/'implementation'/name; target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(CODE_ROOT/name,target)
        with (output/'run.log').open('a',buffering=1) as log:
            with contextlib.redirect_stdout(cam.Tee(sys.stdout,log)), contextlib.redirect_stderr(cam.Tee(sys.stderr,log)), cam.log_errors():
                stages=cam.Stages(output,resume)
                for side, branches in frozen.items():
                    for branch, spec in branches.items():
                        key=side+'_'+branch; directory=output/side/branch
                        print(f'\n{side}/{branch}: {spec["condition"]}; umbral fijo={spec["threshold"]}',flush=True)
                        if spec['cached_test']:
                            print('Reutilizando informes originales de test verificados.',flush=True)
                            stages.execute(key+'_cached',directory,
                                lambda:copy_cached(Path(spec['source_directory']),directory))
                            continue
                        maps,pseudo=directory/'maps_test',directory/'pseudo_test'
                        stages.execute(key+'_maps',maps,lambda:generate(spec['config'],branch,'test',root,maps))
                        stages.execute(key+'_pseudo',pseudo,lambda:materialize(maps,spec['calibration'],pseudo))
                        localization=directory/'localization_test'; segmentation=directory/'segmentation_test'
                        stages.execute(key+'_localization',localization,lambda:evaluate(pseudo,root,localization))
                        stages.execute(key+'_segmentation',segmentation,
                            lambda:evaluate_checkpoint(spec['segmenter'],root,'test',segmentation))
                stages.execute('report',output/'report',lambda:report(output,frozen))
                print(f'\nTEST completado: {output}/report/index.html. Sin entrenamiento ni recalibración.',flush=True)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--variant-run',required=True)
    p.add_argument('--output')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args(); run(a.root,a.variant_run,a.output,a.resume)


if __name__=='__main__':
    main()

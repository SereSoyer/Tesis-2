"""Isolated train-standardization + image-class weighting + controlled CAM comparison."""
import argparse
import ast
import contextlib
import copy
import fcntl
import html
import shutil
import sys
import time
from pathlib import Path

import torch

from src.datasets.protocol import check_partitions
from src.pipeline import cam_ablation as cam
from src.pipeline.artifacts import (dataset, environment, load_artifact, relative_file,
                                    setup, sha256, write_rows, check_checkpoint_data)
from src.pipeline.maps import generate
from src.pipeline.pseudo import calibrate, materialize, evaluate
from src.preprocessing.source_standardize import fit_training_inputs
from src.segmentation.train import train as train_segmenter, evaluate_checkpoint
from src.training.train import run_experiment, validate_config, write_json

CODE_ROOT = Path(__file__).resolve().parents[2]
CLASS_METRICS = ('accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'tn', 'fp', 'fn', 'tp')


def validate_plan(plan):
    expected = dict(experiment_type='combined_preprocessing_class_weight_ablation',
        normalization='train_source_standardize', class_weighting='inverse_frequency_mean_one',
        fit_split='train', evaluation_split='val', test_enabled=False, train_gate='predicted_presence',
        classifier_initialization='fresh_same_seed_and_original_budget', validation_loss='unweighted',
        cam_protocol='inherit_all_conditions_and_layers_from_source_run',
        cam_selection='macro_iou_positive_validation', cam_tie_break='source_condition_order',
        segmentation_policy='same_original_segmenter_and_budget_one_per_branch',
        segmentation_preprocessing='same_fitted_source_statistics_as_classifiers')
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError('Unexpected combined experiment protocol; train-only fit and val-only selection required')
    if (Path(plan['experiment_id']).name != plan['experiment_id'] or plan['experiment_id'] in ('', '.', '..')
            or plan['run_directory'] != f"results/ablations/{plan['experiment_id']}"):
        raise ValueError('A separate experiment ID and output directory are required')


def preflight(root, source_run):
    """Pin references and input bytes; never open train masks or test data."""
    saved = cam.read_json(source_run/'experiment.json')['signature']
    base, protocol = saved['base'], saved['plan']
    cam.validate_plan(protocol, base)
    references, provenance = cam.preflight(protocol, base, root)
    files = provenance['files']

    def pin(path):
        files[str(path.resolve())] = sha256(path)
        return cam.read_json(path) if path.suffix == '.json' else None

    pin(source_run/'experiment.json')
    # Preprocessing may change; evaluation formulas must remain the same.
    for name in ('src/evaluation/spatial.py', 'src/evaluation/classification.py'):
        if saved['code'][name] != sha256(CODE_ROOT/name):
            raise ValueError(f'Evaluation implementation differs from baseline: {name}')
    name = 'src/pipeline/artifacts.py'
    original_code = source_run/'implementation'/name
    pin(original_code)
    if sha256(original_code) != saved['code'][name]:
        raise ValueError('Original saved implementation changed')
    def formulas(path):
        return {node.name: ast.dump(node, include_attributes=False)
                for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)
                and node.name in ('aggregate_spatial', 'spatial_record')}
    if formulas(original_code) != formulas(CODE_ROOT/name):
        raise ValueError('Spatial aggregation implementation differs from baseline')
    marker = pin(source_run/'completed/comparison.json')
    if marker['files'] != cam.tree_hashes(source_run/'comparison_val'):
        raise ValueError('Original CAM comparison is incomplete or modified')
    comparison = pin(source_run/'comparison_val/comparison.json')
    old_results = {(r['branch'], r['condition']): r for r in comparison['results']}
    datasets = {s: dataset(base, root, s) for s in ('train', 'val')}
    check_partitions({s: d.rows for s, d in datasets.items()})
    for split, ds in datasets.items():
        pin(root/base['manifests'][split])
        for row in ds.rows:
            # GT files are permitted only for validation. Train mask paths are never resolved.
            for kind in (('image', 'mask') if split == 'val' else ('image',)):
                path = relative_file(root, row[kind+'_path'])
                pin(path)
                expected = row.get(kind+'_file_sha256')
                if expected and files[str(path.resolve())] != expected:
                    raise ValueError(f'Admitted {kind} changed: {row["sample_id"]}')
    if base.get('data_admission'):
        pin(root/base['data_admission']['path'])
    configs, budget = {}, None
    for branch, spec in base['branches'].items():
        state = torch.load(root/spec['checkpoint'], map_location='cpu', weights_only=False)
        cfg = copy.deepcopy(state['config'])
        for split in ('train', 'val'):
            check_checkpoint_data(state, dict(base, _root=str(root)), split)
        del state
        validate_config(cfg)
        if cfg['model'] != branch or cfg.get('class_balance') is not None:
            raise ValueError('Expected original unweighted classifier checkpoint')
        keys = ('seed', 'epochs', 'batch_size', 'optimizer', 'learning_rate', 'weight_decay',
                'scheduler', 'early_stopping', 'checkpoint_metric', 'pretrained', 'loss',
                'threshold', 'device', 'threads', 'num_workers', 'augmentation')
        current = {k: cfg.get(k) for k in keys}
        if budget is not None and current != budget:
            raise ValueError('Original classifier budgets differ between branches')
        budget = current
        if cfg['seed'] != base['seed'] or cfg['threshold'] != base['classification_threshold']:
            raise ValueError('Classifier seed/threshold differs from original pipeline')
        configs[branch] = cfg
        original = root/protocol['baseline_run']/branch
        for name in ('classification.json', 'classification_by_dataset.json'):
            path = original/'maps_val'/name
            if path.exists():
                pin(path)
        seg = pin(original/'segmentation_val/summary.json')
        if (seg['split'] != 'val' or seg['branch'] != branch
                or seg['evaluation_manifest_sha256'] != provenance['validation_manifest_sha256']
                or seg['config']['segmentation'] != base['segmentation']
                or seg['config']['preprocessing'] != base['preprocessing']):
            raise ValueError('Original segmentation comparison protocol differs')
        for condition in protocol['conditions']:
            directory = source_run/branch/condition['id']
            for suffix in ('', '_fixed'):
                report = pin(directory/f'localization_val{suffix}/summary.json')
                if (report['split'] != 'val' or report['branch'] != branch
                        or report['source_manifest_sha256'] != provenance['validation_manifest_sha256']):
                    raise ValueError('Original CAM report differs from validation population')
                if not suffix:
                    cam.assert_reproduced({k: report[k] for k in cam.METRICS},
                        old_results[branch, condition['id']], protocol['metric_tolerance'])
    return base, protocol, configs, dict(files=files), references


class TrainingStages(cam.Stages):
    def train(self, key, directory, action):
        """Continue the last atomic epoch; recover a completed last.pt before marking success."""
        marker = self.output/'completed'/f'{key}.json'
        if marker.exists() or not (directory/'last.pt').exists():
            return self.execute(key, directory, lambda: action(False))
        if not self.resume:
            raise FileExistsError(directory)
        started = time.perf_counter()
        print(f'Reanudando entrenamiento desde last.pt: {key}', flush=True)
        action(True)
        write_json(marker, dict(files=cam.tree_hashes(directory), seconds=time.perf_counter()-started,
                               resumed_from_last_checkpoint=True))


def save_config(path, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if cam.read_json(path) != cfg:
            raise ValueError(f'Effective configuration changed: {path}')
    else:
        write_json(path, cfg)


def effective_classifier(cfg, plan, preprocessing, balance, branch):
    result = copy.deepcopy(cfg)
    result.update(preprocessing=copy.deepcopy(preprocessing), class_balance=copy.deepcopy(balance),
                  preprocessing_experiment='source_standardize_v1',
                  experiment_id=f"{plan['experiment_id']}/{branch}/classifier")
    return result


def evaluate_condition(stages, cfg, branch, directory, root, fixed_threshold):
    key = branch+'_'+directory.name
    maps, calibration = directory/'maps_val', directory/'calibration'
    stages.execute(key+'_maps', maps, lambda: generate(cfg, branch, 'val', root, maps))
    stages.execute(key+'_calibration', calibration, lambda: calibrate(maps, root, calibration))
    for suffix in ('', '_fixed'):
        cal = calibration
        if suffix:
            cal = directory/'calibration_fixed'
            def fixed():
                selected = cam.read_json(calibration/'threshold.json')
                selected.update(threshold=fixed_threshold, criterion='fixed_original_validation_threshold',
                                tie_break=None)
                cal.mkdir()
                write_json(cal/'threshold.json', selected)
            stages.execute(key+'_calibration_fixed', cal, fixed)
        pseudo, report = directory/('pseudo_val'+suffix), directory/('localization_val'+suffix)
        stages.execute(key+'_pseudo'+suffix, pseudo, lambda: materialize(maps, cal/'threshold.json', pseudo))
        stages.execute(key+'_evaluate'+suffix, report, lambda: evaluate(pseudo, root, report))


def comparison_rows(branch, condition, stage, old, new, metrics, source='all'):
    result = []
    for metric in metrics:
        a, b = old[metric], new[metric]
        result.append(dict(branch=branch, condition=condition, stage=stage, dataset=source,
            metric=metric, baseline=a, variant=b,
            delta=None if a is None or b is None else b-a,
            delta_pp=None if a is None or b is None or metric in ('tn', 'fp', 'fn', 'tp') else 100*(b-a),
            baseline_threshold=old.get('threshold'), variant_threshold=new.get('threshold')))
    if set(old.get('by_dataset', {})) != set(new.get('by_dataset', {})):
        raise ValueError('Compared evaluation sources differ')
    for source in new.get('by_dataset', {}):
        result += comparison_rows(branch, condition, stage, old['by_dataset'][source],
                                  new['by_dataset'][source], metrics, source)
    return result


def report(output, root, source_run, base, protocol, destination, full=False):
    records, selection = [], {}
    for branch in base['branches']:
        old_dir = root/protocol['baseline_run']/branch
        new_dir = output/branch/'gradcam_original/maps_val'
        old_class = cam.read_json(old_dir/'maps_val/classification.json')
        new_class = cam.read_json(new_dir/'classification.json')
        for folder, value in ((old_dir/'maps_val', old_class), (new_dir, new_class)):
            if (folder/'classification_by_dataset.json').exists():
                value['by_dataset'] = cam.read_json(folder/'classification_by_dataset.json')
        records += comparison_rows(branch, '', 'classification', old_class, new_class, CLASS_METRICS)
        candidates = []
        for condition in protocol['conditions']:
            name = condition['id']
            for suffix in ('', '_fixed'):
                old = cam.read_json(source_run/branch/name/f'localization_val{suffix}/summary.json')
                new = cam.read_json(output/branch/name/f'localization_val{suffix}/summary.json')
                if suffix and old['threshold'] != new['threshold']:
                    raise ValueError('Fixed-threshold comparison must use the identical old threshold')
                records += comparison_rows(branch, name, 'pseudo_labels'+suffix, old, new, cam.METRICS)
                if not suffix:
                    candidates.append(dict(condition=name, macro_iou_positive=new['macro_iou_positive'],
                                           threshold=new['threshold']))
        # Python max retains first item on exact ties, as predeclared in the plan.
        selection[branch] = max(candidates, key=lambda r: r['macro_iou_positive'])
        if full:
            old = cam.read_json(old_dir/'segmentation_val/summary.json')
            new = cam.read_json(output/branch/'segmentation_val/summary.json')
            records += comparison_rows(branch, selection[branch]['condition'], 'segmentation', old, new, cam.METRICS)
    destination.mkdir()
    write_rows(destination/'comparison.csv', records)
    write_json(destination/'comparison.json', dict(split='val', test_evaluated=False, results=records,
               combined_intervention=True, selection_and_evaluation_use_same_validation_set=True))
    write_json(destination/'selection.json', dict(criterion='macro_iou_positive_validation',
        tie_break='source_condition_order', branches=selection))
    body = ['<!doctype html><html lang="es"><meta charset="utf-8"><title>Comparación del experimento</title>',
        '<style>body{font-family:system-ui;margin:24px}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ccc}th{background:#eee}</style>',
        '<h1>Estandarización + balanceo: validación</h1>',
        '<p>Compara el mismo CAM antes y después del cambio de entrenamiento. Los umbrales fijos son los del Grad-CAM original anterior. '
        'El resultado final de segmentación incluye también la selección de CAM y el nuevo preprocesamiento. '
        'Esta prueba conjunta no separa el efecto de normalización del balanceo. '
        'Se usa validación para seleccionar; test no fue evaluado. Una semilla no demuestra superioridad general.</p>',
        '<p><a href="comparison.csv">Todas las métricas y resultados por fuente (CSV)</a> · '
        '<a href="comparison.json">JSON</a> · <a href="selection.json">Selección de CAM</a></p>']
    for stage, metric in [('classification', 'f1'), ('pseudo_labels', 'macro_iou_positive'),
                           ('pseudo_labels_fixed', 'macro_iou_positive'), ('segmentation', 'macro_iou_positive')]:
        rows = [r for r in records if r['stage'] == stage and r['metric'] == metric and r['dataset'] == 'all']
        if not rows:
            continue
        body.append(f'<h2>{stage}: {metric} (%)</h2><table><tr><th>Rama</th><th>CAM</th><th>Antes</th><th>Ahora</th><th>Cambio (pp)</th></tr>')
        for r in rows:
            body.append(f'<tr><td>{html.escape(r["branch"])}</td><td>{html.escape(r["condition"])}</td>'
                        f'<td>{100*r["baseline"]:.3f}</td><td>{100*r["variant"]:.3f}</td><td>{r["delta_pp"]:+.3f}</td></tr>')
        body.append('</table>')
        print(f'\n{stage}: {metric} (%) — antes / ahora / cambio (pp)', flush=True)
        for r in rows:
            print(f'{r["branch"]:12} {r["condition"]:23} {100*r["baseline"]:8.3f} '
                  f'{100*r["variant"]:8.3f} {r["delta_pp"]:+8.3f}', flush=True)
    body.append('</html>')
    (destination/'index.html').write_text('\n'.join(body))
    print(f'Informe listo: {destination}/index.html', flush=True)
    for branch, chosen in selection.items():
        print(f'{branch}: {chosen["condition"]}, IoU pseudo val={100*chosen["macro_iou_positive"]:.3f}%, umbral={chosen["threshold"]}', flush=True)


def run(plan_path, root, source_run, resume=False, through='full', output=None):
    root, source_run, plan_path = Path(root).resolve(), Path(source_run).resolve(), Path(plan_path).resolve()
    plan = cam.read_json(plan_path)
    validate_plan(plan)
    output = Path(output or CODE_ROOT/plan['run_directory']).resolve()
    if through not in ('localization', 'full'):
        raise ValueError('Unknown completion stage')
    if output.exists() and not resume:
        raise FileExistsError(f'Salida conservada: {output}; use --resume para continuarla')
    if resume and not (output/'experiment.json').exists():
        raise ValueError('Resume requires an initialized experiment')
    print('Verificando datos de train/val y resultados anteriores...', flush=True)
    base, protocol, classifiers, provenance, refs = preflight(root, source_run)
    protected = [source_run, root/protocol['baseline_run'], root/'data', root/'splits']
    if any(output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output) for p in protected):
        raise ValueError('Output overlaps original inputs/results')
    env = environment(setup(base['seed'], base['threads'], base['device']))
    implementation = [p for folder, glob in [('src', '*.py'), ('tests', '*.py'), ('configs', '*.json'),
                                             ('scripts', '*.sh'), ('scripts', '*.py')]
                      for p in sorted((CODE_ROOT/folder).rglob(glob))]
    implementation += [CODE_ROOT/'requirements.txt', CODE_ROOT/'docs/REPRODUCIBILIDAD.md']
    # Local assistant instructions are optional and are not distributed with the code.
    if (CODE_ROOT/'AGENTS.md').is_file():
        implementation.append(CODE_ROOT/'AGENTS.md')
    signature = dict(plan=plan, base=base, cam_protocol=protocol, classifier_configs=classifiers,
        source_run=str(source_run), data_root=str(root), provenance=provenance,
        code={str(p.relative_to(CODE_ROOT)): sha256(p) for p in implementation},
        runtime={k: env[k] for k in ('device', 'cuda', 'hardware', 'versions')})
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with (output/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if cam.read_json(output/'experiment.json')['signature'] != signature:
                raise ValueError('Code, inputs, baseline, configuration or runtime changed; use a new experiment')
        else:
            write_json(output/'experiment.json', dict(experiment_id=plan['experiment_id'], signature=signature,
                environment=env, test_enabled=False, training_targets='image_labels_then_pseudo_masks'))
            for path in implementation:
                target = output/'implementation'/path.relative_to(CODE_ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
            shutil.copy2(plan_path, output/'implementation/experiment_plan.json')
        with (output/'run.log').open('a', buffering=1) as log:
            with contextlib.redirect_stdout(cam.Tee(sys.stdout, log)), contextlib.redirect_stderr(cam.Tee(sys.stderr, log)), cam.log_errors():
                stages = TrainingStages(output, resume)
                fitting = output/'training_inputs'
                stages.execute('training_inputs', fitting, lambda: fit_training_inputs(base, root, fitting))
                prep, balance = cam.read_json(fitting/'preprocessing.json'), cam.read_json(fitting/'class_balance.json')
                pipeline = copy.deepcopy(base)
                pipeline.update(preprocessing=prep, preprocessing_experiment='source_standardize_v1')
                for branch in base['branches']:
                    pipeline['branches'][branch]['checkpoint'] = str(output/branch/'classifier/best.pt')
                cam_plan = dict(protocol, experiment_id=plan['experiment_id'], run_directory=plan['run_directory'])
                for branch in base['branches']:
                    cfg = effective_classifier(classifiers[branch], plan, prep, balance, branch)
                    save_config(output/'effective_configs'/f'{branch}_classifier.json', cfg)
                    print(f'\nClasificador {branch}: {cfg["epochs"]} épocas', flush=True)
                    stages.train(branch+'_classifier', output/branch/'classifier',
                        lambda again: run_experiment(cfg, root, output/branch/'classifier', again, allow_completed=True))
                    reference = None
                    for condition in protocol['conditions']:
                        cfg = cam.effective_config(pipeline, cam_plan, branch, condition)
                        directory = output/branch/condition['id']
                        save_config(directory/'config.json', cfg)
                        print(f'CAM {branch}: {condition["id"]}', flush=True)
                        evaluate_condition(stages, cfg, branch, directory, root, refs[branch]['calibration']['threshold'])
                        if reference is None:
                            meta, rows = load_artifact(directory/'maps_val', 'maps')
                            reference = dict(metadata=meta, rows=rows)
                        diag = cam.map_diagnostics(directory/'maps_val', reference, protocol['probability_tolerance'])
                        save_config(directory/'diagnostics.json', diag)
                stages.execute('report_localization', output/'report_localization',
                    lambda: report(output, root, source_run, base, protocol, output/'report_localization'))
                if through == 'localization':
                    return output
                choices = cam.read_json(output/'report_localization/selection.json')['branches']
                for branch, chosen in choices.items():
                    directory = output/branch/chosen['condition']
                    cfg = cam.read_json(directory/'config.json')
                    maps, pseudo = directory/'maps_train', directory/'pseudo_train'
                    stages.execute(branch+'_maps_train', maps, lambda: generate(cfg, branch, 'train', root, maps))
                    stages.execute(branch+'_pseudo_train', pseudo,
                        lambda: materialize(maps, directory/'calibration/threshold.json', pseudo))
                    segmenter, evaluation = output/branch/'segmenter', output/branch/'segmentation_val'
                    print(f'\nSegmentador {branch}: {cfg["segmentation"]["epochs"]} épocas, CAM={chosen["condition"]}', flush=True)
                    stages.train(branch+'_segmenter', segmenter,
                        lambda again: train_segmenter(cfg, root, pseudo, segmenter, again, allow_completed=True))
                    stages.execute(branch+'_segmentation_val', evaluation,
                        lambda: evaluate_checkpoint(segmenter/'best.pt', root, 'val', evaluation))
                stages.execute('report_full', output/'report',
                    lambda: report(output, root, source_run, base, protocol, output/'report', full=True))
                print(f'Completado. Resultados separados: {output}. Test no evaluado.', flush=True)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=str(CODE_ROOT/'configs/experiments/l4s_roy_14_v1/standardize_class_balance.json'))
    p.add_argument('--root', required=True, help='Original repository with data and baseline checkpoints')
    p.add_argument('--source-run', required=True, help='Completed original four-condition CAM ablation')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--through', choices=['localization', 'full'], default='full')
    a = p.parse_args()
    run(a.config, a.root, a.source_run, a.resume, a.through)


if __name__ == '__main__':
    main()

"""Validation-only CAM method/layer ablation. Never trains or evaluates test."""
import argparse
import contextlib
import copy
import fcntl
import json
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.pipeline.artifacts import (dataset, environment, load_artifact, load_arrays,
                                    sha256, setup, write_rows)
from src.pipeline.maps import generate
from src.pipeline.pseudo import calibrate, materialize, evaluate
from src.pseudo_labels.masks import training_gate
from src.training.train import write_json


METRICS = ('macro_iou_positive', 'macro_dice_positive', 'micro_iou', 'micro_dice',
           'pixel_precision', 'pixel_recall', 'pixel_f1', 'negative_false_region_rate')
CODE_ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(Path(path).read_text())


def validate_plan(plan, base):
    if (plan['split'] != 'val' or plan['experiment_type'] != 'validation_localization_ablation'
            or plan['training_enabled_in_runner'] is not False
            or plan['segmentation_enabled_in_runner'] is not False
            or plan['prior_ablation_applied'] is not False):
        raise ValueError('This ablation is validation only, with no training or prior label-gate change')
    expected = [('gradcam_original', 'gradcam', 'original'),
                ('layercam_original', 'layercam', 'original'),
                ('gradcam_intermediate', 'gradcam', 'intermediate'),
                ('layercam_intermediate', 'layercam', 'intermediate')]
    if [(c['id'], c['method'], c['layer_set']) for c in plan['conditions']] != expected:
        raise ValueError('Expected the explicit two-method by two-layer design')
    if plan['reference_condition'] != 'gradcam_original':
        raise ValueError('Reference must be the original Grad-CAM condition')
    if (training_gate(base) != 'predicted_presence' or base['pseudo_labels']['refinement'] != 'none'
            or set(base['branches']) != set(plan['intermediate_layers'])
            or any(s['method'] != 'gradcam' for s in base['branches'].values())):
        raise ValueError('Use the original Grad-CAM baseline with predicted presence and no refinement')
    if (plan['transformer_layercam_policy'] != 'experimental_spatial_feature_adaptation'
            or plan['threshold_policy'] != 'same_validation_grid_per_condition_and_fixed_original_threshold'):
        raise ValueError('Explicit Transformer adaptation and common threshold policies required')
    for key in ('probability_tolerance', 'metric_tolerance'):
        if not np.isfinite(plan[key]) or not 0 <= plan[key] <= 1e-4:
            raise ValueError('Invalid reproduction tolerance')
    if (Path(plan['experiment_id']).name != plan['experiment_id']
            or plan['experiment_id'] in ('', '.', '..')
            or plan['run_directory'] != f"results/ablations/{plan['experiment_id']}"):
        raise ValueError('Use a unique experiment ID and its own results/ablations directory')


def preflight(plan, base, root):
    """Read only original validation artifacts/checkpoints and immutable manifests."""
    ds = dataset(base, root, 'val')
    val_hash = sha256(root/base['manifests']['val'])
    references, sources = {}, {}
    baseline = root/plan['baseline_run']
    for branch, spec in base['branches'].items():
        directory = baseline/branch
        meta, rows = load_artifact(directory/'maps_val', 'maps')
        threshold = read_json(directory/'calibration/threshold.json')
        report = read_json(directory/'localization_val/summary.json')
        if (meta['branch'] != branch or meta['split'] != 'val'
                or meta['source_manifest_sha256'] != val_hash
                or meta['checkpoint_sha256'] != sha256(root/spec['checkpoint'])
                or meta['method'] != spec['method'] or meta['target_layer'] != spec['target_layer']):
            raise ValueError(f'Baseline maps/checkpoint mismatch: {branch}')
        for key in ('preprocessing', 'image_size', 'dataset', 'source_datasets', 'seed',
                    'classification_threshold', 'manifests', 'pseudo_labels'):
            if meta['config'].get(key) != base.get(key):
                raise ValueError(f'Baseline input/protocol differs: {branch}/{key}')
        if (len(rows) != len(ds.rows) or any(any(r.get(k) != v for k, v in source.items())
                for r, source in zip(rows, ds.rows))):
            raise ValueError(f'Baseline validation sample identities differ: {branch}')
        if (threshold['stage'] != 'calibration' or threshold['branch'] != branch
                or threshold['checkpoint_sha256'] != meta['checkpoint_sha256']
                or threshold['validation_manifest_sha256'] != val_hash
                or threshold['maps_manifest_sha256'] != meta['manifest_sha256']
                or threshold['method'] != spec['method'] or threshold['target_layer'] != spec['target_layer']
                or threshold['classification_threshold'] != base['classification_threshold']
                or threshold['preprocessing'] != base['preprocessing'] or threshold['refinement'] != 'none'
                or [p['threshold'] for p in threshold['curve']] != sorted(base['pseudo_labels']['threshold_grid'])):
            raise ValueError(f'Baseline calibration differs: {branch}')
        if (report['branch'] != branch or report['split'] != 'val'
                or report['source_manifest_sha256'] != val_hash
                or report['threshold'] != threshold['threshold']):
            raise ValueError(f'Baseline localization report differs: {branch}')
        references[branch] = dict(metadata=meta, rows=rows, calibration=threshold, report=report)
        for path in (directory/'maps_val/metadata.json', directory/'maps_val/manifest.csv',
                     directory/'calibration/threshold.json', directory/'localization_val/summary.json',
                     root/spec['checkpoint']):
            sources[str(path.resolve())] = sha256(path)
    return references, dict(files=sources, validation_manifest_sha256=val_hash)


def effective_config(base, plan, branch, condition):
    cfg = copy.deepcopy(base)
    cfg['experiment_id'] = f"{plan['experiment_id']}/{branch}/{condition['id']}"
    cfg['run_directory'] = f"{plan['run_directory']}/{branch}/{condition['id']}"
    cfg['branches'][branch]['method'] = condition['method']
    if condition['layer_set'] == 'intermediate':
        cfg['branches'][branch]['target_layer'] = plan['intermediate_layers'][branch]
    return cfg


def tree_hashes(directory):
    return {str(p.relative_to(directory)): sha256(p) for p in sorted(directory.rglob('*')) if p.is_file()}


class Stages:
    def __init__(self, output, resume):
        self.output, self.resume = output, resume
        (output/'completed').mkdir(exist_ok=True)

    def execute(self, key, directory, action):
        marker = self.output/'completed'/f'{key}.json'
        if marker.exists():
            if read_json(marker)['files'] != tree_hashes(directory):
                raise ValueError(f'Completed stage artifacts changed: {key}')
            print(f'Etapa conservada: {key}', flush=True)
            return
        if directory.exists():
            if not self.resume:
                raise FileExistsError(directory)
            archived = directory.with_name(directory.name + '.interrupted_' +
                                          datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
            directory.rename(archived)
            print(f'Etapa incompleta conservada en {archived}', flush=True)
        started = time.perf_counter()
        action()
        write_json(marker, dict(files=tree_hashes(directory), seconds=time.perf_counter()-started))


def map_diagnostics(directory, reference, tolerance):
    meta, rows = load_artifact(directory, 'maps')
    if ([r['sample_id'] for r in rows] != [r['sample_id'] for r in reference['rows']]
            or meta['checkpoint_sha256'] != reference['metadata']['checkpoint_sha256']
            or meta['source_manifest_sha256'] != reference['metadata']['source_manifest_sha256']):
        raise ValueError('Ablation changed the classifier or validation samples')
    original = np.array([float(r['probability']) for r in reference['rows']])
    actual = np.array([float(r['probability']) for r in rows])
    delta = float(np.max(np.abs(actual-original)))
    cut = meta['config']['classification_threshold']
    if (not np.isfinite(actual).all() or not np.isfinite(original).all() or delta > tolerance
            or not np.array_equal(actual >= cut, original >= cut)):
        raise ValueError('Classification predictions changed during a localization-only ablation')
    grids, constants = set(), 0
    for row in rows:
        arrays = load_arrays(directory, row)
        grids.add(tuple(arrays['signed_native'].shape))
        constants += int(arrays['normalized'].max() == arrays['normalized'].min())
    if len(grids) != 1:
        raise ValueError('Unexpected varying native map geometry')
    h, w = next(iter(grids))
    return dict(native_height=h, native_width=w, constant_maps=constants,
                max_probability_difference=delta, spatial_adapter=meta['spatial_adapter'],
                transformer_layercam_experimental=meta['transformer_layercam_experimental'])


def assert_reproduced(actual, original, tolerance):
    for key in METRICS:
        a, b = actual[key], original[key]
        if ((a is None) != (b is None)
                or (a is not None and (not np.isfinite([a, b]).all() or abs(a-b) > tolerance))):
            raise ValueError(f'Original Grad-CAM was not reproduced: {key}: {b} -> {a}')
    if set(actual.get('by_dataset', {})) != set(original.get('by_dataset', {})):
        raise ValueError('Baseline evaluation sources differ')
    for source in actual.get('by_dataset', {}):
        assert_reproduced(actual['by_dataset'][source], original['by_dataset'][source], tolerance)


def comparison(output, base, plan, references):
    records, by_source = [], []
    for branch in base['branches']:
        reports = {c['id']: read_json(output/branch/c['id']/'localization_val/summary.json')
                   for c in plan['conditions']}
        for c in plan['conditions']:
            directory = output/branch/c['id']
            current = reports[c['id']]
            fixed = read_json(directory/'localization_val_fixed/summary.json')
            diag = read_json(directory/'diagnostics.json')
            ref = references[branch]['report']
            same_layer_gradcam = reports[f"gradcam_{c['layer_set']}"]
            same_method_original = reports[f"{c['method']}_original"]
            row = dict(branch=branch, condition=c['id'], method=c['method'],
                target_layer=read_json(directory/'config.json')['branches'][branch]['target_layer'],
                **diag, threshold=current['threshold'], baseline_threshold=ref['threshold'],
                baseline_macro_iou_positive=ref['macro_iou_positive'],
                delta_baseline_pp=100*(current['macro_iou_positive']-ref['macro_iou_positive']),
                delta_method_same_layer_pp=100*(current['macro_iou_positive']-same_layer_gradcam['macro_iou_positive']),
                delta_layer_same_method_pp=100*(current['macro_iou_positive']-same_method_original['macro_iou_positive']),
                fixed_threshold_macro_iou_positive=fixed['macro_iou_positive'],
                fixed_threshold_delta_baseline_pp=100*(fixed['macro_iou_positive']-ref['macro_iou_positive']),
                **{k: current[k] for k in METRICS})
            records.append(row)
            for source, source_report in current.get('by_dataset', {}).items():
                source_ref = ref['by_dataset'][source]
                by_source.append(dict(branch=branch, condition=c['id'], dataset=source,
                    threshold=current['threshold'], baseline_threshold=ref['threshold'],
                    baseline_macro_iou_positive=source_ref['macro_iou_positive'],
                    delta_baseline_pp=100*(source_report['macro_iou_positive']-source_ref['macro_iou_positive']),
                    fixed_threshold_macro_iou_positive=fixed['by_dataset'][source]['macro_iou_positive'],
                    **{k: source_report[k] for k in METRICS}))
    destination = output/'comparison_val'
    destination.mkdir()
    write_rows(destination/'comparison.csv', records)
    if by_source:
        write_rows(destination/'comparison_by_dataset.csv', by_source)
    write_json(destination/'comparison.json', dict(results=records, plan=plan, split='val',
        stage='localization_pseudo_labels', networks_trained=False, test_evaluated=False,
        interpretation='Development-set comparison; thresholds are selected on this same validation set. '
                       'Single seed, experimental Transformer adapters; not final segmentation or family superiority.'))


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


@contextlib.contextmanager
def log_errors():
    try:
        yield
    except Exception:
        traceback.print_exc()
        raise


def run(plan_path, root, resume=False, output=None):
    plan_path, root = Path(plan_path).resolve(), Path(root).resolve()
    plan = read_json(plan_path)
    base_path = CODE_ROOT/plan['base_config']
    base = read_json(base_path)
    validate_plan(plan, base)
    output = Path(output or plan['run_directory']).resolve()
    if output.is_relative_to((root/plan['baseline_run']).resolve()):
        raise ValueError('Ablation output must be separate from the baseline')
    if output.exists() and not resume:
        raise FileExistsError(f'Salida conservada: {output}. Use --resume for this exact experiment.')
    if resume and not (output/'experiment.json').is_file():
        raise ValueError('Resume needs an initialized experiment')
    references, provenance = preflight(plan, base, root)
    env = environment(setup(base['seed'], base['threads'], base['device']))
    implementation = list(sorted((CODE_ROOT/'src').rglob('*.py'))) + list(sorted((CODE_ROOT/'tests').rglob('*.py')))
    implementation += list(sorted((CODE_ROOT/'configs').rglob('*.json')))
    implementation += [CODE_ROOT/'scripts/run_cam_ablation.sh', CODE_ROOT/'requirements.txt']
    signature = dict(plan=plan, base=base, provenance=provenance,
                     code={str(p.relative_to(CODE_ROOT)): sha256(p) for p in implementation},
                     runtime={k: env[k] for k in ('device', 'cuda', 'hardware', 'versions')})
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with (output/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if read_json(output/'experiment.json')['signature'] != signature:
                raise ValueError('Code, configuration, baseline or environment changed; create a new experiment')
        else:
            write_json(output/'experiment.json', dict(experiment_id=plan['experiment_id'],
                environment=env, signature=signature, data_root=str(root), networks_trained=False))
            for path in implementation:
                target = output/'implementation'/path.relative_to(CODE_ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
            shutil.copy2(plan_path, output/'implementation/experiment_plan.json')
            shutil.copy2(base_path, output/'implementation/baseline_config.json')
            write_json(output/'baseline_reference.json', {
                b: {k: v for k, v in r.items() if k != 'rows'} for b, r in references.items()})
        with (output/'run.log').open('a', buffering=1) as log:
            with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)), log_errors():
                stages = Stages(output, resume)
                for branch in base['branches']:
                    for condition in plan['conditions']:
                        key = f"{branch}_{condition['id']}"
                        directory = output/branch/condition['id']
                        directory.mkdir(parents=True, exist_ok=True)
                        cfg = effective_config(base, plan, branch, condition)
                        config_path = directory/'config.json'
                        if config_path.exists() and read_json(config_path) != cfg:
                            raise ValueError('Effective configuration changed')
                        if not config_path.exists():
                            write_json(config_path, cfg)
                        print(f'\n{branch}: {condition["id"]}; solo mapas y validación', flush=True)
                        maps, calibration = directory/'maps_val', directory/'calibration'
                        stages.execute(key+'_maps', maps, lambda: generate(cfg, branch, 'val', root, maps))
                        diag = map_diagnostics(maps, references[branch], plan['probability_tolerance'])
                        diagnostics_path = directory/'diagnostics.json'
                        if diagnostics_path.exists() and read_json(diagnostics_path) != diag:
                            raise ValueError('Saved map diagnostics changed')
                        if not diagnostics_path.exists():
                            write_json(diagnostics_path, diag)
                        stages.execute(key+'_calibration', calibration, lambda: calibrate(maps, root, calibration))
                        for suffix in ('', '_fixed'):
                            cal_dir = calibration
                            if suffix:
                                cal_dir = directory/'calibration_fixed'
                                def fixed_calibration():
                                    fixed = read_json(calibration/'threshold.json')
                                    fixed.update(threshold=references[branch]['calibration']['threshold'],
                                        criterion='fixed_original_validation_threshold', tie_break=None,
                                        original_calibration=references[branch]['calibration'])
                                    cal_dir.mkdir()
                                    write_json(cal_dir/'threshold.json', fixed)
                                stages.execute(key+'_calibration_fixed', cal_dir, fixed_calibration)
                            pseudo, evaluation = directory/('pseudo_val'+suffix), directory/('localization_val'+suffix)
                            stages.execute(key+'_pseudo'+suffix, pseudo,
                                lambda: materialize(maps, cal_dir/'threshold.json', pseudo))
                            stages.execute(key+'_evaluate'+suffix, evaluation, lambda: evaluate(pseudo, root, evaluation))
                        if condition['id'] == plan['reference_condition']:
                            actual = read_json(directory/'localization_val/summary.json')
                            if actual['threshold'] != references[branch]['calibration']['threshold']:
                                raise ValueError('Original validation threshold was not reproduced')
                            assert_reproduced(actual, references[branch]['report'], plan['metric_tolerance'])
                stages.execute('comparison', output/'comparison_val', lambda: comparison(output, base, plan, references))
                print('\nVALIDACIÓN DE PSEUDOETIQUETAS: IoU (%) y cambio respecto al Grad-CAM original (pp)')
                print(f'{"Rama":12} {"Condición":23} {"IoU":>8} {"Cambio":>9} {"Umbral":>8}')
                for row in read_json(output/'comparison_val/comparison.json')['results']:
                    print(f'{row["branch"]:12} {row["condition"]:23} {100*row["macro_iou_positive"]:8.3f} '
                          f'{row["delta_baseline_pp"]:+9.3f} {row["threshold"]:8.2f}')
                print(f'Resultados: {output}/comparison_val. No se entrenaron redes ni se evaluó test.')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/l4s_roy_14_v1/cam_ablation.json')
    parser.add_argument('--root', required=True, help='Original data/checkpoint/baseline repository, read only')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.config, args.root, args.resume)


if __name__ == '__main__':
    main()

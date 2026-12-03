"""Complete historical proposals 2/3 and compare all four frozen protocols."""
import argparse
import contextlib
import copy
import fcntl
import html
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from src.pipeline import cam_ablation as cam, final_test, standardize_balance as sb
from src.pipeline.artifacts import (aggregate_spatial, dataset, environment, load_artifact,
                                    setup, sha256, write_rows)
from src.pipeline.maps import generate
from src.pipeline.pseudo import materialize, evaluate
from src.segmentation.train import train as train_segmenter, evaluate_checkpoint
from src.training.train import write_json

CODE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = CODE_ROOT/'configs/experiments/l4s_roy_14_v1/complete_proposals.json'
PROPOSALS = ('original', 'train_image_labels', 'cam_only', 'standardize_balance_cam')
LABELS = ('Original', '2: etiquetas de train', '3: solo CAM seleccionado', '4: estandarización + balanceo + CAM')


def validate_plan(plan):
    required = dict(experiment_type='completion_of_existing_proposals', classifier_training=False,
        proposal2_training=False, proposal3_segmenters='one_per_branch_same_baseline_budget',
        cam_selection='macro_iou_positive_validation', cam_tie_break='original_condition_order',
        cam_test_conditions='all_four_preexisting_conditions',
        threshold_policies=['validation_selected','fixed_original_validation_threshold'],
        recalibration=False, test_previously_observed=True, report_all_proposals=True)
    if any(plan.get(k) != v for k,v in required.items()):
        raise ValueError('Expected frozen historical proposals and validation-only selection')
    if Path(plan['experiment_id']).name != plan['experiment_id'] or plan['experiment_id'] in ('','.','..'):
        raise ValueError('Invalid experiment ID')


def preflight(root, label_run, cam_run, variant_run, previous_test):
    # Fail early if the historical proposal is unavailable; never retrain it implicitly.
    source_base = cam.read_json(cam_run/'experiment.json')['signature']['base']
    for branch in source_base['branches']:
        checkpoint = label_run/branch/'segmenter/best.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Falta checkpoint de propuesta 2: {checkpoint}. Ajuste PROPOSAL_LABEL_RUN.')
    # Existing checks bind original CAM results to original train/val images and weights.
    base, protocol, _, provenance, _ = sb.preflight(root, cam_run)
    _, previous_frozen, test_sources = final_test.preflight(root, variant_run)
    if (set(previous_frozen['baseline']) != set(base['branches'])
            or any(spec['config'] != base for spec in previous_frozen['baseline'].values())):
        raise ValueError('Historical CAM experiment and previous test use different baselines')
    files = dict(provenance['files'], **test_sources)

    def pin(path):
        path = Path(path).resolve()
        files[str(path)] = sha256(path)
        return cam.read_json(path) if path.suffix == '.json' else None

    def completed(run, key, directory, names):
        record = pin(run/'completed'/f'{key}.json')['files']
        for name in names:
            path = directory/name
            pin(path)
            if record.get(name) != files[str(path.resolve())]:
                raise ValueError(f'Completed source changed: {key}/{name}')

    previous = pin(previous_test/'experiment.json')
    if (previous.get('split') != 'test' or previous.get('training_enabled') is not False
            or previous['signature']['frozen'] != previous_frozen):
        raise ValueError('Previous test does not match frozen baseline and combined variant')
    for path, digest in previous['signature']['source_sha256'].items():
        if path in files and files[path] != digest:
            raise ValueError(f'Previous test source changed: {path}')
    for name,digest in previous['signature']['code_sha256'].items():
        if sha256(CODE_ROOT/name) != digest:
            raise ValueError(f'Numerical code changed since previous test: {name}')
    completed(previous_test,'report',previous_test/'report',
              ['comparison.json','comparison.csv','frozen_protocol.json','index.html'])
    for side, branches in previous_frozen.items():
        for branch,spec in branches.items():
            directory = previous_test/side/branch
            names = list(final_test.REPORT_FILES)
            if base.get('source_datasets'):
                names.append('maps_test/classification_by_dataset.json')
            if spec['cached_test']:
                completed(previous_test,side+'_'+branch+'_cached',directory,names)
            else:
                for stage,folder in [('maps','maps_test'),('pseudo','pseudo_test'),
                                     ('localization','localization_test'),('segmentation','segmentation_test')]:
                    completed(previous_test,side+'_'+branch+'_'+stage,directory/folder,
                              [str(Path(n).relative_to(folder)) for n in names if n.startswith(folder+'/')])

    chosen, candidates, labels = {}, {}, {}
    # No score from test participates in this loop. Every candidate existed in the old val ablation.
    for branch in base['branches']:
        candidates[branch] = {}
        for condition in protocol['conditions']:
            name=condition['id']; directory=cam_run/branch/name; key=branch+'_'+name
            cfg=pin(directory/'config.json')
            if cfg != cam.effective_config(base,protocol,branch,condition):
                raise ValueError('Historical CAM configuration changed')
            completed(cam_run,key+'_maps',directory/'maps_val',['metadata.json','manifest.csv'])
            meta,_=load_artifact(directory/'maps_val','maps')
            if (meta['config'] != cfg or meta['checkpoint_sha256'] != sha256(root/base['branches'][branch]['checkpoint'])
                    or meta['source_manifest_sha256'] != base['manifest_sha256']['val']):
                raise ValueError('Historical CAM validation maps differ')
            for suffix in ('','_fixed'):
                cal_dir=directory/('calibration'+suffix)
                completed(cam_run,key+'_calibration'+suffix,cal_dir,['threshold.json'])
                cal=pin(cal_dir/'threshold.json')
                if (cal['stage'] != 'calibration' or cal['branch'] != branch
                        or cal['validation_manifest_sha256'] != base['manifest_sha256']['val']
                        or cal['maps_manifest_sha256'] != meta['manifest_sha256']
                        or cal['checkpoint_sha256'] != meta['checkpoint_sha256']
                        or cal['method'] != cfg['branches'][branch]['method']
                        or cal['target_layer'] != cfg['branches'][branch]['target_layer']
                        or cal['preprocessing'] != base['preprocessing']
                        or cal['classification_threshold'] != base['classification_threshold']):
                    raise ValueError('CAM calibration differs from validation protocol')
                if not suffix:
                    best=max(cal['curve'],key=lambda r:(r['macro_iou_positive'],r['threshold']))
                    if cal['criterion'] != 'macro_iou_positive_validation' or cal['threshold'] != best['threshold']:
                        raise ValueError('Validation threshold selection changed')
                elif (cal['criterion'] != 'fixed_original_validation_threshold'
                      or cal['threshold'] != previous_frozen['baseline'][branch]['threshold']):
                    raise ValueError('Fixed original validation threshold changed')
            completed(cam_run,key+'_evaluate',directory/'localization_val',['summary.json','per_sample.json'])
            score=pin(directory/'localization_val/summary.json')
            cam.assert_reproduced(score,aggregate_spatial(pin(directory/'localization_val/per_sample.json')),1e-12)
            calibration=pin(directory/'calibration/threshold.json')
            if (score['split'] != 'val' or score['branch'] != branch
                    or score['source_manifest_sha256'] != base['manifest_sha256']['val']
                    or score['threshold'] != calibration['threshold'] or score['macro_iou_positive'] is None
                    or not np.isfinite(score['macro_iou_positive'])):
                raise ValueError('Invalid historical validation score')
            candidates[branch][name]=dict(condition=name,config=cfg,
                calibration=str(directory/'calibration/threshold.json'),
                calibration_fixed=str(directory/'calibration_fixed/threshold.json'),
                threshold=calibration['threshold'],validation_iou=score['macro_iou_positive'])
        chosen[branch]=copy.deepcopy(max(candidates[branch].values(),key=lambda c:c['validation_iou']))

        # Proposal 2 must be the historical label-gate-only segmenter, never the combined model.
        segmenter=label_run/branch/'segmenter'; checkpoint=segmenter/'best.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Falta checkpoint de propuesta 2: {checkpoint}. Ajuste PROPOSAL_LABEL_RUN.')
        pin(checkpoint)
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        cfg=state['config']; expected=copy.deepcopy(base)
        expected['pseudo_labels']['train_gate']='image_label'
        def substantive(c):
            return {k:v for k,v in c.items() if k not in ('experiment_id','run_directory')}
        if (state['kind'] != 'pseudo_segmentation' or state['branch'] != branch
                or substantive(cfg) != substantive(expected)):
            raise ValueError('Proposal 2 must differ only in the training label gate')
        summary=pin(segmenter/'summary.json')
        if (summary['completed_epochs'] != base['segmentation']['epochs']
                or summary['best_epoch'] != state['epoch'] or summary['training_targets'] != 'pseudo_masks_only'):
            raise ValueError('Proposal 2 training is incomplete or checkpoint changed')
        pseudo=label_run/branch/'pseudo_train'
        pm,prows=load_artifact(pseudo,'pseudo_labels')
        for filename,provenance_key in [('metadata.json','pseudo_metadata'),('manifest.csv','pseudo_manifest')]:
            pin(pseudo/filename)
            if sha256(pseudo/filename) != state['provenance'][provenance_key]:
                raise ValueError('Proposal 2 pseudo-label provenance changed')
        train_rows=dataset(base,root,'train').rows
        if (pm['config'] != cfg or pm['split'] != 'train' or pm['branch'] != branch
                or pm['source_manifest_sha256'] != base['manifest_sha256']['train']
                or pm.get('presence_gate') != 'image_label' or pm.get('masks_opened') is not False
                or pm['calibration'] != cam.read_json(root/protocol['baseline_run']/branch/'calibration/threshold.json')
                or len(prows) != len(train_rows)
                or any(any(r.get(k) != v for k,v in t.items()) for r,t in zip(prows,train_rows))):
            raise ValueError('Proposal 2 training population, calibration or supervision changed')
        for split in ('train','val'):
            if state['provenance'][split] != base['manifest_sha256'][split]:
                raise ValueError('Proposal 2 split changed')
        val=pin(label_run/branch/'segmentation_val/summary.json')
        if (val['split'] != 'val' or val['config'] != cfg or val['checkpoint_sha256'] != sha256(checkpoint)
                or val['evaluation_manifest_sha256'] != base['manifest_sha256']['val']):
            raise ValueError('Proposal 2 checkpoint differs from historical validation evaluation')
        labels[branch]=dict(config=cfg,segmenter=str(checkpoint))
        del state
    return base,protocol,dict(selection=chosen,candidates=candidates,label_models=labels,
        previous_frozen=previous_frozen),files


def verify_classification(maps, reference, tolerance):
    meta,rows=load_artifact(maps,'maps'); old,original=load_artifact(reference,'maps')
    if (meta['split'] != 'test' or meta['source_manifest_sha256'] != old['source_manifest_sha256']
            or meta['checkpoint_sha256'] != old['checkpoint_sha256'] or len(rows) != len(original)
            or [(r['sample_id'],r['dataset'],r['label']) for r in rows] !=
               [(r['sample_id'],r['dataset'],r['label']) for r in original]):
        raise ValueError('CAM-only test population/classifier changed')
    a=np.array([float(r['probability']) for r in rows]); b=np.array([float(r['probability']) for r in original])
    threshold=meta['config']['classification_threshold']
    if np.max(np.abs(a-b)) > tolerance or not np.array_equal(a>=threshold,b>=threshold):
        raise ValueError('CAM-only experiment changed classification predictions')


def load_report(path, stage):
    report=cam.read_json(path)
    if stage == 'classification' and (path.parent/'classification_by_dataset.json').exists():
        report['by_dataset']=cam.read_json(path.parent/'classification_by_dataset.json')
    return report


def report(output, frozen, plan):
    rows,cam_rows=[],[]
    for branch,choice in frozen['selection'].items():
        original=output/'references/baseline'/branch
        combined=output/'references/variant'/branch
        p3=output/'proposal3'/branch
        for stage,relative,metrics in [('classification','maps_test/classification.json',sb.CLASS_METRICS),
                                      ('pseudo_labels','localization_test/summary.json',cam.METRICS),
                                      ('segmentation','segmentation_test/summary.json',cam.METRICS)]:
            paths={'original':original/relative,'standardize_balance_cam':combined/relative,
                   'train_image_labels':output/'proposal2'/branch/relative if stage=='segmentation' else original/relative,
                   'cam_only':p3/'selected'/relative if stage=='segmentation' else p3/choice['condition']/relative}
            before=load_report(paths['original'],stage)
            for proposal in PROPOSALS:
                value=load_report(paths[proposal],stage)
                condition=(choice['condition'] if proposal=='cam_only' else
                           frozen['previous_frozen']['variant'][branch]['condition'] if proposal=='standardize_balance_cam'
                           else 'gradcam_original')
                for r in sb.comparison_rows(branch,condition,stage,before,value,metrics):
                    rows.append(dict(proposal=proposal,**r,
                        reused_original_prediction=proposal=='train_image_labels' and stage!='segmentation'))
        for name in frozen['candidates'][branch]:
            for suffix,policy in zip(('','_fixed'),plan['threshold_policies']):
                value=cam.read_json(p3/name/('localization_test'+suffix)/'summary.json')
                before=cam.read_json(original/'localization_test/summary.json')
                for r in sb.comparison_rows(branch,name,'pseudo_labels',before,value,cam.METRICS):
                    cam_rows.append(dict(threshold_policy=policy,selected_for_segmentation=name==choice['condition'],**r))
    destination=output/'report';destination.mkdir()
    write_rows(destination/'comparison.csv',rows)
    write_json(destination/'comparison.json',dict(split='test',results=rows,proposals=list(PROPOSALS),
        test_previously_observed=True,seed=next(iter(frozen['selection'].values()))['config']['seed'],
        selection_uses_test=False,classifiers_trained=False,
        new_segmenters=len(frozen['selection']),proposal2_retrained=False,
        interpretation='Historical-proposal completion; one seed; combined effects not individually identified.'))
    write_rows(destination/'cam_comparison.csv',cam_rows)
    write_json(destination/'cam_comparison.json',dict(split='test',results=cam_rows,selection_uses_test=False))
    write_json(destination/'frozen_protocol.json',frozen)
    body=['<!doctype html><html lang="es"><meta charset="utf-8"><title>Comparación de propuestas</title>',
          '<style>body{font-family:system-ui;margin:24px;max-width:1200px}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}th{background:#eee}</style>',
          '<h1>Comparación final de las cuatro propuestas</h1>',
          '<p>Modelos y umbrales fijados con validación. El test ya había sido observado. Una semilla; '
          'esta tabla no permite atribuir efectos individuales a los componentes de la propuesta combinada.</p>',
          '<p>La propuesta 2 solo cambia las pseudoetiquetas de entrenamiento: sus predicciones de clasificación '
          'y pseudoetiquetas de test son las originales. La propuesta 3 conserva clasificadores y preprocesamiento originales; '
          'entrena un segmentador por rama con el CAM seleccionado por IoU de validación. '
          'LayerCAM en Transformers usa la adaptación espacial experimental documentada.</p>',
          '<p><a href="comparison.csv">Todas las métricas por propuesta y dataset</a> · '
          '<a href="cam_comparison.csv">Todas las combinaciones CAM y ambas políticas de umbral</a> · '
          '<a href="frozen_protocol.json">Configuraciones y selección congeladas</a></p>']
    for stage,metric in [('classification','f1'),('pseudo_labels','macro_iou_positive'),
                         ('segmentation','macro_iou_positive'),('segmentation','negative_false_region_rate')]:
        body.append(f'<h2>{stage}: {metric} (%)</h2><table><tr><th>Rama</th>'+''.join(f'<th>{x}</th>' for x in LABELS)+'</tr>')
        print(f'\nTEST {stage} / {metric}: original | etiquetas train | solo CAM | combinado',flush=True)
        for branch in frozen['selection']:
            values=[]
            for proposal in PROPOSALS:
                r=next(r for r in rows if (r['proposal'],r['branch'],r['stage'],r['metric'],r['dataset'])==
                       (proposal,branch,stage,metric,'all'))
                values.append('—' if r['variant'] is None else f'{100*r["variant"]:.3f}')
            body.append('<tr><td>'+html.escape(branch)+'</td>'+''.join('<td>'+v+'</td>' for v in values)+'</tr>')
            print(branch+': '+' | '.join(values),flush=True)
        body.append('</table>')
    body.append('<p>IoU macro positivo incluye todas las imágenes con presencia real, también las no detectadas. '
                'La tasa de falsas regiones cuenta imágenes negativas con al menos un píxel falso. '
                'No se ha entrenado un segmentador por cada combinación CAM: solo para la seleccionada en validación.</p>')
    (destination/'index.html').write_text('\n'.join(body+['</html>']),encoding='utf-8')


def run(root, label_run, cam_run, variant_run, previous_test, output=None, resume=False, plan_path=DEFAULT_PLAN):
    root,label_run,cam_run,variant_run,previous_test=map(lambda p:Path(p).resolve(),
        (root,label_run,cam_run,variant_run,previous_test))
    plan=cam.read_json(plan_path);validate_plan(plan)
    output=Path(output or CODE_ROOT/'results/final_evaluations'/plan['experiment_id']).resolve()
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (root,label_run,cam_run,variant_run,previous_test)):
        raise ValueError('Output must be separate from all original inputs and results')
    if output.exists() and not resume:
        raise FileExistsError(f'Salida conservada: {output}. Use --resume para continuar.')
    if resume and not (output/'experiment.json').is_file():
        raise ValueError('Resume requires an initialized experiment')
    print('Verificando propuestas anteriores, modelos y selección de validación...',flush=True)
    base,protocol,frozen,sources=preflight(root,label_run,cam_run,variant_run,previous_test)
    for branch,choice in frozen['selection'].items():
        cfg=copy.deepcopy(choice['config'])
        cfg.update(experiment_id=plan['experiment_id']+'/'+branch+'/cam_only',
                   run_directory=str(output/'proposal3'/branch/'selected'))
        choice['training_config']=cfg
        print(f'Selección VAL {branch}: {choice["condition"]}, IoU={100*choice["validation_iou"]:.3f}%, umbral={choice["threshold"]}',flush=True)
    env=environment(setup(base['seed'],base['threads'],base['device']))
    implementation=[p for folder,pattern in [('src','*.py'),('tests','*.py'),('configs','*.json'),('scripts','*.sh')]
                    for p in sorted((CODE_ROOT/folder).rglob(pattern))]
    implementation += [CODE_ROOT/'requirements.txt']
    # A public checkout does not include local assistant instructions.
    if (CODE_ROOT/'AGENTS.md').is_file():
        implementation.append(CODE_ROOT/'AGENTS.md')
    signature=dict(plan=plan,data_root=str(root),label_run=str(label_run),cam_run=str(cam_run),
        variant_run=str(variant_run),previous_test=str(previous_test),frozen=frozen,source_sha256=sources,
        code={str(p.relative_to(CODE_ROOT)):sha256(p) for p in implementation},
        runtime={k:env[k] for k in ('device','cuda','hardware','versions')})
    if not resume:output.mkdir(parents=True)
    with (output/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if resume:
            if cam.read_json(output/'experiment.json')['signature'] != signature:
                raise ValueError('Inputs, frozen selection, code or runtime changed')
        else:
            write_json(output/'experiment.json',dict(experiment_id=plan['experiment_id'],signature=signature,
                environment=env,classifier_training=False,proposal2_training=False,
                proposal3_segmenters=len(base['branches']),selection_split='val',test_previously_observed=True))
            for path in implementation:
                target=output/'implementation'/path.relative_to(CODE_ROOT)
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        with (output/'run.log').open('a',buffering=1) as log:
            with contextlib.redirect_stdout(cam.Tee(sys.stdout,log)),contextlib.redirect_stderr(cam.Tee(sys.stderr,log)),cam.log_errors():
                stages=sb.TrainingStages(output,resume)
                # Copy small verified reports, preserving the previous test in its original directory.
                for side in ('baseline','variant'):
                    for branch in base['branches']:
                        destination=output/'references'/side/branch
                        stages.execute('reference_'+side+'_'+branch,destination,
                            lambda:final_test.copy_cached(previous_test/side/branch,destination))
                for branch,spec in frozen['label_models'].items():
                    destination=output/'proposal2'/branch/'segmentation_test'
                    print(f'\nPropuesta 2: test del segmentador existente {branch}',flush=True)
                    stages.execute('proposal2_'+branch,destination,
                        lambda:evaluate_checkpoint(spec['segmenter'],root,'test',destination))
                # Finish training/validation before inspecting any new CAM test scores.
                for branch,choice in frozen['selection'].items():
                    directory=output/'proposal3'/branch/'selected';cfg=choice['training_config']
                    sb.save_config(directory/'config.json',cfg)
                    key='proposal3_'+branch
                    maps,pseudo,segmenter=directory/'maps_train',directory/'pseudo_train',directory/'segmenter'
                    stages.execute(key+'_maps_train',maps,lambda:generate(cfg,branch,'train',root,maps))
                    stages.execute(key+'_pseudo_train',pseudo,lambda:materialize(maps,choice['calibration'],pseudo))
                    print(f'\nPropuesta 3: segmentador {branch}, {choice["condition"]}; {cfg["segmentation"]["epochs"]} épocas',flush=True)
                    stages.train(key+'_segmenter',segmenter,
                        lambda again:train_segmenter(cfg,root,pseudo,segmenter,again,allow_completed=True))
                    validation=directory/'segmentation_val'
                    stages.execute(key+'_segmentation_val',validation,
                        lambda:evaluate_checkpoint(segmenter/'best.pt',root,'val',validation))
                for branch,conditions in frozen['candidates'].items():
                    for name,spec in conditions.items():
                        directory=output/'proposal3'/branch/name;key='proposal3_'+branch+'_'+name
                        sb.save_config(directory/'config.json',spec['config'])
                        maps=directory/'maps_test'
                        stages.execute(key+'_maps_test',maps,lambda:generate(spec['config'],branch,'test',root,maps))
                        verify_classification(maps,output/'references/baseline'/branch/'maps_test',protocol['probability_tolerance'])
                        for suffix in ('','_fixed'):
                            pseudo,evaluation=directory/('pseudo_test'+suffix),directory/('localization_test'+suffix)
                            stages.execute(key+'_pseudo_test'+suffix,pseudo,
                                lambda:materialize(maps,spec['calibration'+suffix],pseudo))
                            stages.execute(key+'_localization_test'+suffix,evaluation,lambda:evaluate(pseudo,root,evaluation))
                    directory=output/'proposal3'/branch/'selected';evaluation=directory/'segmentation_test'
                    stages.execute('proposal3_'+branch+'_segmentation_test',evaluation,
                        lambda:evaluate_checkpoint(directory/'segmenter/best.pt',root,'test',evaluation))
                stages.execute('report',output/'report',lambda:report(output,frozen,plan))
                print(f'\nComparación completa: {output}/report/index.html',flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','label-run','cam-run','variant-run','previous-test'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--output');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--plan',default=str(DEFAULT_PLAN))
    a=parser.parse_args()
    run(a.root,a.label_run,a.cam_run,a.variant_run,a.previous_test,a.output,a.resume,a.plan)


if __name__=='__main__':
    main()

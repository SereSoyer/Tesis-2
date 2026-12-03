import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py

from src.pipeline import cam_ablation as cam, final_test, standardize_balance
from src.pipeline.artifacts import read_rows, sha256, write_rows
from src.pipeline.maps import generate
from src.pipeline.pseudo import calibrate, materialize, evaluate
from src.segmentation.train import train as train_segmenter, evaluate_checkpoint
from src.training.train import run_experiment, write_json
from tests.test_standardize_balance import fixture, Tiny14
from tests.test_pipeline import TinySegmenter


def completed_sources(work):
    root=work/'original'; root.mkdir()
    base,cfg=fixture(root)
    test=[]
    for original in read_rows(root/'val.csv'):
        row=dict(original)
        sid=row['sample_id'].replace('_val_','_test_')
        row.update(sample_id=sid,partition='test',image_path=sid+'.h5',mask_path=sid+'_mask.h5')
        row['source_split']='TestData' if row['dataset']=='landslide4sense' else 'RoyOriginal'
        row['geographic_group']=row['geographic_group'].replace('_val_','_test_')
        with h5py.File(root/original['image_path'],'r') as src, h5py.File(root/row['image_path'],'w') as dest:
            dest['img']=src['img'][:]*1.01
        with h5py.File(root/original['mask_path'],'r') as src, h5py.File(root/row['mask_path'],'w') as dest:
            dest['mask']=src['mask'][:]
        row['image_file_sha256']=sha256(root/row['image_path'])
        row['mask_file_sha256']=sha256(root/row['mask_path'])
        test.append(row)
    write_rows(root/'test.csv',test)
    base['manifests']['test']='test.csv'; base['manifest_sha256']['test']=sha256(root/'test.csv')
    run_experiment(cfg,root,root/'classifier')
    protocol=cam.read_json('configs/experiments/l4s_roy_14_v1/cam_ablation.json')
    protocol.update(base_config=str(root/'base.json'),intermediate_layers={'resnet18':'backbone.layer3'})
    write_json(root/'base.json',base); write_json(work/'cam.json',protocol)
    baseline=root/protocol['baseline_run']/'resnet18'
    generate(base,'resnet18','val',root,baseline/'maps_val')
    calibrate(baseline/'maps_val',root,baseline/'calibration')
    materialize(baseline/'maps_val',baseline/'calibration/threshold.json',baseline/'pseudo_val')
    evaluate(baseline/'pseudo_val',root,baseline/'localization_val')
    generate(base,'resnet18','train',root,baseline/'maps_train')
    materialize(baseline/'maps_train',baseline/'calibration/threshold.json',baseline/'pseudo_train')
    train_segmenter(base,root,baseline/'pseudo_train',baseline/'segmenter')
    evaluate_checkpoint(baseline/'segmenter/best.pt',root,'val',baseline/'segmentation_val')
    cam.run(work/'cam.json',root,output=work/'old_cam')
    variant=work/'variant'
    standardize_balance.run('configs/experiments/l4s_roy_14_v1/standardize_class_balance.json',
                           root,work/'old_cam',output=variant)
    return root,variant,base,baseline


class FinalTestTests(unittest.TestCase):
    @patch('src.training.train.build_model',side_effect=lambda *a:Tiny14())
    @patch('src.pipeline.maps.build_model',side_effect=lambda *a:Tiny14())
    @patch('src.segmentation.train.DeepLabV3Plus',TinySegmenter)
    def test_final_evaluation_freezes_selection_reuses_baseline_and_resumes(self,*_):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            work=Path(temp); root,variant,base,baseline=completed_sources(work)
            generate(base,'resnet18','test',root,baseline/'maps_test')
            materialize(baseline/'maps_test',baseline/'calibration/threshold.json',baseline/'pseudo_test')
            evaluate(baseline/'pseudo_test',root,baseline/'localization_test')
            evaluate_checkpoint(baseline/'segmenter/best.pt',root,'test',baseline/'segmentation_test')
            # Original server baseline predates this optional metadata digest.
            legacy_path=baseline/'pseudo_test/metadata.json'
            legacy=cam.read_json(legacy_path); legacy.pop('maps_metadata_sha256')
            write_json(legacy_path,legacy)
            originals=cam.tree_hashes(root); trained=cam.tree_hashes(variant)
            out=work/'final'
            with patch('src.training.train.run_experiment',side_effect=AssertionError('No training')), \
                 patch('src.segmentation.train.train',side_effect=AssertionError('No training')), \
                 patch('src.pipeline.pseudo.calibrate',side_effect=AssertionError('No calibration')), \
                 patch('src.preprocessing.source_standardize.fit_training_inputs',side_effect=AssertionError('No fitting')):
                def last_stage(*args,**kwargs):
                    raise RuntimeError('interrupted evaluation')
                with patch('src.pipeline.final_test.evaluate_checkpoint',side_effect=last_stage):
                    with self.assertRaisesRegex(RuntimeError,'interrupted evaluation'):
                        final_test.run(root,variant,out)
                maps=out/'variant/resnet18/maps_test/metadata.json'; mtime=maps.stat().st_mtime_ns
                final_test.run(root,variant,out,resume=True)
                self.assertEqual(maps.stat().st_mtime_ns,mtime)
                report=cam.read_json(out/'report/comparison.json')
                self.assertEqual(report['split'],'test')
                self.assertFalse(report['training_performed']); self.assertFalse(report['calibration_performed'])
                self.assertTrue(report['baseline_test_previously_observed'])
                self.assertEqual({r['stage'] for r in report['results']},{'classification','pseudo_labels','segmentation'})
                self.assertTrue((out/'baseline/resnet18/reused_reports.json').exists())
                self.assertTrue((out/'report/index.html').exists())
                choices=cam.read_json(variant/'report/selection.json')['branches']
                new=cam.read_json(out/'variant/resnet18/pseudo_test/metadata.json')['calibration']
                self.assertEqual(new['threshold'],choices['resnet18']['threshold'])
                self.assertEqual(new['validation_manifest_sha256'],base['manifest_sha256']['val'])
                self.assertNotEqual(new['validation_manifest_sha256'],base['manifest_sha256']['test'])
                self.assertEqual(originals,cam.tree_hashes(root)); self.assertEqual(trained,cam.tree_hashes(variant))
                with self.assertRaises(FileExistsError): final_test.run(root,variant,out)
                final_test.run(root,variant,out,resume=True)
                self.assertEqual(maps.stat().st_mtime_ns,mtime)
                # Missing historical test artifacts: evaluate original weights into a new output only.
                for name in ('maps_test','pseudo_test','localization_test','segmentation_test'):
                    (baseline/name).rename(baseline/(name+'_archived'))
                originals=cam.tree_hashes(root)
                fresh=work/'final_without_cache'; final_test.run(root,variant,fresh)
                self.assertFalse((fresh/'baseline/resnet18/reused_reports.json').exists())
                self.assertEqual(report['results'],cam.read_json(fresh/'report/comparison.json')['results'])
                self.assertEqual(originals,cam.tree_hashes(root)); self.assertEqual(trained,cam.tree_hashes(variant))
                # Frozen selection cannot be edited, even if a different threshold might score better.
                path=variant/'report/selection.json'; choice=cam.read_json(path)
                choice['branches']['resnet18']['threshold']=.123
                write_json(path,choice)
                with self.assertRaisesRegex(ValueError,'source stage changed'):
                    final_test.run(root,variant,work/'rejected')
                self.assertFalse((work/'rejected').exists())

    def test_output_cannot_overlap_existing_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'original'; root.mkdir()
            with self.assertRaisesRegex(ValueError,'separate code/output'):
                final_test.run(root,Path(temp)/'variant',root/'new_results')


if __name__=='__main__':
    unittest.main()

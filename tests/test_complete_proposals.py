"""End-to-end checks of historical proposal completion on tiny, 14-band data."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.pipeline import cam_ablation as cam, complete_proposals as runner, final_test
from src.pipeline.artifacts import read_rows
from src.pipeline.maps import generate
from src.pipeline.pseudo import materialize, evaluate
from src.segmentation.train import train as train_segmenter, evaluate_checkpoint
from src.training.train import write_json
from tests.test_final_test import completed_sources
from tests.test_standardize_balance import Tiny14
from tests.test_pipeline import TinySegmenter


def sources(work):
    root, variant, base, baseline = completed_sources(work)
    labels = work/'labels'
    cfg = copy.deepcopy(base)
    cfg['pseudo_labels']['train_gate'] = 'image_label'
    cfg.update(experiment_id='historical_labels', run_directory=str(labels))
    for branch in base['branches']:
        directory = labels/branch
        materialize(baseline/'maps_train', baseline/'calibration/threshold.json',
                    directory/'pseudo_train', cfg, root)
        train_segmenter(cfg, root, directory/'pseudo_train', directory/'segmenter')
        evaluate_checkpoint(directory/'segmenter/best.pt', root, 'val', directory/'segmentation_val')
        generate(base, branch, 'test', root, baseline/'maps_test')
        materialize(baseline/'maps_test', baseline/'calibration/threshold.json', baseline/'pseudo_test')
        evaluate(baseline/'pseudo_test', root, baseline/'localization_test')
        evaluate_checkpoint(baseline/'segmenter/best.pt', root, 'test', baseline/'segmentation_test')
    previous = work/'previous_test'
    final_test.run(root, variant, previous)
    return root, labels, work/'old_cam', variant, previous


class CompleteProposalsTests(unittest.TestCase):
    @patch('src.training.train.build_model', side_effect=lambda *a:Tiny14())
    @patch('src.pipeline.maps.build_model', side_effect=lambda *a:Tiny14())
    @patch('src.segmentation.train.DeepLabV3Plus', TinySegmenter)
    def test_complete_and_resume_without_classifier_or_proposal2_training(self, *_):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            work = Path(tmp)
            inputs = sources(work)
            root, labels, cams, variant, previous = inputs
            originals = {str(p):cam.tree_hashes(p) for p in inputs}
            # Training masks deliberately do not exist: training must use pseudo-masks only.
            self.assertTrue(all(not (root/r['mask_path']).exists() for r in read_rows(root/'train.csv')))
            output = work/'completion'
            with patch('src.training.train.run_experiment', side_effect=AssertionError('No classifier training')), \
                 patch('src.pipeline.pseudo.calibrate', side_effect=AssertionError('No recalibration')), \
                 patch('src.preprocessing.source_standardize.fit_training_inputs', side_effect=AssertionError('No refitting')):
                trained = []
                def interrupted(cfg, data, pseudo, destination, resume=False, **kwargs):
                    self.assertTrue(Path(destination).is_relative_to(output/'proposal3'))
                    self.assertEqual(cfg['preprocessing']['normalization'], 'per_image_minmax')
                    trained.append(destination)
                    train_segmenter(cfg, data, pseudo, destination, resume, **kwargs)
                    raise RuntimeError('interrupted after checkpoint')
                with patch('src.pipeline.complete_proposals.train_segmenter', side_effect=interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted after checkpoint'):
                        runner.run(*inputs, output=output)
                self.assertEqual(len(trained), 1)
                proposal2 = output/'proposal2/resnet18/segmentation_test/summary.json'
                saved_mtime = proposal2.stat().st_mtime_ns
                maps = output/'proposal3/resnet18/selected/maps_train/metadata.json'
                maps_mtime = maps.stat().st_mtime_ns
                with patch('src.pipeline.complete_proposals.train_segmenter', wraps=train_segmenter) as resumed:
                    runner.run(*inputs, output=output, resume=True)
                    self.assertEqual(resumed.call_count, 1)
                    self.assertTrue(resumed.call_args.args[4])
                self.assertEqual(proposal2.stat().st_mtime_ns, saved_mtime)
                self.assertEqual(maps.stat().st_mtime_ns, maps_mtime)
                report = cam.read_json(output/'report/comparison.json')
                self.assertEqual(report['proposals'], list(runner.PROPOSALS))
                self.assertFalse(report['classifiers_trained'])
                self.assertFalse(report['proposal2_retrained'])
                self.assertFalse(report['selection_uses_test'])
                self.assertEqual(report['new_segmenters'], 1)
                self.assertEqual(report['split'], 'test')
                self.assertEqual({r['dataset'] for r in report['results']}, {'all','landslide4sense','roy_l4s_pe'})
                for r in report['results']:
                    if r['proposal']=='train_image_labels' and r['stage']!='segmentation':
                        self.assertTrue(r['reused_original_prediction'])
                        self.assertEqual(r['baseline'], r['variant'])
                    if r['proposal']=='cam_only' and r['stage']=='classification':
                        self.assertEqual(r['baseline'], r['variant'])
                frozen = cam.read_json(output/'report/frozen_protocol.json')
                chosen = frozen['selection']['resnet18']
                candidates = list(frozen['candidates']['resnet18'].values())
                self.assertEqual(chosen['condition'], max(candidates,key=lambda c:c['validation_iou'])['condition'])
                self.assertEqual(chosen['threshold'], cam.read_json(chosen['calibration'])['threshold'])
                all_cams = cam.read_json(output/'report/cam_comparison.json')['results']
                self.assertEqual(len({r['condition'] for r in all_cams}), 4)
                self.assertEqual({r['threshold_policy'] for r in all_cams},
                                 {'validation_selected','fixed_original_validation_threshold'})
                self.assertTrue((output/'report/index.html').is_file())
                completed_mtime = (output/'report/index.html').stat().st_mtime_ns
                with patch('src.pipeline.complete_proposals.train_segmenter', side_effect=AssertionError('Already trained')):
                    runner.run(*inputs, output=output, resume=True)
                self.assertEqual((output/'report/index.html').stat().st_mtime_ns, completed_mtime)
                with self.assertRaises(FileExistsError): runner.run(*inputs, output=output)
                for p in inputs: self.assertEqual(cam.tree_hashes(p), originals[str(p)])
                # Missing proposal 2 weights must be reported before training/output creation.
                with self.assertRaisesRegex(FileNotFoundError, 'propuesta 2'):
                    runner.run(root, work/'missing_labels', cams, variant, previous, output=work/'missing_rejected')
                self.assertFalse((work/'missing_rejected').exists())
                # A historical calibration cannot be edited to use the observed test scores.
                cal = cams/'resnet18/gradcam_original/calibration/threshold.json'
                altered = cam.read_json(cal); altered['threshold'] = .123
                write_json(cal, altered)
                with self.assertRaisesRegex(ValueError, 'Completed source changed'):
                    runner.run(*inputs, output=work/'altered_rejected')
                self.assertFalse((work/'altered_rejected').exists())

    def test_output_never_overlaps_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'root'; root.mkdir()
            with self.assertRaisesRegex(ValueError, 'separate'):
                runner.run(root,root/'labels',root/'cams',root/'variant',root/'previous',output=root/'out')


if __name__ == '__main__':
    unittest.main()

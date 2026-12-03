import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import tests.test_pipeline as fixtures
from src.localization.gradcam import GradCAM
from src.localization.layercam import LayerCAM
from src.models.classifiers import build_model
from src.pipeline import cam_ablation
from src.pipeline.artifacts import sha256
from src.pipeline.maps import generate
from src.pipeline.pseudo import calibrate, materialize, evaluate
from src.training.train import write_json


class SpatialProbe(nn.Module):
    """Nonuniform signed spatial gradients with an analytically known answer."""
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layer4 = nn.Conv2d(2, 2, 1, bias=False)
        with torch.no_grad():
            self.backbone.layer4.weight.copy_(torch.eye(2).reshape(2, 2, 1, 1))
        self.register_buffer('coefficients', torch.tensor([[[1., -1.], [2., -2.]],
                                                          [[-1., 3.], [0., 1.]]]))

    def forward(self, x):
        return (self.backbone.layer4(x)*self.coefficients).sum((1, 2, 3))


class MultiLayerTinyClassifier(fixtures.TinyClassifier):
    def __init__(self):
        super().__init__()
        self.backbone.layer3 = nn.Identity()

    def forward(self, x):
        return self.backbone.layer4(self.backbone.layer3(x)).mean((1, 2, 3))


class CamAblationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_layercam_local_positive_gradients_and_legacy_gradcam_formula(self):
        model = SpatialProbe()
        image = torch.arange(1., 9.).reshape(1, 2, 2, 2)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        for method, expected in [(GradCAM, [[3.75, 4.5], [5.25, 6.]]),
                                 (LayerCAM, [[1., 18.], [6., 8.]])]:
            cam = method(model, 'resnet18')
            result = cam(image)
            np.testing.assert_array_equal(result['raw'][0].numpy(), expected)
            cam.close()
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))

    def test_real_fourteen_channel_adapters_both_methods_and_layers(self):
        plan = json.loads(Path('configs/experiments/l4s_roy_14_v1/cam_ablation.json').read_text())
        cfg = json.loads(Path(plan['base_config']).read_text())
        for name in cfg['branches']:
            torch.manual_seed(42)
            model = build_model(name, 14, 128).eval()
            image = torch.randn(1, 14, 128, 128)
            with torch.no_grad():
                expected_logit = model(image)
            for which in ('original', 'intermediate'):
                layer = cfg['branches'][name]['target_layer'] if which == 'original' else plan['intermediate_layers'][name]
                size = 8 if name == 'deit_small' or which == 'intermediate' else 4
                for method in (GradCAM, LayerCAM):
                    with self.subTest(name=name, layer=layer, method=method.__name__):
                        cam = method(model, name, target_layer=layer)
                        result = cam(image)
                        self.assertEqual(tuple(result['signed_native'].shape), (1, size, size))
                        self.assertEqual(tuple(result['raw'].shape), (1, 128, 128))
                        torch.testing.assert_close(result['logits'], expected_logit, rtol=0, atol=0)
                        self.assertTrue(torch.isfinite(result['raw']).all())
                        self.assertTrue(all(p.grad is None for p in model.parameters()))
                        cam.close()

    def test_plan_rejects_test_training_and_previous_label_gate(self):
        plan = json.loads(Path('configs/experiments/l4s_roy_14_v1/cam_ablation.json').read_text())
        base = json.loads(Path(plan['base_config']).read_text())
        cam_ablation.validate_plan(plan, base)
        for field, value in [('split', 'test'), ('training_enabled_in_runner', True),
                             ('prior_ablation_applied', True)]:
            invalid = dict(plan, **{field: value})
            with self.assertRaisesRegex(ValueError, 'validation only'):
                cam_ablation.validate_plan(invalid, base)
        altered = copy.deepcopy(base)
        altered['pseudo_labels']['train_gate'] = 'image_label'
        with self.assertRaisesRegex(ValueError, 'original Grad-CAM baseline'):
            cam_ablation.validate_plan(plan, altered)

    def test_metric_reproduction_rejects_changed_results(self):
        metrics = {k: .1 for k in cam_ablation.METRICS}
        cam_ablation.assert_reproduced(metrics, metrics, 1e-6)
        with self.assertRaisesRegex(ValueError, 'not reproduced'):
            cam_ablation.assert_reproduced(dict(metrics, macro_iou_positive=.2), metrics, 1e-6)

    def test_comparison_separates_method_layer_and_fixed_threshold_effects(self):
        plan = json.loads(Path('configs/experiments/l4s_roy_14_v1/cam_ablation.json').read_text())
        base = json.loads(Path(plan['base_config']).read_text())
        base['branches'] = {'resnet18': base['branches']['resnet18']}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            references = {}
            for condition, score in zip(plan['conditions'], (.1, .2, .15, .3)):
                destination = output/'resnet18'/condition['id']
                destination.mkdir(parents=True)
                cfg = cam_ablation.effective_config(base, plan, 'resnet18', condition)
                write_json(destination/'config.json', cfg)
                write_json(destination/'diagnostics.json', dict(native_height=4, native_width=4))
                for suffix, value in [('', score), ('_fixed', score-.05)]:
                    metrics = {key: value for key in cam_ablation.METRICS}
                    report = dict(metrics, threshold=.5, by_dataset={
                        'landslide4sense': metrics, 'roy_l4s_pe': metrics})
                    target = destination/('localization_val'+suffix)
                    target.mkdir()
                    write_json(target/'summary.json', report)
                    if condition['id'] == 'gradcam_original' and not suffix:
                        references['resnet18'] = {'report': report}
            cam_ablation.comparison(output, base, plan, references)
            result = json.loads((output/'comparison_val/comparison.json').read_text())['results'][-1]
            self.assertAlmostEqual(result['delta_baseline_pp'], 20)
            self.assertAlmostEqual(result['delta_method_same_layer_pp'], 15)
            self.assertAlmostEqual(result['delta_layer_same_method_pp'], 10)
            self.assertAlmostEqual(result['fixed_threshold_delta_baseline_pp'], 15)
            self.assertEqual(len((output/'comparison_val/comparison_by_dataset.csv').read_text().splitlines()), 9)

    @patch('src.pipeline.maps.build_model', side_effect=lambda *a: MultiLayerTinyClassifier())
    def test_full_validation_ablation_resume_provenance_and_no_training(self, _):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(directory)/'original'
            root.mkdir()
            base = fixtures.PipelineTests().fixture(root)
            base['branches'] = {'resnet18': base['branches']['resnet18']}
            plan = json.loads(Path('configs/experiments/l4s_roy_14_v1/cam_ablation.json').read_text())
            plan['intermediate_layers'] = {'resnet18': 'backbone.layer3'}
            plan['base_config'] = str(root/'baseline_config.json')
            write_json(root/'baseline_config.json', base)
            plan_path = Path(directory)/'plan.json'
            write_json(plan_path, plan)
            baseline = root/plan['baseline_run']/'resnet18'
            generate(base, 'resnet18', 'val', root, baseline/'maps_val')
            calibrate(baseline/'maps_val', root, baseline/'calibration')
            materialize(baseline/'maps_val', baseline/'calibration/threshold.json', baseline/'pseudo_val')
            evaluate(baseline/'pseudo_val', root, baseline/'localization_val')
            originals = cam_ablation.tree_hashes(root)
            output = Path(directory)/'new_run'
            real_materialize = materialize

            def interrupt(maps, calibration, destination):
                if 'layercam_original' in str(destination):
                    destination.mkdir()
                    (destination/'partial.txt').write_text('preserve this interrupted artifact')
                    raise RuntimeError('simulated interruption')
                return real_materialize(maps, calibration, destination)

            with patch('src.training.train.run_experiment', side_effect=AssertionError('classifier trained')), \
                 patch('src.segmentation.train.train', side_effect=AssertionError('segmenter trained')):
                with patch('src.pipeline.cam_ablation.materialize', side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                        cam_ablation.run(plan_path, root, output=output)
                finished_map = output/'resnet18/gradcam_original/maps_val/metadata.json'
                previous_mtime = finished_map.stat().st_mtime_ns
                self.assertIn('simulated interruption', (output/'run.log').read_text())
                cam_ablation.run(plan_path, root, resume=True, output=output)
                self.assertEqual(finished_map.stat().st_mtime_ns, previous_mtime)
                self.assertTrue(list(output.glob('resnet18/layercam_original/pseudo_val.interrupted_*/partial.txt')))
                comparison = json.loads((output/'comparison_val/comparison.json').read_text())
                self.assertEqual(len(comparison['results']), 4)
                self.assertFalse(comparison['networks_trained'])
                self.assertFalse(comparison['test_evaluated'])
                for row in comparison['results']:
                    self.assertEqual(row['max_probability_difference'], 0)
                    self.assertEqual(row['delta_baseline_pp'], 0)
                self.assertEqual(originals, cam_ablation.tree_hashes(root))
                self.assertTrue((output/'implementation/src/localization/layercam.py').is_file())
                with self.assertRaises(FileExistsError):
                    cam_ablation.run(plan_path, root, output=output)
                # Corrupt an artifact: a resume must fail, not silently reuse or overwrite it.
                with (output/'resnet18/gradcam_original/maps_val/maps/000000.npz').open('ab') as stream:
                    stream.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'artifacts changed'):
                    cam_ablation.run(plan_path, root, resume=True, output=output)


if __name__ == '__main__':
    unittest.main()

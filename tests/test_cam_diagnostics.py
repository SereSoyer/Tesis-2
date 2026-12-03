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
from tests.test_cam_ablation import MultiLayerTinyClassifier
from src.localization.diagnostics import empty_map_reason, occlusion, parity_mass, probe, state_digest, window_grid
from src.localization.gradcam import GradCAM
from src.localization.layercam import LayerCAM
from src.models.classifiers import build_model
from src.pipeline import cam_ablation, cam_diagnostics
from src.pipeline.maps import generate
from src.pipeline.pseudo import calibrate, materialize, evaluate
from src.training.train import write_json


PLAN = Path('configs/experiments/l4s_roy_14_v1/cam_diagnostics.json')


class NegativeFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layer4 = nn.Conv2d(1, 1, 1, bias=False)
        nn.init.ones_(self.backbone.layer4.weight)

    def forward(self, x):
        return self.backbone.layer4(x).mean((1, 2, 3))+10


class WeightedSum(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.linspace(-1, 1, 49).reshape(1, 1, 7, 7))

    def forward(self, x):
        return (x*self.weights).sum((1, 2, 3))


class CamDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_parity_and_empty_reasons_distinguish_failure_stages(self):
        self.assertEqual(parity_mass(np.ones((8, 8))), [.25]*4)
        checker = np.zeros((8, 8)); checker[::2, ::2] = 1
        self.assertEqual(parity_mass(checker), [1, 0, 0, 0])
        self.assertEqual(parity_mass(checker*0), [None]*4)
        with self.assertRaises(ValueError): parity_mass(np.array([[np.nan]*2]*2))
        z = np.zeros((2, 2)); one = np.ones((2, 2))
        self.assertEqual(empty_map_reason(-one, z, z), 'removed_by_relu')
        self.assertEqual(empty_map_reason(z, z, z), 'zero_signed_map')
        self.assertEqual(empty_map_reason(one, one, z), 'constant_map_removed_by_normalization')
        self.assertEqual(empty_map_reason(one, one, one), 'nonempty_cam')

    def test_positive_classifier_can_have_negative_signed_cam_without_zero_gradient(self):
        model = NegativeFeatures()
        before = state_digest(model)
        arrays, info = probe(model, 'resnet18', -torch.arange(1., 17.).reshape(1, 1, 4, 4)/10,
                             'backbone.layer4')
        self.assertGreater(info['probability'], .99)
        self.assertGreater(info['gradient_l1'], 0)
        for method in ('gradcam', 'layercam'):
            self.assertEqual(info['methods'][method]['empty_reason'], 'removed_by_relu')
            self.assertLess(float(arrays[method+'_signed_native'].max()), 0)
            self.assertFalse(arrays[method+'_normalized'].any())
        self.assertEqual(before, state_digest(model))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_probe_reproduces_both_methods_for_all_four_real_adapters(self):
        plan = json.loads(Path('configs/experiments/l4s_roy_14_v1/cam_ablation.json').read_text())
        base = json.loads(Path('configs/experiments/l4s_roy_14_v1/pipeline.json').read_text())
        for branch in base['branches']:
            torch.manual_seed(42)
            model = build_model(branch, 14, 128).eval()
            image = torch.randn(1, 14, 128, 128)
            before = state_digest(model)
            layers = [base['branches'][branch]['target_layer'], plan['intermediate_layers'][branch]]
            for layer in layers:
                with self.subTest(branch=branch, layer=layer):
                    arrays, info = probe(model, branch, image, layer)
                    for method, factory in [('gradcam', GradCAM), ('layercam', LayerCAM)]:
                        cam = factory(model, branch, layer)
                        try: result = cam(image)
                        finally: cam.close()
                        np.testing.assert_allclose(arrays[method+'_signed_native'], result['signed_native'][0].numpy(), atol=1e-7)
                        np.testing.assert_allclose(arrays[method+'_raw'], result['raw'][0].numpy(), atol=1e-7)
                        self.assertAlmostEqual(info['probability'], float(result['logits'][0].sigmoid()), places=6)
                    if branch == 'deit_small':
                        self.assertIn('prefix_gradient', arrays)
            self.assertEqual(before, state_digest(model))
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_occlusion_matches_exact_linear_model_response_and_covers_edges(self):
        model = WeightedSum().eval()
        image = torch.arange(98., dtype=torch.float32).reshape(1, 2, 7, 7)/100
        before = state_digest(model)
        for fill in ('channel_mean', 'channel_median'):
            arrays, info = occlusion(model, image, 4, 2, fill, 3)
            self.assertEqual(len(arrays['window_bounds']), 9)
            self.assertTrue((arrays['coverage'] > 0).all())
            expected = []
            replacement = torch.tensor(arrays['fill_values'])[:, None, None]
            for y0, x0, y1, x1 in arrays['window_bounds']:
                difference = image[0, :, y0:y1, x0:x1]-replacement
                expected.append(float((difference*model.weights[0, :, y0:y1, x0:x1]).sum().detach()))
            np.testing.assert_allclose(arrays['window_logit_drop'], expected, atol=2e-6)
            serial, _ = occlusion(model, image, 4, 2, fill, 1)
            np.testing.assert_allclose(arrays['mean_logit_drop'], serial['mean_logit_drop'], atol=2e-6)
            self.assertEqual(info['original_logit'], float(model(image)[0].detach()))
        self.assertEqual(before, state_digest(model))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        with self.assertRaises(ValueError): window_grid(7, 7, 4, 5)

    def test_protocol_rejects_test_training_and_threshold_tuning(self):
        plan = json.loads(PLAN.read_text())
        source = json.loads(Path('configs/experiments/l4s_roy_14_v1/cam_ablation.json').read_text())
        base = json.loads(Path('configs/experiments/l4s_roy_14_v1/pipeline.json').read_text())
        cam_diagnostics.validate_plan(plan, base, source)
        for key, value in [('split', 'test'), ('training_enabled', True), ('threshold_selection_enabled', True),
                           ('probe_sample_ids', ['duplicate', 'duplicate'])]:
            bad = dict(plan, **{key: value})
            with self.assertRaises(ValueError): cam_diagnostics.validate_plan(bad, base, source)

    @patch('src.pipeline.maps.build_model', side_effect=lambda *a: MultiLayerTinyClassifier())
    @patch('src.pipeline.cam_diagnostics.build_model', side_effect=lambda *a: MultiLayerTinyClassifier())
    def test_complete_diagnostic_resume_preserves_sources_and_rejects_changes(self, *_):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            workspace = Path(directory)
            root = workspace/'data'; root.mkdir()
            base = fixtures.PipelineTests().fixture(root)
            base['branches'] = {'resnet18': base['branches']['resnet18']}
            # Training and test images/masks/manifests are unavailable throughout this diagnostic.
            for pattern in ('train*', 'test*'):
                for path in root.glob(pattern): path.unlink()
            base_path = workspace/'base.json'; write_json(base_path, base)
            source_plan = json.loads(Path('configs/experiments/l4s_roy_14_v1/cam_ablation.json').read_text())
            source_plan['base_config'] = str(base_path)
            source_plan['intermediate_layers'] = {'resnet18': 'backbone.layer3'}
            source_plan_path = workspace/'source_plan.json'; write_json(source_plan_path, source_plan)
            baseline = root/source_plan['baseline_run']/'resnet18'
            generate(base, 'resnet18', 'val', root, baseline/'maps_val')
            calibrate(baseline/'maps_val', root, baseline/'calibration')
            materialize(baseline/'maps_val', baseline/'calibration/threshold.json', baseline/'pseudo_val')
            evaluate(baseline/'pseudo_val', root, baseline/'localization_val')
            source = cam_ablation.run(source_plan_path, root, output=workspace/'source')
            plan = json.loads(PLAN.read_text())
            plan['probe_sample_ids'] = ['val_0', 'val_1']
            plan['occlusion'].update(patch_sizes=[2, 4], batch_size=3)
            plan_path = workspace/'diagnostic_plan.json'; write_json(plan_path, plan)
            original_data, original_source = cam_ablation.tree_hashes(root), cam_ablation.tree_hashes(source)
            output = workspace/'diagnostic'
            def interrupted(*args):
                destination = args[-1]
                destination.mkdir(parents=True)
                (destination/'partial.txt').write_text('keep interrupted output')
                raise RuntimeError('simulated diagnostic interruption')
            with patch('src.training.train.run_experiment', side_effect=AssertionError('classifier trained')), \
                 patch('src.segmentation.train.train', side_effect=AssertionError('segmenter trained')):
                with patch('src.pipeline.cam_diagnostics.occlusion_sample', side_effect=interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'simulated diagnostic interruption'):
                        cam_diagnostics.run(plan_path, root, source, output)
                done = output/'resnet18/sample_000/probe/native_maps.png'
                mtime = done.stat().st_mtime_ns
                cam_diagnostics.run(plan_path, root, source, output, resume=True)
            self.assertEqual(mtime, done.stat().st_mtime_ns)
            self.assertTrue(list(output.glob('resnet18/sample_000/occlusion.interrupted_*/partial.txt')))
            self.assertEqual(original_data, cam_ablation.tree_hashes(root))
            self.assertEqual(original_source, cam_ablation.tree_hashes(source))
            self.assertTrue((output/'implementation/src/localization/diagnostics.py').is_file())
            summary = json.loads((output/'report/summary.json').read_text())
            self.assertEqual(len(summary['probes']), 8)
            self.assertEqual(len(summary['occlusion']), 8)
            self.assertTrue(all(r['max_normalized_difference'] == 0 for r in summary['probes']))
            self.assertTrue((output/'report/index.html').is_file())
            self.assertTrue((output/'resnet18/sample_001/occlusion/occlusion.png').is_file())
            with self.assertRaises(FileExistsError): cam_diagnostics.run(plan_path, root, source, output)
            # A changed source input invalidates resuming; don't overwrite the prior diagnostic.
            original_bytes = (root/'val_1.h5').read_bytes()
            with (root/'val_1.h5').open('ab') as stream: stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                cam_diagnostics.run(plan_path, root, source, output, resume=True)
            (root/'val_1.h5').write_bytes(original_bytes)
            # Even an unselected source map must remain intact after its audit is completed.
            with (source/'resnet18/gradcam_original/maps_val/maps/000002.npz').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'Source spatial artifact changed'):
                cam_diagnostics.run(plan_path, root, source, output, resume=True)


if __name__ == '__main__':
    unittest.main()

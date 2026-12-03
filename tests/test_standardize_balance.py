import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn

from src.datasets.classification import make_loader
from src.pipeline import cam_ablation as cam, standardize_balance as runner
from src.pipeline.artifacts import dataset, read_rows, sha256, write_rows
from src.pipeline.maps import generate
from src.pipeline.pseudo import calibrate, materialize, evaluate
from src.preprocessing.source_standardize import (fit_training_inputs, build_preprocess,
    class_balance, parameter_digest, validate_statistics)
from src.segmentation.train import train as train_segmenter, evaluate_checkpoint
from src.training.epochs import run_epoch
from src.training.train import run_experiment, write_json, prepare_data
from tests.test_pipeline import TinySegmenter


class Tiny14(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layer3 = nn.Identity()
        self.backbone.layer4 = nn.Conv2d(14, 1, 1, bias=False)
        nn.init.constant_(self.backbone.layer4.weight, 1/14)

    def forward(self, x):
        return self.backbone.layer4(self.backbone.layer3(x)).mean((1, 2, 3))


def fixture(root):
    base = cam.read_json('configs/experiments/l4s_roy_14_v1/pipeline.json')
    base.update(device='cpu', image_size=8, threads=1, band_mapping_status='verified')
    base.pop('data_admission')
    base['branches'] = {'resnet18': dict(base['branches']['resnet18'], checkpoint='classifier/best.pt')}
    base['segmentation'].update(epochs=2, batch_size=2)
    base['manifests'] = dict(train='train.csv', val='val.csv', test='TEST_DOES_NOT_EXIST.csv')
    for split in ('train', 'val'):
        rows = []
        for source in base['source_datasets']:
            for i in range(3):
                sid = f'{source}_{split}_{i}'
                image = np.arange(8*8*14).reshape(8, 8, 14).astype('float32')/100 + i
                image += .01 if split == 'val' else 0
                if source == 'roy_l4s_pe':
                    image = 1000 + 100*image
                with h5py.File(root/f'{sid}.h5', 'w') as f:
                    f['img'] = image
                mask = np.zeros((8, 8), dtype='uint8')
                if i > 0:
                    mask[4:, :] = 1
                if split == 'val':
                    with h5py.File(root/f'{sid}_mask.h5', 'w') as f:
                        f['mask'] = mask
                rows.append(dict(sample_id=sid, dataset=source, image_path=f'{sid}.h5',
                    image_file_sha256=sha256(root/f'{sid}.h5'), mask_path=f'{sid}_mask.h5', label=int(i>0),
                    source_split=('TrainData' if split == 'train' else 'ValidData') if source == 'landslide4sense' else 'RoyOriginal',
                    partition=split, status='accepted', training_eligible='true', dataset_version=base['dataset'],
                    band_mapping_status='verified', geographic_group=f'roy_overlap_{split}_{i}' if source == 'roy_l4s_pe' else '',
                    alignment_policy='iris_mask_area_reconstructed_v1', height=8, width=8, channels=14))
        write_rows(root/f'{split}.csv', rows)
    base['manifest_sha256'] = {s: sha256(root/base['manifests'][s]) for s in ('train', 'val')}
    base['manifest_sha256']['test'] = 'not-read'
    cfg = cam.read_json('configs/experiments/l4s_roy_14_v1/train_resnet18.json')
    cfg.update({k: copy.deepcopy(base[k]) for k in ('dataset', 'device', 'image_size', 'threads', 'band_mapping_status', 'preprocessing')})
    cfg.pop('data_admission')
    cfg.update(epochs=2, batch_size=2, manifests={s: base['manifests'][s] for s in ('train', 'val')},
               manifest_sha256={s: base['manifest_sha256'][s] for s in ('train', 'val')})
    return base, cfg


class StandardizeBalanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_train_only_source_statistics_match_numpy_and_keep_val_fixed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base, cfg = fixture(root)
            # Holdout values must not affect fitting; no train masks or test files exist.
            for row in read_rows(root/'val.csv'):
                with h5py.File(root/row['image_path'], 'r+') as f:
                    f['img'][:] = 1e6
            p, weights = fit_training_inputs(base, root, root/'stats')
            for source in base['source_datasets']:
                values = []
                for row in read_rows(root/'train.csv'):
                    if row['dataset'] == source:
                        with h5py.File(root/row['image_path'], 'r') as f:
                            values.append(f['img'][:].reshape(-1, 14).astype('float64'))
                all_pixels = np.concatenate(values)
                actual = p['statistics']['by_source'][source]
                np.testing.assert_allclose(actual['mean'], all_pixels.mean(0), rtol=1e-12)
                np.testing.assert_allclose(actual['std'], all_pixels.std(0), rtol=1e-12)
            self.assertEqual(weights['weights'], [1.5, .75])
            self.assertFalse(p['statistics']['masks_used'])
            prep = build_preprocess(p)
            image = np.ones((8, 8, 14))*1e6
            val = prep(image, source='landslide4sense')
            self.assertGreater(val.min().item(), 100)
            with self.assertRaisesRegex(ValueError, 'Unknown normalization source'):
                prep(image, source='new-source')
            altered = copy.deepcopy(p); altered['statistics']['by_source']['landslide4sense']['mean'][0] += 1
            with self.assertRaisesRegex(ValueError, 'digest'):
                build_preprocess(altered)
            with self.assertRaisesRegex(ValueError, 'another training manifest'):
                validate_statistics(p, 'different')
            altered = copy.deepcopy(p)
            altered['statistics']['by_source']['landslide4sense']['std'][0] = 0
            altered['statistics_sha256'] = parameter_digest(altered['statistics'])
            with self.assertRaisesRegex(ValueError, 'Invalid mean/std'):
                build_preprocess(altered)
            effective = runner.effective_classifier(cfg, {'experiment_id': 'test'}, p, weights, 'resnet18')
            loaders = prepare_data(effective, root)
            self.assertEqual(next(iter(loaders['train']))['image'].shape[1], 14)
            effective['class_balance']['weights'][0] = 10
            with self.assertRaisesRegex(ValueError, 'Class weights differ'):
                prepare_data(effective, root)

    def test_image_class_weights_equalize_class_mass_and_match_weighted_bce(self):
        rows = [{'label': y} for y in [0, 1, 1, 1]]
        balance = class_balance(rows, 'train-only')
        self.assertAlmostEqual(balance['weights'][0]*1, balance['weights'][1]*3)
        self.assertAlmostEqual(sum(balance['weights'][r['label']] for r in rows)/4, 1)
        class Logits(nn.Module):
            def forward(self, x):
                return x
        samples = [dict(image=torch.tensor(x), label=torch.tensor(float(r['label'])))
                   for x, r in zip([2., -1., .5, 3.], rows)]
        loader = make_loader(samples, batch_size=3)
        report = run_epoch(Logits(), loader, torch.device('cpu'), class_weights=balance['weights'])
        losses = nn.functional.binary_cross_entropy_with_logits(torch.tensor([2., -1., .5, 3.]),
            torch.tensor([0., 1., 1., 1.]), reduction='none')
        expected = (losses*torch.tensor([2., 2/3, 2/3, 2/3])).mean()
        self.assertAlmostEqual(report['loss'], expected.item(), places=6)
        self.assertAlmostEqual(report['unweighted_loss'], losses.mean().item(), places=6)
        validation = run_epoch(Logits(), loader, torch.device('cpu'))
        self.assertAlmostEqual(validation['loss'], losses.mean().item(), places=6)
        self.assertNotIn('unweighted_loss', validation)

    @patch('src.training.train.build_model', side_effect=lambda *a: Tiny14())
    @patch('src.pipeline.maps.build_model', side_effect=lambda *a: Tiny14())
    @patch('src.segmentation.train.DeepLabV3Plus', TinySegmenter)
    def test_full_pipeline_no_train_gt_or_test_resumes_epochs_preserves_baseline(self, *_):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            work = Path(d)
            root = work/'original'; root.mkdir()
            base, cfg = fixture(root)
            run_experiment(cfg, root, root/'classifier')
            protocol = cam.read_json('configs/experiments/l4s_roy_14_v1/cam_ablation.json')
            protocol.update(base_config=str(root/'base.json'), intermediate_layers={'resnet18': 'backbone.layer3'})
            write_json(root/'base.json', base)
            write_json(work/'cam_plan.json', protocol)
            baseline = root/protocol['baseline_run']/'resnet18'
            generate(base, 'resnet18', 'val', root, baseline/'maps_val')
            calibrate(baseline/'maps_val', root, baseline/'calibration')
            materialize(baseline/'maps_val', baseline/'calibration/threshold.json', baseline/'pseudo_val')
            evaluate(baseline/'pseudo_val', root, baseline/'localization_val')
            generate(base, 'resnet18', 'train', root, baseline/'maps_train')
            materialize(baseline/'maps_train', baseline/'calibration/threshold.json', baseline/'pseudo_train')
            train_segmenter(base, root, baseline/'pseudo_train', baseline/'segmenter')
            evaluate_checkpoint(baseline/'segmenter/best.pt', root, 'val', baseline/'segmentation_val')
            source = work/'old_cam'
            cam.run(work/'cam_plan.json', root, output=source)
            originals, old_cam = cam.tree_hashes(root), cam.tree_hashes(source)
            plan = Path('configs/experiments/l4s_roy_14_v1/standardize_class_balance.json')
            output = work/'new'
            calls = 0
            def interrupt(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise RuntimeError('interrupted after epoch one')
                return run_epoch(*args, **kwargs)
            with patch('src.training.train.run_epoch', side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, 'interrupted after epoch one'):
                    runner.run(plan, root, source, output=output)
            state = torch.load(output/'resnet18/classifier/last.pt', weights_only=False)
            self.assertEqual(state['epoch'], 1)
            epoch_one = state['history'][0]
            runner.run(plan, root, source, output=output, resume=True, through='localization')
            history = cam.read_json(output/'resnet18/classifier/history.json')
            self.assertEqual(history[0], epoch_one)
            self.assertEqual(len(history), 2)
            self.assertIn('unweighted_loss', history[0]['train'])
            self.assertNotIn('unweighted_loss', history[0]['val'])
            self.assertFalse((output/'resnet18/segmenter').exists())
            self.assertTrue((output/'report_localization/index.html').exists())
            # Simulate interruption after the final classifier epoch but before stage commit.
            (output/'completed/resnet18_classifier.json').unlink()
            runner.run(plan, root, source, output=output, resume=True)
            self.assertTrue(cam.read_json(output/'resnet18/classifier/summary.json')['recovered_completed_checkpoint'])
            self.assertEqual(cam.read_json(output/'resnet18/classifier/history.json'), history)
            self.assertTrue((output/'report/index.html').is_file())
            rows = cam.read_json(output/'report/comparison.json')['results']
            self.assertEqual({r['stage'] for r in rows}, {'classification', 'pseudo_labels', 'pseudo_labels_fixed', 'segmentation'})
            self.assertEqual({r['dataset'] for r in rows}, {'all', 'landslide4sense', 'roy_l4s_pe'})
            self.assertEqual(cam.tree_hashes(root), originals)
            self.assertEqual(cam.tree_hashes(source), old_cam)
            self.assertFalse(list(root.glob('*_train_*_mask.h5')))
            self.assertFalse((root/'TEST_DOES_NOT_EXIST.csv').exists())
            finished_time = (output/'resnet18/classifier/best.pt').stat().st_mtime_ns
            # Same recovery boundary for the common segmenter.
            (output/'completed/resnet18_segmenter.json').unlink()
            runner.run(plan, root, source, output=output, resume=True)
            self.assertTrue(cam.read_json(output/'resnet18/segmenter/summary.json')['recovered_completed_checkpoint'])
            self.assertEqual((output/'resnet18/classifier/best.pt').stat().st_mtime_ns, finished_time)
            with self.assertRaises(FileExistsError):
                runner.run(plan, root, source, output=output)
            with (root/read_rows(root/'train.csv')[0]['image_path']).open('ab') as f:
                f.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'Admitted image changed'):
                runner.run(plan, root, source, output=output, resume=True)

    def test_plan_explicitly_rejects_test_and_training_label_gate(self):
        plan = cam.read_json('configs/experiments/l4s_roy_14_v1/standardize_class_balance.json')
        runner.validate_plan(plan)
        for key, value in [('test_enabled', True), ('fit_split', 'val'), ('train_gate', 'image_label')]:
            with self.assertRaisesRegex(ValueError, 'protocol'):
                runner.validate_plan(dict(plan, **{key: value}))


if __name__ == '__main__':
    unittest.main()

"""Train-only, per-source channel moments and explicit source-aware transforms."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from src.preprocessing.multispectral import Preprocess
from src.preprocessing.statistics import ChannelMoments


NORMALIZATION = 'train_source_standardize'


def parameter_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_statistics(preprocessing, train_manifest_hash=None, sources=None):
    s = preprocessing['statistics']
    if (s['fit_split'] != 'train' or s['estimator'] != 'pixel_population_mean_std_by_source'
            or s['masks_used'] is not False or s['labels_used'] is not False
            or s['zero_variance_policy'] != 'error' or s['clipping'] != 'none'):
        raise ValueError('Source statistics require explicit train-only unsupervised fitting')
    if parameter_digest(s) != preprocessing['statistics_sha256']:
        raise ValueError('Source statistics digest changed')
    if train_manifest_hash is not None and s['train_manifest_sha256'] != train_manifest_hash:
        raise ValueError('Statistics were fitted on another training manifest')
    if sources is not None and set(s['by_source']) != set(sources):
        raise ValueError('Statistics sources differ from the admitted sources')
    for values in s['by_source'].values():
        Preprocess(preprocessing['channels'], 'error', 'standardize', values['mean'], values['std'])
        if values['samples'] < 1 or min(values['pixel_counts']) < 1:
            raise ValueError('Empty source statistics')


class SourceStandardize:
    requires_source = True

    def __init__(self, config):
        validate_statistics(config)
        self.transforms = {source: Preprocess(config['channels'], config['nan_policy'], 'standardize',
                                              values['mean'], values['std'])
                           for source, values in config['statistics']['by_source'].items()}

    def __call__(self, array, *, source):
        if source not in self.transforms:
            raise ValueError(f'Unknown normalization source: {source}; never fit on evaluation data')
        return self.transforms[source](array)


def build_preprocess(config):
    if config['normalization'] == NORMALIZATION:
        return SourceStandardize(config)
    return Preprocess(config['channels'], config['nan_policy'], config['normalization'],
                      config.get('mean'), config.get('std'))


def class_balance(rows, manifest_hash):
    counts = Counter(int(r['label']) for r in rows)
    if set(counts) != {0, 1}:
        raise ValueError('Class balancing requires both binary image-label classes in train')
    return dict(method='inverse_frequency_mean_one', fit_split='train',
                train_manifest_sha256=manifest_hash,
                counts={str(c): counts[c] for c in (0, 1)},
                weights=[len(rows)/(2*counts[c]) for c in (0, 1)],
                validation_loss='unweighted', sampling='original_shuffle', scope='global_image_labels')


def fit_training_inputs(cfg, root, output):
    """Read only train images and image labels; never load any segmentation mask."""
    from src.pipeline.artifacts import dataset, sha256, relative_file
    from src.training.train import write_json
    root, output = Path(root), Path(output)
    ds = dataset(cfg, root, 'train')
    p = cfg['preprocessing']
    channels = p['channels']
    moments, sources, files = {}, Counter(), {}
    for i, row in enumerate(ds.rows):
        path = relative_file(root, row['image_path'])
        digest = sha256(path)
        expected = row.get('image_file_sha256') or row.get('source_file_sha256')
        if expected and digest != expected:
            raise ValueError(f'Training image changed: {row["sample_id"]}')
        files[row['sample_id']] = dict(image_path=row['image_path'], sha256=digest, source=row['dataset'])
        with h5py.File(path, 'r') as stream:
            x = stream[p['image_key']][:]
        if p['layout'] == 'CHW':
            x = x.transpose(1, 2, 0)
        if x.shape[:2] != (cfg['image_size'], cfg['image_size']):
            raise ValueError('Training image size differs from configuration')
        x = x[..., channels]
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite training image: explicit NoData policy required')
        source = row['dataset']
        moments.setdefault(source, ChannelMoments(len(channels))).update(x)
        sources[source] += 1
        if (i+1) % 250 == 0:
            print(f'Estadísticas de train: {i+1}/{len(ds)}', flush=True)
    s = dict(fit_split='train', estimator='pixel_population_mean_std_by_source',
             train_manifest_sha256=sha256(root/cfg['manifests']['train']),
             masks_used=False, labels_used=False, zero_variance_policy='error', clipping='none',
             training_images_sha256=parameter_digest(files), by_source={})
    for source, m in sorted(moments.items()):
        report = m.report()
        s['by_source'][source] = dict(samples=sources[source],
            mean=[v['mean'] for v in report], std=[v['std'] for v in report],
            minimum=[v['minimum'] for v in report], maximum=[v['maximum'] for v in report],
            pixel_counts=[v['finite_count'] for v in report])
    effective = copy.deepcopy(p)
    effective.update(normalization=NORMALIZATION, statistics=s, statistics_sha256=parameter_digest(s))
    validate_statistics(effective, s['train_manifest_sha256'], sources)
    balance = class_balance(ds.rows, s['train_manifest_sha256'])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'preprocessing.json', effective)
    write_json(output/'class_balance.json', balance)
    write_json(output/'training_images.json', files)
    print(f'Balanceo de imágenes: {balance["counts"]}; pesos [0, 1]: {balance["weights"]}', flush=True)
    return effective, balance

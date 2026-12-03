"""Export saved validation CAM ablations to PNG/HTML; no model execution."""
import argparse
import html
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.datasets.protocol import check_manifest_integrity, check_rows
from src.evaluation.spatial import spatial_metrics
from src.pipeline.artifacts import (ground_truth, load_arrays, load_artifact,
                                    read_rows, relative_file, sha256)


CONDITIONS = ('gradcam_original', 'layercam_original',
              'gradcam_intermediate', 'layercam_intermediate')
BRANCHES = ('resnet18', 'resnet50', 'deit_small', 'mit_b1')


def select_samples(rows, count, seed, explicit):
    by_id = {r['sample_id']: r for r in rows}
    if explicit:
        if len(set(explicit)) != len(explicit) or not set(explicit) <= by_id.keys():
            raise ValueError('Sample IDs must be unique and belong to this validation set')
        return [by_id[s] for s in explicit]
    if count < 1:
        raise ValueError('--samples must be positive')
    # Round robin by source and image label; never select by prediction or IoU.
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r['sample_id']):
        groups[(row['dataset'], row['label'])].append(row)
    rng = np.random.default_rng(seed)
    pools = [groups[k] for k in sorted(groups)]
    for pool in pools:
        rng.shuffle(pool)
    chosen = []
    while len(chosen) < min(count, len(rows)):
        for pool in pools:
            if pool and len(chosen) < min(count, len(rows)):
                chosen.append(pool.pop())
    return chosen


def display_rgb(root, row, preprocessing):
    with h5py.File(relative_file(root, row['image_path']), 'r') as stream:
        image = stream[preprocessing['image_key']][:]
    if preprocessing['layout'] == 'CHW':
        image = np.moveaxis(image, 0, -1)
    elif preprocessing['layout'] != 'HWC':
        raise ValueError('Unknown image layout')
    if image.ndim != 3 or image.shape[2] != 14:
        raise ValueError('This viewer expects the documented 14-channel images')
    rgb = image[..., [3, 2, 1]].astype(np.float64)
    if not np.isfinite(rgb).all():
        raise ValueError('Nonfinite RGB display values')
    for channel in range(3):
        band = rgb[..., channel]
        low, high = np.percentile(band, [2, 98])
        rgb[..., channel] = np.clip((band-low)/(high-low), 0, 1) if high > low else 0
    return rgb


def render(path, branch, row, rgb, target, panels, mode):
    fig, axes = plt.subplots(4, 5, figsize=(15, 12), layout='constrained')
    try:
        for i, panel in enumerate(panels):
            cam, mask = panel['map'], panel['mask']
            if rgb.shape[:2] != target.shape or cam.shape != target.shape or mask.shape != target.shape:
                raise ValueError('Image, ground truth and saved artifacts are not spatially aligned')
            if not np.isfinite(cam).all() or cam.min() < 0 or cam.max() > 1:
                raise ValueError('Invalid normalized localization map')
            axes[i, 0].imshow(rgb, interpolation='nearest')
            axes[i, 1].imshow(target, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            heat = axes[i, 2].imshow(cam, cmap='turbo', vmin=0, vmax=1, interpolation='nearest')
            axes[i, 3].imshow(rgb, interpolation='nearest')
            axes[i, 3].imshow(cam, cmap='turbo', vmin=0, vmax=1, alpha=.45, interpolation='nearest')
            if target.any() and not target.all():
                axes[i, 3].contour(target, levels=[.5], colors=['lime'], linewidths=.8)
            axes[i, 4].imshow(mask, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            iou = panel['iou']
            overlap = 'N/D (ambas vacías)' if iou is None else f'{100*iou:.2f}%'
            gate = '; descartada por clasificador' if panel['gated_out'] else ''
            titles = ['Imagen: RGB orientativo', 'Máscara real (referencia)',
                      f'Mapa: {panel["native_shape"][0]}×{panel["native_shape"][1]} → {cam.shape[0]}×{cam.shape[1]}',
                      'Superposición; contorno verde = real',
                      f'Pseudo: umbral={panel["threshold"]:.2f}\nIoU={overlap}{gate}']
            for ax, title in zip(axes[i], titles):
                ax.set_title(title, fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
            label = panel['condition'].replace('gradcam', 'Grad-CAM').replace('layercam', 'LayerCAM')
            axes[i, 0].set_ylabel(label.replace('_intermediate', '\ncapa intermedia').replace('_original', '\ncapa original'), fontsize=10)
        fig.colorbar(heat, ax=axes[:, 2], shrink=.65, label='Intensidad normalizada por imagen (no probabilidad)')
        fig.suptitle(f'{branch} | {row["sample_id"]} | {row["dataset"]} | etiqueta={row["label"]}\n'
                     f'P(huayco)={panels[0]["probability"]:.3f} | umbrales: {mode} | solo validación', fontsize=12)
        fig.supxlabel('RGB: canales 3/2/1, percentiles 2–98 solo para mostrar. Blanco = región marcada. '
                      'Los mapas conservan la normalización del experimento.', fontsize=9)
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)


def export(root, run, output, branches, count=8, seed=42, sample_ids=None, mode='selected'):
    root, run, output = Path(root).resolve(), Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Gallery already exists; choose another --output: {output}')
    if output.is_relative_to(run):
        raise ValueError('Store the gallery outside the completed experiment')
    experiment = json.loads((run/'experiment.json').read_text())
    signature = experiment['signature']
    plan, base = signature['plan'], signature['base']
    if (plan['split'] != 'val' or tuple(c['id'] for c in plan['conditions']) != CONDITIONS
            or base['dataset'] != 'l4s_roy_14_v1' or mode not in ('selected', 'fixed')):
        raise ValueError('Expected the saved fourteen-channel validation CAM ablation')
    if not branches or not set(branches) <= set(BRANCHES) & set(base['branches']):
        raise ValueError('Unknown branch')
    check_manifest_integrity(base, root, 'val')
    manifest = relative_file(root, base['manifests']['val'])
    original = read_rows(manifest)
    check_rows(base, original, 'val')
    chosen = select_samples(original, count, seed, sample_ids)
    sources = {str(run/'experiment.json'): sha256(run/'experiment.json'), str(manifest): sha256(manifest)}
    artifacts = {}
    suffix = '_fixed' if mode == 'fixed' else ''
    for branch in branches:
        for condition in CONDITIONS:
            directory = run/branch/condition
            maps, pseudo = directory/'maps_val', directory/('pseudo_val'+suffix)
            mm, mr = load_artifact(maps, 'maps')
            pm, pr = load_artifact(pseudo, 'pseudo_labels')
            for meta, rows in ((mm, mr), (pm, pr)):
                if (meta['split'] != 'val' or meta['branch'] != branch
                        or meta['source_manifest_sha256'] != sources[str(manifest)]
                        or meta['config']['preprocessing'] != base['preprocessing']
                        or len(rows) != len(original) or any(
                            any(row.get(k) != v for k, v in source.items())
                            for row, source in zip(rows, original))):
                    raise ValueError('Saved artifact differs from original validation population/protocol')
                check_rows(meta['config'], rows, 'val')
            if (pm['maps_metadata_sha256'] != sha256(maps/'metadata.json')
                    or pm['maps_manifest_sha256'] != mm['manifest_sha256']):
                raise ValueError('Pseudo-labels do not belong to these maps')
            for folder in (maps, pseudo):
                for filename in ('metadata.json', 'manifest.csv'):
                    sources[str(folder/filename)] = sha256(folder/filename)
            artifacts[branch, condition] = (maps, pseudo, pm,
                {r['sample_id']: r for r in mr}, {r['sample_id']: r for r in pr})
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for number, row in enumerate(chosen):
        rgb = display_rgb(root, row, base['preprocessing'])
        target = ground_truth(root, row)  # Validation reference only, no training.
        for key in ('image_path', 'mask_path'):
            path = relative_file(root, row[key])
            sources[str(path)] = sha256(path)
        for branch in branches:
            panels, details = [], []
            for condition in CONDITIONS:
                maps, pseudo, meta, map_rows, pseudo_rows = artifacts[branch, condition]
                mrow, prow = map_rows[row['sample_id']], pseudo_rows[row['sample_id']]
                ma, pa = load_arrays(maps, mrow), load_arrays(pseudo, prow)
                if not np.array_equal(ma['normalized'], pa['normalized']):
                    raise ValueError('Map and pseudo-label stored different normalized arrays')
                metrics = spatial_metrics(target, pa['pseudo_mask'])
                detail = dict(condition=condition, threshold=float(prow['pseudo_threshold']),
                    probability=float(mrow['probability']), native_shape=list(ma['signed_native'].shape),
                    gated_out=float(mrow['probability']) < meta['calibration']['classification_threshold'],
                    iou=metrics['iou'], map_sha256=mrow['artifact_sha256'], pseudo_sha256=prow['artifact_sha256'])
                details.append(detail)
                panels.append(dict(detail, map=ma['normalized'], mask=pa['pseudo_mask']))
            filename = f'{number:03d}_{branch}.png'
            render(output/filename, branch, row, rgb, target, panels, mode)
            records.append(dict(sample_id=row['sample_id'], dataset=row['dataset'], label=row['label'],
                                branch=branch, png=filename, png_sha256=sha256(output/filename), panels=details))
            print(f'{number+1}/{len(chosen)}: {branch} | {row["sample_id"]}', flush=True)
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(), run=str(run), split='val',
        mode=mode, seed=seed, selection='explicit_ids' if sample_ids else 'seeded_round_robin_dataset_label',
        selected_ids=[r['sample_id'] for r in chosen], requested_samples=count, sources=sources,
        exporter_sha256=sha256(Path(__file__)), rgb_indices=[3, 2, 1], display_percentiles=[2, 98],
        selection_uses_model_metrics=False, networks_executed=False, records=records)
    (output/'gallery.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+'\n')
    title = 'Revisión visual de pseudoetiquetas · validación'
    body = [f'<!doctype html><html lang="es"><meta charset="utf-8"><title>{title}</title>',
            '<style>body{font-family:system-ui;margin:24px;max-width:1600px}img{max-width:100%}summary{cursor:pointer;padding:12px}details{border:1px solid #ccc;margin:10px 0}</style>',
            f'<h1>{title}</h1><p>Umbrales: {mode}. Misma selección en todas las ramas. '
            'Selección cualitativa por fuente y etiqueta; no representa las proporciones del conjunto. '
            'El color del CAM es intensidad relativa, no probabilidad. Contorno verde: máscara real. '
            'IoU N/D: predicción y referencia vacías.</p>']
    for record in records:
        caption = html.escape(f'{record["sample_id"]} | {record["dataset"]} | etiqueta={record["label"]} | {record["branch"]}')
        body.append(f'<details><summary>{caption}</summary><a href="{record["png"]}">Abrir PNG</a>'
                    f'<br><img loading="lazy" src="{record["png"]}" alt="{caption}"></details>')
    (output/'index.html').write_text('\n'.join(body)+'\n</html>\n', encoding='utf-8')
    print(f'Galería: {output}/index.html ({len(records)} PNG). No se ejecutaron modelos.')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, help='Original dataset root')
    parser.add_argument('--run', default='results/ablations/l4s_roy_14_v1_cam_methods_seed42')
    parser.add_argument('--output', required=True, help='New gallery directory, outside the experiment')
    parser.add_argument('--branches', nargs='+', choices=BRANCHES, default=list(BRANCHES))
    parser.add_argument('--samples', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sample-id', action='append', help='Optional exact validation ID; repeatable')
    parser.add_argument('--threshold-mode', choices=('selected', 'fixed'), default='selected')
    args = parser.parse_args()
    export(args.root, args.run, args.output, args.branches, args.samples, args.seed,
           args.sample_id, args.threshold_mode)


if __name__ == '__main__':
    main()

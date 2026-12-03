"""Static figures for CAM diagnostics; saved separately from experiment artifacts."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def display_image(image):
    x = np.asarray(image)
    rgb = x[[3, 2, 1]].transpose(1, 2, 0).astype(float) if x.shape[0] >= 4 else np.repeat(x[0, :, :, None], 3, axis=2).astype(float)
    for channel in range(3):
        band = rgb[..., channel]
        lo, hi = np.percentile(band, [2, 98])
        rgb[..., channel] = np.clip((band-lo)/(hi-lo), 0, 1) if hi > lo else 0
    return rgb


def contour(ax, target):
    if target.any() and not target.all():
        ax.contour(target, levels=[.5], colors=['lime'], linewidths=.8)


def probe_figure(path, image, target, panels, title):
    fig, axes = plt.subplots(len(panels), 5, figsize=(15, 3*len(panels)), squeeze=False, layout='constrained')
    try:
        for row, panel in zip(axes, panels):
            row[0].imshow(display_image(image)); contour(row[0], target)
            signed = panel['signed_native']; bound = float(np.abs(signed).max()) or 1.
            im = row[1].imshow(signed, cmap='RdBu_r', vmin=-bound, vmax=bound, interpolation='nearest')
            fig.colorbar(im, ax=row[1], shrink=.65)
            im = row[2].imshow(panel['gradient_l1_map'], cmap='magma', interpolation='nearest')
            fig.colorbar(im, ax=row[2], shrink=.65)
            row[3].imshow(panel['normalized'], cmap='turbo', vmin=0, vmax=1, interpolation='nearest')
            contour(row[3], target)
            row[4].imshow(panel['pseudo_mask'], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            row[0].set_ylabel(panel['condition'].replace('_', '\n'), fontsize=9)
            names = ['Imagen; verde = máscara real', 'CAM nativo antes de ReLU\nAzul: negativo; rojo: positivo',
                     'Magnitud del gradiente\nCuadrícula nativa, sin suavizado',
                     'CAM normalizado guardado\nIntensidad relativa, no probabilidad',
                     f'Pseudo guardada; t={panel["threshold"]:.2f}\n{panel["empty_reason"]}']
            for ax, name in zip(row, names):
                ax.set_title(name, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(title, fontsize=12)
        fig.supxlabel('Diagnóstico de validación. Las escalas del mapa firmado y del gradiente son propias de cada panel.', fontsize=9)
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)


def occlusion_figure(path, image, target, results, title):
    sizes = sorted({r['patch_size'] for r in results})
    fig, axes = plt.subplots(len(sizes), 3, figsize=(12, 4*len(sizes)), squeeze=False, layout='constrained')
    try:
        for row, size in zip(axes, sizes):
            subset = [r for r in results if r['patch_size'] == size]
            bound = max(float(np.abs(r['mean_logit_drop']).max()) for r in subset) or 1.
            row[0].imshow(display_image(image)); contour(row[0], target)
            row[0].set_title(f'Ventana {size}×{size}; verde = real')
            for ax, fill in zip(row[1:], ('channel_mean', 'channel_median')):
                result = next(r for r in subset if r['fill'] == fill)
                im = ax.imshow(result['mean_logit_drop'], cmap='RdBu_r', vmin=-bound, vmax=bound, interpolation='nearest')
                contour(ax, target)
                ax.set_title('Relleno: '+('media por canal' if fill == 'channel_mean' else 'mediana por canal'))
                fig.colorbar(im, ax=ax, shrink=.7)
            for ax in row:
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(title, fontsize=12)
        fig.supxlabel('Rojo: tapar reduce el logit de huayco. Azul: tapar lo aumenta. No son probabilidades ni pseudomáscaras.\n'
                      'Promedio de ventanas superpuestas; resultados sensibles al relleno y tamaño. No prueba causalidad por sí solo.', fontsize=9)
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)

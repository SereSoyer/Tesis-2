"""Read-only gradient probes and occlusion; no spatial supervision or optimizer."""
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from src.localization.gradcam import GradCAM
from src.pseudo_labels.masks import normalize_map


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def parity_mass(array):
    """Mass at (row mod 2, col mod 2); descriptive, not a checkerboard verdict."""
    x = np.abs(np.asarray(array, dtype=np.float64))
    if x.ndim != 2 or not np.isfinite(x).all() or min(x.shape) < 2:
        raise ValueError('Expected finite spatial grid of at least 2x2')
    values = [float(x[i::2, j::2].sum()) for i in range(2) for j in range(2)]
    total = sum(values)
    return [v/total for v in values] if total else [None]*4


def empty_map_reason(signed, raw, normalized):
    if np.any(normalized):
        return 'nonempty_cam'
    if np.all(signed == 0):
        return 'zero_signed_map'
    if np.max(signed) <= 0 and np.all(raw == 0):
        return 'removed_by_relu'
    if np.max(raw) == np.min(raw):
        return 'constant_map_removed_by_normalization'
    return 'requires_review'


def probe(model, name, images, target_layer):
    """Use the existing spatial adapter; expose both CAM formulas before ReLU.

    Unlike production generation, zero gradients are retained as diagnostic data.
    Gradients are taken with respect to the positive logit, never a sigmoid score.
    """
    if images.ndim != 4 or images.shape[0] != 1:
        raise ValueError('Probe requires one NCHW image')
    model.eval()
    adapter = GradCAM(model, name, target_layer)
    try:
        with torch.enable_grad():
            logits = model(images.detach().requires_grad_(True))
            captured = adapter.activation
            if captured is None or logits.shape != (1,):
                raise ValueError('Missing activation or invalid binary classifier output')
            gradient, = torch.autograd.grad(logits.sum(), captured)
            a = adapter._spatial(captured, *images.shape[-2:])
            g = adapter._spatial(gradient, *images.shape[-2:])
            if not all(torch.isfinite(t).all() for t in (a, g, logits)):
                raise ValueError('Nonfinite diagnostic activation/gradient/logit')
            arrays = dict(activation=a[0].detach().cpu().numpy(),
                          gradient=g[0].detach().cpu().numpy(),
                          gradient_l1_map=g.abs().sum(1)[0].detach().cpu().numpy(),
                          positive_gradient_map=g.relu().sum(1)[0].detach().cpu().numpy())
            info = dict(target_layer=target_layer, spatial_adapter=adapter.adapter,
                logit=float(logits[0].detach()), probability=float(logits[0].detach().sigmoid()),
                native_shape=list(a.shape[-2:]), gradient_l1=float(g.abs().sum()),
                gradient_positive_fraction=float((g > 0).float().mean()),
                activation_negative_fraction=float((a < 0).float().mean()),
                gradient_parity_mass=parity_mass(arrays['gradient_l1_map']), methods={})
            if name == 'deit_small':
                prefix = model.backbone.num_prefix_tokens
                arrays['prefix_activation'] = captured[0, :prefix].detach().cpu().numpy()
                arrays['prefix_gradient'] = gradient[0, :prefix].detach().cpu().numpy()
                info['prefix_gradient_l1'] = float(gradient[:, :prefix].abs().sum())
            for method in ('gradcam', 'layercam'):
                weights = g.mean((-2, -1), keepdim=True) if method == 'gradcam' else g.relu()
                contributions = weights*a
                signed = contributions.sum(1)
                raw = F.interpolate(signed.relu()[:, None], size=images.shape[-2:],
                                    mode='bilinear', align_corners=False)[0, 0]
                sn, rn = signed[0].detach().cpu().numpy(), raw.detach().cpu().numpy()
                normalized, constant = normalize_map(rn)
                positive = float(contributions.relu().sum())
                negative = float((-contributions).relu().sum())
                total = positive+negative
                for key, value in dict(signed_native=sn, raw=rn, normalized=normalized).items():
                    arrays[method+'_'+key] = value
                info['methods'][method] = dict(
                    signed_min=float(sn.min()), signed_max=float(sn.max()),
                    signed_positive_fraction=float((sn > 0).mean()),
                    signed_negative_fraction=float((sn < 0).mean()),
                    positive_contribution_sum=positive, negative_contribution_abs_sum=negative,
                    cancellation_fraction=max(0., min(1., 1-float(signed.abs().sum())/total)) if total else None,
                    normalized_constant=constant, empty_reason=empty_map_reason(sn, rn, normalized),
                    positive_map_parity_mass=parity_mass(np.maximum(sn, 0)))
        return arrays, info
    finally:
        adapter.close()


def window_grid(height, width, patch, stride):
    if not 0 < stride <= patch <= min(height, width):
        raise ValueError('Require 0 < stride <= patch <= image size')
    def starts(size):
        values = list(range(0, size-patch+1, stride))
        if values[-1] != size-patch:
            values.append(size-patch)
        return values
    return [(y, x, y+patch, x+patch) for y in starts(height) for x in starts(width)]


def occlusion(model, images, patch, stride, fill, batch_size):
    """Scan all windows without masks; retain signed score changes and coverage.

    Fill values come from this already preprocessed image, once per channel.
    All channels share a window. No normalization is refitted after occlusion.
    """
    if images.ndim != 4 or images.shape[0] != 1 or batch_size < 1:
        raise ValueError('Expected one NCHW image and positive batch size')
    if fill not in ('channel_mean', 'channel_median') or not torch.isfinite(images).all():
        raise ValueError('Invalid fill/input')
    model.eval()
    height, width = images.shape[-2:]
    windows = window_grid(height, width, patch, stride)
    flattened = images[0].flatten(1)
    replacement = (flattened.mean(1) if fill == 'channel_mean'
                   else torch.quantile(flattened, .5, dim=1))[:, None, None]
    scores = []
    with torch.no_grad():
        original = model(images)
        if original.shape != (1,):
            raise ValueError('Expected one positive logit per image')
        for offset in range(0, len(windows), batch_size):
            group = windows[offset:offset+batch_size]
            batch = images.expand(len(group), -1, -1, -1).clone()
            for i, (y0, x0, y1, x1) in enumerate(group):
                batch[i, :, y0:y1, x0:x1] = replacement
            result = model(batch)
            if result.shape != (len(group),):
                raise ValueError('Invalid occlusion classifier output')
            scores.append(result.detach().cpu())
    scores = torch.cat(scores)
    if not torch.isfinite(scores).all() or not torch.isfinite(original).all():
        raise ValueError('Nonfinite occlusion prediction')
    logit = float(original[0])
    probability = float(original[0].sigmoid())
    drops = logit-scores.numpy()
    probability_drops = probability-scores.sigmoid().numpy()
    coverage = np.zeros((height, width), dtype=np.int32)
    heat = np.zeros((height, width), dtype=np.float64)
    for bounds, drop in zip(windows, drops):
        y0, x0, y1, x1 = bounds
        heat[y0:y1, x0:x1] += float(drop)
        coverage[y0:y1, x0:x1] += 1
    if not (coverage > 0).all():
        raise ValueError('Occlusion left uncovered pixels')
    return dict(window_bounds=np.asarray(windows), window_logits=scores.numpy(),
                window_logit_drop=drops, window_probability_drop=probability_drops,
                mean_logit_drop=heat/coverage, coverage=coverage,
                fill_values=replacement[:, 0, 0].detach().cpu().numpy()), dict(
                    original_logit=logit, original_probability=probability,
                    patch_size=patch, stride=stride, fill=fill, windows=len(windows),
                    max_logit_drop=float(drops.max()), min_logit_drop=float(drops.min()))

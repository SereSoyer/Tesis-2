import numpy as np


def training_gate(cfg):
    """Historical configurations retain predicted-presence gating."""
    gate = cfg['pseudo_labels'].get('train_gate', 'predicted_presence')
    if gate not in ('predicted_presence', 'image_label'):
        raise ValueError('train_gate must be predicted_presence or image_label')
    return gate


def normalize_map(raw):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or not raw.size or not np.isfinite(raw).all():
        raise ValueError('Expected finite nonempty 2D map')
    lo, hi = float(raw.min()), float(raw.max())
    constant = hi == lo
    return (np.zeros_like(raw) if constant else (raw - lo) / (hi - lo)), constant


def pseudo_mask(normalized, probability, threshold, classification_threshold=0.5):
    """Gate by predicted presence, including all validation/test predictions."""
    m = np.asarray(normalized)
    if m.ndim != 2 or not m.size or not np.isfinite(m).all() or ((m < 0) | (m > 1)).any():
        raise ValueError('Expected normalized finite 2D map')
    if not 0 < threshold < 1 or not 0 <= classification_threshold <= 1:
        raise ValueError('Invalid threshold')
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Invalid classification probability')
    return ((m >= threshold) & (probability >= classification_threshold)).astype(np.uint8)


def training_pseudo_mask(normalized, image_label, threshold, *, split):
    """Use an existing image label only on train; never accept a spatial target."""
    if split != 'train':
        raise ValueError('Image-label gating is restricted to train')
    if not np.isscalar(image_label) or image_label not in (0, 1):
        raise ValueError('Expected binary training image label')
    thresholded = pseudo_mask(normalized, 1.0, threshold)
    return thresholded if image_label == 1 else np.zeros_like(thresholded)

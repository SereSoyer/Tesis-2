"""Binary classification epochs. No spatial targets are consumed."""
import time
import torch
from src.evaluation import ClassificationMetrics


def run_epoch(model, loader, device, threshold=0.5, optimizer=None, expected_shape=None, class_weights=None):
    training = optimizer is not None
    model.train(training)
    metrics = ClassificationMetrics(threshold)
    total_loss, total_unweighted, count = 0.0, 0.0, 0
    weights = None
    if class_weights is not None:
        weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        if weights.shape != (2,) or not torch.isfinite(weights).all() or not (weights > 0).all():
            raise ValueError('Expected finite positive weights for image classes [0, 1]')
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch in loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            if expected_shape is not None and tuple(images.shape[1:]) != tuple(expected_shape):
                raise ValueError('Input shape differs from configuration; no implicit resize')
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if logits.shape != labels.shape:
                raise ValueError('Expected one logit per image')
            unweighted = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
            loss = (unweighted if weights is None else torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels, weight=weights[labels.long()]))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            if training:
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not all(torch.isfinite(g).all() for g in grads):
                    raise ValueError('Missing or nonfinite gradients')
                optimizer.step()
            metrics.update(labels, logits.detach().sigmoid())
            count += labels.numel()
            total_loss += loss.item() * labels.numel()
            total_unweighted += unweighted.item() * labels.numel()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    report = metrics.compute()
    report.update(loss=total_loss/count, seconds=time.perf_counter()-start)
    if weights is not None:
        report['unweighted_loss'] = total_unweighted/count
    return report

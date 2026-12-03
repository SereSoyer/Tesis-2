"""Positive-logit Grad-CAM for the four configured classifiers."""
import torch
from torch.nn import functional as F


class GradCAM:
    """Use a forward hook and autograd.grad without updating classifier weights.

    DeiT uses tokens before the final attention mixing, not final patch tokens.
    MiT's encoder output is already spatial. No ground-truth input is accepted.
    """
    def __init__(self, model, name, target_layer=None):
        self.model, self.name = model, name
        self.token_stride = None
        if name in ('resnet18', 'resnet50'):
            self.layer_name = target_layer or 'backbone.layer4'
            if self.layer_name not in ('backbone.layer2', 'backbone.layer3', 'backbone.layer4'):
                raise ValueError('Unsupported ResNet CAM target layer')
            layer = getattr(model.backbone, self.layer_name.split('.')[-1])
            self.adapter = 'cnn_spatial_features'
        elif name == 'deit_small':
            self.layer_name = target_layer or 'backbone.blocks[-1].norm1'
            supported = {'backbone.blocks[-1].norm1': -1, 'backbone.blocks[-2].norm1': -2}
            if self.layer_name not in supported:
                raise ValueError('Unsupported DeiT CAM target layer')
            layer = model.backbone.blocks[supported[self.layer_name]].norm1
            self.adapter = 'deit_patch_tokens_excluding_prefix'
        elif name == 'mit_b1':
            self.layer_name = target_layer or 'encoder.last_hidden_state'
            if self.layer_name == 'encoder.last_hidden_state':
                layer = model.encoder
                self.adapter = 'mit_final_spatial_features'
            elif self.layer_name == 'encoder.encoder.layer_norm[2]':
                layer = model.encoder.encoder.layer_norm[2]
                self.token_stride = 1
                for stride in model.encoder.config.strides[:3]:
                    self.token_stride *= stride
                self.adapter = 'mit_stage3_tokens_to_spatial'
            else:
                raise ValueError('Unsupported MiT CAM target layer')
        else:
            raise ValueError('No configured Grad-CAM adapter for this classifier')
        self.activation = None
        self.handle = layer.register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self.activation = output.last_hidden_state if self.layer_name == 'encoder.last_hidden_state' else output

    def _spatial(self, tensor, height, width):
        if self.name == 'deit_small':
            ph, pw = self.model.backbone.patch_embed.patch_size
            gh, gw = height // ph, width // pw
            prefix = self.model.backbone.num_prefix_tokens
            tensor = tensor[:, prefix:, :]
            if tensor.shape[1] != gh * gw:
                raise ValueError('DeiT token grid does not match input geometry')
            return tensor.reshape(tensor.shape[0], gh, gw, tensor.shape[-1]).permute(0, 3, 1, 2)
        if self.token_stride is not None:
            # Segformer uses odd kernels with symmetric padding: each stage ceil-divides H/W.
            gh = (height + self.token_stride - 1) // self.token_stride
            gw = (width + self.token_stride - 1) // self.token_stride
            if tensor.ndim != 3 or tensor.shape[1] != gh * gw:
                raise ValueError('MiT token grid does not match input geometry')
            return tensor.reshape(tensor.shape[0], gh, gw, tensor.shape[-1]).permute(0, 3, 1, 2)
        if tensor.ndim != 4:
            raise ValueError('Expected NCHW spatial activation')
        return tensor

    def _combine(self, activation, gradient):
        return (gradient.mean((-2, -1), keepdim=True) * activation).sum(1)

    def __call__(self, images):
        self.model.eval()
        self.activation = None
        with torch.enable_grad():
            images = images.detach().requires_grad_(True)
            logits = self.model(images)
            if self.activation is None or logits.shape != (images.shape[0],):
                raise ValueError('Expected captured features and one logit per image')
            gradient, = torch.autograd.grad(logits.sum(), self.activation)
            activation = self._spatial(self.activation, *images.shape[-2:])
            gradient = self._spatial(gradient, *images.shape[-2:])
            if not torch.isfinite(activation).all() or not torch.isfinite(gradient).all():
                raise ValueError('Nonfinite features or gradients')
            magnitude = gradient.abs().flatten(1).sum(1)
            if (magnitude == 0).any():
                raise ValueError('Zero spatial gradients: review target layer/checkpoint')
            signed = self._combine(activation, gradient)
            raw = F.interpolate(signed.relu()[:, None], size=images.shape[-2:],
                                mode='bilinear', align_corners=False)[:, 0]
            if not torch.isfinite(raw).all() or not torch.isfinite(logits).all():
                raise ValueError('Nonfinite attribution output')
            result = {'logits': logits.detach(), 'raw': raw.detach(),
                      'signed_native': signed.detach(), 'gradient_l1': magnitude.detach()}
        self.activation = None
        return result

    def close(self):
        self.handle.remove()
        self.activation = None

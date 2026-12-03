"""Single-layer LayerCAM, Jiang et al. (2021), equations 6–8.

https://mmcheng.net/mftp/Papers/21TIP_LayerCAM.pdf
Spatial weights are positive logit gradients; sum weighted activations then ReLU.
The inherited caller applies that ReLU, resizing and finite-gradient checks.
For DeiT/MiT this is an explicit experimental feature/token adaptation, not
attention rollout or a claim of reproducing the paper's CNN validation on ViTs.
No layer fusion, trained refinement, or parameter updates are performed.
"""
from src.localization.gradcam import GradCAM


class LayerCAM(GradCAM):
    def _combine(self, activation, gradient):
        return (gradient.relu() * activation).sum(1)

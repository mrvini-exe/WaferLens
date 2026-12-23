"""Grad-CAM: which regions of the wafer raised a class score?"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from waferlens.model import WaferNetMini


def grad_cam(
    model: WaferNetMini, x: torch.Tensor, target: torch.Tensor | None = None
) -> torch.Tensor:
    """Heatmaps in ``[0, 1]`` with shape ``(N, H, W)``, one per wafer.

    ``target`` is a class index per wafer; the default is the predicted class.
    A wafer with no positive evidence gets an all-zero map.
    """
    if model.training:
        raise ValueError("grad_cam needs the model in eval mode")
    captured = []
    handle = model.cam_layer.register_forward_hook(lambda m, i, out: captured.append(out))
    try:
        with torch.enable_grad():
            logits = model(x)
    finally:
        handle.remove()
    if target is None:
        target = logits.argmax(dim=1)

    features = captured[0]
    # In eval mode wafers do not interact, so the gradient of the sum holds
    # each wafer's own gradient.
    score = logits.gather(1, target.to(x.device)[:, None]).sum()
    (gradient,) = torch.autograd.grad(score, features)
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * features).sum(dim=1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[:, 0]
    peak = cam.amax(dim=(1, 2), keepdim=True)
    return torch.where(peak > 0, cam / peak.clamp_min(1e-12), cam)

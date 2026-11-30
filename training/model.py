"""Model construction and Grad-CAM for the candidate CNNs (via timm)."""
from pathlib import Path

import timm
import torch
import torch.nn.functional as F

from config import CLASSES, PRETRAINED, WEIGHTS_DIR


def build_model(name: str, pretrained: bool = True, drop_rate: float = 0.2) -> torch.nn.Module:
    """Create a 1-channel, 3-class model, starting from ImageNet weights if available.

    timm adapts the first convolution from 3 input channels to 1 by summing the RGB
    filters, and drops the 1000-class ImageNet head.
    """
    kwargs = dict(num_classes=len(CLASSES), in_chans=1, drop_rate=drop_rate)
    if not pretrained:
        return timm.create_model(name, pretrained=False, **kwargs)
    if name not in PRETRAINED:
        raise ValueError(f"No pretrained weights listed for {name}; add it to config.PRETRAINED")
    weights = WEIGHTS_DIR / PRETRAINED[name].rsplit("/", 1)[1]
    if not weights.exists():
        raise FileNotFoundError(f"{weights} is missing. Run: python training/download_weights.py {name}")
    return timm.create_model(name, pretrained=True,
                             pretrained_cfg_overlay=dict(file=str(weights)), **kwargs)


def freeze_early_layers(model: torch.nn.Module, n_stages: int) -> list:
    """Freeze the stem and the first n_stages stages; return the frozen modules.

    Early layers detect edges and textures that transfer well from ImageNet, and
    they run at the highest resolution, so skipping their gradients makes CPU
    training about twice as fast and reduces overfitting on a small dataset.
    Call .eval() on the returned modules after every model.train() so their
    batch-norm statistics stay fixed.
    """
    if n_stages <= 0:
        return []
    if hasattr(model, "blocks"):                      # EfficientNet, MobileNetV2/V3
        frozen = [model.conv_stem, model.bn1] + list(model.blocks[:n_stages])
    elif hasattr(model, "layer1"):                    # ResNet
        frozen = [model.conv1, model.bn1] + [getattr(model, f"layer{i}") for i in range(1, min(n_stages, 4) + 1)]
    else:
        raise ValueError(f"Don't know how to freeze {type(model).__name__}; use --freeze 0")
    for module in frozen:
        for p in module.parameters():
            p.requires_grad_(False)
    return frozen


def load_checkpoint(path, map_location="cpu"):
    """Load a model saved by train.py. Returns (model, checkpoint dict)."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    model = build_model(ckpt["model_name"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def predict_with_gradcam(model: torch.nn.Module, x: torch.Tensor, target: int | None = None):
    """Class probabilities plus a Grad-CAM map for one batch.

    Grad-CAM weights the last convolutional feature map by how much each channel
    raises the score of the target class (default: the predicted class), then keeps
    the positive part. Works for any timm CNN because it uses forward_features /
    forward_head instead of layer names.

    Returns probs (B, C) and cams (B, H, W) scaled to 0-1 at the input resolution.
    """
    model.eval()
    with torch.enable_grad():
        feats = model.forward_features(x)
        feats.retain_grad()
        logits = model.forward_head(feats)
        probs = logits.softmax(dim=1)
        cls = probs.argmax(dim=1) if target is None else torch.full((x.shape[0],), target)
        score = logits.gather(1, cls[:, None]).sum()
        model.zero_grad(set_to_none=True)
        score.backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    lo, hi = flat.min(dim=1).values, flat.max(dim=1).values
    cam = (cam - lo[:, None, None]) / (hi - lo).clamp_min(1e-8)[:, None, None]
    return probs.detach(), cam.detach()

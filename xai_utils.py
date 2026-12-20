"""Shared helpers for the XAI scripts (Tasks 3-6).

All methods explain the same scalar for the same images: the log-odds of the predicted class
(see predict_logodds). Every explanation method works on the same object: a PyTorch module that takes a batch of
grey-scale chest X-rays as floats in [0, 1] with shape (N, 1, 224, 224) and returns the two
class logits (NORMAL, PNEUMONIA). The model-specific pre-processing (VGG16 caffe scaling for
M1/M2, training-set standardisation for M3) lives inside the wrapper, so Grad-CAM, LIME and
RISE all see exactly the same function and the same images.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common_cxr import (CKPT, IMAGENET_MEAN, IMAGENET_STD, OUT, build_vgg16, load_gray, load_m1, load_m2, load_m3,
                        load_split)

XAI_OUT = os.path.join(OUT, "xai")
MAP_DIR = os.path.join(XAI_OUT, "maps")
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def no_inplace(model):
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False
    return model


class VGGGrey(nn.Module):
    """M1: grey [0,1] -> 3 identical channels -> caffe normalisation -> fine-tuned VGG16."""

    def __init__(self, vgg):
        super().__init__()
        self.net = no_inplace(vgg)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.target_layer = self.net.features[29]          # ReLU after conv5_3 (14 x 14 x 512)

    def forward(self, g):
        return self.net((g.repeat(1, 3, 1, 1) - self.mean) / self.std)


class VGGFeatLogReg(nn.Module):
    """M2 as one differentiable function: frozen VGG16 features -> GAP -> standardise -> logistic regression.
    Logits are (0, w.z + b) so that softmax gives the same P(PNEUMONIA) as sklearn."""

    def __init__(self, m2):
        super().__init__()
        self.net = no_inplace(build_vgg16()).features
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        sc, lr = m2["scaler"], m2["logreg"]
        self.register_buffer("mu", torch.tensor(sc.mean_, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sc.scale_, dtype=torch.float32))
        self.register_buffer("w", torch.tensor(lr.coef_[0], dtype=torch.float32))
        self.register_buffer("b", torch.tensor(lr.intercept_[0], dtype=torch.float32))
        self.target_layer = self.net[29]

    def forward(self, g):
        f = self.net((g.repeat(1, 3, 1, 1) - self.mean) / self.std).mean(dim=(2, 3))
        s = ((f - self.mu) / self.sd) @ self.w + self.b
        return torch.stack([torch.zeros_like(s), s], 1)


class CNNGrey(nn.Module):
    """M3: grey [0,1] -> training-set standardisation -> small CNN."""

    def __init__(self, cnn, mean, std):
        super().__init__()
        self.net = no_inplace(cnn)
        self.mean, self.std = float(mean), float(std)
        self.target_layer = self.net.features[18]          # ReLU of the 5th block (14 x 14 x 256)

    def forward(self, g):
        return self.net((g - self.mean) / self.std)


def load_explained_model(key=None):
    """Returns (key, wrapped model). key defaults to the model selected in Task 2 (best validation macro-F1)."""
    if key is None:
        key = json.load(open(os.path.join(OUT, "task2", "comparison_summary.json")))["selected_for_xai"]
    if key == "M1":
        model = VGGGrey(load_m1()[0])
    elif key == "M2":
        model = VGGFeatLogReg(load_m2())
    else:
        m3, ck = load_m3()
        model = CNNGrey(m3, ck["mean"], ck["std"])
    return key, model.eval()


def to_input(gray_u8):
    """uint8 (224,224) or (N,224,224) -> float tensor (N,1,224,224) in [0,1]."""
    g = np.asarray(gray_u8, dtype=np.float32) / 255.0
    if g.ndim == 2:
        g = g[None]
    return torch.from_numpy(g)[:, None]


@torch.no_grad()
def predict_proba(model, g, batch=32):
    """g: float tensor (N,1,224,224) in [0,1] -> numpy (N,2) class probabilities."""
    out = []
    for b in range(0, len(g), batch):
        out.append(torch.softmax(model(g[b:b + batch]), 1))
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_logodds(model, g, batch=32):
    """Log-odds of each class, log(p_c / (1 - p_c)) = z_c - z_other (two-class softmax).
    This is the score all three XAI methods explain: unlike the probability it does not saturate
    at 1.0, so perturbation methods (LIME, RISE) can still see changes for very confident
    predictions, and it equals the logit difference whose gradient Grad-CAM uses."""
    out = []
    for b in range(0, len(g), batch):
        z = model(g[b:b + batch])
        s = z[:, 1] - z[:, 0]
        out.append(torch.stack([-s, s], 1))
    return torch.cat(out).numpy()


def blur_baseline(gray01, sigma=10):
    """Heavily blurred copy of the image: the 'information removed' reference for RISE and the
    deletion/insertion tests (stays in the X-ray intensity range, unlike a black image)."""
    import cv2
    return cv2.GaussianBlur(np.asarray(gray01, np.float32), (0, 0), sigma)


# --------------------------------------------------------------------------------------------
# Lung-field masks (anatomical reference for judging whether explanations look at the lungs)
# --------------------------------------------------------------------------------------------
_SEG = None


def lung_field_mask(gray_u8):
    """Lung-field region of interest (224 x 224 bool) from the pretrained PSPNet anatomy
    segmenter in torchxrayvision (Left Lung + Right Lung outputs).

    The segmenter tends to leave out densely consolidated lung (it looks like soft tissue), which
    is exactly where pneumonia is. To avoid penalising explanations that focus on such regions,
    the detected lungs are mirrored about the spine and combined, then holes are filled."""
    global _SEG
    import torchxrayvision as xrv
    from scipy import ndimage as ndi
    if _SEG is None:
        _SEG = xrv.baseline_models.chestx_det.PSPNet().eval()
    x = torch.from_numpy(xrv.datasets.normalize(np.asarray(gray_u8, np.float32), 255))[None, None]
    x = F.interpolate(x, size=512, mode="bilinear", align_corners=False)
    with torch.no_grad():
        o = torch.sigmoid(_SEG(x))[0]
    names = _SEG.targets
    lungs = ((o[names.index("Left Lung")] > 0.5) | (o[names.index("Right Lung")] > 0.5)).numpy()
    spine = (o[names.index("Spine")] > 0.5).numpy()
    cx = int(np.round(np.nonzero(spine)[1].mean())) if spine.sum() > 50 else 256
    # mirror horizontally about column cx
    cols = np.arange(512)
    src = 2 * cx - cols
    mirror = np.zeros_like(lungs)
    ok = (src >= 0) & (src < 512)
    mirror[:, cols[ok]] = lungs[:, src[ok]]
    roi = ndi.binary_fill_holes(ndi.binary_closing(lungs | mirror, iterations=5))
    roi = F.interpolate(torch.from_numpy(roi.astype(np.float32))[None, None], size=224, mode="nearest")[0, 0]
    raw = F.interpolate(torch.from_numpy(lungs.astype(np.float32))[None, None], size=224, mode="nearest")[0, 0]
    return roi.numpy() > 0.5, raw.numpy() > 0.5


# --------------------------------------------------------------------------------------------
# Saliency-map statistics
# --------------------------------------------------------------------------------------------
def positive_mass_in(sal, mask):
    """Share of the positive saliency that falls inside mask."""
    p = np.clip(sal, 0, None)
    tot = p.sum()
    return float(p[mask].sum() / tot) if tot > 0 else float("nan")


def border_mask(width=0.08, size=224):
    k = int(round(width * size))
    m = np.zeros((size, size), bool)
    m[:k] = m[-k:] = True
    m[:, :k] = m[:, -k:] = True
    return m


def norm01(sal):
    s = np.asarray(sal, np.float32)
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo + 1e-12)


def save_map(case_id, method, sal, extra=None):
    os.makedirs(MAP_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(MAP_DIR, f"{case_id}__{method}.npz"), sal=np.asarray(sal, np.float32),
                        **(extra or {}))


def load_map(case_id, method):
    return np.load(os.path.join(MAP_DIR, f"{case_id}__{method}.npz"))["sal"]


def load_cases():
    import pandas as pd
    return pd.read_csv(os.path.join(XAI_OUT, "xai_cases.csv"))

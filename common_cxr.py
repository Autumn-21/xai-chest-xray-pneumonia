"""Shared settings for the chest X-ray pneumonia XAI project (WQF7009 Assignment 3)."""
import os
import re

# ---------------------------------------------------------------- paths
# The original Kaggle images are NOT stored in this repository (1.2 GB). By default the
# project expects them next to the project folder: ../chest_xray/{train,test,val}/{NORMAL,PNEUMONIA}
DATA_ROOT = os.environ.get("CXR_DATA_ROOT", os.path.join("..", "chest_xray"))
CACHE = os.path.join("data", "cache224")        # 224x224 grey-scale PNG copies (made by 01_prepare_data.py)
MANIFEST = os.path.join("data", "manifest.csv")  # one row per image (made by 01_prepare_data.py)
SPLIT = os.path.join("data", "split.csv")        # final train/val/test assignment (made by 02_make_split.py)
OUT = "outputs"
CKPT = "checkpoints"

# ---------------------------------------------------------------- settings
SEED = 2021
IMG_SIZE = 224
CLASSES = ["NORMAL", "PNEUMONIA"]                # target y: NORMAL = 0, PNEUMONIA = 1
VAL_FRACTION = 0.15                              # of patients in the training pool

# Preprocessing for the ImageNet VGG16 weights (original VGG release, "caffe" style):
# RGB in 0-255 minus channel means, no division by a standard deviation.
IMAGENET_MEAN = [123.68 / 255, 116.779 / 255, 103.939 / 255]
IMAGENET_STD = [1 / 255, 1 / 255, 1 / 255]


def patient_id(filename, label):
    """Patient identifier encoded in the Kaggle file names.
    PNEUMONIA: person1000_bacteria_2931.jpeg -> 'P-person1000'
    NORMAL:    IM-0115-0001.jpeg -> 'N-IM-0115';  NORMAL2-IM-1427-0001.jpeg -> 'N-NORMAL2-IM-1427'
    The prefix keeps the two numbering schemes apart."""
    name = os.path.basename(filename)
    if label == "PNEUMONIA":
        m = re.match(r"(person\d+)_", name)
        return "P-" + m.group(1) if m else "P-" + name
    m = re.match(r"((?:NORMAL\d+-)?IM-\d+)-", name)
    return "N-" + m.group(1) if m else "N-" + name


def subtype(filename, label):
    """bacteria / virus for PNEUMONIA images (from the file name), 'normal' otherwise."""
    if label != "PNEUMONIA":
        return "normal"
    name = os.path.basename(filename).lower()
    return "bacteria" if "bacteria" in name else ("virus" if "virus" in name else "unknown")


# ================================================================ data, models and metrics (Tasks 2-6)
import random

import numpy as np


def set_seed(seed=SEED):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split():
    import pandas as pd
    return pd.read_csv(SPLIT)


def load_gray(cache_file):
    """224x224 grey-scale image as uint8 array."""
    from PIL import Image
    return np.asarray(Image.open(os.path.join(CACHE, cache_file)))


def to_vgg_tensor(gray_u8):
    """Grey-scale uint8 (224x224) -> VGG16 input tensor (3x224x224): replicate the channel,
    scale to [0,1], subtract the ImageNet channel means (caffe-style, std = 1/255)."""
    import torch
    x = torch.from_numpy(gray_u8.astype(np.float32) / 255.0)[None].repeat(3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def vgg_tensor_to_gray(x):
    """Inverse of to_vgg_tensor (for display): returns float array in [0,1], shape 224x224."""
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    return np.clip(x.detach().cpu().numpy() * std + mean, 0, 1)[0]


class VGGDataset:
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return to_vgg_tensor(load_gray(r.cache_file)), int(r.y)


BASE_WEIGHTS = os.path.join("weights", "vgg16_imagenet_converted.pth")


def build_vgg16(base_weights=BASE_WEIGHTS):
    """M1 architecture: ImageNet VGG16 with a new 2-class output layer (NORMAL, PNEUMONIA)."""
    import torch
    import torch.nn as nn
    import torchvision.models as models
    m = models.vgg16(weights=None)
    if base_weights:
        m.load_state_dict(torch.load(base_weights, map_location="cpu"))
    m.classifier[6] = nn.Linear(m.classifier[6].in_features, 2)
    return m


def vgg16_trainable_state(m):
    keep = ("features.24.", "features.26.", "features.28.", "classifier.3.", "classifier.6.")
    return {k: v for k, v in m.state_dict().items() if k.startswith(keep)}


def load_m1(device="cpu"):
    """Fine-tuned VGG16 (M1): ImageNet base weights + saved fine-tuned layers, in eval mode."""
    import torch
    m = build_vgg16()
    ck = torch.load(os.path.join(CKPT, "m1_vgg16_finetuned.pt"), map_location="cpu")
    m.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=False)
    return m.to(device).eval(), ck


def binary_metrics(y, p_pneu, threshold=0.5):
    """Metrics with PNEUMONIA (1) as the positive class."""
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                                 recall_score, roc_auc_score, average_precision_score)
    y = np.asarray(y); p = np.asarray(p_pneu)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "accuracy": accuracy_score(y, pred),
            "f1_pneumonia": f1_score(y, pred), "f1_normal": f1_score(1 - y, 1 - pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "precision": precision_score(y, pred, zero_division=0), "recall_sensitivity": recall_score(y, pred),
            "specificity": tn / (tn + fp), "roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": threshold}


def build_small_cnn(channels=(16, 32, 64, 128, 256)):
    """M3 architecture: 5 x [3x3 conv - batch-norm - ReLU - 2x2 max-pool], GAP, dropout 0.3, linear -> 2."""
    import torch.nn as nn

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            layers, c_in = [], 1
            for c in channels:
                layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=False), nn.MaxPool2d(2)]
                c_in = c
            self.features = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c_in, 2))

        def forward(self, x):
            return self.head(self.features(x))

    return SmallCNN()


def m3_tensor(u8_batch, mean, std):
    """Grey-scale uint8 batch (N,224,224) -> M3 input (N,1,224,224) standardised with training statistics."""
    import torch
    x = torch.from_numpy(np.asarray(u8_batch).astype(np.float32) / 255.0)[:, None]
    return (x - mean) / std


def load_m3(device="cpu"):
    import torch
    ck = torch.load(os.path.join(CKPT, "m3_cnn_scratch.pt"), map_location="cpu")
    m = build_small_cnn()
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


def load_m2():
    """M2: (frozen ImageNet VGG16 conv1-5 + maxpool + GAP) -> StandardScaler -> LogisticRegression."""
    import joblib
    return joblib.load(os.path.join(CKPT, "m2_vgg16_features_logreg.joblib"))

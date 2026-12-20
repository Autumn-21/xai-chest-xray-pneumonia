# %% [markdown]
# # Task 2 (part 2) - Model M3: a small CNN trained from scratch
#
# Purpose in the comparison: does pretraining on ImageNet help? M3 sees the same 224 x 224
# grey-scale images but starts from random weights.
#
# * Input: 1 x 224 x 224, pixel values / 255, then standardised with the mean and standard
#   deviation of the TRAINING split (fitted on training data only).
# * Augmentation (training only): random rotation +/- 7 deg, shift +/- 5 %, scale 0.95-1.05,
#   brightness/contrast +/- 10 %. No horizontal flip (anatomy is not left-right symmetric).
# * Architecture: 5 x [3x3 conv - batch-norm - ReLU - 2x2 max-pool] with 16-32-64-128-256
#   channels, global average pooling, dropout 0.3, linear 256 -> 2.
# * Class-weighted cross-entropy, Adam (lr 1e-3, weight decay 1e-4), batch 32, 12 epochs;
#   the epoch with the best validation macro-F1 is kept.

# %% Imports
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T

from common_cxr import CKPT, OUT, SEED, binary_metrics, build_small_cnn, load_gray, load_split, set_seed

T2 = os.path.join(OUT, "task2")
os.makedirs(T2, exist_ok=True)
os.makedirs(CKPT, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))
set_seed()
split = load_split()
parts = {s: split[split.split == s].reset_index(drop=True) for s in ["train", "val", "test"]}

# %% Load all images into memory (uint8) and fit the scaling on the training split
IMGS = {s: np.stack([load_gray(f) for f in d.cache_file]) for s, d in parts.items()}
Y = {s: torch.tensor(d.y.values) for s, d in parts.items()}
MEAN = float(IMGS["train"].mean() / 255.0)
STD = float(IMGS["train"].std() / 255.0)
print("Training-split pixel mean/std (0-1 scale):", round(MEAN, 4), round(STD, 4))

augment = T.Compose([T.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                     T.ColorJitter(brightness=0.1, contrast=0.1)])


def to_tensor(u8_batch, train=False):
    x = torch.from_numpy(u8_batch.astype(np.float32) / 255.0)[:, None]
    if train:
        x = torch.stack([augment(xi) for xi in x])
    return (x - MEAN) / STD


def predict(model, u8, batch=64):
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(u8), batch):
            out.append(torch.softmax(model(to_tensor(u8[b:b + batch])), 1)[:, 1])
    return torch.cat(out).numpy()


if __name__ == "__main__":
    model = build_small_cnn()          # architecture defined in common_cxr.py
    n_params = sum(p.numel() for p in model.parameters())
    print(f"M3 parameters: {n_params:,}")
    counts = np.bincount(Y["train"].numpy(), minlength=2)
    w = torch.tensor(len(Y["train"]) / (2 * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    EPOCHS, BATCH = 12, 32
    rng = np.random.default_rng(SEED)
    log, best = [], {"macro_f1": -1}
    for ep in range(EPOCHS):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(Y["train"]))
        tot, correct = 0.0, 0
        for b in range(0, len(order), BATCH):
            ids = order[b:b + BATCH]
            x = to_tensor(IMGS["train"][ids], train=True)
            yb = Y["train"][ids]
            out = model(x)
            loss = loss_fn(out, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(ids); correct += (out.argmax(1) == yb).sum().item()
        pv = predict(model, IMGS["val"])
        mv = binary_metrics(Y["val"].numpy(), pv)
        row = {"epoch": ep + 1, "train_loss": tot / len(order), "train_acc": correct / len(order),
               "val_f1_pneumonia": mv["f1_pneumonia"], "val_macro_f1": mv["macro_f1"], "val_acc": mv["accuracy"],
               "val_auc": mv["roc_auc"], "seconds": time.time() - t0}
        log.append(row)
        print(f"M3 epoch {ep + 1}/{EPOCHS} loss {row['train_loss']:.4f} acc {row['train_acc']:.3f} | val F1(pn) "
              f"{mv['f1_pneumonia']:.4f} macro-F1 {mv['macro_f1']:.4f} AUC {mv['roc_auc']:.4f} ({row['seconds']:.0f}s)",
              flush=True)
        if mv["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": float(mv["macro_f1"]), "epoch": ep + 1, "f1_pneumonia": float(mv["f1_pneumonia"])}
            torch.save({"state_dict": model.state_dict(), "epoch": ep + 1, "mean": MEAN, "std": STD,
                        "val_macro_f1": float(mv["macro_f1"])}, os.path.join(CKPT, "m3_cnn_scratch.pt"))
    pd.DataFrame(log).to_csv(os.path.join(T2, "m3_train_log.csv"), index=False)
    json.dump({"params": n_params, "epochs": EPOCHS, "batch": BATCH, "lr": 1e-3, "weight_decay": 1e-4,
               "class_weights": w.tolist(), "train_pixel_mean": MEAN, "train_pixel_std": STD, "best": best},
              open(os.path.join(T2, "m3_training.json"), "w"), indent=1)
    print("M3 best epoch:", best)

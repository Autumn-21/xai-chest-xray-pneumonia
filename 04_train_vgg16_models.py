# %% [markdown]
# # Task 2 (part 1) - Models M1 and M2, both built on the ImageNet VGG16
#
# * **M1 - VGG16 fine-tuned.** ImageNet VGG16 [Simonyan & Zisserman 2015] with a new
#   2-class output layer (NORMAL, PNEUMONIA). Conv blocks 1-4 and fc6 are frozen; conv
#   block 5, fc7 and the new output layer are trained with class-weighted cross-entropy
#   (Adam, lr 1e-4, batch 32, 6 epochs); the epoch with the best validation macro-F1 is kept.
# * **M2 - frozen VGG16 features + logistic regression.** The pretrained network is not
#   changed: conv blocks 1-5 + max-pooling give a 512 x 7 x 7 map that is global-average
#   pooled to 512 features, standardised (fitted on the training split) and classified by a
#   class-balanced logistic regression; C is chosen by validation macro-F1.
#
# Because blocks 1-4 are frozen in both models, their output (512 x 14 x 14) is computed
# once for every image and cached; this makes CPU training feasible and gives exactly the
# same result as running the frozen layers every time. No data augmentation is used for
# these two models (a cached frozen-layer output cannot be augmented; horizontal flips are
# also anatomically wrong for chest X-rays because the heart lies on the left).

# %% Imports
import json
import os
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from common_cxr import (CKPT, OUT, SEED, VGGDataset, binary_metrics, build_vgg16, load_split, set_seed,
                        vgg16_trainable_state)

T2 = os.path.join(OUT, "task2")
for d in (T2, CKPT, "cache"):
    os.makedirs(d, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))
set_seed()
split = load_split()
idx = {s: np.where(split.split.values == s)[0] for s in ["train", "val", "test"]}
y_all = split.y.values
print({s: len(v) for s, v in idx.items()})

base = build_vgg16().eval()
frozen = base.features[:24]

# %% Cache the frozen blocks 1-4 output for every image (fp16, resumable per split)
def cache_split(s):
    path = f"cache/feat24_{s}.pt"
    if os.path.exists(path):
        return torch.load(path)
    ds = VGGDataset(split.iloc[idx[s]])
    out, t0 = [], time.time()
    with torch.no_grad():
        for b in range(0, len(ds), 16):
            x = torch.stack([ds[i][0] for i in range(b, min(b + 16, len(ds)))])
            out.append(frozen(x).half())
            if (b // 16) % 40 == 0:
                print(f"  {s}: {b + len(x)}/{len(ds)} ({time.time() - t0:.0f}s)", flush=True)
    feats = torch.cat(out)
    torch.save(feats, path)
    return feats

F = {s: cache_split(s) for s in ["train", "val", "test"]}
print("Cached:", {s: tuple(v.shape) for s, v in F.items()})
Y = {s: torch.tensor(y_all[idx[s]]) for s in F}

# %% M2 - frozen VGG16 features + logistic regression
pre_block5 = base.features[24:]          # pretrained conv block 5 + max-pool (frozen)


def gap_features(feats):
    out = []
    with torch.no_grad():
        for b in range(0, len(feats), 64):
            out.append(pre_block5(feats[b:b + 64].float()).mean(dim=(2, 3)))
    return torch.cat(out).numpy()


G = {s: gap_features(F[s]) for s in F}
scaler = StandardScaler().fit(G["train"])
Z = {s: scaler.transform(G[s]) for s in G}
search = []
for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED).fit(Z["train"], Y["train"].numpy())
    f = f1_score(Y["val"].numpy(), lr.predict(Z["val"]), average="macro")
    search.append({"C": C, "val_macro_f1": f})
    print(f"M2 C={C:<6} validation macro-F1 {f:.4f}")
best_C = max(search, key=lambda r: r["val_macro_f1"])["C"]
m2 = LogisticRegression(C=best_C, class_weight="balanced", max_iter=5000, random_state=SEED).fit(Z["train"], Y["train"].numpy())
joblib.dump({"scaler": scaler, "logreg": m2, "C": best_C, "feature": "pretrained VGG16 conv1-5 + maxpool, global average pool (512)"},
            os.path.join(CKPT, "m2_vgg16_features_logreg.joblib"))
m2_val = binary_metrics(Y["val"].numpy(), m2.predict_proba(Z["val"])[:, 1])
print(f"M2 selected C={best_C}: validation F1(pneumonia) {m2_val['f1_pneumonia']:.4f}, macro-F1 {m2_val['macro_f1']:.4f}")

# %% M1 - fine-tune conv block 5, fc7 and the new output layer
model = build_vgg16()
for p in model.parameters():
    p.requires_grad_(False)
for layer in [model.features[24], model.features[26], model.features[28], model.classifier[3], model.classifier[6]]:
    for p in layer.parameters():
        p.requires_grad_(True)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all = sum(p.numel() for p in model.parameters())
print(f"M1 trainable parameters: {n_train:,} of {n_all:,}")


def tail(feats):
    x = model.features[24:](feats)
    x = torch.flatten(model.avgpool(x), 1)
    return model.classifier(x)


counts = np.bincount(Y["train"].numpy(), minlength=2)
w = torch.tensor(len(Y["train"]) / (2 * counts), dtype=torch.float32)
loss_fn = nn.CrossEntropyLoss(weight=w)
opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
EPOCHS, BATCH = 6, 32
rng = np.random.default_rng(SEED)


def predict_tail(feats):
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(feats), 64):
            out.append(torch.softmax(tail(feats[b:b + 64].float()), 1)[:, 1])
    return torch.cat(out).numpy()


log, best = [], {"macro_f1": -1}
for ep in range(EPOCHS):
    t0 = time.time()
    model.train()
    order = rng.permutation(len(F["train"]))
    tot, correct = 0.0, 0
    for b in range(0, len(order), BATCH):
        ids = torch.as_tensor(order[b:b + BATCH])
        out = tail(F["train"][ids].float())
        loss = loss_fn(out, Y["train"][ids])
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item() * len(ids); correct += (out.argmax(1) == Y["train"][ids]).sum().item()
    pv = predict_tail(F["val"])
    mv = binary_metrics(Y["val"].numpy(), pv)
    row = {"epoch": ep + 1, "train_loss": tot / len(order), "train_acc": correct / len(order),
           "val_f1_pneumonia": mv["f1_pneumonia"], "val_macro_f1": mv["macro_f1"], "val_acc": mv["accuracy"],
           "val_auc": mv["roc_auc"], "seconds": time.time() - t0}
    log.append(row)
    print(f"M1 epoch {ep + 1}/{EPOCHS} loss {row['train_loss']:.4f} acc {row['train_acc']:.3f} | val F1(pn) "
          f"{mv['f1_pneumonia']:.4f} macro-F1 {mv['macro_f1']:.4f} AUC {mv['roc_auc']:.4f} ({row['seconds']:.0f}s)", flush=True)
    if mv["macro_f1"] > best["macro_f1"]:
        best = {"macro_f1": float(mv["macro_f1"]), "epoch": ep + 1, "f1_pneumonia": float(mv["f1_pneumonia"])}
        torch.save({"state_dict": {k: v.half() for k, v in vgg16_trainable_state(model).items()},
                    "epoch": ep + 1, "val_macro_f1": float(mv["macro_f1"]), "classes": ["NORMAL", "PNEUMONIA"],
                    "note": "fine-tuned layers only (fp16); base = weights/vgg16_imagenet_converted.pth"},
                   os.path.join(CKPT, "m1_vgg16_finetuned.pt"))

import pandas as pd
pd.DataFrame(log).to_csv(os.path.join(T2, "m1_train_log.csv"), index=False)
json.dump({"m1": {"trainable_params": n_train, "total_params": n_all, "epochs": EPOCHS, "batch": BATCH, "lr": 1e-4,
                  "class_weights": w.tolist(), "best": best},
           "m2": {"C_search": search, "best_C": best_C, "n_features": 512}},
          open(os.path.join(T2, "vgg16_models_training.json"), "w"), indent=1)
print("M1 best epoch:", best)

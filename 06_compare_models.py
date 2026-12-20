# %% [markdown]
# # Task 2 (part 3) - Evaluate and compare the three models with the F1 score
#
# All three models are evaluated end-to-end on the raw 224 x 224 images of the validation
# split (used for model selection) and the untouched test split (reported once):
#   M1 fine-tuned VGG16 | M2 frozen VGG16 features + logistic regression | M3 small CNN from scratch
# Positive class = PNEUMONIA (1); decision threshold 0.5 on P(PNEUMONIA) for every model.
# Main metric: F1 for PNEUMONIA (as required by the brief) plus macro-F1 (both classes
# weighted equally - important because NORMAL is the minority class), with precision,
# recall (sensitivity), specificity, ROC-AUC, confusion matrices and bootstrap 95 % CIs.
# The model used for the XAI tasks is chosen by VALIDATION macro-F1 (never by the test set).

# %% Imports
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_curve, roc_curve

from common_cxr import (OUT, SEED, VGGDataset, binary_metrics, build_vgg16, load_gray, load_m1, load_m2, load_m3,
                        load_split, m3_tensor, set_seed)

T2 = os.path.join(OUT, "task2")
os.makedirs(T2, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))
set_seed()
split = load_split()
parts = {s: split[split.split == s].reset_index(drop=True) for s in ["val", "test"]}
NAMES = {"M1": "M1 VGG16 fine-tuned", "M2": "M2 VGG16 features + LogReg", "M3": "M3 CNN from scratch"}

m1, ck1 = load_m1()
m2 = load_m2()
m3, ck3 = load_m3()
pre = build_vgg16().eval()                    # unchanged ImageNet VGG16 for M2's features


def probs(df):
    ds = VGGDataset(df)
    p1, feats = [], []
    with torch.no_grad():
        for b in range(0, len(ds), 16):
            x = torch.stack([ds[i][0] for i in range(b, min(b + 16, len(ds)))])
            p1.append(torch.softmax(m1(x), 1)[:, 1])
            feats.append(pre.features(x).mean(dim=(2, 3)))
    p1 = torch.cat(p1).numpy()
    z = m2["scaler"].transform(torch.cat(feats).numpy())
    p2 = m2["logreg"].predict_proba(z)[:, 1]
    u8 = np.stack([load_gray(f) for f in df.cache_file])
    p3 = []
    with torch.no_grad():
        for b in range(0, len(u8), 64):
            p3.append(torch.softmax(m3(m3_tensor(u8[b:b + 64], ck3["mean"], ck3["std"])), 1)[:, 1])
    return {"M1": p1, "M2": p2, "M3": torch.cat(p3).numpy()}


P = {s: probs(d) for s, d in parts.items()}

# %% Metrics table with bootstrap confidence intervals for the test F1 scores
rng = np.random.default_rng(SEED)
rows = []
for s in ["val", "test"]:
    y = parts[s].y.values
    for k in NAMES:
        r = {"split": s, "model": NAMES[k], **binary_metrics(y, P[s][k])}
        if s == "test":
            pred = (P[s][k] >= 0.5).astype(int)
            bs_f1, bs_mf1 = [], []
            for _ in range(1000):
                i = rng.integers(0, len(y), len(y))
                bs_f1.append(f1_score(y[i], pred[i]))
                bs_mf1.append(f1_score(y[i], pred[i], average="macro"))
            r["f1_pneumonia_ci95"] = [float(np.percentile(bs_f1, 2.5)), float(np.percentile(bs_f1, 97.5))]
            r["macro_f1_ci95"] = [float(np.percentile(bs_mf1, 2.5)), float(np.percentile(bs_mf1, 97.5))]
        rows.append(r)
res = pd.DataFrame(rows)
cols = ["split", "model", "f1_pneumonia", "f1_normal", "macro_f1", "accuracy", "precision", "recall_sensitivity",
        "specificity", "roc_auc", "tn", "fp", "fn", "tp"]
print(res[cols].round(4).to_string(index=False))
res.to_csv(os.path.join(T2, "model_comparison.csv"), index=False)

val = res[res.split == "val"].set_index("model")
best_key = max(NAMES, key=lambda k: val.loc[NAMES[k], "macro_f1"])
print("\nModel selected for XAI (best validation macro-F1):", NAMES[best_key])

# per-image test predictions (used to choose the XAI cases)
pred_df = parts["test"][["cache_file", "file", "label", "y", "subtype", "patient_id"]].copy()
for k in NAMES:
    pred_df[f"p_pneumonia_{k}"] = P["test"][k]
    pred_df[f"pred_{k}"] = (P["test"][k] >= 0.5).astype(int)
pred_df.to_csv(os.path.join(T2, "test_predictions.csv"), index=False)

# %% Figures
colors = {"M1": "#C44E52", "M2": "#4C72B0", "M3": "#55A868"}
te = res[res.split == "test"].set_index("model")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
x = np.arange(3); wbar = 0.25
for j, (metric, lab) in enumerate([("f1_pneumonia", "F1 (PNEUMONIA)"), ("f1_normal", "F1 (NORMAL)"), ("macro_f1", "Macro-F1")]):
    vals = [te.loc[NAMES[k], metric] for k in NAMES]
    bars = axes[0].bar(x + (j - 1) * wbar, vals, wbar, label=lab)
    for xi, k, v in zip(x + (j - 1) * wbar, NAMES, vals):
        top = te.loc[NAMES[k], "f1_pneumonia_ci95"][1] if metric == "f1_pneumonia" else v
        axes[0].text(xi, top + 0.012, f"{v:.2f}", ha="center", fontsize=8)
for xi, k in zip(x, NAMES):
    lo, hi = te.loc[NAMES[k], "f1_pneumonia_ci95"]
    axes[0].plot([xi - wbar, xi - wbar], [lo, hi], color="k", lw=1)
axes[0].set_xticks(x); axes[0].set_xticklabels([NAMES[k].replace(" ", "\n", 1) for k in NAMES], fontsize=9)
axes[0].set_ylim(0, 1.15); axes[0].set_title("Test-set F1 scores (black line: 95% CI of F1-PNEUMONIA)")
axes[0].legend(fontsize=8, loc="upper center", ncol=3)
y = parts["test"].y.values
for k in NAMES:
    fpr, tpr, _ = roc_curve(y, P["test"][k])
    axes[1].plot(fpr, tpr, color=colors[k], label=f"{NAMES[k]} (AUC {te.loc[NAMES[k], 'roc_auc']:.3f})")
    pr, rc, _ = precision_recall_curve(y, P["test"][k])
    axes[2].plot(rc, pr, color=colors[k], label=NAMES[k])
axes[1].plot([0, 1], [0, 1], "k:", lw=1); axes[1].set_xlabel("False positive rate (1 - specificity)")
axes[1].set_ylabel("True positive rate (sensitivity)"); axes[1].set_title("ROC curves (test)"); axes[1].legend(fontsize=8)
axes[2].set_xlabel("Recall (PNEUMONIA)"); axes[2].set_ylabel("Precision (PNEUMONIA)")
axes[2].set_title("Precision-recall curves (test)"); axes[2].legend(fontsize=8); axes[2].set_ylim(0.5, 1.01)
for ax in axes[1:]:
    ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(T2, "model_comparison.png"), dpi=130); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, k in zip(axes, NAMES):
    r = te.loc[NAMES[k]]
    cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=390)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > 200 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["NORMAL", "PNEUMONIA"]); ax.set_yticks([0, 1])
    ax.set_yticklabels(["NORMAL", "PNEUMONIA"]); ax.set_xlabel("Predicted"); ax.set_ylabel("True label")
    ax.set_title(f"{NAMES[k]}\nF1 {r.f1_pneumonia:.3f}, macro-F1 {r.macro_f1:.3f}", fontsize=10)
fig.suptitle("Test-set confusion matrices (n = 624; row percentages)", fontsize=12, y=1.0)
fig.tight_layout(); fig.savefig(os.path.join(T2, "confusion_matrices.png"), dpi=130, bbox_inches="tight"); plt.close(fig)

# training curves (M1 and M3 are trained by epochs; M2 is a convex logistic regression tuned over C)
m1_log = pd.read_csv(os.path.join(T2, "m1_train_log.csv"))
m3_log = pd.read_csv(os.path.join(T2, "m3_train_log.csv"))
m2_info = json.load(open(os.path.join(T2, "vgg16_models_training.json")))["m2"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for log, k in [(m1_log, "M1"), (m3_log, "M3")]:
    axes[0].plot(log.epoch, log.train_loss, "o-", color=colors[k], label=f"{NAMES[k]} - training loss")
    axes[1].plot(log.epoch, log.train_acc, "o--", color=colors[k], alpha=0.6, label=f"{NAMES[k]} - training accuracy")
    axes[1].plot(log.epoch, log.val_macro_f1, "o-", color=colors[k], label=f"{NAMES[k]} - validation macro-F1")
    best = log.loc[log.val_macro_f1.idxmax()]
    axes[1].scatter([best.epoch], [best.val_macro_f1], s=150, facecolors="none", edgecolors="k", zorder=5)
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Class-weighted cross-entropy"); axes[0].set_title("Training loss")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score"); axes[1].set_ylim(0.8, 1.0)
axes[1].set_title("Training accuracy vs validation macro-F1\n(circle = checkpoint kept)")
cs = m2_info["C_search"]
axes[2].semilogx([d["C"] for d in cs], [d["val_macro_f1"] for d in cs], "o-", color=colors["M2"])
axes[2].scatter([m2_info["best_C"]], [max(d["val_macro_f1"] for d in cs)], s=150, facecolors="none", edgecolors="k")
axes[2].set_xlabel("Inverse regularisation C"); axes[2].set_ylabel("Validation macro-F1")
axes[2].set_title("M2: choice of C on the validation set (circle = chosen)")
for ax in axes:
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8); axes[1].legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(T2, "training_curves.png"), dpi=130); plt.close(fig)

json.dump({"selected_for_xai": best_key, "selected_name": NAMES[best_key],
           "selection_rule": "highest validation macro-F1 at threshold 0.5",
           "results": res.to_dict(orient="records")}, open(os.path.join(T2, "comparison_summary.json"), "w"),
          indent=1, default=float)
print("Saved to", T2)

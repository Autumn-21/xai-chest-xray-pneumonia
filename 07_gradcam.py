# %% [markdown]
# # Task 3 - XAI method 1: Grad-CAM
#
# Model explained: the model selected in Task 2 on VALIDATION macro-F1 (06_compare_models.py).
# Grad-CAM (Selvaraju et al., 2017) weights each feature map of the last convolutional layer by
# the spatial average of the gradient of the class score, sums them and keeps the positive part:
#       L^c = ReLU( sum_k  a_k^c A^k ),   a_k^c = mean_ij  d y^c / d A^k_ij
# The 14 x 14 map is up-sampled to 224 x 224 and overlaid on the X-ray.
# Class score y^c = log-odds of class c = z_c - z_other (logit difference). The same score is
# explained by LIME and RISE; it does not saturate the way the softmax probability does.
#
# Explained class: the class the model PREDICTED for that image (TP/FP -> PNEUMONIA,
# TN/FN -> NORMAL). The same images and the same class are used for LIME and RISE.
#
# This script
#   1. selects the explanation cases from the untouched test set: 2 true positives, 2 true
#      negatives, 2 false positives and 2 false negatives (the most confident one and the one with
#      median confidence in each group),
#   2. computes Grad-CAM for them (own implementation, cross-checked against the pytorch-grad-cam
#      library) and a lung-field mask for each image,
#   3. runs a model-randomisation sanity check (Adebayo et al., 2018),
#   4. runs Grad-CAM over the whole test set to describe the model's overall logic: average
#      heat-maps and how much of the heat falls inside the lung fields.

# %% Imports
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from common_cxr import OUT, SEED, load_gray, load_split, set_seed
from xai_utils import (CLASS_NAMES, XAI_OUT, border_mask, load_explained_model, lung_field_mask, norm01,
                       positive_mass_in, save_map, to_input)

os.makedirs(XAI_OUT, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))
set_seed()
KEY, model = load_explained_model()
print("Explaining model", KEY)


# %% Grad-CAM implementation
class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, g, target):
        """g: (1,1,224,224) in [0,1]; returns (224x224 map in [0,1] scale-free, P(target), raw 14x14 map)."""
        self.model.zero_grad()
        logits = self.model(g)
        (logits[0, target] - logits[0, 1 - target]).backward()      # log-odds of the target class
        w = self.grads.mean(dim=(2, 3), keepdim=True)                 # a_k^c
        cam = F.relu((w * self.acts).sum(1, keepdim=True)).detach()   # 1 x 1 x 14 x 14
        up = F.interpolate(cam, size=224, mode="bilinear", align_corners=False)[0, 0].numpy()
        p = torch.softmax(logits.detach(), 1)[0, target].item()
        return up, p, cam[0, 0].numpy()


gradcam = GradCAM(model, model.target_layer)

# %% 1. Choose the explanation cases from the test-set predictions of the selected model
pred = pd.read_csv(os.path.join(OUT, "task2", "test_predictions.csv"))
split = load_split().set_index("cache_file")
pred["p"] = pred[f"p_pneumonia_{KEY}"]
pred["pred"] = pred[f"pred_{KEY}"]
pred["category"] = np.select([(pred.y == 1) & (pred.pred == 1), (pred.y == 0) & (pred.pred == 0),
                              (pred.y == 0) & (pred.pred == 1)], ["TP", "TN", "FP"], "FN")
pred["confidence"] = np.where(pred.pred == 1, pred.p, 1 - pred.p)
print(pred.category.value_counts().to_dict())
cases = []


def add_case(i, case_id, which):
    r = pred.loc[i]
    cases.append({"case_id": case_id, "category": r.category, "which": which,
                  "cache_file": r.cache_file, "file": r.file, "label": r.label, "y": int(r.y),
                  "pred": int(r.pred), "pred_label": CLASS_NAMES[int(r.pred)], "p_pneumonia": float(r.p),
                  "target": int(r.pred), "subtype": r.subtype,
                  "orig_w": int(split.loc[r.cache_file, "orig_w"]), "orig_h": int(split.loc[r.cache_file, "orig_h"])})


for cat in ["TP", "TN", "FP", "FN"]:
    g = pred[pred.category == cat].sort_values("confidence", ascending=False)
    if len(g) == 0:
        print(f"No {cat} cases for {KEY} on the test set - category unavailable")
        continue
    add_case(g.index[0], f"{cat}1", "most confident")
    med = g.iloc[(g.confidence - g.confidence.median()).abs().argsort()].index
    add_case([i for i in med if i != g.index[0]][0], f"{cat}2", "median confidence")
# If a whole error type is missing (e.g. no false negatives), add the borderline cases nearest to the
# threshold instead: the least confident TP (closest to becoming a FN) and the least confident FP.
if (pred.category == "FN").sum() == 0:
    for cat in ["TP", "FP"]:
        g = pred[pred.category == cat].sort_values("confidence")
        add_case(g.index[0], f"{cat}3", "least confident (nearest the 0.5 threshold)")
cases = sorted(cases, key=lambda d: (["TP", "TN", "FP", "FN"].index(d["category"]), d["case_id"]))
cases = pd.DataFrame(cases)
cases.to_csv(os.path.join(XAI_OUT, "xai_cases.csv"), index=False)
print(cases[["case_id", "file", "label", "pred_label", "p_pneumonia", "subtype"]].to_string(index=False))

# %% 2. Grad-CAM + lung-field masks for the cases; cross-check with pytorch-grad-cam
from pytorch_grad_cam import GradCAM as LibGradCAM


class LogOddsTarget:                                  # same score for the library implementation
    def __init__(self, c):
        self.c = c

    def __call__(self, out):
        return out[..., self.c] - out[..., 1 - self.c]


lib = LibGradCAM(model=model, target_layers=[model.target_layer])
rows = []
for c in cases.itertuples():
    g8 = load_gray(c.cache_file)
    x = to_input(g8)
    cam, p, cam14 = gradcam(x, c.target)
    roi, lungs_raw = lung_field_mask(g8)
    save_map(c.case_id, "gradcam", cam, {"cam14": cam14})
    save_map(c.case_id, "lungroi", roi.astype(np.float32), {"lungs_raw": lungs_raw})
    lib_cam = lib(input_tensor=x, targets=[LogOddsTarget(c.target)])[0]
    rho = spearmanr(cam.ravel(), lib_cam.ravel())[0]
    rows.append({"case_id": c.case_id, "p_target": p, "lung_mass": positive_mass_in(cam, roi),
                 "lung_area": float(roi.mean()), "border_mass": positive_mass_in(cam, border_mask()),
                 "spearman_vs_pytorch_grad_cam": rho})
gc_stats = pd.DataFrame(rows)
print(gc_stats.round(3).to_string(index=False))
gc_stats.to_csv(os.path.join(XAI_OUT, "gradcam_case_stats.csv"), index=False)


# %% Figure: Grad-CAM for the eight cases
def overlay(ax, g8, sal, roi=None, title=""):
    ax.imshow(g8, cmap="gray", vmin=0, vmax=255)
    ax.imshow(norm01(sal), cmap="jet", alpha=0.45, vmin=0, vmax=1)
    if roi is not None:
        ax.contour(roi, [0.5], colors="white", linewidths=0.8, linestyles="--")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


fig, axes = plt.subplots(4, 4, figsize=(13, 13.6))
for j, c in enumerate(cases.itertuples()):
    r, col = divmod(j, 2)
    g8 = load_gray(c.cache_file)
    roi = np.load(os.path.join(XAI_OUT, "maps", f"{c.case_id}__lungroi.npz"))["sal"] > 0.5
    cam = np.load(os.path.join(XAI_OUT, "maps", f"{c.case_id}__gradcam.npz"))["sal"]
    ax0, ax1 = axes[r, 2 * col], axes[r, 2 * col + 1]
    ax0.imshow(g8, cmap="gray"); ax0.axis("off")
    ax0.set_title(f"{c.case_id}: true {c.label}" + (f" ({c.subtype})" if c.y == 1 else ""), fontsize=9)
    overlay(ax1, g8, cam, roi, f"Grad-CAM for {c.pred_label}\nP(PNEUMONIA)={c.p_pneumonia:.3f}")
fig.suptitle(f"Task 3 - Grad-CAM ({KEY}, last conv layer, 14x14) on test cases "
             f"(no false negatives exist; TP3/FP3 = nearest the 0.5 threshold)\n"
             "red = strongest evidence for the predicted class; dashed white = lung field", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(XAI_OUT, "fig_gradcam_cases.png"), dpi=120); plt.close(fig)

# %% 3. Sanity check: cascading randomisation of the trained layers, top layer first


layers = [("fc8 (classifier.6)", "net.classifier.6"), ("fc7 (classifier.3)", "net.classifier.3"),
          ("conv5_3", "net.features.28"), ("conv5_2", "net.features.26"), ("conv5_1", "net.features.24")]
sanity = []
if KEY == "M1":
    rmodel = load_explained_model(KEY)[1]          # fresh copy of the same trained model
    rcam = GradCAM(rmodel, rmodel.target_layer)
    torch.manual_seed(SEED)
    sanity_maps = {}
    for name, path in layers:
        mod = rmodel.get_submodule(path)
        torch.nn.init.normal_(mod.weight, std=0.01); torch.nn.init.zeros_(mod.bias)
        for c in cases.itertuples():
            orig = np.load(os.path.join(XAI_OUT, "maps", f"{c.case_id}__gradcam.npz"))["sal"]
            m, _, _ = rcam(to_input(load_gray(c.cache_file)), c.target)
            sanity.append({"randomised_up_to": name, "case_id": c.case_id,
                           "spearman_with_original": spearmanr(orig.ravel(), m.ravel())[0]})
            if c.case_id == "TP1":
                sanity_maps[name] = m
    sanity = pd.DataFrame(sanity)
    sanity.to_csv(os.path.join(XAI_OUT, "gradcam_sanity_check.csv"), index=False)
    print(sanity.groupby("randomised_up_to", sort=False).spearman_with_original.agg(["mean", "min", "max"]).round(3))
    c0 = cases.iloc[0]
    fig, axes = plt.subplots(1, 6, figsize=(16, 3.2))
    overlay(axes[0], load_gray(c0.cache_file), np.load(os.path.join(XAI_OUT, "maps", "TP1__gradcam.npz"))["sal"],
            title="trained model")
    for ax, (name, _) in zip(axes[1:], layers):
        m = sanity_maps[name]
        overlay(ax, load_gray(c0.cache_file), m if m.max() > 0 else m + 1e-9, title=f"randomised up to\n{name}")
    fig.suptitle("Grad-CAM sanity check (case TP1): explanations should change when the learned weights are destroyed",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.9]); fig.savefig(os.path.join(XAI_OUT, "fig_gradcam_sanity_check.png"), dpi=120); plt.close(fig)

# %% 4. Whole test set: average Grad-CAM and how much heat falls in the lung fields
CAMS_FILE = os.path.join(XAI_OUT, "maps", "gradcam_all_test_u8.npy")
if os.path.exists(CAMS_FILE):                       # reuse a previous run (same model, images and score)
    cams = np.load(CAMS_FILE).astype(np.float32) / 255.0
else:
    t0 = time.time()
    cams = np.zeros((len(pred), 224, 224), np.float32)
    for i, r in enumerate(pred.itertuples()):
        cams[i] = norm01(gradcam(to_input(load_gray(r.cache_file)), int(r.pred))[0])
    print(f"Grad-CAM for all {len(pred)} test images: {time.time() - t0:.0f}s")
    np.save(CAMS_FILE, (cams * 255).astype(np.uint8))

# lung-field statistics on a stratified sample (segmentation is slow on CPU)
rng = np.random.default_rng(SEED)
sample = []
for cat, n in [("TP", 50), ("TN", 50), ("FP", 50), ("FN", 40)]:
    idx = pred.index[pred.category == cat].to_numpy()
    sample += list(rng.choice(idx, size=min(n, len(idx)), replace=False))
ROI_FILE = os.path.join(XAI_OUT, "maps", "lungroi_population_sample.npz")
if os.path.exists(ROI_FILE):                        # lung masks depend only on the images
    rois = np.load(ROI_FILE)["roi"]
else:
    rois = np.stack([lung_field_mask(load_gray(pred.loc[i, "cache_file"]))[0] for i in sample])
    np.savez_compressed(ROI_FILE, roi=rois, index=np.array(sample))
bm = border_mask()
pop = pd.DataFrame([{"cache_file": pred.loc[i, "cache_file"], "category": pred.loc[i, "category"],
                     "lung_mass": positive_mass_in(cams[i], roi), "lung_area": float(roi.mean()),
                     "border_mass": positive_mass_in(cams[i], bm)} for i, roi in zip(sample, rois)])
pop["lung_ratio"] = pop.lung_mass / pop.lung_area           # > 1 = heat concentrated on the lungs
pop.to_csv(os.path.join(XAI_OUT, "gradcam_population_lung_stats.csv"), index=False)
summary_pop = pop.groupby("category")[["lung_mass", "lung_area", "lung_ratio", "border_mass"]].agg(["mean", "median"])
print(summary_pop.round(3))

present = [c for c in ["TP", "TN", "FP", "FN"] if (pred.category == c).any()]
fig, axes = plt.subplots(1, len(present) + 1, figsize=(4 * (len(present) + 1), 4.2))
mean_g = np.stack([load_gray(f) for f in pred.cache_file]).mean(0)
for ax, cat in zip(axes[:-1], present):
    m = pred.category.to_numpy() == cat
    ax.imshow(mean_g, cmap="gray")
    if m.sum():
        ax.imshow(cams[m].mean(0), cmap="jet", alpha=0.5, vmin=0, vmax=1)
    ax.set_title(f"Mean Grad-CAM, {cat} (n={m.sum()})\nexplained class = "
                 f"{'PNEUMONIA' if cat in ('TP', 'FP') else 'NORMAL'}", fontsize=9)
    ax.axis("off")
order = [c for c in ["TP", "TN", "FP", "FN"] if (pop.category == c).any()]
axes[-1].boxplot([pop.lung_ratio[pop.category == c] for c in order], tick_labels=order)
axes[-1].axhline(1, color="k", ls=":", lw=1)
axes[-1].set_ylabel("Grad-CAM share inside lungs / lung area share")
axes[-1].set_title("Concentration of Grad-CAM on lung fields\n(1 = no better than chance)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(XAI_OUT, "fig_gradcam_population.png"), dpi=120); plt.close(fig)

json.dump({"model": KEY, "target_layer": "features[29] (ReLU after conv5_3), 14x14x512" if KEY != "M3" else
           "features[18], 14x14x256", "explained_class": "predicted class",
           "cases": cases.case_id.tolist(), "case_stats": gc_stats.to_dict(orient="records"),
           "sanity_mean_spearman": (sanity.groupby("randomised_up_to", sort=False).spearman_with_original.mean().to_dict()
                                    if len(sanity) else None),
           "population_sample_size": len(pop),
           "population_by_category": {c: pop[pop.category == c][["lung_mass", "lung_area", "lung_ratio", "border_mass"]]
                                      .median().round(4).to_dict() for c in order if (pop.category == c).any()}},
          open(os.path.join(XAI_OUT, "gradcam_summary.json"), "w"), indent=1, default=float)
print("Saved to", XAI_OUT)

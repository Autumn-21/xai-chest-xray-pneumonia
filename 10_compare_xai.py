# %% [markdown]
# # Tasks 4 and 6 support - comparing Grad-CAM, LIME and RISE, and checking model reliability
#
# 1. Side-by-side figures of the three explanations for the same eight test images.
# 2. Faithfulness - deletion and insertion tests (Petsiuk et al., 2018). Pixels are removed
#    (replaced by the blurred image) or inserted in the order of importance given by each
#    method; a faithful map makes the class probability fall quickly when its top pixels are
#    deleted (low deletion AUC) and rise quickly when they are inserted (high insertion AUC).
#    A random pixel order is the reference.
# 3. Agreement between methods - Spearman rank correlation of the maps and overlap (IoU) of
#    their top-15 % regions.
# 4. Plausibility - share of each map's positive evidence that lies inside the lung fields,
#    divided by the lung-field share of the image (1 = no better than chance).
# 5. Shortcut check - can the ORIGINAL image size (before resizing) predict the label?
#    If yes, the dataset offers a non-clinical shortcut that the explanations should be read
#    against.

# %% Imports
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common_cxr import OUT, SEED, load_gray, load_split, set_seed
from xai_utils import (XAI_OUT, blur_baseline, load_cases, load_explained_model, load_map, norm01, predict_logodds,
                       predict_proba)

torch.set_num_threads(max(1, os.cpu_count() or 1))
set_seed()
KEY, model = load_explained_model()
cases = load_cases()
METHODS = ["gradcam", "lime", "rise"]
LABEL = {"gradcam": "Grad-CAM", "lime": "LIME", "rise": "RISE", "random": "Random order"}


# %% 1. Side-by-side figures
def side_by_side(sub, fname, title):
    fig, axes = plt.subplots(len(sub), 4, figsize=(12, 3.15 * len(sub)))
    for r, c in enumerate(sub.itertuples()):
        g8 = load_gray(c.cache_file)
        roi = load_map(c.case_id, "lungroi") > 0.5
        axes[r, 0].imshow(g8, cmap="gray")
        axes[r, 0].contour(roi, [0.5], colors="yellow", linewidths=0.8, linestyles="--")
        axes[r, 0].set_title(f"{c.case_id}: true {c.label}, pred {c.pred_label}\nP(PNEUMONIA)={c.p_pneumonia:.3f}",
                             fontsize=9)
        for k, m in enumerate(METHODS):
            s = np.clip(load_map(c.case_id, m), 0, None)
            axes[r, k + 1].imshow(g8, cmap="gray")
            axes[r, k + 1].imshow(norm01(s), cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[r, k + 1].contour(roi, [0.5], colors="white", linewidths=0.6, linestyles="--")
            axes[r, k + 1].set_title(f"{LABEL[m]} - evidence for {c.pred_label}", fontsize=9)
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(XAI_OUT, fname), dpi=110); plt.close(fig)


side_by_side(cases[cases.category.isin(["TP", "TN"])], "fig_compare_correct_cases.png",
             f"Grad-CAM vs LIME vs RISE ({KEY}) - correctly classified test images (dashed = lung field)")
side_by_side(cases[cases.category.isin(["FP", "FN"])], "fig_compare_error_cases.png",
             f"Grad-CAM vs LIME vs RISE ({KEY}) - misclassified test images (dashed = lung field)")

# %% 2. Deletion / insertion (faithfulness)
# Score tracked: log-odds of the explained class (the score the maps explain). Every pixel order
# shares the same end points (0 % = original image, 100 % = fully blurred image), so each method
# is judged by its AUC relative to a random pixel order on the same image:
#   deletion:  AUC(method) - AUC(random) < 0  -> the method's top pixels lower the score faster
#   insertion: AUC(method) - AUC(random) > 0  -> the method's top pixels restore the score faster
# (Probabilities are also saved, but they sit at ~1.0 for most cases and hide the differences.)
STEPS = np.linspace(0, 1, 21)


def curves(g01, blur, sal, target, rng):
    order = np.lexsort((rng.random(sal.size), -sal.ravel()))   # descending saliency, random tie-break
    n = sal.size
    dele, ins = [], []
    for f in STEPS:
        k = int(round(f * n))
        d = g01.ravel().copy(); d[order[:k]] = blur.ravel()[order[:k]]
        i = blur.ravel().copy(); i[order[:k]] = g01.ravel()[order[:k]]
        dele.append(d.reshape(224, 224)); ins.append(i.reshape(224, 224))
    x = torch.from_numpy(np.stack(dele + ins).astype(np.float32))[:, None]
    s = predict_logodds(model, x, batch=21)[:, target]
    return s[:len(STEPS)], s[len(STEPS):]


rng = np.random.default_rng(SEED)
fid_rows, curve_store = [], {}
for c in cases.itertuples():
    g01 = load_gray(c.cache_file).astype(np.float32) / 255.0
    blur = blur_baseline(g01)
    maps = {m: load_map(c.case_id, m) for m in METHODS}
    for m in METHODS + ["random"]:
        reps = 5 if m == "random" else 1
        ds, is_ = [], []
        for _ in range(reps):
            sal = maps[m] if m != "random" else rng.random((224, 224))
            d, i = curves(g01, blur, sal, c.target, rng)
            ds.append(d); is_.append(i)
        d, i = np.mean(ds, 0), np.mean(is_, 0)
        curve_store[(c.case_id, m)] = (d, i)
        sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
        fid_rows.append({"case_id": c.case_id, "explained_class": c.pred_label, "method": LABEL[m],
                         "deletion_auc_logodds": float(np.trapezoid(d, STEPS)),
                         "insertion_auc_logodds": float(np.trapezoid(i, STEPS)),
                         "deletion_auc_prob": float(np.trapezoid(sig(d), STEPS)),
                         "insertion_auc_prob": float(np.trapezoid(sig(i), STEPS)),
                         "logodds_original": float(d[0]), "logodds_blurred": float(d[-1])})
fid = pd.DataFrame(fid_rows)
rand = fid[fid.method == "Random order"].set_index("case_id")
fid["deletion_vs_random"] = fid.deletion_auc_logodds - fid.case_id.map(rand.deletion_auc_logodds)
fid["insertion_vs_random"] = fid.insertion_auc_logodds - fid.case_id.map(rand.insertion_auc_logodds)
fid.to_csv(os.path.join(XAI_OUT, "faithfulness_deletion_insertion.csv"), index=False)
f3 = fid[fid.method != "Random order"]
fid_sum = f3.groupby("method", sort=False).agg(
    deletion_vs_random_mean=("deletion_vs_random", "mean"), insertion_vs_random_mean=("insertion_vs_random", "mean"),
    cases_deletion_better_than_random=("deletion_vs_random", lambda v: int((v < 0).sum())),
    cases_insertion_better_than_random=("insertion_vs_random", lambda v: int((v > 0).sum())),
    n_cases=("deletion_vs_random", "size"))
print(fid_sum.round(3))
print(fid[["case_id", "method", "logodds_original", "logodds_blurred"]].drop_duplicates("case_id").round(2).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
colors = {"gradcam": "#C44E52", "lime": "#4C72B0", "rise": "#55A868", "random": "0.5"}
groups = [("PNEUMONIA", cases[cases.target == 1].case_id.tolist()), ("NORMAL", cases[cases.target == 0].case_id.tolist())]
for col, (cls, ids) in enumerate(groups):
    for m in METHODS + ["random"]:
        for row, kind in enumerate(["deletion", "insertion"]):
            y = np.mean([curve_store[(cid, m)][row] for cid in ids], 0)
            axes[row, col].plot(STEPS * 100, y, color=colors[m], ls=":" if m == "random" else "-", lw=2, label=LABEL[m])
    axes[0, col].set_title(f"Deletion - explained class {cls} (n={len(ids)})\nlower = more faithful", fontsize=10)
    axes[1, col].set_title(f"Insertion - explained class {cls} (n={len(ids)})\nhigher = more faithful", fontsize=10)
for ax in axes.ravel():
    ax.set_xlabel("% of pixels replaced by / restored from the blurred image")
    ax.set_ylabel("Log-odds of explained class (mean)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(XAI_OUT, "fig_deletion_insertion.png"), dpi=120); plt.close(fig)

# %% 3. Agreement between methods
def pool(s, k=4):
    return s.reshape(224 // k, k, 224 // k, k).mean((1, 3))


agr = []
for c in cases.itertuples():
    maps = {m: pool(load_map(c.case_id, m)) for m in METHODS}
    for a, b in [("gradcam", "lime"), ("gradcam", "rise"), ("lime", "rise")]:
        x, y = maps[a].ravel(), maps[b].ravel()
        k = int(0.15 * x.size)
        ta, tb = set(np.argsort(-x)[:k]), set(np.argsort(-y)[:k])
        agr.append({"case_id": c.case_id, "pair": f"{LABEL[a]} vs {LABEL[b]}", "spearman": spearmanr(x, y)[0],
                    "top15_iou": len(ta & tb) / len(ta | tb)})
agr = pd.DataFrame(agr)
agr.to_csv(os.path.join(XAI_OUT, "method_agreement.csv"), index=False)
agr_sum = agr.groupby("pair", sort=False)[["spearman", "top15_iou"]].mean()
print(agr_sum.round(3))

# %% 4. Lung-field concentration and cost per method
stats = {m: pd.read_csv(os.path.join(XAI_OUT, f"{m}_case_stats.csv")).set_index("case_id") for m in METHODS}
plaus = []
for c in cases.itertuples():
    for m in METHODS:
        s = stats[m].loc[c.case_id]
        plaus.append({"case_id": c.case_id, "category": c.category, "method": LABEL[m], "lung_mass": s.lung_mass,
                      "lung_area": s.lung_area, "lung_ratio": s.lung_mass / s.lung_area, "border_mass": s.border_mass})
plaus = pd.DataFrame(plaus)
plaus.to_csv(os.path.join(XAI_OUT, "lung_focus_by_method.csv"), index=False)
print(plaus.pivot(index="case_id", columns="method", values="lung_ratio").round(2))

# %% 5. Shortcut check: original image size vs label
split = load_split()
split["area_mpx"] = split.orig_w * split.orig_h / 1e6
short = {}
for s in ["train", "val", "test"]:
    d = split[split.split == s]
    short[s] = {"auc_area_predicts_pneumonia": float(roc_auc_score(d.y, -d.area_mpx)),
                "median_area_normal_mpx": float(d[d.y == 0].area_mpx.median()),
                "median_area_pneumonia_mpx": float(d[d.y == 1].area_mpx.median())}
pred = pd.read_csv(os.path.join(OUT, "task2", "test_predictions.csv")).merge(
    split[["cache_file", "area_mpx"]], on="cache_file")
within = {lab: float(spearmanr(g.area_mpx, g[f"p_pneumonia_{KEY}"])[0]) for lab, g in pred.groupby("label")}
short["test_spearman_area_vs_model_p_within_class"] = within
pn = pred[pred.y == 0]
short["test_normal_auc_small_area_predicts_FP"] = float(roc_auc_score(pn[f"pred_{KEY}"], -pn.area_mpx))
print(json.dumps(short, indent=1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for lab, col in [("NORMAL", "#4C72B0"), ("PNEUMONIA", "#C44E52")]:
    d = split[(split.split != "test") & (split.label == lab)]
    axes[0].hist(d.area_mpx, bins=50, alpha=0.6, color=col, label=lab, density=True)
    g = pred[pred.label == lab]
    axes[1].scatter(g.area_mpx, g[f"p_pneumonia_{KEY}"], s=8, alpha=0.5, color=col, label=lab)
axes[0].set_xlabel("Original image area (megapixels)"); axes[0].set_ylabel("Density")
axes[0].set_title(f"Train+val: original size differs by class\n(size alone gives AUC "
                  f"{short['train']['auc_area_predicts_pneumonia']:.2f} for PNEUMONIA)", fontsize=10)
axes[1].set_xlabel("Original image area (megapixels)"); axes[1].set_ylabel(f"{KEY} P(PNEUMONIA)")
axes[1].set_title("Test set: model output vs original image size", fontsize=10)
for ax in axes:
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(XAI_OUT, "fig_shortcut_image_size.png"), dpi=120); plt.close(fig)

# %% 6. What does the model predict when the image content is removed?
# Perturbation methods (LIME, RISE, deletion/insertion) need a "removed information" reference.
# If the model already calls that reference PNEUMONIA, the default answer of the model is
# PNEUMONIA and NORMAL has to be earned by visible normal structure.
g_all = np.stack([load_gray(f) for f in pred.cache_file]).astype(np.float32) / 255.0
blurred = np.stack([blur_baseline(x) for x in g_all])
p_blur = predict_proba(model, torch.from_numpy(blurred)[:, None])[:, 1]
consts = {f"uniform grey {v}": predict_proba(model, torch.full((1, 1, 224, 224), v / 255.0))[0, 1]
          for v in [0, 64, 128, 192, 255]}
base_chk = {"share_of_blurred_test_images_called_pneumonia": float((p_blur >= 0.5).mean()),
            "share_blurred_called_pneumonia_true_normal": float((p_blur[pred.y.values == 0] >= 0.5).mean()),
            "p_pneumonia_uniform_images": {k: float(v) for k, v in consts.items()}}
print(json.dumps(base_chk, indent=1))

# %% 7. Hypothesis suggested by the explanations: does the model read "loss of sharp detail" as pneumonia?
# Grad-CAM puts NORMAL evidence on sharp midline structures and the blurred / information-free images are
# all called PNEUMONIA. If image sharpness drives the score, NORMAL test images that are less sharp should be
# the ones called PNEUMONIA (false positives). Sharpness = variance of the Laplacian of the 224 x 224 image.
import cv2

split["sharpness"] = [float(cv2.Laplacian(load_gray(f), cv2.CV_64F).var()) for f in split.cache_file]
sharp = split.groupby(["split", "label"]).sharpness.median().round(1)
print(sharp)
pt = pred.merge(split[["cache_file", "sharpness"]], on="cache_file")
pt["pred"] = (pt[f"p_pneumonia_{KEY}"] >= 0.5).astype(int)
nt = pt[pt.y == 0]
sharp_chk = {
    "median_sharpness": {f"{s}/{l}": float(v) for (s, l), v in sharp.items()},
    "test_normal_median_sharpness_TN": float(nt[nt.pred == 0].sharpness.median()),
    "test_normal_median_sharpness_FP": float(nt[nt.pred == 1].sharpness.median()),
    "test_normal_auc_sharpness_predicts_FP": float(roc_auc_score(nt.pred, -nt.sharpness)),
    "test_normal_spearman_sharpness_vs_p": float(spearmanr(nt.sharpness, nt[f"p_pneumonia_{KEY}"])[0]),
}
print(json.dumps(sharp_chk, indent=1))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
groups = [("train", "NORMAL"), ("train", "PNEUMONIA"), ("test", "NORMAL"), ("test", "PNEUMONIA")]
axes[0].boxplot([split[(split.split == s) & (split.label == l)].sharpness for s, l in groups],
                tick_labels=[f"{s}\n{l}" for s, l in groups], showfliers=False)
axes[0].set_ylabel("Sharpness (variance of Laplacian)"); axes[0].set_title("Image sharpness by split and class", fontsize=10)
axes[1].scatter(nt.sharpness, nt[f"p_pneumonia_{KEY}"], s=10, alpha=0.6, c=np.where(nt.pred == 1, "#C44E52", "#4C72B0"))
axes[1].axhline(0.5, color="k", ls=":", lw=1); axes[1].set_xscale("log")
axes[1].set_xlabel("Sharpness (log scale)"); axes[1].set_ylabel(f"{KEY} P(PNEUMONIA)")
axes[1].set_title(f"NORMAL test images (red = false positive)\nAUC of 'less sharp -> FP': "
                  f"{sharp_chk['test_normal_auc_sharpness_predicts_FP']:.2f} (0.5 = no relation)", fontsize=10)
for ax in axes:
    ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(XAI_OUT, "fig_sharpness_hypothesis.png"), dpi=120); plt.close(fig)

# %% Summary table
cost = {"Grad-CAM": "1 forward + 1 backward pass"}
for m in ["lime", "rise"]:
    cost[LABEL[m]] = f"{stats[m].seconds.mean():.0f} s per image on 2 CPU cores" if "seconds" in stats[m] else ""
summary = pd.DataFrame({
    "deletion_vs_random": fid_sum.deletion_vs_random_mean, "insertion_vs_random": fid_sum.insertion_vs_random_mean,
    "deletion_wins": fid_sum.cases_deletion_better_than_random, "insertion_wins": fid_sum.cases_insertion_better_than_random,
    "lung_ratio_median": plaus.groupby("method").lung_ratio.median(),
    "border_mass_median": plaus.groupby("method").border_mass.median()})
summary["cost"] = [cost.get(i, "-") for i in summary.index]
print(summary.round(3).to_string())
summary.to_csv(os.path.join(XAI_OUT, "xai_method_summary.csv"))
json.dump({"model": KEY, "faithfulness": fid_sum.round(4).to_dict(orient="index"),
           "baseline_check": base_chk, "sharpness_check": sharp_chk,
           "agreement": agr_sum.round(4).to_dict(orient="index"),
           "lung_ratio_median": plaus.groupby("method").lung_ratio.median().round(3).to_dict(),
           "shortcut_image_size": short},
          open(os.path.join(XAI_OUT, "xai_comparison_summary.json"), "w"), indent=1, default=float)
print("Saved to", XAI_OUT)

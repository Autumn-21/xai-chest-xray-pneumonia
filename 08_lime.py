# %% [markdown]
# # Task 5 - XAI method 2: LIME (Local Interpretable Model-agnostic Explanations)
#
# LIME (Ribeiro et al., 2016) treats the model as a black box. For one image it
#   1. splits the X-ray into ~100 compact superpixels (SLIC),
#   2. creates 1,000 perturbed copies in which a random subset of superpixels is "switched off",
#   3. asks the model for the log-odds of the class on every copy (log(p / (1 - p)); the
#      probability itself saturates at 1.0 for this very confident model, which leaves LIME
#      almost nothing to fit),
#   4. fits a weighted linear model (ridge) on the on/off pattern, with samples closer to the
#      original image weighted more (exponential kernel, width 0.25),
#   5. reads each superpixel's coefficient as its contribution to the class score
#      (positive = supports the class, negative = speaks against it).
#
# "Switched off" here means: replaced by a heavily blurred copy of the same X-ray (Gaussian,
# sigma = 10 px). This removes local detail (opacities, edges, markers) while keeping the image
# looking like a chest X-ray; the same reference is used by RISE and by the deletion/insertion
# tests, so the three methods are compared on equal terms. (Implementation trick: LIME fills
# hidden superpixels with the sentinel value -1, which the classifier function swaps for the
# blurred pixels.)
#
# Same model, same eight test images and same explained class (the predicted class) as Task 3.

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
from lime import lime_image
from scipy.stats import spearmanr
from skimage.segmentation import mark_boundaries, slic

from common_cxr import SEED, load_gray, set_seed
from xai_utils import (XAI_OUT, blur_baseline, border_mask, load_cases, load_explained_model, load_map,
                       positive_mass_in, predict_logodds, save_map)

torch.set_num_threads(max(1, os.cpu_count() or 1))
set_seed()
KEY, model = load_explained_model()
cases = load_cases()
N_SAMPLES, N_SEGMENTS, COMPACTNESS = 1000, 100, 0.2
SENTINEL = -1.0


def segment(img3):
    return slic(img3[..., 0], n_segments=N_SEGMENTS, compactness=COMPACTNESS, sigma=1, start_label=0,
                channel_axis=None)


def make_classifier(blur):
    def classifier_fn(images):                      # images: (N,224,224,3) floats from LIME
        g = images[..., 0].astype(np.float32)
        g = np.where(g < -0.5, blur[None], g)       # hidden superpixels -> blurred X-ray
        return predict_logodds(model, torch.from_numpy(g)[:, None], batch=25)   # log-odds, not probability
    return classifier_fn


def run_lime(g8, target, seed):
    g01 = g8.astype(np.float32) / 255.0
    img3 = np.repeat(g01[..., None], 3, axis=2).astype(np.float64)
    explainer = lime_image.LimeImageExplainer(kernel_width=0.25, random_state=seed)
    exp = explainer.explain_instance(img3, make_classifier(blur_baseline(g01)), labels=(target,), top_labels=None,
                                     hide_color=SENTINEL, num_samples=N_SAMPLES, batch_size=25,
                                     segmentation_fn=segment, random_seed=seed)
    seg = exp.segments
    weights = dict(exp.local_exp[target])
    sal = np.zeros(seg.shape, np.float32)
    for s, w in weights.items():
        sal[seg == s] = w
    return sal, seg, exp


rows = []
t0 = time.time()
for c in cases.itertuples():
    g8 = load_gray(c.cache_file)
    t1 = time.time()
    sal, seg, exp = run_lime(g8, c.target, SEED)
    secs = time.time() - t1
    save_map(c.case_id, "lime", sal, {"segments": seg})
    roi = load_map(c.case_id, "lungroi") > 0.5
    w = np.array(sorted(exp.local_exp[c.target], key=lambda t: -t[1]))
    rows.append({"case_id": c.case_id, "n_superpixels": int(seg.max() + 1), "surrogate_r2": float(exp.score),
                 "surrogate_local_pred": float(np.ravel(exp.local_pred)[0]),
                 "model_logodds_target": float(predict_logodds(model, torch.from_numpy(g8[None, None] / 255.0).float())[0, c.target]),
                 "n_positive": int((w[:, 1] > 0).sum()), "top5_share_of_positive": float(
                     w[:5, 1].clip(0).sum() / max(w[:, 1].clip(0).sum(), 1e-12)),
                 "lung_mass": positive_mass_in(sal, roi), "lung_area": float(roi.mean()),
                 "border_mass": positive_mass_in(sal, border_mask()), "seconds": secs})
    print(f"{c.case_id}: R2 {exp.score:.3f}  ({time.time() - t0:.0f}s)", flush=True)
stats = pd.DataFrame(rows)
print(stats.round(3).to_string(index=False))
stats.to_csv(os.path.join(XAI_OUT, "lime_case_stats.csv"), index=False)

# %% Stability: LIME is random (sampling). Re-run two cases with other seeds and compare.
stab = []
for cid in ["TP1", "FP1"]:
    if cid not in set(cases.case_id):
        continue
    c = cases.set_index("case_id").loc[cid]
    base = load_map(cid, "lime")
    for seed in [SEED + 1]:
        sal2, _, _ = run_lime(load_gray(c.cache_file), int(c.target), seed)
        a, b = base.ravel(), sal2.ravel()
        k = int(0.15 * a.size)
        ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
        stab.append({"case_id": cid, "seed": seed, "spearman_with_seed_2021": spearmanr(a, b)[0],
                     "top15pct_iou": len(ta & tb) / len(ta | tb)})
stab = pd.DataFrame(stab)
print(stab.round(3).to_string(index=False))
stab.to_csv(os.path.join(XAI_OUT, "lime_stability.csv"), index=False)

# %% Figure: LIME explanations for the eight cases
fig, axes = plt.subplots(4, 4, figsize=(13, 13.6))
for j, c in enumerate(cases.itertuples()):
    r, col = divmod(j, 2)
    g8 = load_gray(c.cache_file)
    d = np.load(os.path.join(XAI_OUT, "maps", f"{c.case_id}__lime.npz"))
    sal, seg = d["sal"], d["segments"]
    roi = load_map(c.case_id, "lungroi") > 0.5
    vmax = np.abs(sal).max() + 1e-12
    ax0, ax1 = axes[r, 2 * col], axes[r, 2 * col + 1]
    ax0.imshow(g8, cmap="gray", vmin=0, vmax=255)
    ax0.imshow(np.ma.masked_where(np.abs(sal) < 0.05 * vmax, sal), cmap="bwr", vmin=-vmax, vmax=vmax, alpha=0.5)
    ax0.contour(roi, [0.5], colors="k", linewidths=0.8, linestyles="--")
    ax0.set_title(f"{c.case_id}: true {c.label}, pred {c.pred_label}\nLIME weights (red supports, blue opposes)",
                  fontsize=9)
    weights = {s: sal[seg == s][0] for s in np.unique(seg)}
    pos = [s for s, w in sorted(weights.items(), key=lambda t: -t[1]) if w > 0][:5]
    show = np.isin(seg, pos)
    img = mark_boundaries(np.repeat((g8 / 255.0)[..., None], 3, 2), show.astype(int), color=(0, 1, 0), mode="thick")
    dim = np.where(show[..., None], img, img * 0.45)
    ax1.imshow(dim)
    ax1.set_title(f"Top-5 superpixels for {c.pred_label}\nP(PNEUMONIA)={c.p_pneumonia:.3f}", fontsize=9)
    ax0.axis("off"); ax1.axis("off")
fig.suptitle(f"Task 5 - LIME ({KEY}; {N_SEGMENTS} SLIC superpixels, {N_SAMPLES} perturbations, hidden = blurred; "
             "score = log-odds of predicted class)",
             fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(XAI_OUT, "fig_lime_cases.png"), dpi=120); plt.close(fig)

json.dump({"model": KEY, "num_samples": N_SAMPLES, "n_segments": N_SEGMENTS, "compactness": COMPACTNESS,
           "kernel_width": 0.25, "hidden_value": "Gaussian-blurred image (sigma 10 px)",
           "case_stats": stats.to_dict(orient="records"), "stability": stab.to_dict(orient="records")},
          open(os.path.join(XAI_OUT, "lime_summary.json"), "w"), indent=1, default=float)
print("Saved to", XAI_OUT)

# %% [markdown]
# # Extra XAI method 3: RISE (Randomized Input Sampling for Explanation)
#
# RISE (Petsiuk et al., 2018) is also a black-box method, but instead of superpixels it uses
# smooth random masks:
#   1. draw N = 1,500 random binary 8 x 8 grids (each cell kept with probability p = 0.5),
#   2. up-sample each grid bilinearly to a soft 224 x 224 mask and shift it randomly by up to
#      one cell, so the masks are not tied to a fixed grid,
#   3. show the model   mask * image + (1 - mask) * blurred image   and record the log-odds of
#      the class (same score as Grad-CAM and LIME; the probability saturates at 1.0),
#   4. saliency(pixel) = average of the score over the masks, each mask weighted by how much it
#      kept that pixel:   S = sum_i P_i * M_i / (N * p).
# We report S minus the mean score over all masks, so positive values mean "keeping this region
# raises the class log-odds above its average" and negative values mean the opposite.
#
# Same model, same eight test images and same explained class as Grad-CAM and LIME.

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

from common_cxr import SEED, load_gray, set_seed
from xai_utils import (XAI_OUT, blur_baseline, border_mask, load_cases, load_explained_model, load_map, norm01,
                       positive_mass_in, predict_logodds, save_map)

torch.set_num_threads(max(1, os.cpu_count() or 1))
set_seed()
KEY, model = load_explained_model()
cases = load_cases()
N_MASKS, GRID, P_KEEP, SIZE = 1500, 8, 0.5, 224


def make_masks(n, s=GRID, p=P_KEEP, seed=SEED):
    rng = np.random.default_rng(seed)
    cell = int(np.ceil(SIZE / s))
    up = (s + 1) * cell
    grids = (rng.random((n, 1, s, s)) < p).astype(np.float32)
    big = F.interpolate(torch.from_numpy(grids), size=(up, up), mode="bilinear", align_corners=False).numpy()
    masks = np.empty((n, SIZE, SIZE), np.float32)
    for i in range(n):
        dx, dy = rng.integers(0, cell, 2)
        masks[i] = big[i, 0, dx:dx + SIZE, dy:dy + SIZE]
    return masks


MASKS = make_masks(N_MASKS)


def run_rise(g8, target, masks=MASKS, batch=25):
    g01 = g8.astype(np.float32) / 255.0
    blur = blur_baseline(g01)
    scores = np.empty(len(masks), np.float32)
    for b in range(0, len(masks), batch):
        m = masks[b:b + batch]
        x = m * g01[None] + (1 - m) * blur[None]
        scores[b:b + batch] = predict_logodds(model, torch.from_numpy(x)[:, None], batch=batch)[:, target]
    sal = np.tensordot(scores, masks, axes=1) / (len(masks) * P_KEEP)
    return sal - scores.mean(), scores


rows = []
t0 = time.time()
for c in cases.itertuples():
    g8 = load_gray(c.cache_file)
    t1 = time.time()
    sal, scores = run_rise(g8, c.target)
    secs = time.time() - t1
    save_map(c.case_id, "rise", sal, {"mask_scores": scores})
    roi = load_map(c.case_id, "lungroi") > 0.5
    rows.append({"case_id": c.case_id, "mean_masked_logodds": float(scores.mean()), "sd_masked_logodds": float(scores.std()),
                 "lung_mass": positive_mass_in(sal, roi), "lung_area": float(roi.mean()),
                 "border_mass": positive_mass_in(sal, border_mask()), "seconds": secs})
    print(f"{c.case_id}: mean masked log-odds {scores.mean():.3f} ({time.time() - t0:.0f}s)", flush=True)

# convergence check: saliency from the first half of the masks vs the full set
from scipy.stats import spearmanr

for r, c in zip(rows, cases.itertuples()):
    d = np.load(os.path.join(XAI_OUT, "maps", f"{c.case_id}__rise.npz"))
    sc = d["mask_scores"]
    half = np.tensordot(sc[:N_MASKS // 2], MASKS[:N_MASKS // 2], axes=1)
    r["spearman_half_vs_full"] = float(spearmanr(half.ravel(), d["sal"].ravel())[0])
stats = pd.DataFrame(rows)
print(stats.round(3).to_string(index=False))
stats.to_csv(os.path.join(XAI_OUT, "rise_case_stats.csv"), index=False)

# %% Figure
fig, axes = plt.subplots(4, 4, figsize=(13, 13.6))
for j, c in enumerate(cases.itertuples()):
    r, col = divmod(j, 2)
    g8 = load_gray(c.cache_file)
    sal = load_map(c.case_id, "rise")
    roi = load_map(c.case_id, "lungroi") > 0.5
    ax0, ax1 = axes[r, 2 * col], axes[r, 2 * col + 1]
    ax0.imshow(g8, cmap="gray"); ax0.axis("off")
    ax0.set_title(f"{c.case_id}: true {c.label}" + (f" ({c.subtype})" if c.y == 1 else ""), fontsize=9)
    vmax = np.abs(sal).max() + 1e-12
    ax1.imshow(g8, cmap="gray", vmin=0, vmax=255)
    ax1.imshow(sal, cmap="bwr", alpha=0.5, vmin=-vmax, vmax=vmax)
    ax1.contour(roi, [0.5], colors="k", linewidths=0.8, linestyles="--")
    ax1.set_title(f"RISE for {c.pred_label} (red supports, blue opposes)\nP(PNEUMONIA)={c.p_pneumonia:.3f}", fontsize=9)
    ax1.axis("off")
fig.suptitle(f"RISE ({KEY}; {N_MASKS} random {GRID}x{GRID} masks, p={P_KEEP}, hidden = blurred image; "
             "score = log-odds of predicted class)", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(XAI_OUT, "fig_rise_cases.png"), dpi=120); plt.close(fig)

json.dump({"model": KEY, "n_masks": N_MASKS, "grid": GRID, "p_keep": P_KEEP,
           "hidden_value": "Gaussian-blurred image (sigma 10 px)", "case_stats": stats.to_dict(orient="records")},
          open(os.path.join(XAI_OUT, "rise_summary.json"), "w"), indent=1, default=float)
print("Saved to", XAI_OUT)

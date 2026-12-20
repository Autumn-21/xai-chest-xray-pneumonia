# %% [markdown]
# # Task 1 (part 2) - Input/target separation, train/validation/test split, data checks
#
# * Input X = the 224 x 224 grey-scale image (data/cache224/*.png, made by 01_prepare_data.py);
#   target y = 0 for NORMAL, 1 for PNEUMONIA (from the folder name).
# * The supplied `test` folder (624 images) is kept untouched as the final test set.
# * The supplied `val` folder has only 16 images - too few to select models or thresholds -
#   so it is merged with `train` into a training pool (5,232 images), from which a new
#   validation set of ~15 % is drawn, stratified by class and **grouped by patient**: all
#   images of one patient (and any byte-identical duplicates) stay on the same side.
# * Checks: exact duplicates across splits, patient-ID overlap, label consistency.
# Outputs: data/split.csv, outputs/task1/* (figures, summary JSON).

# %% Imports
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common_cxr import CACHE, CLASSES, MANIFEST, OUT, SEED, SPLIT, VAL_FRACTION

T1 = os.path.join(OUT, "task1")
os.makedirs(T1, exist_ok=True)
m = pd.read_csv(MANIFEST)
m = m[m.readable.astype(bool)].copy()
print("Readable images:", len(m))

# %% Separate input and target
X_files = m.cache_file.values            # input X (image file -> 224x224x1 array when loaded)
y = m.y.values                           # target y
assert set(zip(m.label, m.y)) == {("NORMAL", 0), ("PNEUMONIA", 1)}
x0 = np.asarray(Image.open(os.path.join(CACHE, X_files[0])))
print("Input X:", len(X_files), "images of shape", x0.shape, x0.dtype, "| target y:", np.bincount(y), "(NORMAL, PNEUMONIA)")

# %% Groups: patient ID, merged with byte-identical duplicates (union-find)
m["pool"] = np.where(m.source_split == "test", "test", "pool")
parent = {}


def find(a):
    while parent.setdefault(a, a) != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def union(a, b):
    parent[find(a)] = find(b)


pool = m[m.pool == "pool"]
for pid in pool.patient_id:
    find(pid)
for _, g in pool.groupby("md5"):
    ids = g.patient_id.unique()
    for other in ids[1:]:
        union(ids[0], other)
m["group"] = [find(p) if s == "pool" else p for p, s in zip(m.patient_id, m.pool)]

# %% Stratified, patient-grouped validation split of the training pool
rng = np.random.default_rng(SEED)
m["split"] = np.where(m.pool == "test", "test", "train")
for label in CLASSES:
    sub = m[(m.pool == "pool") & (m.label == label)]
    sizes = sub.groupby("group").size()
    groups = rng.permutation(sizes.index.to_numpy())     # shuffled copy (never shuffle the index in place)
    target, taken, val_groups = VAL_FRACTION * len(sub), 0, []
    for g in groups:
        if taken >= target:
            break
        val_groups.append(g)
        taken += sizes[g]
    m.loc[(m.pool == "pool") & (m.label == label) & m.group.isin(val_groups), "split"] = "val"

# %% Checks
checks = {}
tr, va, te = (set(m[m.split == s].group) for s in ["train", "val", "test"])
checks["patient_groups_in_train_and_val"] = len(tr & va)
dup_groups = m[m.duplicated("md5", keep=False)].groupby("md5")
checks["exact_duplicate_groups"] = int(dup_groups.ngroups)
checks["exact_duplicate_files"] = int(m.duplicated("md5", keep=False).sum())
checks["duplicate_groups_across_splits"] = int(sum(g.split.nunique() > 1 for _, g in dup_groups))
checks["duplicate_groups_with_label_conflict"] = int(sum(g.label.nunique() > 1 for _, g in dup_groups))
pool_ids = set(m[m.pool == "pool"].patient_id)
test_ids = set(m[m.pool == "test"].patient_id)
overlap = sorted(pool_ids & test_ids)
same_subtype = 0
for pid in overlap:
    a = set(m[(m.pool == "pool") & (m.patient_id == pid)].subtype)
    b = set(m[(m.pool == "test") & (m.patient_id == pid)].subtype)
    same_subtype += bool(a & b)
checks["patient_ids_in_pool_and_test"] = len(overlap)
checks["of_which_pneumonia_ids_with_matching_subtype"] = int(same_subtype)
checks["note"] = ("Patient IDs appear to be numbered separately in the train and test folders (e.g. person1 is "
                  "bacterial in train but viral in test), so ID overlap cannot confirm or exclude shared patients.")
print(json.dumps(checks, indent=1))

# %% Final split table
table = m.pivot_table(index="split", columns="label", values="file", aggfunc="count").reindex(["train", "val", "test"])
table["Total"] = table[CLASSES].sum(axis=1)
table.loc["Total"] = table.sum()
table["Patients"] = [m[m.split == s].patient_id.nunique() for s in ["train", "val", "test"]] + [m.patient_id.nunique()]
print(table)
sub = m.pivot_table(index="split", columns="subtype", values="file", aggfunc="count").reindex(["train", "val", "test"])
print(sub)
m[["cache_file", "file", "source_split", "split", "label", "y", "subtype", "patient_id", "group", "md5",
   "orig_w", "orig_h", "mode"]].to_csv(SPLIT, index=False)

# %% Figures: class balance, original image sizes, examples
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
t = table.drop(index="Total")[CLASSES]
t.plot.bar(ax=axes[0], color=["#4C72B0", "#C44E52"], rot=0)
for i, s in enumerate(t.index):
    for j, c in enumerate(CLASSES):
        axes[0].text(i + (j - 0.5) * 0.25, t.loc[s, c] + 40, str(int(t.loc[s, c])), ha="center", fontsize=9)
axes[0].set_title("Images per split and class"); axes[0].set_ylabel("images")
axes[1].scatter(m.orig_w, m.orig_h, s=4, alpha=0.3, c=m.y.map({0: "#4C72B0", 1: "#C44E52"}))
axes[1].set_xlabel("original width (px)"); axes[1].set_ylabel("original height (px)")
axes[1].set_title("Original image sizes (blue NORMAL, red PNEUMONIA)")
fig.tight_layout(); fig.savefig(os.path.join(T1, "class_balance_and_sizes.png"), dpi=130); plt.close(fig)

ex = []
rs = np.random.default_rng(SEED)
for subtype_, n in [("normal", 4), ("bacteria", 2), ("virus", 2)]:
    cand = m[(m.split == "train") & (m.subtype == subtype_)]
    ex += cand.iloc[rs.choice(len(cand), n, replace=False)].to_dict("records")
fig, axes = plt.subplots(2, 4, figsize=(10.4, 6.6))       # top row NORMAL, bottom row PNEUMONIA
for ax, r in zip(axes.ravel(), ex):
    ax.imshow(Image.open(os.path.join(CACHE, r["cache_file"])), cmap="gray")
    ax.set_title(f"{r['label']} ({r['subtype']})\n{r['file']}\n{r['orig_w']}x{r['orig_h']} -> 224x224", fontsize=7.5)
    ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(T1, "examples.png"), dpi=130); plt.close(fig)

json.dump({"table": table.reset_index().to_dict("records"), "subtypes": sub.fillna(0).astype(int).reset_index().to_dict("records"),
           "checks": checks, "seed": SEED, "val_fraction": VAL_FRACTION,
           "image_mode_counts": m["mode"].value_counts().to_dict(),
           "orig_size": {"w_min": int(m.orig_w.min()), "w_median": float(m.orig_w.median()), "w_max": int(m.orig_w.max()),
                         "h_min": int(m.orig_h.min()), "h_median": float(m.orig_h.median()), "h_max": int(m.orig_h.max())}},
          open(os.path.join(T1, "task1_summary.json"), "w"), indent=1, default=int)
print("Saved", SPLIT, "and", T1)

# %% [markdown]
# # Task 1 (part 1) - Load and check every image, build the manifest and a 224x224 copy
#
# Reads the original Kaggle images from DATA_ROOT (default ../chest_xray), and for every
# file in {train,test,val}/{NORMAL,PNEUMONIA}:
#   * opens and fully decodes it (unreadable files are excluded and reported),
#   * records original width/height, colour mode, whether RGB channels are identical,
#     the MD5 hash of the file bytes (exact-duplicate check), patient ID and subtype,
#   * converts it to grey-scale ("L") and resizes it to 224 x 224 (PIL bilinear with
#     antialiasing - the same operation torchvision's Resize applies) and saves a
#     lossless PNG in data/cache224/.
# The target is taken from the folder name: NORMAL = 0, PNEUMONIA = 1.
#
# Needs only Python, NumPy, Pillow and pandas. Resumable: re-run until it prints "complete".
#   python 01_prepare_data.py               (optionally: --max-seconds 150)

# %% Imports
import argparse
import hashlib
import os
import time

import numpy as np
import pandas as pd
from PIL import Image

from common_cxr import CACHE, CLASSES, DATA_ROOT, IMG_SIZE, MANIFEST, patient_id, subtype

ap = argparse.ArgumentParser()
ap.add_argument("--max-seconds", type=float, default=1e9, help="stop after this many seconds (resume later)")
args = ap.parse_args()
t0 = time.time()
os.makedirs(CACHE, exist_ok=True)
os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)

# %% Enumerate the image files (input X = image file, target y = folder name)
files = []
for split in ["train", "val", "test"]:
    for label in CLASSES:
        folder = os.path.join(DATA_ROOT, split, label)
        for name in sorted(os.listdir(folder)):
            if name.startswith(".") or not name.lower().endswith((".jpeg", ".jpg", ".png")):
                continue
            files.append((split, label, name))
print(f"Found {len(files)} image files under {DATA_ROOT}")

# %% Load, check and cache every image (resumable)
partial = MANIFEST + ".partial.csv"
rows = pd.read_csv(partial).to_dict("records") if os.path.exists(partial) else []
done = {(r["source_split"], r["label"], r["file"]) for r in rows}
for k, (split, label, name) in enumerate(files):
    if (split, label, name) in done:
        continue
    if time.time() - t0 > args.max_seconds:
        break
    path = os.path.join(DATA_ROOT, split, label, name)
    raw = open(path, "rb").read()
    row = {"source_split": split, "label": label, "y": CLASSES.index(label), "file": name,
           "patient_id": patient_id(name, label), "subtype": subtype(name, label),
           "md5": hashlib.md5(raw).hexdigest(), "bytes": len(raw)}
    try:
        im = Image.open(path)
        im.load()
        row.update(orig_w=im.width, orig_h=im.height, mode=im.mode, readable=True)
        if im.mode == "RGB":
            a = np.asarray(im)
            row["rgb_channels_identical"] = bool((a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all())
        g = im.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        cache_name = f"{split}__{label}__{os.path.splitext(name)[0]}.png"
        g.save(os.path.join(CACHE, cache_name))
        row["cache_file"] = cache_name
    except Exception as e:                                   # unreadable -> excluded
        row.update(readable=False, error=str(e)[:200])
    rows.append(row)
    if len(rows) % 250 == 0:
        pd.DataFrame(rows).to_csv(partial, index=False)
        print(f"  {len(rows)}/{len(files)} images ({time.time() - t0:.0f}s)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(partial, index=False)
if len(df) < len(files):
    print(f"Stopped after {len(df)}/{len(files)} images - run again to continue.")
    raise SystemExit(0)

# %% Final manifest and summary
df = df.sort_values(["source_split", "label", "file"]).reset_index(drop=True)
df.to_csv(MANIFEST, index=False)
try:
    os.remove(partial)                     # progress file (ignored by git) - keep it if deletion is not allowed
except OSError:
    pass
print("\nImages per source folder:")
print(df.pivot_table(index="source_split", columns="label", values="file", aggfunc="count", margins=True))
print("\nUnreadable images:", int((~df.readable.astype(bool)).sum()))
print("Colour modes:", df["mode"].value_counts().to_dict())
if "rgb_channels_identical" in df:
    rgb = df[df["mode"] == "RGB"]
    print(f"RGB images with identical channels: {int(rgb.rgb_channels_identical.sum())}/{len(rgb)}")
print(f"Original width  min/median/max: {df.orig_w.min()}/{int(df.orig_w.median())}/{df.orig_w.max()}")
print(f"Original height min/median/max: {df.orig_h.min()}/{int(df.orig_h.median())}/{df.orig_h.max()}")
dup = df[df.duplicated("md5", keep=False)]
print("Exact duplicate files (same MD5):", len(dup), "in", dup.md5.nunique(), "groups")
print(f"Manifest written to {MANIFEST}; 224x224 PNGs in {CACHE}/ - complete ({time.time() - t0:.0f}s)")

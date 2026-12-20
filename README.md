# Explaining a Pneumonia Chest X-Ray Classifier with Grad-CAM, LIME and RISE

**WQF7009 Explainable Artificial Intelligence, Assignment 3: XAI on chest X-ray images**
Master of Artificial Intelligence, Universiti Malaya. Semester 1, 2026/2027

| | |
|---|---|
| Student | Pyae Sone Khant Aung (24226606) |
| Lecturer | Professor Dr. Loo Chu Kiong |
| Dataset | [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), NORMAL = 0, PNEUMONIA = 1 |
| Models | M1 VGG16 fine-tuned, M2 frozen VGG16 features + logistic regression, M3 small CNN from scratch |
| XAI methods | Grad-CAM (Task 3), LIME (Task 5), RISE (third method for the comparison) |
| Report | `Explainable_AI_Assignment_3_Report` (submitted separately) |

> **Not for clinical use.** This is coursework. The models, predictions and heatmaps have not been validated by
> clinicians and must not be used for diagnosis.

---

## Results at a glance

**Task 2: three models, untouched test set (624 images, threshold 0.5, PNEUMONIA = positive class)**

| Model | Val macro-F1 | Test F1 (PNEUMONIA) | Test macro-F1 | Precision | Recall | Specificity | ROC-AUC |
|---|---|---|---|---|---|---|---|
| M1 VGG16 fine-tuned (explained) | 0.982 | **0.853** | 0.726 | 0.744 | 1.000 | 0.427 | 0.924 |
| M2 VGG16 features + LogReg | 0.972 | **0.859** | 0.747 | 0.758 | 0.990 | 0.474 | 0.940 |
| M3 CNN from scratch | 0.973 | **0.838** | 0.687 | 0.725 | 0.992 | 0.372 | 0.938 |

M1 was chosen for explanation because it had the best **validation** macro-F1. All three models are near-perfect on
validation but call more than half of the NORMAL test images pneumonia (M1: 134 false positives, 0 false negatives).

**Tasks 3–6: what Grad-CAM, LIME and RISE show (same 8 test cases, same score = log-odds of the predicted class)**

- **PNEUMONIA evidence** sits mainly at the lower outer chest corners (patient's left base), the image border and text
  overlays, not in the lung tissue. False positives use the same cues as true positives.
- **NORMAL evidence** sits on sharp midline anatomy (trachea, spine, heart base).
- One confident false positive (FP1) is driven by a **burned-in timestamp**. A borderline true positive (TP3) partly
  depends on the **"R" side marker**.
- **Default = PNEUMONIA:** 100% of blurred test images and every uniform grey image are called PNEUMONIA.
- **Shortcut:** the original image size alone predicts the label (ROC-AUC 0.91 train,
  0.94 test). Smaller NORMAL originals are more often false positives (AUC 0.71).

| | Grad-CAM | LIME | RISE |
|---|---|---|---|
| Deletion AUC minus random (log-odds, lower = better) | -8.0 | -13.5 | -11.9 |
| Insertion AUC minus random (higher = better) | +7.7 | +10.0 | +6.5 |
| Median lung concentration (1 = chance) | 0.56 | 0.92 | 0.98 |
| Time per image (2 CPU cores) | < 1 s | ~150 s | ~225 s |

Agreement between methods: Spearman 0.45–0.60; top-15% overlap IoU
0.34–0.46 (chance 0.08). The Grad-CAM randomisation sanity check passes.

**Conclusion:** the model's F1 of 0.853 hides a decision logic that is not reasonable enough for hospital
deployment.

| Grad-CAM vs LIME vs RISE, false positives | Deletion / insertion |
|---|---|
| ![errors](outputs/xai/fig_compare_error_cases.png) | ![faithfulness](outputs/xai/fig_deletion_insertion.png) |

![Grad-CAM over the whole test set](outputs/xai/fig_gradcam_population.png)

---

## Repository structure

```
xai-chest-xray-pneumonia/
├── common_cxr.py               shared settings, loading, pre-processing, model builders, metrics
├── xai_utils.py                wrappers that give all XAI methods the same model function and score
├── 01_prepare_data.py          Task 1: read every image, checks, manifest, 224x224 grey-scale cache
├── 02_make_split.py            Task 1: X / y, patient-grouped stratified train/val split, Figure 1
├── 03_get_vgg16_weights.py     download + convert the original VGG16 ImageNet weights
├── 04_train_vgg16_models.py    Task 2: M1 (fine-tuned VGG16) and M2 (VGG16 features + logistic regression)
├── 05_train_cnn_scratch.py     Task 2: M3 (small CNN trained from scratch)
├── 06_compare_models.py        Task 2: F1 / macro-F1 / ROC / confusion matrices, model selection
├── 07_gradcam.py               Task 3: Grad-CAM, case selection, sanity check, whole-test-set analysis
├── 08_lime.py                  Task 5: LIME on the same cases, stability check
├── 09_rise.py                  third method: RISE on the same cases
├── 10_compare_xai.py           Tasks 4 and 6: side-by-side figures, faithfulness, agreement, shortcut checks
├── run_xai.sh                  runs 06 to 10 in order
├── requirements.txt
├── checkpoints/                trained M1 (fine-tuned layers only), M2 and M3
├── data/                       manifest.csv and split.csv (the image cache is not uploaded)
└── outputs/
    ├── task1/                  dataset summary and example figure
    ├── task2/                  training logs, metrics, predictions, figures
    └── xai/                    all explanation figures, maps (.npz) and tables
```

## How to run

1. Download the Kaggle dataset and extract it so that `chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}` sits next to
   this folder (or set the environment variable `CXR_DATA_ROOT` to the `chest_xray` folder).
2. `pip install -r requirements.txt`
3. Run the scripts in order:

```bash
python 01_prepare_data.py          # ~5,856 images -> data/cache224/ + data/manifest.csv
python 02_make_split.py            # data/split.csv, outputs/task1/
python 03_get_vgg16_weights.py     # weights/vgg16_imagenet_converted.pth (~550 MB, not uploaded)
python 04_train_vgg16_models.py    # M1 + M2 (CPU: about 30 min)
python 05_train_cnn_scratch.py     # M3 (CPU: about 20 min)
./run_xai.sh                       # 06 to 10 (CPU: about 1.5 h, mostly LIME and RISE)
```

The trained checkpoints are included, so steps 4 and 5 can be skipped. To use them, run steps 1–3 and then
`run_xai.sh`. Every script is written as `# %%` cells, so it can also be opened and run cell by cell in VS Code or
Jupyter. All random seeds are 2021.

## Method notes

- **Data and split.** The archive contains 5,856 images. That is 8 fewer than the brief's 5,864, but it equals
  the 5,232 training + 624 test images of the original release. The supplied `val` folder (16 images) is merged into
  the training pool. A 15% validation set is then drawn, grouped by patient ID and MD5 hash and stratified by class.
  The supplied `test` folder is kept untouched.
- **VGG16 weights.** Torchvision's weight server was not reachable, so the original Keras VGG16 ImageNet weights are
  converted (`03_get_vgg16_weights.py`) and used with the caffe pre-processing they were trained with.
- **Frozen-feature cache.** Conv blocks 1–4 are frozen in M1 and M2, so their output is computed once and cached.
  The result is identical to running them every step and makes CPU training possible.
- **One score for all XAI methods.** Every method explains the **log-odds of the predicted class** (z_c − z_other).
  The probability saturates at 1.000 for this model. In a pilot run, explaining the probability gave LIME surrogate
  R² 0.13–0.56 and unstable maps (`outputs/xai_pilot_probability_score/`). With log-odds, R² is 0.57–0.91.
- **Removed-information baseline.** LIME, RISE and the deletion/insertion tests replace hidden pixels with a
  Gaussian-blurred copy of the same X-ray (σ = 10 px).
- **No false negatives.** M1 makes no false negatives on the test set, so the case panel uses the least confident
  TP (TP3, P = 0.501) and the least confident FP (FP3) as boundary cases.
- **Lung masks** come from the pretrained TorchXRayVision PSPNet anatomy segmenter. They are mirrored about the spine
  so that consolidated lung is not cut out, and are used only as a reference.

## References

- Kermany, D. S. et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning.
  *Cell* 172(5), 1122–1131.
- Simonyan, K. & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization.
  *ICCV*.
- Ribeiro, M. T., Singh, S. & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any
  classifier. *KDD*.
- Petsiuk, V., Das, A. & Saenko, K. (2018). RISE: Randomized input sampling for explanation of black-box models.
  *BMVC*.
- Adebayo, J. et al. (2018). Sanity checks for saliency maps. *NeurIPS*.
- Cohen, J. P. et al. (2022). TorchXRayVision: A library of chest X-ray datasets and models. *MIDL*, PMLR 172.
- Zech, J. R. et al. (2018). Variable generalization performance of a deep learning model to detect pneumonia in
  chest radiographs. *PLoS Medicine* 15(11), e1002683.

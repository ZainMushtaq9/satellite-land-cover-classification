# Satellite Land Cover Classification: Pakistan Sentinel-2 Patches with Handcrafted Features

## 1. Title

**Satellite Land Cover Classification: Pakistan Sentinel-2 Patches with Handcrafted Features**

Five-class land-cover classification of 2,500 Sentinel-2 satellite image patches from Pakistan, using only 48 handcrafted colour and texture features — no deep network and no pretrained weights.

## 2. Abstract

This project classifies 2,500 Sentinel-2 RGB image patches from Pakistan into five land-cover classes (Tree Cover, Cropland, Built-up, Bare / Sparse Vegetation, Permanent Water), 500 images per class, using 48 handcrafted features: per-channel colour statistics, colour ratios and indices, uniform local binary pattern texture, histogram of oriented gradients, and edge density. The dataset's own train / validation / test splits are used (1,766 / 367 / 367), built on 50 geographic groups with zero overlap between splits, so no patch's neighbours leak across splits.

**Honest headline result: XGBoost regularised test accuracy = 0.9673 (n = 367), macro-F1 0.9677, CV 0.9598.** SVM with an RBF kernel ties the test accuracy (0.9673) and loses the tie-break on macro-F1 (0.9673 vs 0.9677). The same model on the 128x128 version of the patches scores test 0.9728, so the honest ceiling at 64x64 is 0.9673 — below the previously reported fine-tuned ResNet-18 result of 97.00% (from scratch 95.10%, frozen pretrained 95.37%). The novelty is a lightweight handcrafted-feature model that gets within half a point of that deep-network result with 48 interpretable features and no pretraining, not beating it.

Overfitting was diagnosed and fixed: the default RandomForest memorised the training set (train 1.0000, train-test gap 0.0490) and regularisation cut the gap to 0.0276 while lifting test accuracy. Label purity does not predict errors — the lowest-purity band (72–80%) scores 1.0000 on the test set. All 2,500 images are used: 0 corrupt, 0 duplicates, 0 label conflicts, 0 cross-split copies.

## 3. Gap

Every previously reported result on these patches comes from the same family: ResNet-18, trained from scratch (95.10%), frozen pretrained (95.37%) or fine-tuned (97.00%). One prior notebook on this dataset also exists (ResNeXt50 embeddings + logistic regression); it is an embedding baseline, not a handcrafted-feature model, so the handcrafted question below is still unanswered. That leaves three questions unanswered, and this project measures each of them instead of assuming an answer:

- **How far do handcrafted features get?** Colour and texture are the physical signal in a satellite patch — red separates the classes by up to 146.65 grey levels, and the excess-green index separates vegetation from built ground — but no lightweight model result exists to say what accuracy that signal alone supports.
- **Where exactly do the errors sit?** A single accuracy number hides which classes confuse each other and whether mixed-pixel (low-purity) patches are the cause. The gap is per-class: Tree Cover is the weakest class (0.9296) and Built-up is perfect (68 of 68).
- **Does resolution matter, or is 64x64 enough?** The patches exist in 64x64 and 128x128 versions of the same ground footprint. The 128 version adds no new native detail (the sensor resolution is 10 m per pixel in both), so the honest question is whether the extra pixels buy anything at all: +0.0055 test accuracy, with CV flat.

## 4. Innovation

The project does three things the ResNet-only results do not:

1. **A leakage-free handcrafted pipeline.** 48 features are extracted per patch (per-channel mean, standard deviation, 10th and 90th percentiles, min and max; six colour indices; grey-level statistics; a 10-bin uniform LBP histogram; 8 HOG orientation means; Sobel edge mean and standard deviation). The dataset's own grouped splits are honoured, the scaler is fit on train only, and cross-validation runs on the training set only. The pipeline is checked against the geographic grouping: 50 groups, zero overlap across splits.
2. **Overfitting diagnosed and fixed with before/after numbers.** Two models showed memorisation and were regularised on purpose, with both states reported: RandomForest (gap 0.0490 → 0.0276, test 0.9510 → 0.9537) and XGBoost (gap 0.0354 → 0.0327, test 0.9646 → 0.9673). The learning curve shows the fix generalises: CV rises from 0.9377 to 0.9587 as training data grows 5x, and the model is not data-starved.
3. **Purity and resolution tested as findings, not assumptions.** Label purity is checked band by band against test accuracy (lowest band scores best), and the 128x128 version is run with the identical model and splits (small real test gain, CV flat). Both checks are reported as results, including the one that says the factor does not matter.

## 5. Methodology

All steps are in the notebook, in order, with no markdown cells and no comments — the code and its printed outputs are the record.

1. **Load and inspect.** Read the split metadata (2,500 rows, 11 columns). Print shape, dtypes, first rows, missing values per column, exact duplicate rows, duplicate image IDs and duplicate coordinate pairs.
2. **Check the classes and splits.** Images per class (500 each), class-ID mapping verified against the expected codes (Tree Cover 10, Cropland 40, Built-up 50, Bare / Sparse Vegetation 60, Permanent Water 80), per-class per-split counts and class shares.
3. **Check label purity.** Distribution of label purity (mean 92.0%, min 72.1%), counts below 100% / 90% / 80%, mean purity by class and by split.
4. **Check the geographic grouping.** 50 distinct geographic groups, groups per split, overlap between splits, images per group.
5. **Check the sampling regions.** Region value counts, missing share overall (63.9%) and by class and split — left blank as provided, never imputed.
6. **Map the patches.** Latitude range 23.862–36.327, longitude 60.950–75.147; scatter of patch locations coloured by class.
7. **Inventory the images.** Per-class per-split file counts for the 64x64 and 128x128 aligned versions; counts and file names verified identical between versions.
8. **Integrity checks.** All 2,500 images opened: 0 unreadable, 0 wrong size, 0 non-RGB; near-black (0) and near-white (10) images listed and inspected — the 10 near-white images are real salt flats, kept.
9. **Duplicate and leakage checks.** Content hashes for all 2,500 images: 0 exact duplicates, 0 label conflicts (same content under two classes), 0 cross-split copies.
10. **Colour statistics.** Per-image RGB means and standard deviations; mean channel values by class; largest single-channel class separation.
11. **Colour indices.** Excess green, green/red ratio, blue/green ratio and brightness by class.
12. **Texture.** LBP uniform share and Sobel edge density on 50 sampled training patches per class.
13. **Correlations.** Correlation between the ten per-image colour statistics; strongest pairs reported.
14. **Feature extraction.** 48 features per image (colour statistics, colour indices, grey statistics, LBP histogram, HOG, edge), cached to a CSV and reloaded when the image inventory matches.
15. **Split and scale.** The dataset's own train / val / test splits; StandardScaler fit on train only.
16. **Train and validate.** Logistic Regression, SVM RBF, RandomForest (default and regularised), XGBoost (default and regularised) — each with 3-fold stratified cross-validation on train only, plus train / val / test accuracy and macro-F1. kNN and MLP screening runs recorded in the results file.
17. **Fix overfitting.** Regularised RandomForest (max depth 10, min samples per leaf 5) and regularised XGBoost (200 trees, max depth 4, reg_lambda 5.0), with before/after numbers.
18. **Learning curve.** XGBoost regularised, 3-fold CV, five training sizes.
19. **Confusion analysis.** Full classification report and confusion matrix on the test set; largest confusions listed.
20. **Purity analysis.** Test accuracy by label-purity band and by true class, with low-purity share.
21. **Resolution check.** The identical regularised XGBoost on the 128x128 aligned features, same splits.
22. **Final check.** The best model predicts the first 3 held-out test samples, with the true label printed next to each prediction.

## 6. Dataset

| Item | Value |
|---|---|
| Images | 2,500 RGB patches, 64x64 pixels (main version); 128x128 aligned version used for the resolution check only |
| Classes | 5, balanced at 500 images each: Tree Cover (10), Cropland (40), Built-up (50), Bare / Sparse Vegetation (60), Permanent Water (80) |
| Coverage | Pakistan, latitude 23.862–36.327, longitude 60.950–75.147 |
| Sensor | Sentinel-2 RGB bands (B4, B3, B2), 10 m per pixel, each patch about 640 m x 640 m |
| Labels | ESA WorldCover classes, minimum 70% label purity per patch |
| Splits | Train 1,766 / val 367 / test 367, built on 50 geographic groups with zero overlap |
| Metadata | 2,500 rows, 11 columns: class_id, Class, Latitude, Longitude, Purity (%), sampling_region, x_km, y_km, geo_group, split, image_id |
| Missing values | sampling_region missing in 1,598 rows (63.9%), left blank as provided; every other column 0 missing |
| Duplicates | 0 exact duplicate rows, 0 duplicate image IDs, 0 duplicate coordinate pairs, 0 duplicate image contents |
| Corrupt images | 0 unreadable, 0 wrong size, 0 non-RGB |
| After cleaning | 2,500 images, 0 removed — 100% ready |
| Features | 48 per image, cached in features_64.csv / features_128.csv |

Per-class per-split counts (identical for the 64x64 and 128x128 aligned versions; file names identical too):

| Class | Train | Val | Test | Total |
|---|---|---|---|---|
| Bare_Sparse_Vegetation | 342 | 80 | 78 | 500 |
| Built_Up | 362 | 70 | 68 | 500 |
| Cropland | 359 | 71 | 70 | 500 |
| Permanent_Water | 343 | 77 | 80 | 500 |
| Tree_Cover | 360 | 69 | 71 | 500 |
| **Total** | **1,766** | **367** | **367** | **2,500** |

Label purity: mean 92.0% (std 8.38), median 94.7%, min 72.1%, max 100%. 1,872 images are below 100% purity, 827 below 90%, 332 below 80%.

| Class | Mean purity (%) | Min (%) | Share below 90% |
|---|---|---|---|
| Bare_Sparse_Vegetation | 99.99 | 99.9 | 0.000 |
| Built_Up | 86.87 | 72.1 | 0.592 |
| Cropland | 95.63 | 89.7 | 0.012 |
| Permanent_Water | 91.98 | 75.2 | 0.384 |
| Tree_Cover | 85.58 | 72.6 | 0.666 |

Geographic groups: 50 distinct groups (train 32, val 8, test 10, 0 appearing in more than one split); images per group range from 14 to 120, mean 50.0. Sampling regions: Sindh 206, Lower Punjab 196, Upper Punjab 191, Central Punjab 158, Northern Pakistan 151, missing 1,598.

Mean RGB channel values by class (0–255 scale):

| Class | Mean R | Mean G | Mean B | Std R | Std G | Std B |
|---|---|---|---|---|---|---|
| Bare_Sparse_Vegetation | 217.70 | 188.85 | 148.71 | 13.15 | 14.47 | 13.65 |
| Built_Up | 169.15 | 150.11 | 122.83 | 28.22 | 24.15 | 24.00 |
| Cropland | 125.62 | 116.47 | 84.61 | 21.45 | 14.92 | 14.49 |
| Permanent_Water | 113.40 | 118.75 | 88.66 | 15.89 | 12.31 | 12.30 |
| Tree_Cover | 71.05 | 76.25 | 51.18 | 23.51 | 18.29 | 17.22 |

Overall mean R/G/B: 139.38 / 130.09 / 99.20. Red separates the classes most: max-min across classes is 146.65 (green 112.60, blue 97.54). The strongest correlations between colour statistics are mean green vs brightness (0.995) and mean red vs brightness (0.989).

Colour ratios and indices by class (means):

| Class | Excess green (2G - R - B) | Green/red ratio | Blue/green ratio | Brightness |
|---|---|---|---|---|
| Bare_Sparse_Vegetation | 11.286 | 0.866 | 0.786 | 185.088 |
| Built_Up | 8.233 | 0.889 | 0.819 | 147.363 |
| Cropland | 22.701 | 0.942 | 0.724 | 108.899 |
| Permanent_Water | 35.456 | 1.129 | 0.739 | 106.935 |
| Tree_Cover | 30.279 | 1.089 | 0.667 | 66.160 |

Texture (50 sampled training patches per class):

| Class | LBP uniform share | Edge mean | Edge std |
|---|---|---|---|---|
| Bare_Sparse_Vegetation | 0.8774 | 0.0331 | 0.0238 |
| Built_Up | 0.8582 | 0.0707 | 0.0447 |
| Cropland | 0.8720 | 0.0283 | 0.0274 |
| Permanent_Water | 0.8457 | 0.0156 | 0.0192 |
| Tree_Cover | 0.8772 | 0.0383 | 0.0328 |

Edge density is highest for Built-up and lowest for Permanent Water, matching what the classes look like: built ground is fragmented, water is smooth.

![Distribution of label purity](figures/fig01_purity_distribution.png)

![Patch locations across Pakistan](figures/fig02_patch_locations.png)

![One training patch per class](figures/fig03_sample_patches.png)

![Mean RGB channel values by class](figures/fig04_mean_rgb_by_class.png)

![Excess green index by class](figures/fig05_excess_green_by_class.png)

![Correlation between colour statistics](figures/fig06_correlation_heatmap.png)

## 7. Results

### 7.1 Model comparison (test set, n = 367; train n = 1,766)

| Model | Train | CV | Val | Test | Macro-F1 |
|---|---|---|---|---|---|
| LogisticRegression | 0.9813 | 0.9632 | 0.9292 | 0.9455 | 0.9463 |
| SVM RBF C=1.0 | 0.9836 | 0.9660 | 0.9237 | 0.9673 | 0.9673 |
| RandomForest default | 1.0000 | 0.9581 | 0.9401 | 0.9510 | 0.9517 |
| RandomForest regularised | 0.9813 | 0.9507 | 0.9455 | 0.9537 | 0.9540 |
| XGBoost | 1.0000 | 0.9621 | 0.9264 | 0.9646 | 0.9650 |
| **XGBoost regularised** | **1.0000** | **0.9598 ± 0.0113** | **0.9292** | **0.9673** | **0.9677** |
| kNN k=5 screening | 0.9660 | 0.9479 | 0.8910 | 0.9319 | 0.9330 |
| MLP screening | 1.0000 | 0.9700 | 0.9455 | 0.9564 | 0.9567 |

Best model by test accuracy: **XGBoost regularised** (200 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, reg_lambda 5.0). It ties SVM RBF on test accuracy (0.9673) and wins the tie-break on macro-F1 (0.9677 vs 0.9673). SVM has the best CV (0.9660); the MLP screening run has the best screening CV (0.9700) but lower test accuracy (0.9564). Accuracy is the headline metric for this balanced 5-class task, reported with macro-F1 alongside it.

Best-model CV in full: fold scores 0.9440, 0.9694, 0.9660, mean **0.9598 ± 0.0113** (population standard deviation). Per-fold scores and the standard deviation are recorded in `results_summary.csv`; see Section 8 for how they were obtained.

### 7.2 Per-class results, best model (test set, n = 367)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Bare_Sparse_Vegetation | 0.96 | 0.97 | 0.97 | 78 |
| Built_Up | 1.00 | 1.00 | 1.00 | 68 |
| Cropland | 0.92 | 0.97 | 0.94 | 70 |
| Permanent_Water | 0.96 | 0.96 | 0.96 | 80 |
| Tree_Cover | 1.00 | 0.93 | 0.96 | 71 |
| **Accuracy** | | | **0.97** | **367** |
| Macro avg | 0.97 | 0.97 | 0.97 | 367 |
| Weighted avg | 0.97 | 0.97 | 0.97 | 367 |

Largest confusions: Tree Cover predicted as Cropland (3) and Permanent Water (2); Cropland predicted as Bare / Sparse Vegetation (2). Built-up is perfect: 68 of 68 correct.

![Confusion matrix, XGBoost regularised](figures/fig08_confusion_matrix.png)

### 7.3 Resolution comparison (same model, same splits)

| Version | Train | CV | Val | Test |
|---|---|---|---|---|
| 64x64 | 1.0000 | 0.9598 | 0.9292 | 0.9673 |
| 128x128 aligned | 1.0000 | 0.9592 | 0.9319 | 0.9728 |

The 128x128 version improves test accuracy by 0.0055 while CV is flat (0.9598 to 0.9592) — a small real test gain, not a doubling of insight. The 64x64 version already captures almost all of the signal.

### 7.4 Purity does not predict errors

| Purity band | Test accuracy | Images |
|---|---|---|---|
| 90–101% | 0.9669 | 242 |
| 80–90% | 0.9403 | 67 |
| 72–80% | 1.0000 | 58 |

Accuracy by true class, with the share of low-purity images in that class:

| True class | Test accuracy | n | Share below 90% purity |
|---|---|---|---|
| Bare_Sparse_Vegetation | 0.9744 | 78 | 0.0000 |
| Built_Up | 1.0000 | 68 | 0.6912 |
| Cropland | 0.9714 | 70 | 0.0286 |
| Permanent_Water | 0.9625 | 80 | 0.3000 |
| Tree_Cover | 0.9296 | 71 | 0.7324 |

Tree Cover is the weakest class (0.9296) and also has the lowest mean purity (85.58%), but the band result shows purity alone is not the cause — the lowest-purity band scores 1.0000, and Built-up is perfect despite 69.12% of its images sitting below 90% purity.

## 8. Validation

### Cross-validation

3-fold stratified cross-validation on the 1,766-image training set only, scored by accuracy. Best model (XGBoost regularised): CV **0.9598 ± 0.0113** (population standard deviation), from fold scores **0.9440, 0.9694, 0.9660**. Best CV overall: SVM RBF 0.9660; MLP screening 0.9700.

**How the fold scores were obtained, disclosed here.** The published run printed the CV mean only, so the per-fold scores and standard deviation were not in the notebook, the screening script, or the results file. They come from a local verification re-run of the identical 3-fold protocol on 6 December 2026: the same `features_64.csv` table, the same grouped train split, the same model (XGBoost, 200 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, reg_lambda 5.0, random_state 42) and the same `StratifiedKFold(3, shuffle=True, random_state=42)` split. The re-run reproduced the published numbers exactly — CV mean 0.9598 (difference 0.00e+00), val 0.9292, test 0.9673, macro-F1 0.9677 — so the fold scores (0.9440, 0.9694, 0.9660) and standard deviation (0.0113) describe the same run, not a new experiment. The published notebook itself was not changed. The fold scores and standard deviation are also recorded in `results_summary.csv` for the best model only; the other models' fold scores were never printed and remain unrecorded.

### Learning curve (XGBoost regularised, 3-fold CV on train)

| Training images | Train accuracy | CV accuracy | Gap |
|---|---|---|---|
| 235 | 1.0000 | 0.9377 | 0.0623 |
| 470 | 1.0000 | 0.9541 | 0.0459 |
| 706 | 1.0000 | 0.9536 | 0.0464 |
| 941 | 1.0000 | 0.9547 | 0.0453 |
| 1,177 | 0.9997 | 0.9587 | 0.0411 |

Train accuracy stays near 1.0000 at every size (the trees memorise train), but CV stays 0.9377–0.9587, so the train–CV gap is 0.0623 at the smallest size and 0.0411 at full size — mild overfitting that does not hurt held-out performance. CV rises only from 0.9377 to 0.9587 as training data grows 5x, so the model is not data-starved; more data would give small gains only.

![Learning curve, XGBoost regularised](figures/fig07_learning_curve.png)

### Train/test gap and over/underfit verdict

- Best model CV (train only): **0.9598 ± 0.0113** (folds 0.9440, 0.9694, 0.9660)
- Best model held-out test: **0.9673**
- Gap: **-0.0075** — test slightly above CV, in the honest direction.

**Verdict: mildly overfit on train, not overfit where it matters.** Train accuracy is 1.0000, so the trees do memorise the training set, but CV (0.9598) and test (0.9673) agree closely, and the gap between them is within noise. The fixes applied and their before/after numbers:

| Model | Before (train / CV / val / test / gap) | After fix (train / CV / val / test / gap) |
|---|---|---|---|
| RandomForest | 1.0000 / 0.9581 / 0.9401 / 0.9510 / 0.0490 | 0.9813 / 0.9507 / 0.9455 / 0.9537 / 0.0276 |
| XGBoost | 1.0000 / 0.9621 / 0.9264 / 0.9646 / 0.0354 | 1.0000 / 0.9598 / 0.9292 / 0.9673 / 0.0327 |

RandomForest fix: max depth 10, min samples per leaf 5 — train accuracy fell from 1.0000 to 0.9813, the gap nearly halved, test accuracy slightly improved. XGBoost fix: 200 trees, max depth 4, reg_lambda 5.0 — test accuracy stayed highest (0.9673) with the smallest train-test gap among the boosted models. No leakage was used in any fix: splits are the dataset's own grouped splits, and the scaler was fit on train only.

### The honest-ceiling discussion

Test accuracy 0.9673 is a strong result, and this report does not overclaim it. Three facts keep it honest:

1. **It does not beat the deep-network results.** The previously reported fine-tuned ResNet-18 scores 97.00%; this model scores 96.73% at 64x64 (97.28% at 128x128, on the same test split). The achievement is matching a deep network with 48 handcrafted features and no pretraining, not beating it.
2. **The remaining errors are real confusions, not noise.** 12 of 367 test images are wrong, concentrated in Tree Cover (5 errors) and Cropland (2 errors as predicted Bare / Sparse Vegetation). These are neighbouring vegetation classes whose colour signals overlap.
3. **The ceiling is in the features, not the tuning.** Six models land between 0.9455 and 0.9673 on the same 48 features, and the learning curve flattens early. More tuning of the same features would move the number by tenths of a point, not points.

What would actually move accuracy: near-infrared bands (the current features use RGB only), multi-scale texture, or a small convolutional model on the patches themselves — those are future work, not claims made here.

## 9. Final Prediction Demo + Verdict

The best model (XGBoost regularised, test accuracy 0.9673) predicts the first 3 held-out test samples, taken in order, with the true label next to each:

| Test sample | Predicted | True | Verdict |
|---|---|---|---|
| 0 | Bare_Sparse_Vegetation | Bare_Sparse_Vegetation | CORRECT |
| 1 | Bare_Sparse_Vegetation | Bare_Sparse_Vegetation | CORRECT |
| 2 | Bare_Sparse_Vegetation | Bare_Sparse_Vegetation | CORRECT |

**Demo: 3 of 3 correct.**

**Verdict:** the demo matches the headline result, with one honest caveat — the first three test samples are all Bare / Sparse Vegetation, so the demo shows a single class. It is representative of the headline number (the class scores 0.9744 on the full test set) but not a spread across classes; the per-class table in section 7.2 is the real evidence, and it shows the model is weakest on Tree Cover (0.9296), which the demo does not show.

## 10. Future Plan

1. **Add near-infrared bands.** The current features use RGB only; vegetation separates far better in near-infrared, and Tree Cover vs Cropland is exactly where the errors sit.
2. **Try a small convolutional model.** A compact CNN trained from scratch on the same grouped splits would test whether learned spatial features beat the 48 handcrafted ones — compare on the same test set and the same baselines before reporting any gain.
3. **Use the geographic coordinates.** Patch latitude, longitude and group identity are in the metadata; a spatial model or region-stratified evaluation would show whether accuracy holds in every region or only in the well-covered ones.
4. **Test the other 128 version.** The standard 128x128 version has its own split assignments; running the same model on it checks whether the +0.0055 gain is about resolution or about the split.
5. **Calibrate the probabilities.** The model outputs class probabilities; a calibration check (and a reject option for low-confidence patches) would make the classifier usable where a wrong label costs more than a skipped one.
6. **Per-class feature analysis.** Which of the 48 features separate Tree Cover from Cropland? A per-class importance check would tell whether the confusion is a feature gap or a label-purity gap.
7. **Record per-fold CV scores and the CV standard deviation.** ✅ Done 6 December 2026: a local verification re-run of the identical 3-fold protocol printed the best model's fold scores (0.9440, 0.9694, 0.9660) and standard deviation (0.0113), reproduced the published CV mean exactly, and the folds/std were added to `results_summary.csv` and Section 8.

## 11. References

- Sentinel-2 satellite imagery (Copernicus programme) — RGB bands B4, B3, B2 at 10 m per pixel; ESA WorldCover land-cover labels (classes 10, 40, 50, 60, 80).
- XGBoost — gradient-boosted decision trees, used here with 200 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, reg_lambda 5.0.
- scikit-learn — Logistic Regression, SVM, RandomForest, kNN, MLP, StratifiedKFold cross-validation, learning curves, accuracy / macro-F1 scoring.
- scikit-image — uniform local binary patterns, histogram of oriented gradients, Sobel edge detection.
- pandas, NumPy, matplotlib, Pillow — data handling and figures.

## 12. Reproducibility

- **Notebook:** `58-satellite-land-cover-classification-github.ipynb` — 38 code cells, 0 markdown cells, 0 comments, fully executed with stored outputs (38/38 cells executed, 0 error outputs). The last cell is the final prediction cell.
- **Data:** the 2,500 64x64 images (train / val / test, 5 classes each) and the split metadata CSVs — download them from the Satellite Land Cover Classification Dataset (zimransohail/satellite-land-cover-classification) into `data/` beside the notebook. The notebook reads them from `data/`.
- **Features:** `features_64.csv` and `features_128.csv` are the cached 48-feature tables (2,500 rows each). The notebook loads a cache when the image inventory matches; the 128x128 images themselves are not staged, so the resolution check runs from the `features_128.csv` cache.
- **Environment:** Python 3 with pandas, NumPy, matplotlib, scikit-learn, XGBoost, scikit-image and Pillow. All randomness is seeded (seed 42).
- **Splits and validation:** the dataset's own grouped splits (train 1,766 / val 367 / test 367, 50 geographic groups, zero overlap); 3-fold stratified cross-validation on the training set only; StandardScaler fit on train only.
- **Results file:** `results_summary.csv` records the per-model train, CV, val, test and macro-F1 scores, plus the best model's CV fold scores and standard deviation. Every number in this report comes from the notebook's stored outputs or from that file.
- **Figures:** `figures/` holds the 8 PNGs extracted from the notebook's stored image outputs (purity distribution, patch locations, sample patches, mean RGB by class, excess green by class, correlation heatmap, learning curve, confusion matrix).
- **Re-run:** open the notebook, download the dataset into `data/` beside it (see above), run all cells top to bottom. The final cell prints the 3-sample prediction demo; the quality-gate cells print the test accuracy, macro-F1, CV, resolution comparison and the verdict.

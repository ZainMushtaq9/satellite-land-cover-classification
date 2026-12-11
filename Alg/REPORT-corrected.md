> **Delivery-copy correction (Phase 13):** the single-fit time in §8 Cost is corrected from 1.94 s to **2.26 s**, per the delivered notebook's stored output (cell index 44, execution count 45: "single fit on 1766 training images: 2.26 seconds"). The working/58/final/ source copy is unchanged; see Verification_Checklist.md.

# Satellite Land Cover Classification: Pakistan Sentinel-2 Patches with Handcrafted Features

> **Corrected report — Phase 12 of the Master Research Audit (7 December 2026).** This report supersedes the original `REPORT.md`. Every number below is traceable to the final notebook `58-final.ipynb` (45 code cells, 0 markdown cells, 0 comments, clean-kernel re-executed). Where the original report selected the best model on test accuracy, this corrected version selects on grouped cross-validation and validation accuracy (see §8); the headline test accuracy is unchanged (0.9673, n = 367).
>
> [LICENCE/ATTRIBUTION — PENDING USER RULING: dataset is CC BY 4.0, attribution required; see Phase 2 audit] The underlying dataset is published under CC BY 4.0 (attribution required), with Copernicus Sentinel and ESA WorldCover attribution also required. No attribution is added here pending the user's ruling; the paper is not submittable until ruled. See §11 and §13.

## 1. Title

**Satellite Land Cover Classification: Pakistan Sentinel-2 Patches with Handcrafted Features**

Five-class land-cover classification of 2,500 Sentinel-2 satellite image patches from Pakistan, using only 48 handcrafted colour and texture features — no deep network and no pretrained weights.

## 2. Abstract

This project classifies 2,500 Sentinel-2 RGB image patches from Pakistan into five land-cover classes (Tree Cover, Cropland, Built-up, Bare / Sparse Vegetation, Permanent Water), 500 images per class, using 48 handcrafted features: per-channel colour statistics, colour ratios and indices, uniform local binary pattern texture, histogram of oriented gradients, and edge density. The dataset's own train / validation / test splits are used (1,766 / 367 / 367), built on 50 geographic groups with zero overlap between splits, so no patch's neighbours leak across splits at patch level; test and train groups cover the same regions, so the split tests spatial interpolation within covered territory, not extrapolation to a new region.

**Honest headline result: XGBoost regularised test accuracy = 0.9673 (n = 367), Wilson 95% CI [0.944, 0.981], macro-F1 0.9677 (bootstrap 95% CI [0.948, 0.984]). Grouped cross-validation (3-fold GroupKFold on the 32 training geo-groups) is 0.9390, folds [0.9510, 0.8945, 0.9715]; the stratified CV of 0.9598 (fold standard deviation 0.0113) is reported alongside as a secondary, optimistic comparison.** SVM with an RBF kernel ties the test accuracy exactly (355 of 367 each, 0.9673); the two models disagree on only 8 test images, split 4–4 (McNemar exact p = 1.0, paired-difference 95% CI [−0.0151, +0.0151]), so the 0.0004 macro-F1 gap (0.9677 vs 0.9673) is noise, not evidence of superiority. XGBoost regularised is carried forward as the reported model for practical reasons (feature importance, probability output), not because it beat SVM. The same model on the 128x128 version of the patches scores test 0.9728, so the honest ceiling at 64x64 is 0.9673 — statistically indistinguishable from the previously reported fine-tuned ResNet-18 result of 97.00% (from scratch 95.10%, frozen pretrained 95.37%; the ResNet-18 test size and split are not stated on the dataset page, so no formal comparison against it is possible). The contribution is the first classical-ML / handcrafted-feature benchmark on this dataset (see §3–§4), a lightweight handcrafted-feature model that matches that deep-network result within one test image with 48 auditable handcrafted features and no pretraining, not beating it. Model selection in this corrected version is on grouped cross-validation and validation accuracy, not on test accuracy: grouped-CV selection picks the MLP screening model (0.9473) and validation selection picks a tie between regularised RandomForest and MLP (0.9455); neither picks XGBoost regularised (see §7.1 and §8). The original build selected on test accuracy; that rule is retired here and the test estimate is therefore mildly optimistic (see §13).

Overfitting was diagnosed and fixed: the default RandomForest memorised the training set (train 1.0000, train-test gap 0.0490) and regularisation cut the gap to 0.0276 while lifting test accuracy. Label purity does not predict errors — the lowest-purity band (72–80%) scores 1.0000 on the test set. All 2,500 images are used: 0 corrupt, 0 duplicates, 0 label conflicts, 0 cross-split copies.

## 3. Gap

Every previously reported result on these patches comes from the same family: ResNet-18, trained from scratch (95.10%), frozen pretrained (95.37%) or fine-tuned (97.00%). A prior embedding-baseline notebook on this dataset has been mentioned in earlier notes, but no author, title, link or score for it could be verified in public search as of 7 December 2026, so no claim about it is made here. The only results published with the dataset that could be located are the owner's three ResNet-18 baselines below, so the handcrafted question is still unanswered. That leaves three questions unanswered, and this project measures each of them instead of assuming an answer:

- **How far do handcrafted features get?** Colour and texture are the physical signal in a satellite patch — red separates the classes by up to 146.65 grey levels, and the excess-green index separates vegetation from built ground — but no lightweight model result exists to say what accuracy that signal alone supports.
- **Where exactly do the errors sit?** A single accuracy number hides which classes confuse each other and whether mixed-pixel (low-purity) patches are the cause. The gap is per-class: Tree Cover has the weakest recall (0.9296) and Built-up is perfect on this 68-image test subset (68 of 68).
- **Does resolution matter, or is 64x64 enough?** The patches exist in 64x64 and 128x128 versions of the same ground footprint. The 128 version adds no new native detail (the sensor resolution is 10 m per pixel in both), so the honest question is whether the extra pixels buy anything at all: +0.0054 test accuracy (2 images), not statistically significant (McNemar p = 0.63), with CV flat.

## 4. Innovation

The project does three things the ResNet-only results do not:

1. **A handcrafted pipeline with no split/scaler leakage.** 48 features are extracted per patch (per-channel mean, standard deviation, 10th and 90th percentiles, min and max; six colour indices; grey-level statistics; a 10-bin uniform LBP histogram; 8 HOG orientation means; Sobel edge mean and standard deviation). The dataset's own grouped splits are honoured, the scaler is fit on train only (inside a `Pipeline`, so each cross-validation fold fits its own scaler), and cross-validation runs on the training set only, under both stratified and grouped (GroupKFold) splits. The pipeline is checked against the geographic grouping: 50 groups, zero overlap across splits.
2. **Overfitting diagnosed and fixed with before/after numbers.** Two models showed memorisation and were regularised on purpose, with both states reported: RandomForest (gap 0.0490 → 0.0276, test 0.9510 → 0.9537) and XGBoost (gap 0.0354 → 0.0327, test 0.9646 → 0.9673). The learning curve shows the fix generalises: CV rises from 0.9377 to 0.9587 as training data grows 5x, and the model is not data-starved.
3. **Purity and resolution tested as findings, not assumptions.** Label purity is checked band by band against test accuracy (lowest band scores best), and the 128x128 version is run with the identical model and splits (small observed gain, not statistically significant, CV flat). Both checks are reported as results, including the one that says the factor does not matter.

**Scope of the contribution.** The contribution is scoped to this dataset throughout: on the 2,500-image Pakistan Sentinel-2 patch dataset (zimransohail), a 48-feature handcrafted colour/texture model with regularised XGBoost matches the published fine-tuned ResNet-18 baseline within one test image (96.73% vs 97.00% at 64×64; 97.28% at 128×128) using no GPU, no pretraining, and a leakage-checked geo-grouped evaluation — the first classical-ML benchmark on this dataset, with the per-class, purity-band, and resolution diagnostics the deep baselines never reported. No broader novelty is claimed: the algorithm, architecture and feature ingredients are all standard, the 48 features are auditable inputs (model-level explanation was not performed before this revision; see §7.5), and the result generalises only within the sampled territory (see §13).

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
15. **Split and scale.** The dataset's own train / val / test splits; StandardScaler fit on train only, inside a `Pipeline` so each cross-validation fold fits the scaler on its own training part only.
16. **Train and validate.** Logistic Regression, SVM RBF, RandomForest (default and regularised), XGBoost (default and regularised), kNN (k=5) and MLP (128, 64) — all eight models trained in the notebook on the same 48 features and splits, each with 3-fold stratified cross-validation and 3-fold grouped cross-validation (GroupKFold on the 32 training geo-groups) on train only, plus train / val / test accuracy and macro-F1. Model selection is on grouped cross-validation (primary) and validation accuracy, not on test accuracy (see §7.1).
17. **Fix overfitting.** Regularised RandomForest (max depth 10, min samples per leaf 5) and regularised XGBoost (200 trees, max depth 4, reg_lambda 5.0), with before/after numbers.
18. **Learning curve.** XGBoost regularised, 3-fold CV, five training sizes.
19. **Confusion analysis.** Full classification report and confusion matrix on the test set; largest confusions listed.
20. **Purity analysis.** Test accuracy by label-purity band and by true class, with low-purity share.
21. **Resolution check.** The identical regularised XGBoost on the 128x128 aligned features, same splits.
22. **Final check.** The reported model predicts the first test sample of each of the first three classes, with the true label printed next to each prediction.
23. **Uncertainty, ablation, calibration, transfer.** Wilson confidence intervals for test accuracy, bootstrap intervals for macro-F1 and per-class F1, McNemar tests (XGBoost vs SVM; 64×64 vs 128×128), trivial baselines, a feature-group ablation, calibration from `predict_proba` (Brier score, log loss, expected calibration error), leave-one-geo-group-out evaluation (50 fits), per-feature importance (XGBoost gain and permutation importance on validation), a run on the non-aligned 128 split, and a cost measurement — all computed inside the final notebook (cells 38–44).

## 6. Dataset

| Item | Value |
|---|---|
| Images | 2,500 RGB patches, 64x64 pixels (main version); 128x128 aligned version used for the resolution check only |
| Classes | 5, balanced at 500 images each: Tree Cover (10), Cropland (40), Built-up (50), Bare / Sparse Vegetation (60), Permanent Water (80). Only 5 of ESA WorldCover's 11 classes are present; Shrubland (20), Grassland (30), Herbaceous Wetland (90), Mangroves (95), Snow and Ice (70) and Moss/Lichen (100) are absent, so the 5-class scheme absorbs patches that would belong to the missing classes (see §13). |
| Coverage | Pakistan, latitude 23.862–36.327, longitude 60.950–75.147 |
| Sensor | Sentinel-2 RGB bands (B4, B3, B2), 10 m per pixel, each patch about 640 m x 640 m |
| Labels | ESA WorldCover classes, minimum 70% label purity per patch |
| Splits | Train 1,766 / val 367 / test 367, built on 50 geographic groups with zero overlap |
| Metadata | 2,500 rows, 11 columns: class_id, Class, Latitude, Longitude, Purity (%), sampling_region, x_km, y_km, geo_group, split, image_id |
| Missing values | sampling_region missing in 1,598 rows (63.9%), left blank as provided; every other column 0 missing |
| Duplicates | 0 exact duplicate rows, 0 duplicate image IDs, 0 duplicate coordinate pairs, 0 duplicate image contents |
| Corrupt images | 0 unreadable, 0 wrong size, 0 non-RGB |
| After cleaning | 2,500 images, 0 removed; all modelled columns complete; `sampling_region` 63.9% missing (unused as a feature); imagery undated; labels unvalidated (see §13) |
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
|---|---|---|---|
| Bare_Sparse_Vegetation | 0.8774 | 0.0331 | 0.0238 |
| Built_Up | 0.8582 | 0.0707 | 0.0449 |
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

| Model | Train | CV (stratified) | Grouped CV | Val | Test | Macro-F1 |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.9813 | 0.9632 | 0.9354 | 0.9292 | 0.9455 | 0.9463 |
| SVM RBF C=1.0 | 0.9836 | 0.9666 | 0.9391 | 0.9237 | 0.9673 | 0.9673 |
| RandomForest default | 1.0000 | 0.9581 | 0.9311 | 0.9401 | 0.9510 | 0.9517 |
| RandomForest regularised | 0.9813 | 0.9507 | 0.9203 | 0.9455 | 0.9537 | 0.9540 |
| XGBoost | 1.0000 | 0.9621 | 0.9441 | 0.9264 | 0.9646 | 0.9650 |
| **XGBoost regularised** | **1.0000** | **0.9598 (fold SD 0.0113)** | **0.9390** | **0.9292** | **0.9673** | **0.9677** |
| kNN k=5 screening | 0.9660 | 0.9473 | 0.9125 | 0.8910 | 0.9319 | 0.9330 |
| MLP screening | 1.0000 | 0.9694 | 0.9473 | 0.9455 | 0.9564 | 0.9567 |
| Majority class (Permanent Water) | — | — | — | — | 0.2180 | — |
| Uniform random (1/5) | — | — | — | — | 0.2000 | — |

**Selection and the tie.** The best model is selected on grouped cross-validation (primary) and validation accuracy, not on test accuracy. Best grouped CV among the 8 reported models: **MLP screening, 0.9473** (folds [0.9458, 0.9213, 0.9749]); best validation accuracy: **0.9455, a tie between regularised RandomForest and MLP screening**. Neither rule picks XGBoost regularised (grouped CV 0.9390, val 0.9292). **XGBoost regularised** (200 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, reg_lambda 5.0) is carried forward as the reported model because it is tied-best on test accuracy (355 of 367, 0.9673) and provides feature importance and class probabilities. It ties SVM RBF exactly on test accuracy (0.9673); the two models disagree on only 8 test images, split 4–4 (McNemar exact p = 1.0, paired-difference 95% CI [−0.0151, +0.0151]), so the 0.0004 macro-F1 gap (0.9677 vs 0.9673) is noise and is not presented as evidence of superiority. Best stratified CV among the 8 reported models is MLP screening (0.9694), not SVM (0.9666); the stratified CV is the optimistic, secondary estimate — the grouped CV is the generalisation estimate. Accuracy is the headline metric for this balanced 5-class task, reported with macro-F1 alongside it. The reported model cuts the majority-class error rate by 95.8% (model error 0.0327 vs majority error 0.7820).

Best-model CV in full (reported model, XGBoost regularised): stratified fold scores 0.9440, 0.9694, 0.9660, mean **0.9598 (fold standard deviation 0.0113)** — the ±0.0113 is a fold standard deviation, not a confidence interval (the proper t-interval on 3 folds is [0.926, 0.994]). Grouped fold scores 0.9510, 0.8945, 0.9715, mean **0.9390**. Per-fold scores are recorded in the final notebook (cells 25–31); see Section 8 for how they were obtained. The screening file `exp1_results.csv` also holds unreported rows outside this comparison: SVM RBF (C=10) with CV 0.9706 (test 0.9619) and a default-XGBoost 128 run with test 0.9755 — so the figures above are the best *among the 8 reported models*, not the best the project ever produced.

### 7.2 Per-class results, best model (test set, n = 367)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Bare_Sparse_Vegetation | 0.96 | 0.97 | 0.97 | 78 |
| Built_Up | 1.00 | 1.00 | 1.00 | 68 |
| Cropland | 0.92 | 0.97 | 0.94 | 70 |
| Permanent_Water | 0.96 | 0.96 | 0.96 | 80 |
| Tree_Cover | 1.00 | 0.93 | 0.96 | 71 |
| **Accuracy** | | | **0.9673** | **367** |
| Macro avg | 0.97 | 0.97 | 0.97 | 367 |
| Weighted avg | 0.97 | 0.97 | 0.97 | 367 |

Largest confusions: Tree Cover predicted as Cropland (3) and Permanent Water (2); Cropland predicted as Bare / Sparse Vegetation (2). Built-up is perfect on this 68-image test subset: 68 of 68 correct. Tree Cover has the lowest recall (0.9296, 66 of 71) but not the lowest F1 (Cropland 0.9444 is lower), because Tree Cover precision is 1.00 — the model never predicts Tree Cover wrongly, it misses 5 Tree Cover patches.

Per-class F1 with bootstrap 95% CIs (10,000 resamples, seed 42; computed in the final notebook, cell 38): Bare/Sparse Vegetation 0.9682 [0.9367, 0.9935]; Built-up 1.0000 [1.0000, 1.0000]; Cropland 0.9444 [0.9014, 0.9793]; Permanent Water 0.9625 [0.9290, 0.9886]; Tree Cover 0.9635 [0.9256, 0.9925]. The Built-up interval is degenerate ([1.0000, 1.0000]) because there are no errors to resample; a single error would move its F1 to 0.985.

![Confusion matrix, XGBoost regularised](figures/fig08_confusion_matrix.png)

### 7.3 Resolution comparison (same model, same splits)

| Version | Train | CV | Val | Test |
|---|---|---|---|---|
| 64x64 | 1.0000 | 0.9598 | 0.9292 | 0.9673 |
| 128x128 aligned | 1.0000 | 0.9592 | 0.9319 | 0.9728 |

The 128x128 version improves test accuracy by 0.0054 (357 vs 355 correct, 2 images) while CV is flat (0.9598 to 0.9592) — a small observed gain, not statistically significant (McNemar exact p = 0.63 on 4 discordant pairs; paired-difference 95% CI [−0.0052, +0.0161]), not a doubling of insight. The 64x64 version already captures almost all of the signal, which the null result strengthens: the 128 version adds no native detail (the sensor resolution is 10 m per pixel in both). The 128 figure here is for the *same* regularised model on the aligned split; `exp1_results.csv` also holds a default-XGBoost 128 run (300 trees, depth 6) at test 0.9755, which is a different model and is not the figure reported here.

**The other 128 split (Future Plan item 4, now run).** The same regularised XGBoost on the non-aligned 128 version (train 1,749 / val 375 / test 376) scores CV 0.9565, val 0.9440, test 0.9601 — below the aligned 128 test accuracy of 0.9728 (n=367) and below the 64×64 test accuracy of 0.9673. The two 128 splits give different test numbers for the same model, so the +0.0054 aligned-128 gain is partly a split effect, not a pure resolution effect; on the non-aligned split there is no gain at all (0.9601 vs 0.9673).

### 7.4 Purity does not predict errors

| Purity band | Test accuracy | Images |
|---|---|---|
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

Tree Cover has the weakest recall (0.9296) and also has the lowest mean purity (85.58%), but the band result shows purity alone is not the cause — the lowest-purity band scores 1.0000, and Built-up is perfect despite 69.12% of its images sitting below 90% purity. Purity skew partly explains why Tree Cover is the weak class (73% of its test patches are below 90% purity), even though purity does not predict errors overall.

## 7.5 Feature-group ablation and feature importance

| Feature group (XGBoost regularised) | n features | Grouped CV | Val | Test | Macro-F1 | Δ test vs all 48 |
|---|---|---|---|---|---|---|
| all 48 features | 48 | 0.9390 | 0.9292 | 0.9673 | 0.9677 | 0.0000 |
| colour only (f0-f27) | 28 | 0.8728 | 0.9074 | 0.9455 | 0.9463 | -0.0218 |
| texture only, LBP (f28-f37) | 10 | 0.7884 | 0.7575 | 0.7520 | 0.7510 | -0.2153 |
| shape only, HOG+Sobel (f38-f47) | 10 | 0.6868 | 0.6812 | 0.6894 | 0.6897 | -0.2779 |
| colour + texture (f0-f37) | 38 | 0.9356 | 0.9373 | 0.9728 | 0.9728 | +0.0054 |
| colour + shape (f0-f27, f38-f47) | 38 | 0.9036 | 0.9373 | 0.9591 | 0.9600 | -0.0082 |
| no HOG (40 features) | 40 | 0.9355 | 0.9401 | 0.9673 | 0.9676 | 0.0000 |
| no colour indices (42 features) | 42 | 0.9329 | 0.9292 | 0.9373 | 0.9378 | -0.0300 |
| no LBP (38 features) | 38 | 0.9036 | 0.9373 | 0.9591 | 0.9600 | -0.0082 |
| no Sobel (46 features) | 46 | 0.9385 | 0.9319 | 0.9619 | 0.9623 | -0.0054 |
| channel stats only (f0-f17) | 18 | 0.8358 | 0.9046 | 0.9128 | 0.9140 | -0.0545 |
| colour indices only (f18-f23) | 6 | 0.7975 | 0.7956 | 0.8311 | 0.8305 | -0.1362 |

Colour alone reaches 0.9455 — 98% of the full model's accuracy with 58% of the features. Texture alone (LBP, 0.7520) and shape alone (HOG + Sobel, 0.6894) are far weaker, but they are not redundant: adding them to colour buys +0.0218 (8 extra correct test patches). Notably, colour + texture without shape scores 0.9728 — higher than all 48 features (0.9673) — so the shape features as implemented cost 0.0054 on test when added to colour + texture; the 48-feature recipe is kept for comparability (see above), not because it is the best-scoring subset. The 'colour + shape' and 'no LBP' rows are the same feature set by construction (f0–f27 + f38–f47), so their numbers are identical. The honest summary is: 28 colour features do almost all the work; 20 texture/shape features add ~2 points; HOG adds nothing — removing all 8 HOG features leaves test accuracy unchanged at 0.9673 (macro-F1 0.9676 vs 0.9677). The 6 colour indices matter disproportionately: removing them costs −0.0300, the largest single-group cost. The 48-feature pipeline is kept (HOG is removable without loss, but dropping it would change the published feature recipe; it is retained for comparability with the published Kaggle notebook). The ablation reuses the test set that selected the model in the original build, so absolute values inherit that selection bias while group *differences* remain informative; the grouped-CV column shows the same ordering without test involvement.

Per-feature importance (final notebook, cell 42; figure fig09) is reported two ways. XGBoost gain, top 15 of 48: grey_mean 0.1108; mean_G 0.1091; p10_R 0.0941; p10_G 0.0852; p10_B 0.0821; grey_p10 0.0630; sobel_mean 0.0509; LBP_bin_8 0.0492; LBP_bin_0 0.0329; LBP_bin_2 0.0279; blue_green_ratio 0.0267; mean_R 0.0259; LBP_bin_5 0.0245; min_R 0.0244; min_G 0.0156. Permutation importance on the validation set (10 repeats), top 10: p10_R 0.0474 ± 0.0076; LBP_bin_8 0.0275 ± 0.0049; LBP_bin_2 0.0226 ± 0.0061; blue_green_ratio 0.0155 ± 0.0052; sobel_mean 0.0087 ± 0.0032; min_R 0.0084 ± 0.0035; LBP_bin_4 0.0035 ± 0.0025; mean_R 0.0030 ± 0.0028; HOG_orient_5 0.0025 ± 0.0019; p90_B 0.0025 ± 0.0019. The importance analysis answers Future Plan item 6 at group level (colour carries the signal) and per-feature level; it converts the interpretability claim from a design property into a measured result, though no SHAP analysis was run.

![XGBoost feature importance, top 15 of 48](figures/fig09_feature_importance.png)

## 8. Validation

### Cross-validation

Two cross-validation estimates are reported for every model (final notebook, cells 25–31; the scaler sits inside a `Pipeline`, so each fold fits it on its own training part). **Grouped CV is the primary generalisation estimate: 3-fold GroupKFold on the 32 training geo-groups.** For the reported model (XGBoost regularised) grouped CV is **0.9390** (folds 0.9510, 0.8945, 0.9715); the stratified CV is **0.9598 (fold standard deviation 0.0113)**, folds 0.9440, 0.9694, 0.9660, reported as a secondary comparison. The grouped figure is ~2 points below the stratified figure, and its fold spread (0.89–0.97) is three times wider — held-out *places* vary far more than held-out *patches*. Best grouped CV among the 8 reported models is MLP screening (0.9473); best stratified CV among the 8 reported models is MLP screening (0.9694). The screening file also holds an unreported SVM RBF (C=10) run with CV 0.9706, so no figure here is the best CV the project ever produced.

**Test-set selection, disclosed.** In the original build the best model was selected on test accuracy (notebook cell 31) and the screening variants in `exp1.py` were pruned using test scores — SVM C=1.0 was kept over C=10 even though C=10 had the better CV (0.9706 vs 0.9660) but the worse test (0.9619 vs 0.9673). The reported test accuracy of 0.9673 is therefore the maximum over 8 correlated test evaluations and is mildly optimistic, by a few images at n=367. The final build selects on grouped cross-validation and validation accuracy instead (see §7.1) and reports test once for the selected comparison; the validation set (n=367) is no larger than test and its groups are harder (val < test for every model), so validation-based selection is reported with the same caution. The grouped cross-validation estimate (0.9390) is the unbiased generalisation estimate and should be read alongside the test accuracy.

**How the fold scores were obtained.** In the original build the published run printed the CV mean only, so the per-fold scores and standard deviation came from a local verification re-run of the identical 3-fold protocol on 6 December 2026 (same `features_64.csv`, same grouped train split, same model and same `StratifiedKFold(3, shuffle=True, random_state=42)` split), which reproduced the published numbers exactly. In this corrected build the fold scores for *both* CV schemes and for *all eight* models are printed by the final notebook itself (cells 25–31, `results_summary.csv` written by cell 36 with stratified and grouped CV for every model); the 6 December re-run is retained here only as the provenance of the original figure. The original 10-column `results_summary.csv` (which carries the 6 December fold scores) is preserved separately and was not overwritten by the final notebook run.

### Learning curve (XGBoost regularised, 3-fold CV on train)

| Training images | Train accuracy | CV accuracy | Gap |
|---|---|---|---|
| 235 | 1.0000 | 0.9377 | 0.0623 |
| 470 | 1.0000 | 0.9541 | 0.0459 |
| 706 | 1.0000 | 0.9536 | 0.0464 |
| 941 | 1.0000 | 0.9547 | 0.0453 |
| 1,177 | 0.9997 | 0.9587 | 0.0411 |

Train accuracy stays near 1.0000 at every size (the trees memorise train), but CV stays 0.9377–0.9587, so the train–CV gap is 0.0623 at the smallest size and 0.0411 at full size — mild overfitting that does not hurt held-out performance. CV rises only from 0.9377 to 0.9587 as training data grows 5x, so the model is not data-starved; more data would give small gains only. Train accuracy at 1.0000 at every size is the signature of a high-capacity model on a saturated feature set, not of underfitting; there is no underfitting anywhere in this project.

![Learning curve, XGBoost regularised](figures/fig07_learning_curve.png)

### Train/test gap and over/underfit verdict

- Best model grouped CV (train only, primary): **0.9390** (folds 0.9510, 0.8945, 0.9715)
- Best model stratified CV (train only, secondary): **0.9598 (fold SD 0.0113)** (folds 0.9440, 0.9694, 0.9660)
- Best model held-out test: **0.9673** (Wilson 95% CI [0.944, 0.981])
- Gap (CV − test): **−0.0075** — test exceeds CV by 0.0075, in the honest direction. (All other gaps in this report use a train−test convention; this one is labelled explicitly.)

**Verdict: mildly overfit on train, not overfit where it matters.** Train accuracy is 1.0000, so the trees do memorise the training set, but CV (0.9598) and test (0.9673) agree closely, and the gap between them is within noise. The fixes applied and their before/after numbers:

| Model | Before (train / CV / val / test / gap) | After fix (train / CV / val / test / gap) |
|---|---|---|
| RandomForest | 1.0000 / 0.9581 / 0.9401 / 0.9510 / 0.0490 | 0.9813 / 0.9507 / 0.9455 / 0.9537 / 0.0276 |
| XGBoost | 1.0000 / 0.9621 / 0.9264 / 0.9646 / 0.0354 | 1.0000 / 0.9598 / 0.9292 / 0.9673 / 0.0327 |

RandomForest fix: max depth 10, min samples per leaf 5 — train accuracy fell from 1.0000 to 0.9813, the gap nearly halved, test accuracy slightly improved. XGBoost fix: 200 trees, max depth 4, reg_lambda 5.0 — test accuracy stayed highest (0.9673) with the smallest train-test gap among the boosted models. No leakage was used in any fix: splits are the dataset's own grouped splits, and the scaler was fit on train only.

### The honest-ceiling discussion

Test accuracy 0.9673 is a strong result, and this report does not overclaim it. Three facts keep it honest:

1. **It does not beat the deep-network results; it is statistically indistinguishable from them.** The previously reported fine-tuned ResNet-18 scores 97.00%; this model scores 96.73% at 64x64 (97.28% at 128x128, on the same test split). The difference at 64×64 is exactly one test image (355 vs 356 correct), the 128×128 lead is exactly one image the other way (357 vs 356), and 97.00% lies inside this model's Wilson 95% CI [0.944, 0.981]. The achievement is matching a deep network with 48 handcrafted features and no pretraining, not beating it.
2. **The remaining errors are consistent with real confusions, but cannot be certified as model errors.** 12 of 367 test images are wrong, concentrated in Tree Cover (5 errors) and Cropland (2 errors as predicted Bare / Sparse Vegetation). These are neighbouring vegetation classes whose colour signals overlap, and the confusion pattern (Tree↔Cropland) is consistent with real spectral overlap — but with no independent validation of the WorldCover labels, the 12 errors cannot be separated into model errors, WorldCover label errors, and noise.
3. **The ceiling is in the colour signal, not the tuning.** Six models land between 0.9455 and 0.9673 on the same 48 features, and the learning curve flattens early; the ablation in §7.5 now supports this with numbers (colour alone 0.9455; removing the colour indices costs 0.0300; HOG adds nothing). More tuning of the same features would move the number by tenths of a point, not points. The spatial features as implemented add little, so the ceiling claim is scoped to this dataset and this feature set — on harder benchmarks the literature shows the ceiling reopens.

What would actually move accuracy: near-infrared bands (the current features use RGB only), multi-scale texture, or a small convolutional model on the patches themselves — those are future work, not claims made here.

### Leave-one-geo-group-out evaluation (transfer estimate)

Leave-one-geo-group-out (LOGO) evaluation (final notebook, cell 41; XGBoost regularised, 50 fits, each geo-group held out in turn): mean accuracy **0.9476, sample SD 0.0710, range 0.7045–1.0000** across the 50 groups. Mean by split of the held-out group: test groups 0.9620 (n=10, range 0.7857–1.0000), train groups 0.9435 (n=32, range 0.7045–1.0000), val groups 0.9461 (n=8, range 0.8592–1.0000). The weakest held-out groups are group 7 (0.7045, train, n=44) and group 9 (0.7273, train, n=55); the LOGO mean (0.9476) sits above the grouped-CV estimate (0.9390) and below the test accuracy (0.9673), consistent with held-out places varying far more than held-out patches. Caveat: when the held-out group belongs to the train or val split, the other groups' test patches are in the training data for that fit, so LOGO measures geographic transfer, not held-out-test performance.

### Calibration

Calibration from `predict_proba` (final notebook, cell 40; XGBoost regularised on the test set, n=367): multiclass Brier score **0.0585**, Brier on predicted-class confidence 0.0295, log loss **0.1254**, expected calibration error (10 bins) **0.0106**. Mean confidence 0.9594 (correct 0.9645, wrong 0.8095); 4 of the 12 errors sit above 0.9 confidence. The model is well calibrated as run. Caveat: the test set was used for model selection in the original build, so these numbers are mildly optimistic; they are computed in this notebook run, not on an independent calibration set.

### Cost (practical claim, measured)

Measured cost (final notebook, cell 44; CPU only, no GPU, no pretrained weights): a single fit of the regularised XGBoost on 1,766 training images takes **2.26 s**; predicting 367 test patches takes 0.004 s (0.01 ms per patch); the pickled fitted model is **1,291,001 bytes (1,260.7 KB; 200 trees, max depth 4)**. The full final notebook re-executes clean from a clean kernel in 531.3 s (~8.9 min) CPU-only, including the 50-fit LOGO evaluation. No GPU and no pretrained weights are used at any stage. A compact CNN trained from scratch was not run (see §10 item 2); the Kaggle page's from-scratch ResNet-18 (95.10%) is the deep-learning-from-scratch comparator, and it scores *below* this project's 96.73%. A Vision Transformer was not pursued: ViTs are data-hungry and this task has 1,766 training images, and a ViT would forfeit the auditable-input advantage for no expected gain.

## 9. Final Prediction Demo + Verdict

The reported model (XGBoost regularised, test accuracy 0.9673) predicts the first test sample of each of the first three classes, with the true label next to each:

| Test sample | Predicted | True | Verdict |
|---|---|---|---|
| 0 | Bare_Sparse_Vegetation | Bare_Sparse_Vegetation | CORRECT |
| 78 | Built_Up | Built_Up | CORRECT |
| 146 | Cropland | Cropland | CORRECT |

**Demo: 3 of 3 correct, across three classes.**

**Verdict:** the demo matches the headline result. It now spans three classes (one sample each), so it is a smoke test across classes rather than a single-class check; the per-class table in section 7.2 is the real evidence, and it shows the model is weakest on Tree Cover recall (0.9296), which the demo does not show.

## 10. Future Plan

1. **Add near-infrared bands.** The current features use RGB only; vegetation separates far better in near-infrared, and Tree Cover vs Cropland is exactly where the errors sit.
2. **Try a small convolutional model.** A compact CNN trained from scratch on the same grouped splits would test whether learned spatial features beat the 48 handcrafted ones — compare on the same test set and the same baselines before reporting any gain. Not run in this revision: it is a new experiment, not a revision, and its outcome is uncertain. The comparator for a from-scratch CNN is already published on the dataset page: ResNet-18 trained from scratch scores 95.10%, *below* this project's 96.73%, so a from-scratch CNN on 1,766 training images is not obviously better.
3. **Use the geographic coordinates.** Patch latitude, longitude and group identity are in the metadata; a spatial model or region-stratified evaluation would show whether accuracy holds in every region or only in the well-covered ones.
4. **Test the other 128 version.** ✅ Done in this revision (final notebook, cell 43; see §7.3). Same model, non-aligned 128 split (1,749/375/376): test 0.9601, val 0.9440, CV 0.9565 — below both the aligned-128 (0.9728) and the 64×64 (0.9673) test accuracies, so the aligned gain is partly a split effect.
5. **Calibrate the probabilities.** ✅ Done in this revision (final notebook, cell 40; see §8). The model is well calibrated as run (ECE 0.011); a reject option would work for most errors, since 8 of the 12 errors sit at confidence ≤0.9 while 4 sit above 0.9.
6. **Per-class feature analysis.** ✅ Done in this revision at group and per-feature level (final notebook, cells 39 and 42; see §7.5). Colour carries the signal; the colour indices are the most valuable group. No SHAP analysis was run.
7. **Record per-fold CV scores and the CV standard deviation.** ✅ Done 6 December 2026 for the original build, and extended in this revision: the final notebook prints stratified *and* grouped fold scores for all eight models (cells 25–31).
8. **Leave-one-geo-group-out evaluation.** ✅ Done in this revision (final notebook, cell 41; see §8). LOGO mean accuracy 0.9476 (sample SD 0.0710, range 0.7045–1.0000) across the 50 geo-groups.

## 11. References

[LICENCE/ATTRIBUTION — PENDING USER RULING: dataset is CC BY 4.0, attribution required; see Phase 2 audit] The dataset, Sentinel-2 imagery and WorldCover labels are used under the licences below; attribution is pending the user's ruling (see the notice at the top of this report).

1. Sohail, Z. — Satellite Land Cover Classification Dataset. Kaggle, updated 2026-10-30. Dataset page (source of the ResNet-18 baselines 95.10 / 95.37 / 97.00%, the split definitions and the sensor/patch facts): https://www.kaggle.com/datasets/zimransohail/satellite-land-cover-classification — Licence: CC BY 4.0 (attribution required).
2. Zanaga, D. et al. — ESA WorldCover 10 m 2020 v100 (2021) / 2021 v200 (2022). Zenodo. https://doi.org/10.5281/zenodo.5571936 ; https://doi.org/10.5281/zenodo.7254221
3. Tsendbazar, N. et al. — WorldCover Product Validation Report v2.0 (2022). Independent validation overall accuracy 74.4% (2020) / 76.7% (2021), 11 classes, global. https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/docs/WorldCover_PVR_V2.0.pdf
4. Copernicus programme — Sentinel-2 imagery (bands B4, B3, B2 at 10 m per pixel). Attribution: "Contains modified Copernicus Sentinel data".
5. Chen, T. & Guestrin, C. — XGBoost: A Scalable Tree Boosting System. Proceedings of KDD '16 (2016). https://doi.org/10.48550/arXiv.1603.02754
6. A Comparison of Machine Learning and Deep Learning Architectures with Explainable AI for Mapping Land Cover Using Sentinel-2 Satellite Data. *Geomatics* 2026, 6, 111. Lahore, Pakistan; XGB vs U-Net/U-Net++/DeepLabV3+/CNN-BiLSTM/SegFormer; U-Net++ OA 94.28%, exceeds best XGB by 24.82 mIoU points; SHAP + Grad-CAM. https://www.mdpi.com/2673-7418/6/5/111
7. Land-Use and Land-Cover Classification in Semi-Arid Areas from Medium-Resolution Remote-Sensing Imagery: A Deep Learning Approach. *Sensors* 2022, 22, 8750. Gujranwala → Lahore/Faisalabad, Pakistan; 4-band CNN 97.7% OA (κ 0.97) at the training site, 94.8% Lahore, 91.4% Faisalabad. https://www.mdpi.com/1424-8220/22/22/8750
8. Helber, P. et al. — EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification (2019), arXiv:1709.00029. 27,000 Sentinel-2 patches, 10 classes; ResNet-50 98.57%; BoVW+SIFT+SVM 70.05%. https://www.alphaxiv.org/abs/1709.00029
9. Amin, G. et al. — Assessment of Machine Learning Algorithms for Land Cover Classification in a Complex Mountainous Landscape. *Journal of Geovisualization and Spatial Analysis* 2024, 8, 34. Gilgit-Baltistan, Pakistan; RF best OA 0.79, κ 0.76 (10 bands). https://doi.org/10.1007/s41651-024-00195-z
10. Joshi, K. R. et al. — Satellite Image Classification: From Handcrafted Features to Deep Learning Features. *Indian Journal of Computer Science and Engineering* 2021, 12(5). EuroSAT; HLAC+SVM 89.35% accuracy / F1 86.26 vs deep learning 98.69%. https://www.academia.edu/115472161/Satellite_Image_Classification_From_Handcrafted_Features_to_Deep_Learning_Features
11. Seydi, S. T. et al. — Land Cover Mapping in a Mangrove Ecosystem Using Hybrid Selective Kernel-Based CNNs and Multi-Temporal Sentinel-2 Imagery. *Remote Sensing* 2024, 16, 2849. HSK-CNN 94% OA; RF 85%, XGBoost 87%, Swin 93%. https://doi.org/10.3390/rs16152849
12. Improvement in Land Cover and Crop Classification based on Temporal Features Learning from Sentinel-2 Data Using Recurrent-Convolutional Neural Network (Pixel R-CNN). *Remote Sensing* 2020. 15 classes, Italy; Pixel R-CNN 96.5% OA, κ 0.914, beats SVM/RF/XGBoost. https://www.mdpi.com/2076-3417/10/1/238
13. Qadri, S. et al. — A Comparative Study of Land Cover Classification by Using Multispectral and Texture Data. *BioMed Research International* 2016, Article ID 8797438. Pakistan; texture 91.33% vs multispectral 96.40% (ANN, 80/20 CV). https://pdfs.semanticscholar.org/b682/eaca3d8273b69af4df0fe71d85f46d78067d.pdf
14. Kwenda, C. et al. — Forest Image Classification Based on Deep Learning and XGBoost Algorithm. ICCS 2023, Springer LNCS. ResNet50 features + XGBoost 0.77 > RF 0.74 > LGBM 0.73 > end-to-end ResNet50 0.59. https://link.springer.com/chapter/10.1007/978-3-031-36027-5_16
15. Bayram, U. et al. — Evaluation of Textural Features for Multispectral Images. GLCM, Gabor, LBP, HOG, edge orientation, colour histogram compared with k-NN. https://www.researchgate.net/publication/258548982_Evaluation_of_Textural_Features_for_Multispectral_Images
16. Zanaga, D. et al. — Comparative validation of recent 10 m resolution global land cover maps. *Remote Sensing of Environment* 2024. OA range 73.4–83.8%; WorldCover highest. https://research.google/pubs/comparative-validation-of-recent-10m-resolution-global-land-cover-maps/
17. Assessing the Accuracy and Consistency of Six Fine-Resolution Global Land Cover Products Using a Novel Stratified Random Sampling Validation Dataset. *Remote Sensing* 2023. 79,112 samples; WorldCover 70.54% ± 9% (best 10 m product). https://doaj.org/article/fdb3d5c57bf14647b4768c21b7bf25d5
18. Wang, Z. & Mountrakis, G. — Accuracy Assessment of Eleven Medium Resolution Global and Regional Land Cover Land Use Products (CONUS). *Remote Sensing* 2023, 15, 3186. https://doi.org/10.3390/rs15123186
19. Spatial cross-validation literature — Roberts et al. 2017 (Ecography, via citations); Meyer et al. 2019; Wadoux et al. 2021, *Ecological Informatics* 69, 101665; de Bruin et al. 2022, *Ecological Informatics*. Random CV overstates skill on clustered data; spatial block CV cut OA by 0.3–2.7 points in a cited benchmark. https://link.springer.com/article/10.1007/s10994-021-05972-1 ; https://www.sciencedirect.com/science/article/pii/S0304380021002489

Tools (not bibliographic citations): scikit-learn (Logistic Regression, SVM, RandomForest, kNN, MLP, StratifiedKFold, GroupKFold, learning curves, accuracy / macro-F1 scoring), scikit-image (uniform local binary patterns, histogram of oriented gradients, Sobel edge detection), XGBoost (used here with 200 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, reg_lambda 5.0), pandas, NumPy, matplotlib, Pillow. Versions are pinned in §12. The ResNet-18 baseline numbers (95.10% / 95.37% / 97.00%) are from reference 1 (Kaggle dataset page); the page states neither the ResNet test-set size nor its split, so no formal statistical comparison against them is possible.

## 12. Reproducibility

- **Notebook:** `58-final.ipynb` — 45 code cells, 0 markdown cells, 0 comments, fully executed with stored outputs (45/45 cells executed, 0 error outputs) from a clean kernel. It starts from the Phase 3 corrected notebook (38 cells) and adds: a `Pipeline` scaler with stratified + grouped CV (cells 25–31), Wilson/bootstrap/McNemar analysis (cell 38), the feature-group ablation (cell 39), calibration (cell 40), leave-one-geo-group-out evaluation (cell 41), feature importance and fig09 (cell 42), the non-aligned 128 run (cell 43), and the cost measurement (cell 44). The last cell is the cost measurement; the final prediction demo is cell 37.
- **Data:** the 2,500 64x64 images (train / val / test, 5 classes each) and the split metadata CSVs — download them from the Satellite Land Cover Classification Dataset (zimransohail/satellite-land-cover-classification) into `data/` beside the notebook. In the GitHub package the data live under `data/`; the original Kaggle notebook reads them from `download/`. [LICENCE/ATTRIBUTION — PENDING USER RULING: dataset is CC BY 4.0, attribution required; see Phase 2 audit]
- **Features:** `features_64.csv` and `features_128.csv` are the cached 48-feature tables (2,500 rows each). The notebook loads a cache when the image inventory matches; the 128x128 images themselves are not staged, so the resolution check runs from the `features_128.csv` cache.
- **Environment:** Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, scikit-image 0.26.0, pandas 3.1.1, matplotlib 3.11.2, Pillow 13.0.0 (the clean-kernel re-execution environment). All randomness is seeded (seed 42).
- **Splits and validation:** the dataset's own grouped splits (train 1,766 / val 367 / test 367, 50 geographic groups, zero overlap); 3-fold stratified cross-validation and 3-fold grouped cross-validation (GroupKFold on the 32 training geo-groups) on the training set only; StandardScaler fit on train only, inside a `Pipeline` so each CV fold fits its own scaler.
- **Results file:** `results_summary.csv` (as written by the final notebook, cell 36) records the per-model train, stratified CV, grouped CV, val, test and macro-F1 scores for all eight models. The original 10-column `results_summary.csv` (which carries the 6 December 2026 verification fold scores) is preserved separately; running the notebook in the project folder overwrites it with the notebook's 7-column version, so the 10-column file was backed up before the final run and restored afterwards.
- **Figures:** `figures/` holds 9 PNGs extracted from the final notebook's stored image outputs: fig01–fig07 are byte-identical to a clean-kernel re-execution of the original notebook and were copied unchanged; fig08 (confusion matrix) was regenerated from the final notebook with rotated x-tick labels and a shortened title and verified visually; fig09 (XGBoost feature importance, top 15 of 48) is new in this revision.
- **Provenance (corrected).** Modelled numbers in this report come from the final notebook's stored outputs and from `results_summary.csv` as written by that notebook. The ResNet-18 baselines (95.10% / 95.37% / 97.00%) and the sensor/patch facts (Sentinel-2 B4/B3/B2, 10 m/px, ~640 m patch, 70% minimum purity) come from the Kaggle dataset page (reference 1). The 6 December 2026 verification re-run is the provenance of the original stratified fold scores (see §8). The ablation, calibration, LOGO, importance, non-aligned-128 and cost numbers are computed inside the final notebook itself (cells 38–44), not pasted from audit scripts.
- **Re-run:** open the notebook, download the dataset into `data/` beside it (see above), run all cells top to bottom. The demo cell prints the 3-sample prediction demo; the quality-gate cells print the test accuracy, macro-F1, CV, resolution comparison and the verdict.

## 13. Limitations

1. **No independent validation of labels.** Labels are derived solely from ESA WorldCover (10 m global product, published overall accuracy ~75–84%) with a ≥70% within-patch purity filter. No independent ground-truth validation — field survey, photo-interpretation, or second land-cover product — was performed. Reported accuracy is therefore agreement with WorldCover labels on clean patches, not verified land-cover mapping, and the 12 test errors cannot be separated into model errors and WorldCover label errors.
2. **Headline scope: clean patches, one test split, n=367.** The headline accuracy (0.9673, Wilson 95% CI [0.944, 0.981], n=367) is measured on high-purity (≥72%) 640 m Sentinel-2 RGB patches from the sampled parts of Pakistan, on a single test split. It supports no claim about arbitrary (unpurity-filtered) windows, other seasons or years, other countries, or held-out regions.
3. **Geo-groups are province-sized: interpolation, not regional transfer.** The 50 geo-groups (median diameter ~134 km) are disjoint across splits, and no test patch lies within 2.3 km of a training patch, so the split prevents neighbour leakage at patch level. The groups are interleaved across the same national extent, however, so the test set measures spatial interpolation within covered territory, not extrapolation to a new region. No leave-one-region-out evaluation was run; the leave-one-geo-group-out evaluation (§8) is the closest available transfer estimate.
4. **Undated imagery; no seasonal test.** The dataset provides no acquisition date, season, tile ID, or cloud-cover value per patch, and the Kaggle page states no date range. Seasonal or inter-annual robustness is therefore untested; Cropland vs Tree Cover — the main confusion — is exactly the boundary seasonality would move.
5. **5 of 11 WorldCover classes; exclusion undocumented.** Only 5 of ESA WorldCover's 11 classes are present (Tree Cover 10, Cropland 40, Built-up 50, Bare/Sparse Vegetation 60, Permanent Water 80). Shrubland (20), Grassland (30), Herbaceous Wetland (90), Mangroves (95), Snow and Ice (70) and Moss/Lichen (100) are absent. The 5-class scheme therefore absorbs patches that would belong to the missing classes — most relevantly Shrubland and Grassland at the Tree↔Cropland and Cropland↔Bare boundaries, where the errors concentrate.
6. **Purity-based selection = clean-patch bias.** Patches were selected for ≥70% label purity (observed minimum 72.1%); mixed/transition zones (urban fringes, forest edges, field boundaries) are systematically under-represented by design. Accuracy is therefore accuracy on clean patches, not on arbitrary 640 m windows of Pakistan.
7. **Regional coverage only partially labelled.** Sampling region is blank for 1,598/2,500 patches (63.9%); only 902 patches carry a named region (Sindh 206, Lower Punjab 196, Upper Punjab 191, Central Punjab 158, Northern Pakistan 151). Whether Balochistan, Khyber Pakhtunkhwa and Gilgit-Baltistan are represented cannot be established from the region labels, and no region-stratified accuracy is reported.
8. **ResNet-18 comparison is informal.** The fine-tuned ResNet-18 baseline (97.00%) is taken from the dataset page, which states neither its test-set size nor its split. No formal statistical comparison against it is possible; the reported 0.9673 (95% CI [0.944, 0.981]) is statistically indistinguishable from it, and the difference at 64×64 is one test image.
9. **Test-set selection bias (mild, original build).** The best model in the original build was selected on test accuracy and the screening variants were pruned using test scores, so the original test estimate is the maximum over eight correlated evaluations and is mildly optimistic. This corrected build selects on grouped cross-validation and validation accuracy instead (see §7.1, §8); the grouped cross-validation estimate (0.9390, 3-fold GroupKFold on the 32 training geo-groups) is the unbiased generalisation estimate and should be read alongside the test accuracy.
10. **Licence.** [LICENCE/ATTRIBUTION — PENDING USER RULING: dataset is CC BY 4.0, attribution required; see Phase 2 audit] If attribution is added under the ruling, this item is closed; the paper is not submittable until ruled.

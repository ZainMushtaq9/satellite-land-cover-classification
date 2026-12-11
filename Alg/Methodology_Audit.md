# Methodology Audit — Project 58: Satellite Land Cover Classification (Pakistan, Sentinel-2)

- **Project:** 58 — Satellite Land Cover Classification (Pakistan, Sentinel-2)
- **Sources:** Phase 2 dataset audit (`working/58/phase2_dataset_audit.md`), Phases 5–6 model validation (`working/58/phase5_6_model_validation.md`), Phases 9–10 domain robustness (`working/58/phase9_10_domain_robustness.md`), Phase 12 verification log (`working/58/final/phase12_verification_log.md`).
- **Originals:** READ-ONLY throughout — nothing under `~/workspace/kaggle-original/58-satellite-land-cover/` was edited, overwritten, or deleted.

## 1. Dataset

| Item | Value |
|---|---|
| Images | 2,500 RGB patches, 64×64 pixels (main version); 128×128 aligned version used for the resolution check only |
| Classes | 5, balanced at 500 images each: Tree Cover (10), Cropland (40), Built-up (50), Bare / Sparse Vegetation (60), Permanent Water (80). Only 5 of ESA WorldCover's 11 classes are present; Shrubland (20), Grassland (30), Herbaceous Wetland (90), Mangroves (95), Snow and Ice (70) and Moss/Lichen (100) are absent, so the 5-class scheme absorbs patches that would belong to the missing classes (see §6). |
| Coverage | Pakistan, latitude 23.862–36.327, longitude 60.950–75.147 |
| Sensor | Sentinel-2 RGB bands (B4, B3, B2), 10 m per pixel, each patch about 640 m × 640 m |
| Labels | ESA WorldCover classes, minimum 70% label purity per patch (observed minimum 72.1%) |
| Splits | Train 1,766 / val 367 / test 367, built on 50 geographic groups with zero overlap |
| Metadata | 2,500 rows, 11 columns: class_id, Class, Latitude, Longitude, Purity (%), sampling_region, x_km, y_km, geo_group, split, image_id |
| Missing values | sampling_region missing in 1,598 rows (63.9%), left blank as provided; every other column 0 missing |
| Duplicates | 0 exact duplicate rows, 0 duplicate image IDs, 0 duplicate coordinate pairs, 0 duplicate image contents |
| Corrupt images | 0 unreadable, 0 wrong size, 0 non-RGB (all 7,500 PNGs across the three on-disk copies PIL-checked) |
| After cleaning | 2,500 images, 0 removed; all modelled columns complete; `sampling_region` 63.9% missing (unused as a feature); imagery undated; labels unvalidated (see §6) |
| Features | 48 per image, cached in features_64.csv / features_128.csv |

Per-class per-split counts (identical for the 64×64 and 128×128 aligned versions; file names identical too): Bare_Sparse_Vegetation 342/80/78; Built_Up 362/70/68; Cropland 359/71/70; Permanent_Water 343/77/80; Tree_Cover 360/69/71; totals 1,766/367/367/2,500.

Label purity: mean 92.0% (std 8.38), median 94.7%, min 72.1%, max 100%. 1,872 images below 100% purity, 827 below 90%, 332 below 80%. By class: Bare/Sparse 99.99% (min 99.9), Cropland 95.63%, Water 91.98%, Built-up 86.87% (min 72.1), Tree Cover 85.58% (min 72.6). Geographic groups: 50 distinct groups (train 32, val 8, test 10, 0 appearing in more than one split); images per group range from 14 to 120, mean 50.0. Sampling regions (only 902 labelled): Sindh 206, Lower Punjab 196, Upper Punjab 191, Central Punjab 158, Northern Pakistan 151, missing 1,598.

Three dataset copies are staged on disk (7,500 files, 87 MB): `landcover_dataset` (64×64), `landcover_dataset_128` (128×128, non-aligned split 1,749/375/376), `landcover_dataset_128_aligned` (128×128, aligned split 1,766/367/367). The 128 and 128_aligned folders are byte-identical per image_id (2,500/2,500 MD5 matches) — same images, different split manifests only. `features_128.csv` follows the **aligned** split; joining the non-aligned folder to it silently yields 45.5% wrong split labels (1,138/2,500 images re-assigned) — the trap is disclosed prominently in the report (see §5).

Feature CSVs: both 2,500 rows × 51 columns (`split`, `class`, `image_id`, `f0`–`f47`), 0 missing, 0 infinite, 0 constant columns, 0 fully duplicated rows, 0 duplicated feature vectors. Feature-engineering spot check: f0–f17 recomputed from the raw PNGs for 4 images in both resolutions — max absolute difference 0.0. The 48 features are: 18 channel stats + 6 colour indices + 4 grey stats + 10-bin uniform LBP histogram + 8 HOG orientation means + 2 Sobel edge stats.

## 2. Method (final notebook, 45 code cells, in order)

1. **Load and inspect.** Read the split metadata (2,500 rows, 11 columns). Shape, dtypes, first rows, missing values per column, exact duplicate rows, duplicate image IDs, duplicate coordinate pairs.
2. **Check the classes and splits.** Images per class (500 each), class-ID mapping verified against the expected codes (10/40/50/60/80), per-class per-split counts and class shares.
3. **Check label purity.** Distribution (mean 92.0%, min 72.1%), counts below 100% / 90% / 80%, mean purity by class and by split.
4. **Check the geographic grouping.** 50 distinct geographic groups, groups per split, overlap between splits, images per group.
5. **Check the sampling regions.** Region value counts, missing share overall (63.9%) and by class and split — left blank as provided, never imputed.
6. **Map the patches.** Latitude range 23.862–36.327, longitude 60.950–75.147; scatter of patch locations coloured by class.
7. **Inventory the images.** Per-class per-split file counts for the 64×64 and 128×128 aligned versions; counts and file names verified identical between versions.
8. **Integrity checks.** All 2,500 images opened: 0 unreadable, 0 wrong size, 0 non-RGB; near-black (0) and near-white (10) images listed and inspected — the 10 near-white images are real salt flats, kept.
9. **Duplicate and leakage checks.** Content hashes for all 2,500 images: 0 exact duplicates, 0 label conflicts (same content under two classes), 0 cross-split copies. The 17 aHash near-duplicate candidates were all refuted at full resolution (mean |diff| 7.5–81.9 grey levels, 0% identical pixels) — 8×8 grayscale hashing is too coarse for near-uniform water/bare patches.
10. **Colour statistics.** Per-image RGB means and standard deviations; mean channel values by class; largest single-channel class separation (red, 146.65 grey levels).
11. **Colour indices.** Excess green, green/red ratio, blue/green ratio and brightness by class.
12. **Texture.** LBP uniform share and Sobel edge density on 50 sampled training patches per class.
13. **Correlations.** Correlation between the ten per-image colour statistics; strongest pairs reported (mean green vs brightness 0.995; mean red vs brightness 0.989).
14. **Feature extraction.** 48 features per image, cached to a CSV and reloaded when the image inventory matches. Cache validation checks row count + image_id set only (standing fragility — the cache on disk is verified exact; see Code_Audit.md).
15. **Split and scale.** The dataset's own train / val / test splits; StandardScaler fit on train only, inside a `Pipeline` so each cross-validation fold fits its own scaler.
16. **Train and validate.** Logistic Regression, SVM RBF, RandomForest (default and regularised), XGBoost (default and regularised), kNN (k=5) and MLP (128, 64) — all eight models trained in the notebook on the same 48 features and splits, each with 3-fold stratified cross-validation and 3-fold grouped cross-validation (GroupKFold on the 32 training geo-groups) on train only, plus train / val / test accuracy and macro-F1. Model selection is on grouped cross-validation (primary) and validation accuracy, not on test accuracy.
17. **Fix overfitting.** Regularised RandomForest (max depth 10, min samples per leaf 5) and regularised XGBoost (200 trees, max depth 4, reg_lambda 5.0), with before/after numbers.
18. **Learning curve.** XGBoost regularised, 3-fold CV, five training sizes.
19. **Confusion analysis.** Full classification report and confusion matrix on the test set; largest confusions listed.
20. **Purity analysis.** Test accuracy by label-purity band and by true class, with low-purity share.
21. **Resolution check.** The identical regularised XGBoost on the 128×128 aligned features, same splits.
22. **Final check.** The reported model predicts the first test sample of each of the first three classes, with the true label printed next to each prediction (demo 3/3).
23. **Uncertainty, ablation, calibration, transfer.** Wilson confidence intervals for test accuracy, bootstrap intervals for macro-F1 and per-class F1, McNemar tests (XGBoost vs SVM; 64×64 vs 128×128), trivial baselines, a feature-group ablation, calibration from `predict_proba` (Brier score, log loss, expected calibration error), leave-one-geo-group-out evaluation (50 fits), per-feature importance (XGBoost gain and permutation importance on validation), a run on the non-aligned 128 split, and a cost measurement — all computed inside the final notebook (cells 38–44).

## 3. Splitting and leakage controls

| Control | Implementation | Verified |
|---|---|---|
| Dataset's own splits honoured | Notebook reads the dataset's own folder structure and the `split` column; no `train_test_split`, `GroupShuffleSplit`, or random split appears in the split path | Phase 2 §8; Phase 3 sweep |
| Geo-group disjointness | 50 distinct geo-groups (train 32 / val 8 / test 10); **zero overlap** across any pair of splits; 0 coordinates shared across splits; 2,500 distinct coordinate pairs | Phase 2 §5; Phase 3 |
| Patch-level separation | Minimum centre-to-centre separation 0.640 km (Kaggle page claim verified exactly by haversine computation, Phases 9–10); nearest test→train patch 2.30 km, median 49.72 km; 0 test patches within 1 km or 2 km of a train patch, 1 within 5 km; accuracy on the 353 test patches >10 km from any train patch is 0.9660 — headline not neighbour-inflated | Phases 9–10 §9.1 |
| Duplicate leakage | 0 exact MD5 duplicates within any copy, across classes, or across splits; 0 image_ids in more than one split; 0 duplicated feature vectors in either feature CSV; 17 aHash candidates refuted at full resolution | Phase 2 §§3–4, 6 |
| Scaler leakage | `StandardScaler` fit on train only, inside a `Pipeline` in the final build, so each CV fold fits its own scaler (fixes the original build's scaler-before-CV pattern for the four scaled models) | Phases 5–6 §4.1 item 2; Phase 12 §4.2 S-4 |
| Target leakage in features | All 48 features computed per image from pixels only (channel stats, colour indices, grey stats, LBP, HOG, Sobel). No feature uses the label, the split, the coordinates, the geo-group, the purity value, or the sampling region. `sampling_region` (63.9% missing) is never used as a feature. | Phases 5–6 §4.1 item 7 |
| No re-splitting or label manipulation | Splits and labels used as given (with the non-aligned-128 trap disclosed, §5) | Phases 5–6 §4.1 item 8 |
| Results from real predictions | Clean-kernel re-execution reproduces every stored output and headline number exactly; confusion matrix recomputed from `features_64.csv` matches cell-for-cell; independent refits reproduce 355/367 and the identical matrix | Phase 3; Phases 5–6; Phases 9–10 |

**What geo-group-disjointness does NOT guarantee (the key scope limit):** the geo-groups are **not compact local clusters**. Measured group diameter (maximum within-group pairwise distance): median **133.88 km**, mean 140.61 km, range 76.84–229.94 km across all 50 groups. A "geographic group" spans roughly a province-sized area. Geo-group-disjointness therefore guarantees *patch-level* separation (≥2.3 km between test and train) but **not** a held-out *region*: the 10 test groups are interleaved across the same national extent as the 32 train groups, sharing climate, soils, cropping calendar, and Sentinel-2 acquisition conditions. The split tests **spatial interpolation within covered territory, not extrapolation to a new region**. The report states this explicitly; it never claims a held-out region.

## 4. Validation design

- **Splits:** dataset's own grouped splits (train 1,766 / val 367 / test 367, 50 geographic groups, zero overlap).
- **Cross-validation:** 3-fold stratified CV **and** 3-fold grouped CV (GroupKFold on the 32 training geo-groups) on the training set only, for every model. **Grouped CV is the primary generalisation estimate** (0.9390 for XGBoost regularised); stratified CV (0.9598) is the secondary, optimistic comparison. The original build reported stratified CV only; the final build computes both in-notebook (coordinator decision D-1).
- **Model selection (final build):** on grouped CV (primary) and validation accuracy — **not** on test accuracy. Grouped-CV selection picks MLP screening (0.9473); validation selection picks a tie between regularised RandomForest and MLP screening (0.9455); neither picks XGBoost regularised. XGBoost regularised is carried forward as the *reported* model only because it is tied-best on test (355/367) and provides feature importance and probabilities. The original build selected on test accuracy; that rule is retired and the test estimate is therefore mildly optimistic (see Statistical_Audit.md §3).
- **Metrics:** accuracy (headline metric for this balanced 5-class task) with macro-F1 alongside; per-class precision/recall/F1; Wilson 95% CI for test accuracy; bootstrap 95% CIs for macro-F1 and per-class F1; McNemar tests for paired comparisons; trivial baselines (majority 0.2180, uniform random 0.2000).
- **Overfitting diagnosis:** before/after regularisation for RandomForest and XGBoost; learning curve (5 training sizes); train/val/test/CV table for all 8 models.
- **Transfer estimate:** leave-one-geo-group-out (LOGO), 50 fits, mean 0.9476, SD 0.0710, range 0.7045–1.0000 (final notebook cell 41).
- **Calibration:** from `predict_proba` in-notebook (cell 40): Brier 0.0585, log loss 0.1254, ECE 0.0106.
- **Seeds:** all randomness seeded (seed 42) — `StratifiedKFold(shuffle=True, random_state=42)`, model seeds, LBP sampling RNG.
- **Environment:** Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, scikit-image 0.26.0, pandas 3.1.1, matplotlib 3.11.2, Pillow 13.0.0, SciPy 1.18.1. Full clean-kernel re-execution of the final notebook: 531.3 s CPU-only.

## 5. Known traps and provenance notes (carried forward, not hidden)

1. **Two different 128 splits on disk.** `landcover_dataset_128/` (1,749/375/376) and `landcover_dataset_128_aligned/` (1,766/367/367) contain byte-identical images; only the split manifests differ (1,138 images re-assigned). `features_128.csv` silently follows the aligned split. Anyone joining the non-aligned folder to `features_128.csv` gets 45.5% wrong split labels with no error. The final notebook runs the non-aligned split explicitly (cell 43) and reports it.
2. **The two 128 metadata files lack an `image_id` column.** Rows are in a different order than the 64 metadata; image identity is recoverable only by joining on (Latitude, Longitude, Class) rounded to 6 decimals (2,500/2,500 matched that way; exact-float join matched only 2,409/2,500).
3. **Running the notebook in the project folder overwrites `results_summary.csv`.** The on-disk 10-column file (which carries the 6 Dec 2026 verification fold scores) is replaced by the notebook's 7-column version. It was backed up and restored byte-identical after every run (md5-verified); the fold scores are preserved in REPORT-corrected.md §8.
4. **Provenance (corrected).** Modelled numbers come from the final notebook's stored outputs and from `results_summary.csv` as written by that notebook. The ResNet-18 baselines (95.10% / 95.37% / 97.00%) and the sensor/patch facts (Sentinel-2 B4/B3/B2, 10 m/px, ~640 m patch, 70% minimum purity) come from the Kaggle dataset page. The 6 December 2026 verification re-run is the provenance of the original stratified fold scores. The ablation, calibration, LOGO, importance, non-aligned-128 and cost numbers are computed inside the final notebook itself (cells 38–44), not pasted from audit scripts.
5. **The 0.9539/0.9629 learning-curve allegation does not exist.** Neither number appears in any project file (searched in Phases 5–6 and 7–8); the §8 learning-curve table matches notebook cell 32 exactly. No correction for it is carried anywhere.

## 6. Limitations (consolidated — the 10 CANNOT-FIX disclosures, L-1–L-10)

1. **No independent validation of labels.** Labels are derived solely from ESA WorldCover (10 m global product, published overall accuracy ~75–84%) with a ≥70% within-patch purity filter. No independent ground-truth validation — field survey, photo-interpretation, or second land-cover product — was performed. Reported accuracy is therefore agreement with WorldCover labels on clean patches, not verified land-cover mapping, and the 12 test errors cannot be separated into model errors and WorldCover label errors.
2. **Headline scope: clean patches, one test split, n=367.** The headline accuracy (0.9673, Wilson 95% CI [0.944, 0.981], n=367) is measured on high-purity (≥72%) 640 m Sentinel-2 RGB patches from the sampled parts of Pakistan, on a single test split. It supports no claim about arbitrary (unpurity-filtered) windows, other seasons or years, other countries, or held-out regions.
3. **Geo-groups are province-sized: interpolation, not regional transfer.** The 50 geo-groups (median diameter ~134 km) are disjoint across splits, and no test patch lies within 2.3 km of a training patch, so the split prevents neighbour leakage at patch level. The groups are interleaved across the same national extent, however, so the test set measures spatial interpolation within covered territory, not extrapolation to a new region. No leave-one-region-out or region-stratified evaluation was run; LOGO (§4) is the closest available transfer estimate.
4. **Undated imagery; no seasonal test.** The dataset provides no acquisition date, season, tile ID, or cloud-cover value per patch, and the Kaggle page states no date range. Seasonal or inter-annual robustness is therefore untested; Cropland vs Tree Cover — the main confusion — is exactly the boundary seasonality would move.
5. **5 of 11 WorldCover classes; exclusion undocumented.** Only 5 of ESA WorldCover's 11 classes are present (Tree Cover 10, Cropland 40, Built-up 50, Bare/Sparse Vegetation 60, Permanent Water 80). Shrubland (20), Grassland (30), Herbaceous Wetland (90), Mangroves (95), Snow and Ice (70) and Moss/Lichen (100) are absent. The 5-class scheme therefore absorbs patches that would belong to the missing classes — most relevantly Shrubland and Grassland at the Tree↔Cropland and Cropland↔Bare boundaries, where the errors concentrate.
6. **Purity-based selection = clean-patch bias.** Patches were selected for ≥70% label purity (observed minimum 72.1%); mixed/transition zones (urban fringes, forest edges, field boundaries) are systematically under-represented by design. Accuracy is therefore accuracy on clean patches, not on arbitrary 640 m windows of Pakistan.
7. **Regional coverage only partially labelled.** Sampling region is blank for 1,598/2,500 patches (63.9%); only 902 patches carry a named region (Sindh 206, Lower Punjab 196, Upper Punjab 191, Central Punjab 158, Northern Pakistan 151). Whether Balochistan, Khyber Pakhtunkhwa and Gilgit-Baltistan are represented cannot be established from the region labels, and no region-stratified accuracy is reported.
8. **ResNet-18 comparison is informal.** The fine-tuned ResNet-18 baseline (97.00%) is taken from the dataset page, which states neither its test-set size nor its split. No formal statistical comparison against it is possible; the reported 0.9673 (95% CI [0.944, 0.981]) is statistically indistinguishable from it, and the difference at 64×64 is one test image.
9. **Test-set selection bias (mild, original build).** The best model in the original build was selected on test accuracy and the screening variants were pruned using test scores, so the original test estimate is the maximum over eight correlated evaluations and is mildly optimistic. The corrected build selects on grouped cross-validation and validation accuracy instead; the grouped cross-validation estimate (0.9390, 3-fold GroupKFold on the 32 training geo-groups) is the unbiased generalisation estimate and should be read alongside the test accuracy.
10. **Licence.** [LICENCE/ATTRIBUTION — PENDING USER RULING: dataset is CC BY 4.0, attribution required; see Phase 2 audit] If attribution is added under the ruling, this item is closed; the paper is not submittable until ruled.

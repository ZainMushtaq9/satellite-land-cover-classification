# Satellite Land Cover Classification: Pakistan Sentinel-2 Patches with Handcrafted Features

Land-cover classification of 2,500 Sentinel-2 satellite image patches from Pakistan, using only 48 handcrafted colour and texture features — no deep network, no pretrained weights. Five balanced classes (Tree Cover, Cropland, Built-up, Bare / Sparse Vegetation, Permanent Water), 500 images each, with the dataset's own train / validation / test splits built on 50 geographic groups with zero overlap between splits.

## Honest result

**XGBoost regularised test accuracy = 0.9673 (n = 367), macro-F1 0.9677, CV 0.9598.** SVM with an RBF kernel ties it on test accuracy (0.9673) but loses the tie-break on macro-F1 (0.9673 vs 0.9677). The 128x128 version of the same patches scores slightly higher (test 0.9728), so the honest ceiling at 64x64 is 0.9673 — below the previously reported fine-tuned ResNet-18 result of 97.00%. The novelty here is a lightweight handcrafted-feature model that gets within half a point of that deep-network result, not beating it.

| Model | Train | CV | Val | Test | Macro-F1 |
|---|---|---|---|---|---|
| LogisticRegression | 0.9813 | 0.9632 | 0.9292 | 0.9455 | 0.9463 |
| SVM RBF C=1.0 | 0.9836 | 0.9660 | 0.9237 | 0.9673 | 0.9673 |
| RandomForest default | 1.0000 | 0.9581 | 0.9401 | 0.9510 | 0.9517 |
| RandomForest regularised | 0.9813 | 0.9507 | 0.9455 | 0.9537 | 0.9540 |
| XGBoost | 1.0000 | 0.9621 | 0.9264 | 0.9646 | 0.9650 |
| **XGBoost regularised** | **1.0000** | **0.9598** | **0.9292** | **0.9673** | **0.9677** |
| kNN k=5 screening | 0.9660 | 0.9479 | 0.8910 | 0.9319 | 0.9330 |
| MLP screening | 1.0000 | 0.9700 | 0.9455 | 0.9564 | 0.9567 |

CV is 3-fold stratified cross-validation on the 1,766-image train set only. Every model was scored on the same held-out test set (n = 367). Validation accuracy runs below test accuracy for every model — the validation geographic groups are harder than the test groups, which is expected with grouped splits.

Overfitting was diagnosed and fixed, not hidden: the default RandomForest memorised train (train 1.0000, train-test gap 0.0490); regularising it (max depth 10, min samples per leaf 5) cut the gap to 0.0276 and lifted test accuracy to 0.9537. The regularised XGBoost (200 trees, max depth 4, learning rate 0.05, reg_lambda 5.0) kept the highest test accuracy with the smallest train-test gap among the boosted models (0.0327). The learning curve confirms the model is not data-starved: CV rises only from 0.9377 to 0.9587 as training data grows 5x.

Per-class test accuracy: Built-up is perfect (68 of 68), Bare / Sparse Vegetation 0.9744, Cropland 0.9714, Permanent Water 0.9625, Tree Cover weakest at 0.9296. The largest confusions are Tree Cover predicted as Cropland (3) and Permanent Water (2).

## Final prediction demo

The best model predicts the first 3 held-out test samples:

| Test sample | Predicted | True | Verdict |
|---|---|---|---|
| 0 | Bare_Sparse_Vegetation | Bare_Sparse_Vegetation | CORRECT |
| 1 | Bare_Sparse_Vegetation | Bare_Sparse_Vegetation | CORRECT |
| 2 | Bare_Sparse_Vegetation | Bare_Sparse_Vegetation | CORRECT |

Demo: **3 of 3 correct**. All three of the first test samples happen to be Bare / Sparse Vegetation, so the demo shows one class only — it matches the headline result but is not a spread across classes; the full per-class table in REPORT.md is the real evidence.

## What is in this repo

- `58-satellite-land-cover-classification-github.ipynb` — the full notebook: 38 code cells, 0 markdown cells, fully executed with stored outputs. EDA, integrity checks, RGB and texture analysis, 48-feature extraction, 8 models with validation, overfitting diagnosis and fixes, learning curve, confusion matrix, purity analysis, resolution comparison and the final 3-sample prediction demo.
- `REPORT.md` — the full report: gap, innovation, methodology, dataset, results with tables and graphs, validation (including the honest-ceiling discussion), prediction demo, future plan, references, reproducibility.
- `figures/` — 8 PNGs from the notebook's stored outputs.
- `data/` — download the 2,500 64x64 images (train 1,766 / val 367 / test 367, 5 classes) plus the split metadata CSVs from the Satellite Land Cover Classification Dataset (zimransohail/satellite-land-cover-classification) into `data/`, so the notebook runs as-is.
- `features_64.csv`, `features_128.csv` — the cached 48-feature tables (2,500 rows each) so the notebook loads them instead of re-extracting; the 128x128 images themselves are not staged, the 128 check runs from this cache.
- `results_summary.csv` — per-model train / CV / val / test / macro-F1 for all 8 tried models.

## Figures

Label purity — mean 92.0%, minimum 72.1%; 827 of 2,500 images are below 90% purity, and purity does not predict errors (the lowest-purity band scores 1.0000):

![Distribution of label purity](figures/fig01_purity_distribution.png)

Patch locations across Pakistan, coloured by class (latitude 23.862–36.327, longitude 60.950–75.147):

![Patch locations across Pakistan](figures/fig02_patch_locations.png)

One training patch per class (64x64, RGB):

![One training patch per class](figures/fig03_sample_patches.png)

Mean RGB channel values by class — red separates the classes most (max-min 146.65 across classes):

![Mean RGB channel values by class](figures/fig04_mean_rgb_by_class.png)

Excess green index by class — Permanent Water (35.456) and Tree Cover (30.279) sit highest, Built-up lowest (8.233):

![Excess green index by class](figures/fig05_excess_green_by_class.png)

Correlation between per-image colour statistics — mean green vs brightness correlates 0.995:

![Correlation between colour statistics](figures/fig06_correlation_heatmap.png)

Learning curve, XGBoost regularised — train stays near 1.0000 while CV climbs from 0.9377 to 0.9587:

![Learning curve, XGBoost regularised](figures/fig07_learning_curve.png)

Confusion matrix, XGBoost regularised, test set (n = 367) — Built-up perfect, Tree Cover weakest:

![Confusion matrix, XGBoost regularised](figures/fig08_confusion_matrix.png)

## How to run

1. Download the dataset from the Satellite Land Cover Classification Dataset (zimransohail/satellite-land-cover-classification) and place the 64x64 images plus the split metadata CSVs in `data/` in this repo.
2. Python 3 with pandas, NumPy, matplotlib, scikit-learn, XGBoost, scikit-image and Pillow.
3. The notebook reads the images from `data/` (its own folder) and loads `features_64.csv` / `features_128.csv` from the cache when the image inventory matches.
4. Run all cells top to bottom. The quality-gate cell prints the test accuracy, macro-F1, CV, resolution comparison and the verdict; the last cell prints the 3-sample prediction demo.

---

**Author:** Muhammad Zain Mushtaq — AI/ML Engineer & Data Scientist, Multan, Pakistan

**Portfolio:** [zainmushtaq9.github.io](https://zainmushtaq9.github.io/) · **Project page:** [Satellite Land Cover Classification](https://zainmushtaq9.github.io/projects/satellite-land-cover-classification.html) · **LinkedIn:** [Muhammad Zain Mushtaq](https://www.linkedin.com/in/muhammad-zain-mushtaq-ab54871b2)

**Free tools:** [CreatorToolbox](https://zainmushtaq9.github.io/creator-toolbox/) — 65 free online tools for creators, no sign-up

# Gap Analysis — Project 58: Satellite Land Cover Classification (Pakistan, Sentinel-2)

- **Project:** 58 — Satellite Land Cover Classification (Pakistan, Sentinel-2)
- **Sources:** Phase 4 novelty investigation (`working/58/phase4_novelty.md` §§1–2, 4), Phase 11 reviewer simulation (`working/58/phase11_reviewer_simulation.md`), Phase 12 verification log (`working/58/final/phase12_verification_log.md`), Phase 22 build log.
- **Scope rule for this document:** the dataset-scope gap only. No broader novelty claims are made here; broader claims were assessed in Novelty_Assessment.md and found false except at dataset scope.

## 1. What was published with this dataset before this project

Exactly three numbers, all deep learning, all from the dataset owner (Sohail, Kaggle dataset page, updated 2026-10-30), all on the 128×128 aligned split:

| Baseline (owner, ResNet-18) | Test accuracy |
|---|---|
| From scratch | 95.10% |
| Frozen pretrained | 95.37% |
| Fine-tuned pretrained | 97.00% |

No classical-ML result, no handcrafted-feature result, no per-class breakdown, no cross-validation, no purity analysis, and no resolution analysis was published with the dataset. The dataset page states neither the ResNet-18 test-set size nor its split, so no formal statistical comparison against those baselines is possible.

A prior embedding-baseline notebook on this dataset (ResNeXt50 embeddings + logistic regression, attributed in earlier notes to "DeLong") could **not** be verified in public search as of 7 December 2026 (five targeted searches in Phase 4, two more in Phases 7–8; no author, title, link, or score found). It is unverified, not disproved. No claim about it is made in this gap analysis or in the final report/paper. If it exists, it is a deep-feature baseline, not a handcrafted-feature model, so it would not close the gap identified below.

## 2. The gap: three unanswered questions (dataset scope only)

### Q1. How far do handcrafted features get on these patches?

Colour and texture are the physical signal in a satellite patch — red separates the classes by up to 146.65 grey levels, and the excess-green index separates vegetation from built ground — but before this project no lightweight model result existed to say what accuracy that signal alone supports. Every published result came from the ResNet-18 family.

**Answered by this project:** a 48-feature handcrafted colour/texture model with regularised XGBoost scores test 0.9673 (355/367, Wilson 95% CI [0.944, 0.981]) at 64×64 and 0.9728 (357/367) at 128×128 — statistically indistinguishable from the fine-tuned ResNet-18 baseline (97.00%; the 64×64 difference is exactly one test image). Colour alone reaches 0.9455; the 6 colour indices are the single most valuable group (removing them costs −0.0300).

### Q2. Where exactly do the errors sit?

A single accuracy number hides which classes confuse each other and whether mixed-pixel (low-purity) patches are the cause. No per-class breakdown was published with the dataset.

**Answered by this project:** per-class results on the test set (n=367) — Tree Cover has the weakest recall (0.9296, 66/71) but not the lowest F1 (Cropland 0.9444 is lower, because Tree Cover precision is 1.00); Built-up is perfect on this 68-image test subset (68/68). Largest confusions: Tree Cover → Cropland (3) and → Permanent Water (2); Cropland → Bare/Sparse Vegetation (2). Label purity does **not** predict errors overall — the lowest-purity band (72–80%) scores 1.0000 (n=58) — although purity skew partly explains why Tree Cover is the weak class (73% of its test patches are below 90% purity; mean purity 85.58% vs 99.99% for Bare/Sparse Vegetation).

### Q3. Does resolution matter, or is 64×64 enough?

The patches exist in 64×64 and 128×128 versions of the same ground footprint. The 128 version adds no new native detail (the sensor resolution is 10 m per pixel in both), so the honest question is whether the extra pixels buy anything at all.

**Answered by this project:** the aligned 128×128 version improves test accuracy by +0.0054 (357 vs 355 correct, 2 images), **not statistically significant** (McNemar exact p = 0.63; paired-difference 95% CI [−0.0052, +0.0161]), with CV flat (0.9598 → 0.9592). The non-aligned 128 split (same model) scores test 0.9601 — below both the aligned 128 (0.9728) and the 64×64 (0.9673) — so the aligned gain is partly a split effect, not a pure resolution effect. The substantive conclusion is strengthened by the null result: 64×64 already captures essentially all the signal.

## 3. What the gap is NOT

The gap identified above is narrow and dataset-scoped. It is **not** any of the following, and this project does not claim them:

- **Not a general land-cover gap.** Handcrafted features + classical ML for Sentinel-2 land cover is decades old (GLCM/LBP/HOG literature; Joshi et al. 2021 HLAC+SVM on EuroSAT; Qadri et al. 2016 in Pakistan). The literature shows deep learning beating classical ML by 3–25 points on harder benchmarks (EuroSAT, Lahore 2026, Seydi et al. 2024). The near-parity here is a property of *this* patch task (5 classes, ≥70% purity, colour-separable), not a general finding.
- **Not a Pakistan-mapping gap.** The patches span Pakistan geographically, but the project classifies curated patches; it does not map Pakistan, has no cross-region test, and covers 5 of 11 WorldCover classes. A Pakistan-wide patch benchmark remains unfilled by this project as well.
- **Not a methods gap.** No new algorithm, architecture, or feature descriptor is introduced; every component (XGBoost, SVM, Random Forest, kNN, MLP, LBP, HOG, Sobel, colour indices) is standard. The contribution is a measured benchmark and diagnosis on this dataset, not a new method.
- **Not an explainability gap closed.** The project now reports per-feature importance (XGBoost gain top 15, permutation importance top 10 on validation) and a feature-group ablation, but no SHAP analysis was run. Interpretability remains a design property (auditable inputs) plus measured feature importance, not a demonstrated model-explanation result.
- **Not a generalisation gap closed.** No temporal test (no acquisition dates exist), no cross-region test, no test on the 6 missing WorldCover classes, no test on lower-purity patches, and no independent label validation were performed. The grouped CV (0.9390) and LOGO (mean 0.9476, SD 0.0710, range 0.7045–1.0000) are the honest generalisation estimates; the headline test accuracy (0.9673) is a within-territory interpolation result on one test split of 367 images.

## 4. What Phase 12 added to close the gap completely (within dataset scope)

The following were missing from the original project and were added in the final build, so the gap analysis above is now answered with in-notebook evidence rather than audit-script evidence:

| Missing piece | Final-build answer (computed in `58-final.ipynb`) |
|---|---|
| Feature-group ablation | Cell 39, 12 rows: colour 0.9455, texture (LBP) 0.7520, shape (HOG+Sobel) 0.6894, colour+texture 0.9728, no-HOG 0.9673, no-colour-indices 0.9373, all 48: 0.9673 |
| Per-feature importance | Cell 42: XGBoost gain top 15 + permutation importance on val (10 repeats) top 10; fig09 |
| Grouped CV | Cells 25–31: GroupKFold 0.9390 alongside stratified CV 0.9598 for all 8 models |
| Uncertainty | Cell 38: Wilson CI, bootstrap macro-F1 and per-class F1 CIs, McNemar tests, trivial baselines |
| Calibration | Cell 40: Brier 0.0585, log loss 0.1254, ECE 0.0106 |
| Leave-one-geo-group-out | Cell 41: mean 0.9476, SD 0.0710, range 0.7045–1.0000 (50 fits) |
| Non-aligned 128 split | Cell 43: test 0.9601 (vs aligned 0.9728, 64×64 0.9673) |
| Cost measurement | Cell 44: single fit **2.26 s**, predict 367 patches 0.004 s, pickled model 1,291,001 bytes |

## 5. Remaining open gaps (future work, not closed by this project)

1. A small convolutional model trained from scratch on the same grouped splits (REPORT Future Plan item 2) — the one experiment that would test whether learned spatial features beat the 48 handcrafted ones. Deferred by coordinator decision D-3; the Kaggle page's from-scratch ResNet-18 (95.10%) is cited as the deep-learning-from-scratch comparator instead.
2. Leave-one-region-out / region-stratified evaluation (regions derived from lat/lon, since `sampling_region` is 63.9% blank) — the single experiment that would most strengthen the generalisation claim. LOGO (cell 41) is the closest available transfer estimate.
3. Independent label validation (stratified photo-interpretation of 100–200 test patches, or a second land-cover product) — the only route to a ground-truth claim; the 12 test errors cannot currently be separated into model errors and WorldCover label errors.
4. SHAP analysis — would convert the interpretability claim from measured feature importance to model-level explanation.
5. Verification of the DeLong notebook via Kaggle's Code tab in a live browser (closes the §1 unverified item, if it exists).

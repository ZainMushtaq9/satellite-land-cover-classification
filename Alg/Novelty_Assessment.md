# Novelty Assessment — Project 58: Satellite Land Cover Classification (Pakistan, Sentinel-2)

- **Project:** 58 — Satellite Land Cover Classification (Pakistan, Sentinel-2)
- **Source:** Phase 4 novelty investigation (`working/58/phase4_novelty.md` §3–§4), updated with Phase 12 final-build outcomes (see §4 below).
- **Ratings:** **Strong** = defensible as a real contribution; **Moderate** = real but narrow/incremental; **Weak** = not demonstrated or not new; **None** = no novelty.

## 1. Summary table — novelty verdicts A–J

| Dimension | Verdict | One-line reason |
|---|---|---|
| A. Algorithmic | Weak | Off-the-shelf XGBoost/SVM/RF; no new algorithm |
| B. Architectural | None | No architecture proposed; standard pipeline |
| C. Methodological | Moderate | First leakage-checked, fully diagnosed evaluation *of this dataset* (overfitting before/after, purity bands, resolution null-finding) |
| D. Feature engineering | Moderate (narrow) | First *measured* 48-feature recipe on this dataset; ingredients all standard; ablation now run in-notebook (Phase 12) |
| E. Dataset-specific | **Strong (narrow)** | First classical-ML / handcrafted-feature result on this dataset — the project's best claim, at dataset scope only |
| F. Domain | Weak | Geographic coverage belongs to the dataset; no mapping, no cross-region test, 5/11 classes |
| G. Explainability | Weak → partial (see §4) | "Interpretable features" was a design property, not a demonstrated result (no SHAP/importance at Phase 4); gain + permutation importance now measured in-notebook, but no SHAP |
| H. Validation methodology | Moderate | Geo-group-disjoint held-out test is genuinely better than the owner baselines; grouped CV now computed in-notebook (Phase 12) |
| I. Generalisation/robustness | Weak | Untested: no temporal, cross-region, cross-sensor, or low-purity test |
| J. Practical/applied | Moderate | Real CPU-only, no-GPU, no-pretraining advantage — now quantified in-notebook (Phase 12: single fit 2.26 s, model 1,291,001 bytes) |

## 2. Verdicts in detail

### A. Algorithmic innovation — WEAK

XGBoost, SVM RBF, Random Forest, kNN, MLP are all off-the-shelf (scikit-learn/XGBoost) with standard hyperparameters; regularisation (max depth 4, reg_lambda 5.0) is textbook. The literature is full of XGBoost/SVM/RF land-cover classifiers (Amin 2024; Seydi 2024; Lahore 2026). No new algorithm, loss, optimiser, or ensemble scheme. No comparison against a tuned classical baseline beyond the models tried (no LightGBM, CatBoost, ExtraTrees, stacking). What is proposed is regularised XGBoost as the best of six standard models on this dataset — and even that designation is a tie: XGBoost regularised and SVM RBF both score 355/367 (McNemar p = 1.0). **Verdict: no algorithmic novelty. Do not claim any.**

### B. Architectural innovation — NONE

No architecture is proposed — there is no network, no pipeline architecture beyond extract-features → scale → classify, the standard classical-ML pipeline. The "pipeline" (feature cache, grouped splits, scaler fit on train only) is good practice, not architecture. **Verdict: none. Do not claim any.**

### C. Methodological innovation — MODERATE

Grouped/spatial splits are recommended practice (Roberts et al. 2017; Meyer et al. 2019; Lahore 2026's 500 m buffered hold-out). Purity-band analysis, resolution comparisons, and learning curves are standard diagnostics. What is missing in the literature *on this dataset* is any leakage-aware protocol at all — the owner's baselines report a single test number with no split hygiene discussion, no CV, no per-class table. This project honours the dataset's own geo-grouped splits + scaler-fit-on-train-only (inside a Pipeline in the final build, so each CV fold fits its own scaler) + 3-fold CV on train only under both stratified and grouped splits + before/after overfitting diagnosis (RF gap 0.0490 → 0.0276; XGBoost 0.0354 → 0.0327) + purity-band and resolution checks as *reported findings* (including the finding that purity does not predict errors and that 128×128 buys only +0.0054 with CV flat). **Verdict: moderate** — a methodological contribution of rigour and diagnosis, not of new method.

### D. Feature-engineering innovation — MODERATE (narrow)

Every component is standard: per-channel statistics, colour indices (incl. excess green), uniform LBP, HOG, Sobel edges (Bayram et al.; Joshi et al. HLAC; Qadri et al.). No new descriptor is introduced. What is missing is any published handcrafted-feature set for *Sentinel-2 RGB patches of Pakistan* in this 5-class WorldCover legend, and any published measurement of how far colour+texture alone gets on these patches. The specific 48-feature recipe (18 channel stats + 6 colour indices + 4 grey stats + 10-bin uniform LBP + 8 HOG means + 2 Sobel stats) is proposed with measured class separations (red separates classes by up to 146.65 grey levels; excess green separates vegetation from built ground) and a cached, exactly reproducible feature table. At Phase 4 the missing experiment was a feature ablation; **Phase 12 ran it in-notebook** (cell 39, 12 rows): colour alone 0.9455, texture alone 0.7520, shape alone 0.6894, colour+texture 0.9728 (higher than all 48), no-HOG 0.9673 (HOG adds nothing), no-colour-indices 0.9373 (−0.0300, the largest single-group cost). **Verdict: moderate, narrowly scoped** — "first measured handcrafted-feature recipe on this dataset", not "new features".

### E. Dataset-specific innovation — STRONG (narrowly scoped)

The dataset (October 2026) had three ResNet-18 baselines only. Missing: any non-deep result; any per-class, CV, purity, or resolution analysis; any classical-ML benchmark. This project is the first classical-ML benchmark on this dataset, on the dataset's own canonical splits, with full diagnostics. The scope is narrow (one 2,500-image Kaggle dataset, published 30 October 2026, ~5 weeks old at audit time), but within that scope the claim is verifiable and true — subject to the DeLong caveat (an unverified embedding+LogReg notebook would still not be a handcrafted-feature model, so it would not overturn this). **Verdict: strong — but only at dataset scope.** This is the project's single strongest novelty dimension, and it must be phrased at that scope ("first handcrafted-feature / classical-ML result on the zimransohail Pakistan Sentinel-2 patch dataset"), never as a general claim about land-cover classification.

### F. Domain contribution — WEAK

Three Pakistan-specific Sentinel-2 land-cover studies exist (Lahore 2026; Gujranwala 2022; Gilgit-Baltistan 2024), plus global WorldCover products covering Pakistan. The patches *span* Pakistan geographically, but the project does not map Pakistan, does not test cross-region transfer (cf. Sensors 2022, where transfer cost 3–6 points), has no regional breakdown (63.9% of `sampling_region` values are blank), and covers only 5 of 11 WorldCover classes (no shrubland, grassland, wetland, snow/ice). The domain contribution is therefore "a benchmark on Pakistani patches", not "a Pakistan land-cover solution". **Verdict: weak.** The geographic coverage is a property of the *dataset*, not a contribution of the *project*.

### G. Explainability — WEAK (potential only at Phase 4; partially demonstrated in the final build)

SHAP + Grad-CAM comparison exists in the Lahore 2026 paper; SHAP on XGBoost is routine in remote sensing. At Phase 4 the project ran no SHAP values, no permutation importance, and no per-class feature analysis (Future Plan 6, explicitly not done), so "interpretable features" was a design property, not a demonstrated result. **Phase 12 update:** the final notebook now computes XGBoost gain importance (top 15 of 48, fig09) and permutation importance on validation (10 repeats, top 10) in cell 42, and the ablation (cell 39) shows which groups matter. That converts the claim from "potential only" to "measured at feature level" — but no SHAP analysis was run, and no per-class top-feature analysis beyond the group level was performed. **Verdict: weak-to-partial.** Phrase as "auditable handcrafted features with measured gain/permutation importance; model-level explanation (SHAP) not performed", never as a demonstrated explainable-model result.

### H. Validation methodology — MODERATE

The grouped-split literature (Roberts et al. 2017; Meyer et al. 2019; Wadoux et al. 2021) and the Lahore 2026 paper's 500 m buffered hold-out are the precedents. No leakage-checked evaluation of this dataset existed before. This project uses the dataset's own 50-group geo-disjoint splits (verified: zero overlap), scaler fit on train only, 3-fold stratified CV on train only, learning curve, and purity-band error analysis. At Phase 4 the weakness was that internal CV was random stratified *within* the training set, not GroupKFold. **Phase 12 update:** the final notebook computes grouped CV (GroupKFold on the 32 training geo-groups) for all eight models (cells 25–31) and reports it as the primary generalisation estimate (0.9390 for XGBoost regularised, folds [0.9510, 0.8945, 0.9715]), with stratified CV (0.9598) as the secondary comparison, and the scaler sits inside a Pipeline. **Verdict: moderate** — genuinely better validation than anything else published on this dataset; the held-out test remains group-disjoint, so the headline 0.9673 is clean.

### I. Generalisation / robustness — WEAK

Transfer tests in the literature (Sensors 2022: −3 to −6 points across Pakistani cities; Lahore 2026: spatial hold-out) show geography matters. This project has no out-of-distribution test: no temporal test (no acquisition dates exist in the metadata), no cross-region test, no sensor test, no test on the 6 missing WorldCover classes, no test on lower-purity patches (test purity min 72.1% by construction), no noise/robustness test. The learning curve flattens early (CV 0.9377 → 0.9587 as train grows 5×), which shows the model is not data-starved *within distribution*. Phase 12 added LOGO (cell 41: mean 0.9476, SD 0.0710, range 0.7045–1.0000 across the 50 geo-groups) — the closest available transfer estimate — but that measures held-out *groups* interleaved across the same national extent, not held-out regions. **Verdict: weak.** Generalisation is untested beyond LOGO, and the honest reading of the accuracy is "within-distribution, on high-purity patches, against WorldCover labels".

### J. Practical / applied contribution — MODERATE

The dataset owner's Streamlit demo and GitHub repo exist; many land-cover demos exist. This project offers a CPU-only, no-GPU, no-pretraining classifier: 48 features, a ~200-tree XGBoost, a cached feature table, and a 3/3 demo. Against a fine-tuned ResNet-18 it needs no GPU, no ImageNet weights, no deep-learning framework at inference, and its inputs are auditable numbers — a real deployment advantage for low-resource settings. At Phase 4 the advantage was real but unquantified. **Phase 12 update:** the cost is now measured in-notebook (cell 44): a single fit takes **2.26 s**; predicting 367 test patches takes 0.004 s (0.01 ms per patch); the pickled fitted model is 1,291,001 bytes (1,260.7 KB); the full final notebook re-executes clean from a clean kernel in 531.3 s (~8.9 min) CPU-only, including the 50-fit LOGO evaluation. No ResNet-18 size was asserted (not re-measured). **Verdict: moderate** — a genuine practical advantage, now quantified. It is also the most *honest* framing for the project: "as accurate as the deep baseline, at a fraction of the cost" rather than "more accurate".

## 3. Strongest scientifically defensible contribution (one sentence, Phase 4 §4.4 — used as the paper's framing)

> **On the 2,500-image Pakistan Sentinel-2 patch dataset (zimransohail), a 48-feature handcrafted colour/texture model with regularised XGBoost matches the published fine-tuned ResNet-18 baseline within one test image (96.73% vs 97.00% at 64×64; 97.28% at 128×128) using no GPU, no pretraining, and a leakage-checked geo-grouped evaluation — the first classical-ML benchmark on this dataset, with the per-class, purity-band, and resolution diagnostics the deep baselines never reported.**

## 4. What the project must NOT claim

- ❌ "100% worldwide novelty" / "first ever" (without the dataset qualifier).
- ❌ "Beats deep learning" (it does not; 355 vs 356 at 64×64, and the 128×128 lead is one image; both differences are statistically indistinguishable — Wilson CIs overlap almost completely).
- ❌ "Novel features / novel algorithm / novel architecture" (all components are standard; §§2A, 2B, 2D).
- ❌ "Interpretable / explainable model" as a result (no SHAP analysis was run; §2G).
- ❌ "Generalisable / robust across Pakistan" (no cross-region or temporal test; §2I).
- ❌ The DeLong notebook's existence, method, or scores (unverified; see Literature_Review.md §3).
- ❌ Accuracy "against ground truth" (labels are WorldCover, ~75–84% accurate globally; see Literature_Review.md §2.3).
- ❌ "Best model" as a proven win over SVM (both 355/367; McNemar p = 1.0; see Statistical_Audit.md). XGBoost regularised is the *reported* model for practical reasons (feature importance, probability output), not the proven better model.

## 5. What would strengthen the claim (future work, not done in this project)

1. A small-CNN experiment on the same grouped splits (REPORT Future Plan item 2; deferred by coordinator decision D-3).
2. SHAP analysis + per-class top features (converts §2G from partial to demonstrated).
3. Leave-one-region-out test using lat/lon-derived regions (the single experiment that would most strengthen §§2F/2I).
4. Independent label validation on a stratified sample of test patches (the only route to a ground-truth claim).
5. Verification of the DeLong notebook via Kaggle's Code tab in a live browser.
6. Attribution ruling (D-4) — unrelated to novelty, but a publication blocker (see Verification_Checklist.md).

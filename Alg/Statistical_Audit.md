# Statistical Audit — Project 58: Satellite Land Cover Classification (Pakistan, Sentinel-2)

- **Project:** 58 — Satellite Land Cover Classification (Pakistan, Sentinel-2)
- **Sources:** Phases 5–6 model validation (`working/58/phase5_6_model_validation.md` + `phase5_6_compute.py` + `phase5_6_ablation.csv`), Phases 9–10 domain robustness (`working/58/phase9_10_domain_robustness.md` + `phase9_10_compute.py` + `phase9_10_results.txt`), Phase 12 verification log (`working/58/final/phase12_verification_log.md`).
- **Key point:** every headline number below was recomputed from real predictions (clean-kernel re-execution in Phase 3, independent refits in Phases 5–6 and 9–10, and in-notebook computation in the final notebook, cells 38–44). No number in this document is pasted from an audit script into the report without a notebook computation behind it in the final build — except the two labelled provenance items in §8.

## 1. Headline result with uncertainty

| Model | Correct / n | Accuracy | Wilson 95% CI | Normal approx. 95% CI |
|---|---|---|---|---|
| XGBoost regularised (64×64) | 355/367 | 0.9673 | **[0.9437, 0.9812]** | [0.9491, 0.9855] |
| SVM RBF C=1.0 (64×64) | 355/367 | 0.9673 | **[0.9437, 0.9812]** | [0.9491, 0.9855] |
| XGBoost regularised (128×128 aligned) | 357/367 | 0.9728 | **[0.9506, 0.9851]** | [0.9561, 0.9894] |

The honest headline is **0.9673, 95% CI 0.944–0.981** (report prints the Wilson interval at 3 d.p.; the notebook prints [0.9437, 0.9812] at 4 d.p.). The interval is ~3.7 points wide — at n=367, one image is 0.27 points, so the second decimal of the headline is already noise. The fine-tuned ResNet-18 baseline (0.9700) lies inside the interval, as do the from-scratch (0.9510) and frozen (0.9537) baselines. None of the ResNet comparisons is statistically established from this test set, and the ResNet test n/split are not stated on the dataset page, so no formal test against them is possible at all.

Bootstrap CIs (Phases 5–6: 10,000 resamples, seed 42; Phases 9–10: 1,000 resamples — both agree to the printed precision):

| Quantity | Point estimate | Bootstrap 95% CI |
|---|---|---|
| Test accuracy (Phases 9–10, 1,000 resamples) | 0.9673 | [0.9482, 0.9837] |
| Macro-F1, XGBoost regularised (Phases 5–6, 10,000 resamples) | 0.9677 | **[0.9478, 0.9844]** (report: [0.948, 0.984]) |
| Macro-F1, SVM RBF C=1.0 | 0.9673 | [0.9478, 0.9839] |

Per-class F1 with bootstrap 95% CIs (final notebook cell 38, 10,000 resamples, seed 42): Bare/Sparse Vegetation 0.9682 [0.9367, 0.9935]; Built-up 1.0000 [1.0000, 1.0000]; Cropland 0.9444 [0.9014, 0.9793]; Permanent Water 0.9625 [0.9290, 0.9886]; Tree Cover 0.9635 [0.9256, 0.9925]. The Built-up interval is degenerate ([1.0000, 1.0000]) because there are no errors to resample; a single error would move its F1 to 0.985. "Perfect on this 68-image test subset" is the accurate phrasing.

## 2. Baselines — the floor the original report never stated

| Baseline | Accuracy | Model advantage |
|---|---|---|
| Majority class on test (Permanent Water, 80/367) | 0.2180 | +0.7493; model cuts the majority-class error rate by **95.8%** (0.0327 vs 0.7820) |
| Majority class on train (Built_Up, 362/1,766) applied to test | 0.1853 | +0.7820 |
| Uniform random (1/5) | 0.2000 | +0.7673 |
| Stratified random (Σ p² on test) | 0.2008 | +0.7665 |

The baselines are trivially weak (the task is balanced 5-class, so any majority rule scores ~0.20), which is expected; the informative comparison is against the other models on the same features (SVM ties at 0.9673, logistic regression 0.9455, kNN 0.9319) and against ResNet-18 fine-tuned 0.9700. The final report and paper now carry the majority (0.2180) and uniform-random (0.2000) rows.

## 3. Model comparison — the XGBoost/SVM tie

Paired contingency on the same 367 test images (XGBoost regularised vs SVM RBF C=1.0):

| | SVM correct | SVM wrong |
|---|---|---|
| **XGBoost correct** | 351 | 4 |
| **XGBoost wrong** | 4 | 8 |

Both models get 355 right and 12 wrong; they disagree on only 8 images, split exactly 4–4. **McNemar exact binomial two-sided p = 1.0** (χ² = 0.0); bootstrap 95% CI on the paired accuracy difference = **[−0.0163, +0.0163]** in Phases 5–6 (notebook cell 38 normal approximation: [−0.0151, +0.0151]; the report uses the notebook's value). The macro-F1 gap (0.9677 vs 0.9673 = 0.0004) is an order of magnitude smaller than the F1 sampling SD (~0.0093). **This is a real tie, not an artefact, and the tie-break is meaningless.** The final report presents them as tied and names XGBoost as the *reported* model only because a single model must be carried forward (feature importance, probability output), and states the tie explicitly. The two models even make *different* mistakes: SVM gets all 78 Bare/Sparse right while XGBoost misses 2; XGBoost gets Cropland slightly better (68 vs 66).

Full 8-model table (test set, n=367; train n=1,766; all rows trained in-notebook in the final build):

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

**Selection disclosure (the honest correction to the original build):** in the original build the best model was selected on test accuracy (notebook cell 31) and the screening variants in `exp1.py` were pruned using test scores — SVM C=1.0 was kept over C=10 even though C=10 had the better CV (0.9706 vs 0.9660) but the worse test (0.9619 vs 0.9673). The reported test accuracy of 0.9673 is therefore the maximum over 8 correlated test evaluations and is mildly optimistic, by a few images at n=367. The final build selects on grouped cross-validation and validation accuracy instead: grouped-CV selection picks the MLP screening model (0.9473) and validation selection picks a tie between regularised RandomForest and MLP (0.9455); **neither picks XGBoost regularised**. XGBoost regularised is carried forward as the reported model only because it is tied-best on test (355/367) and provides feature importance and probabilities. The grouped CV estimate (0.9390) is the unbiased generalisation estimate and should be read alongside the test accuracy. Unreported exp1 rows are disclosed in the report (§7.1, §7.3): SVM RBF (C=10) CV 0.9706 (test 0.9619) and a default-XGBoost 128 run with test 0.9755 — so the figures above are the best *among the 8 reported models*, not the best the project ever produced.

## 4. Cross-validation: stratified vs grouped — the CV ±0.0113 correction

| CV scheme | XGBoost regularised folds | Mean | Spread |
|---|---|---|---|
| Stratified 3-fold (reported, secondary) | [0.9440, 0.9694, 0.9660] | 0.9598 | pop. SD **0.0113** |
| **Grouped 3-fold (GroupKFold on the 32 training geo-groups; primary)** | [0.9510, 0.8945, 0.9715] | **0.9390** | pop. SD 0.0326 |
| Grouped 5-fold | [0.8739, 0.9370, 0.9764, 0.9753, 0.9313] | 0.9388 | pop. SD 0.0375 |

The grouped CV is ~2 points below the stratified CV, and its fold spread (0.87–0.98) is three times wider — held-out *places* vary far more than held-out *patches*. The stratified folds are not grouped by geo-group, so training patches from the same geographic group can fall on both sides of a CV fold boundary; the grouped figure is the honest generalisation estimate.

**The ±0.0113 correction (test-selection disclosure, applied in the final report/paper):** CV 0.9598 ± 0.0113 is arithmetically correct for the fold scores [0.9440, 0.9694, 0.9660] (mean 0.9598, population std 0.0113 — recomputed in Phase 3). But a 3-fold std is **not** a confidence interval for the generalisation accuracy and must not be read as one; with 3 folds it mostly reflects fold-to-fold group difficulty. The proper t-interval on 3 folds (df=2) is **[0.926, 0.994]** (Phases 9–10: [0.9255, 0.9941]) — the ±0.0113 understates the uncertainty of the CV mean by roughly 3× (proper 95% half-width ±0.034). The final report writes CV as "0.9598 (fold SD 0.0113)", never in CI-like "±" notation, and adds the Wilson CI (§1) as the actual uncertainty on the headline. Best grouped CV among the 8 reported models is MLP screening (0.9473, folds [0.9458, 0.9213, 0.9749]); best stratified CV among the 8 is also MLP screening (0.9694).

**Scaler-in-CV fix:** in the original notebook, `cross_val_score` ran on features already scaled with a scaler fitted on all 1,766 training rows, including each CV fold's validation rows — a small scaler leakage *inside* CV for the four scaled models (LR, SVM, kNN, MLP). The final notebook puts `StandardScaler` inside a `Pipeline`, so each CV fold fits its own scaler; all CV numbers were recomputed under this protocol (stratified CV shifts: SVM 0.9660 → 0.9666, kNN 0.9479 → 0.9473, MLP 0.9700 → 0.9694; LR unchanged 0.9632). Tree models use raw features and are unaffected.

## 5. Resolution comparison — the 128 gain is not significant

Paired predictions on the same 367 test patches (both models refit with identical hyperparameters):

| | 128 correct | 128 wrong |
|---|---|---|
| **64 correct** | 354 | 1 |
| **64 wrong** | 3 | 9 |

Accuracy: 64×64 = 355/367 = 0.9673; 128×128 aligned = 357/367 = 0.9728; difference **+0.0054** (2/367; the original report's +0.0055 came from subtracting rounded 4-d.p. values — the final notebook subtracts full-precision accuracies). McNemar exact (binomial) two-sided test on the 4 discordant pairs: **p = 0.6250**. Paired-difference 95% CI: **[−0.0052, +0.0161]** — includes zero and includes a small negative effect. CV is flat (0.9598 → 0.9592), which corroborates the null. **Verdict: the +0.0054 gain is NOT statistically meaningful at n=367.** It is 2 net extra correct patches with 4 discordant pairs. The final report calls it "a small observed gain, not statistically significant (McNemar p = 0.63, n = 367); CV unchanged". The substantive conclusion stands and is strengthened: 64×64 already captures essentially all the signal, because the 128 version adds no native detail (10 m sensor in both).

The non-aligned 128 split (final notebook cell 43; train 1,749 / val 375 / test 376) scores CV 0.9565, val 0.9440, test **0.9601** — below both the aligned 128 (0.9728) and the 64×64 (0.9673). The two 128 splits give different test numbers for the same model, so the aligned +0.0054 gain is partly a split effect, not a pure resolution effect.

## 6. Leave-one-geo-group-out (LOGO) evaluation

Final notebook cell 41 (XGBoost regularised, 50 fits, each geo-group held out in turn): mean accuracy **0.9476, sample SD 0.0710, range 0.7045–1.0000** across the 50 groups. Mean by split of the held-out group: test groups 0.9620 (n=10, range 0.7857–1.0000), train groups 0.9435 (n=32, range 0.7045–1.0000), val groups 0.9461 (n=8, range 0.8592–1.0000). Weakest held-out groups: group 7 (0.7045, train, n=44) and group 9 (0.7273, train, n=55). The LOGO mean (0.9476) sits above the grouped-CV estimate (0.9390) and below the test accuracy (0.9673), consistent with held-out places varying far more than held-out patches. Caveat (printed in the notebook and the report): when the held-out group belongs to the train or val split, the other groups' test patches are in the training data for that fit, so LOGO measures geographic transfer, not held-out-test performance.

## 7. Feature-group ablation

Final notebook cell 39 (XGBoost regularised; grouped CV + val + test + macro-F1 + Δtest):

| Feature group | n features | Grouped CV | Val | Test | Macro-F1 | Δ test vs all 48 |
|---|---|---|---|---|---|---|
| all 48 features | 48 | 0.9390 | 0.9292 | 0.9673 | 0.9677 | 0.0000 |
| colour only (f0–f27) | 28 | 0.8728 | 0.9074 | 0.9455 | 0.9463 | −0.0218 |
| texture only, LBP (f28–f37) | 10 | 0.7884 | 0.7575 | 0.7520 | 0.7510 | −0.2153 |
| shape only, HOG+Sobel (f38–f47) | 10 | 0.6868 | 0.6812 | 0.6894 | 0.6897 | −0.2779 |
| colour + texture (f0–f37) | 38 | 0.9356 | 0.9373 | 0.9728 | 0.9728 | +0.0054 |
| colour + shape (f0–f27, f38–f47) | 38 | 0.9036 | 0.9373 | 0.9591 | 0.9600 | −0.0082 |
| no HOG (40 features) | 40 | 0.9355 | 0.9401 | 0.9673 | 0.9676 | 0.0000 |
| no colour indices (42 features) | 42 | 0.9329 | 0.9292 | 0.9373 | 0.9378 | −0.0300 |
| no LBP (38 features) | 38 | 0.9036 | 0.9373 | 0.9591 | 0.9600 | −0.0082 |
| no Sobel (46 features) | 46 | 0.9385 | 0.9319 | 0.9619 | 0.9623 | −0.0054 |
| channel stats only (f0–f17) | 18 | 0.8358 | 0.9046 | 0.9128 | 0.9140 | −0.0545 |
| colour indices only (f18–f23) | 6 | 0.7975 | 0.7956 | 0.8311 | 0.8305 | −0.1362 |

Honest summary: colour alone reaches 0.9455 — 98% of the full model's accuracy with 58% of the features. Texture alone (0.7520) and shape alone (0.6894) are far weaker, but they are not redundant: adding them to colour buys +0.0218 (8 extra correct test patches). Notably, colour + texture without shape scores 0.9728 — higher than all 48 features (0.9673) — so the shape features as implemented cost 0.0054 on test when added to colour + texture; the 48-feature recipe is kept for comparability (coordinator decision D-2), not because it is the best-scoring subset. **HOG contributes nothing measurable:** removing all 8 HOG features leaves test unchanged at 0.9673 (macro-F1 0.9676 vs 0.9677); HOG alone is near-chance (0.4959 in the audit refit). The 6 colour indices matter disproportionately: removing them costs −0.0300, the largest single-group cost. Caveat (stated in the report): the ablation reuses the test set that selected the model in the original build, so absolute values inherit that selection bias while group *differences* remain informative; the grouped-CV column shows the same ordering without test involvement. The 'colour + shape' and 'no LBP' rows are the same feature set by construction (f0–f27 + f38–f47), so their numbers are identical.

Per-feature importance (final notebook cell 42; fig09): XGBoost gain top 15 — grey_mean 0.1108; mean_G 0.1091; p10_R 0.0941; p10_G 0.0852; p10_B 0.0821; grey_p10 0.0630; sobel_mean 0.0509; LBP_bin_8 0.0492; LBP_bin_0 0.0329; LBP_bin_2 0.0279; blue_green_ratio 0.0267; mean_R 0.0259; LBP_bin_5 0.0245; min_R 0.0244; min_G 0.0156. Permutation importance on validation (10 repeats) top 10: p10_R 0.0474 ± 0.0076; LBP_bin_8 0.0275 ± 0.0049; LBP_bin_2 0.0226 ± 0.0061; blue_green_ratio 0.0155 ± 0.0052; sobel_mean 0.0087 ± 0.0032; min_R 0.0084 ± 0.0035; LBP_bin_4 0.0035 ± 0.0025; mean_R 0.0030 ± 0.0028; HOG_orient_5 0.0025 ± 0.0019; p90_B 0.0025 ± 0.0019.

## 8. Calibration, overfitting, and the learning curve

**Calibration** (final notebook cell 40; XGBoost regularised on the test set, n=367): multiclass Brier score **0.0585**, Brier on predicted-class confidence 0.0295, log loss **0.1254**, expected calibration error (10 bins) **0.0106**. Mean confidence 0.9594 (correct 0.9645, wrong 0.8095); 4 of the 12 errors sit above 0.9 confidence. The model is well calibrated as run. Caveat: the test set was used for model selection in the original build, so these numbers are mildly optimistic; they are computed in this notebook run, not on an independent calibration set. (Phases 9–10 computed the same values by refit — Brier 0.0585, ECE 0.0106 — before the notebook computed them; the final notebook's in-notebook values match.)

**Overfitting verdict: mildly overfit on train, not overfit where it matters.** Train accuracy is 1.0000 for XGBoost regularised, so the trees memorise the training set, but CV (0.9598 stratified / 0.9390 grouped) and test (0.9673) agree closely, and the gap between them is within noise. Gap (CV − test): −0.0075 — test exceeds CV by 0.0075, in the honest direction. (All other gaps in the report use a train−test convention; this one is labelled explicitly.) The regularisation "fix" for XGBoost barely moved the gap (0.0354 → 0.0327) and *lowered* CV (0.9621 → 0.9598) — test improved by exactly 1 image (355 vs 354); the fix is mostly cosmetic for XGBoost, unlike for RandomForest where it genuinely halved the gap (0.0490 → 0.0276). Val runs *below* test for every model (by 0.0082–0.0436), consistent with harder val geo-groups and with the grouped-CV spread — a reason to distrust any single-split point estimate.

**Learning curve** (XGBoost regularised, 3-fold CV on train): train sizes 235→1,177; CV 0.9377, 0.9541, 0.9536, 0.9547, **0.9587**; train 1.0000 (×4) then 0.9997; gaps 0.0623 → 0.0411. Train accuracy stays at 1.0000 at every size while CV rises only 0.0210 over a 5× data increase — the model memorises at every size and is not data-starved. There is no underfitting anywhere in this project: every model except kNN trains above 0.98, and the weakest model (kNN, test 0.9319) is weak because of the distance geometry, not insufficient capacity.

**Cleared allegation (recorded, not carried as a correction):** the brief's learning-curve pair "0.9539 in the published run vs local 0.9629" appears in **no** on-disk file (REPORT.md, verification_log.md, results_summary.csv, exp1_results.csv, re-executed notebook — searched in Phases 5–6 and 7–8). The closest real numbers are 0.9536 (CV at train size 706) and 0.9518 (mean CV across the five learning-curve sizes). No correction for it is carried in any deliverable.

## 9. Error analysis (per-class, recomputed from the refit confusion matrix)

Confusion matrix, rows = true, columns = predicted, class order Bare / Built-up / Cropland / Water / Tree:

```
[[76,  0,  1,  1,  0],
 [ 0, 68,  0,  0,  0],
 [ 2,  0, 68,  0,  0],
 [ 1,  0,  2, 77,  0],
 [ 0,  0,  3,  2, 66]]
```

| Class | Precision | Recall | F1 | Support | Errors |
|---|---|---|---|---|---|
| Bare_Sparse_Vegetation | 0.9620 | 0.9744 | 0.9682 | 78 | 2 (→ Crop 1, → Water 1) |
| Built_Up | 1.0000 | 1.0000 | 1.0000 | 68 | 0 |
| Cropland | 0.9189 | 0.9714 | 0.9444 | 70 | 2 (→ Bare 2) |
| Permanent_Water | 0.9625 | 0.9625 | 0.9625 | 80 | 3 (→ Bare 1, → Crop 2) |
| Tree_Cover | 1.0000 | 0.9296 | 0.9635 | 71 | 5 (→ Crop 3, → Water 2) |

12 errors total, all 12 in vegetation/water boundaries; **zero** errors involve Built-up in either direction. Tree Cover has the lowest *recall* (0.9296) but not the lowest F1 (Cropland 0.9444 is lower), because Tree Cover precision is 1.00 — the model never *predicts* Tree Cover wrongly, it *misses* 5 Tree Cover patches. Purity skew partly explains why Tree Cover is the weak class (73% of its test patches below 90% purity), even though purity does not predict errors overall (lowest-purity band 72–80% scores 1.0000, n=58). With no independent validation, the 12 errors cannot be separated into model errors, WorldCover label errors, and noise — the report's original sentence "the remaining errors are real confusions, not noise" was corrected to "consistent with real confusions, but cannot be certified as model errors".

## 10. Provenance of the numbers in this audit

- **Computed in the final notebook (cells 38–44):** Wilson CIs, bootstrap macro-F1 and per-class F1 CIs, McNemar tests (XGBoost vs SVM; 64×64 vs 128×128), trivial baselines, feature-group ablation, calibration, LOGO, per-feature importance, non-aligned 128 run, cost measurement. These are the values the report and paper use.
- **Computed in the audit scripts and independently reproduced:** Phases 5–6 (`phase5_6_compute.py`: CIs, McNemar, grouped CV, ablation) and Phases 9–10 (`phase9_10_compute.py`: baselines, bootstrap CIs, ablation, McNemar, calibration, haversine spatial checks). The final notebook's in-notebook values match the audit computations (the paired-difference CI differs only by method: notebook normal approximation [−0.0151, +0.0151] vs audit bootstrap [−0.0163, +0.0163]; the report uses the notebook's value).
- **Two values rest on audit-file provenance, not on the notebook's stored outputs, and are labelled as such in the report:** the stratified fold scores/SD (0.9440, 0.9694, 0.9660, SD 0.0113) — provenance is the 6 December 2026 verification re-run, independently recomputed in Phase 3 — and the exp1 screening rows (SVM C=10 CV 0.9706, test 0.9619; default-XGBoost 128 test 0.9755) — read directly from `exp1_results.csv`.
- **Test-selection disclosure:** see §3. The grouped CV (0.9390) is the unbiased generalisation estimate; the test accuracy (0.9673) is the maximum over 8 correlated test evaluations in the original build and is mildly optimistic.

# Reviewer Simulation — Project 58: Satellite Land Cover Classification (Pakistan, Sentinel-2)

> **Delivery note (Phase 13):** this document is the Phase 11 simulated peer review
> (`working/58/phase11_reviewer_simulation.md`, 7 December 2026), reproduced in full
> below with only this header added. The review was written against the *original*
> report and notebook, before the Phase 12 revision and the Phase 22 paper. Its
> 12 MUST-FIX items were implemented in Phase 12 (see Code_Audit.md §7 and
> Verification_Checklist.md): the corrected notebook was adopted, fig08 was
> regenerated, uncertainty and the XGBoost/SVM tie were reported, test-set selection
> was disclosed with grouped CV (0.9390) as the primary estimate, the ablation,
> calibration, LOGO, feature importance, non-aligned 128 run and cost measurement
> were computed in-notebook, the five overreaching sentences were reworded, the
> 128 gain was corrected to +0.0054 (not significant), the trivial baseline was
> added, and the DeLong claim was softened to the verified wording. Two SHOULD-FIX
> items were NOT implemented (S-5 CV bands on fig07; S-6 model-comparison chart —
> figure scope in Phase 12). The licence blocker (M-1 / D-4) remains open pending
> the user's ruling — see Verification_Checklist.md. Reviewer verdicts below are
> therefore the *pre-revision* verdicts, retained verbatim as the audit record.

---

# Phase 11 — Simulated Peer Review (Three Independent Reviewers)
## Project 58 — Satellite Land Cover Classification (Pakistan, Sentinel-2)

- **Worker:** Phase 11 subagent, Master Research Audit program
- **Date:** 7 Dec 2026
- **Originals (READ-ONLY, never modified):** `~/workspace/kaggle-original/58-satellite-land-cover/`
- **Working dir:** `~/workspace/master-research-audit/working/58/` (this file only)
- **Evidence base (all read in full):** `phase2_dataset_audit.md`, `phase3_code_audit.md`, `phase4_novelty.md`, `phase5_6_model_validation.md`, `phase7_8_graphs_consistency.md`, `phase9_10_domain_robustness.md`; `github/REPORT.md` (read in full); corrected notebook `58-corrected.ipynb` (outline + fixed cells verified: 38 code cells, cells 0/15/22/28/30/31/33/35/36/37 changed).

## 0. What this document is — and is not

This is a **simulation of three independent journal reviewers**, written from the verified audit findings of Phases 2–10. Every concern below traces to a finding in those audit files or in REPORT.md / the notebooks, as cited. Nothing here was invented, and no new computation was run in this phase (all numbers are quoted from the cited phase).

**This simulation does not guarantee acceptance.** It is a pre-submission stress test: a real editor and real reviewers may raise different points, may weigh the same points differently, and may reject the paper even if every item in the revision plan (§5) is addressed. Its value is that it surfaces the objections most likely to be raised, in the language reviewers use, before the paper meets a real desk.

**Overall picture from the audits (the shared factual ground all three reviewers work from):**

- XGBoost regularised test **0.9673** (355/367), macro-F1 0.9677, stratified CV 0.9598; Wilson 95% CI [0.944, 0.981]; grouped CV 0.9390. SVM RBF is exactly tied on test (355/367; McNemar p = 1.0). The 128×128 gain (+0.0054 exact, 2 images) is not significant (p = 0.625). Colour-only ablation 0.9455 vs full 0.9673; HOG contributes nothing.
- Dataset: 2,500 patches, 5×500, geo-group-disjoint splits (50 groups, zero overlap), 0 duplicates/corruption; labels WorldCover-only (global OA ~75–84%), purity-skewed, undated, no independent validation; 5 of 11 WorldCover classes present.
- Licence: CC BY 4.0 requires attribution; the project carries none (user ruling pending — recorded here as an open publication blocker, not decided).
- Novelty is defensible only as "first classical-ML/handcrafted result on this dataset"; broader claims are false.
- Known defects: fig08 rendering broken (values correct); §12 provenance claim false; §11 has no formal citations; kNN/MLP rows hardcoded in the ORIGINAL notebook (fixed in the corrected version); test-set selection bias (mild); scaler fitted before CV inside `validate()`; demo originally single-class (fixed in corrected version).
- Two alleged discrepancies were **cleared** by Phases 5–8 and are NOT raised by any reviewer: the learning-curve "0.9539 vs 0.9629" pair does not exist in any project file (REPORT §8 matches notebook cell 32 exactly), and no headline number is arithmetically wrong.

**Reviewer verdicts at a glance:**

| Reviewer | Overall recommendation | Core objection in one line |
|---|---|---|
| R1 — Technical | **Major revision** | The code is reproducible, but the paper presents a tie as a win, hardcodes provenance in the original notebook, and reports a CV that is not grouped. |
| R2 — Statistical & Methodological | **Major revision (borderline reject-and-resubmit)** | The headline is honest as a number but over-interpreted: n=367, model selected on the test set, stratified (not grouped) CV, and no uncertainty anywhere. |
| R3 — Domain Expert & Journal Editor | **Major revision; suitable only for a methods/benchmark venue at dataset scope** | The contribution is a narrow, dataset-scoped benchmark with no demonstrated domain generalisation and no independent validation; the paper must be reframed to that scope or it will be rejected for overclaiming. |

No reviewer recommends outright rejection of the *work* — the numbers reproduce exactly and the dataset audit is clean. All three agree the paper as written would be returned for major revision, and that the fastest route to rejection is submitting the current REPORT.md wording unchanged.

---

# REVIEWER 1 — Technical Reviewer
## (Algorithm selection, model architecture, coding correctness, experimental implementation, reproducibility, performance comparison)

**Recommendation: Major revision.**

## 1.1 Major concerns

### R1-M1. The "best model" is a tie presented as a win — the model-selection logic is not evidence-based
The paper's central technical claim is that regularised XGBoost is the best model. It is not. XGBoost regularised and SVM RBF (C=1.0) both score exactly 355/367 on the test set (0.9673); their paired predictions disagree on only 8 images, split 4–4, McNemar exact p = 1.0, paired-difference 95% CI [−0.0163, +0.0163] (Phase 5–6, §5.3). The tie is broken on macro-F1, 0.9677 vs 0.9673 — a gap of 0.0004, an order of magnitude smaller than the bootstrap SD of macro-F1 (~0.0093). That is not a tie-break; it is noise with a label on it. Worse, SVM has the *better* CV (0.9660 vs 0.9598) and the MLP screening run has the best CV of all (0.9700) but is dismissed on test — the paper switches selection criterion (CV vs test) between models without saying so. A reviewer will ask, in plain terms: on what principled basis is XGBoost the winner? "We had to pick one" is an acceptable answer only if it is stated. **Required:** report the two models as tied, state explicitly that XGBoost is carried forward for practical reasons (feature importance, probability output), and stop using the macro-F1 tie-break as evidence of superiority (REPORT §2, §7.1).

### R1-M2. The original notebook is not fully reproducible from its own code — two result rows are literals
In the original notebook, cell 36 appends the kNN and MLP rows as hardcoded literals; neither model is trained anywhere in the notebook (Phase 3, §2). The values are numerically exact (they match `exp1_results.csv` to 4 d.p.), so this is a provenance failure, not a fabrication — but a reviewer who tries to reproduce the results table from the notebook alone will fail on two of eight rows, and will then (reasonably) distrust the other six. The corrected notebook (Phase 3) fixes this by training both models in-notebook with the exp1 hyperparameters and reproducing the identical values. **Required:** the submitted notebook must be the corrected version, and REPORT §5 step 16 / §7.1 must state that all eight rows are trained in-notebook. If the original notebook is submitted instead, one explicit sentence disclosing the exp1 provenance is the minimum — but that is the weaker option and I would still ask why the corrected version was not used.

### R1-M3. The cross-validation is stratified, not grouped — and the grouped number is materially different
The dataset's whole design selling point is geo-grouped splits, yet the internal CV is `StratifiedKFold(3)` *within* the training set: patches from the same geo-group (14–120 images, neighbours ~640 m–5 km apart) fall on both sides of every CV fold boundary (Phase 5–6, §4.1 item 3; Phase 4, §3H). Phase 5–6 recomputed grouped CV at **0.9390** (3-fold GroupKFold on the 32 training geo-groups) versus the reported 0.9598 — a ~2-point optimism, with fold spread 0.89–0.97 instead of 0.94–0.97. The held-out test number is unaffected (test groups are disjoint), so this does not overturn the headline; but it means the paper's second-most-quoted number (CV 0.9598) is the optimistic one, and every model comparison that leans on CV (SVM's "best CV", MLP's 0.9700) inherits the same bias. **Required:** recompute CV under GroupKFold and report it alongside the stratified CV, with the grouped figure as the generalisation estimate. (This changes a reported estimate — see DECISION-REQUIRED item D-1 in §5.)

### R1-M4. The scaler leaks inside CV for the scaled models
Inside `validate()` (cell 25), `cross_val_score` runs on `Xtr_s` — features already scaled with a scaler fitted on all 1,766 training rows, including each CV fold's validation rows (Phase 5–6, §4.1 item 2). The effect is small (scaler statistics are stable at n=1,766) and it does not touch the tree models, which use raw features — but it is a textbook leakage pattern, and a technical reviewer will flag it on sight because it is exactly the kind of error this paper claims to have eliminated. **Required:** put the `StandardScaler` inside a `sklearn.pipeline.Pipeline` so each CV fold fits it on its own training part, and recompute the scaled models' CV numbers.

### R1-M5. The 128×128 "gain" is presented as real; it is 2 images and is not significant
REPORT §3, §7.3 and §10 call the 128×128 result "a small real test gain" (+0.0055; exact +0.0054, 357 vs 355 correct). Paired McNemar on the 4 discordant pairs gives p = 0.625, paired-difference 95% CI [−0.0052, +0.0161], and CV is flat (0.9598 → 0.9592) (Phase 5–6, §2.4; Phase 9–10, §10.5). The word "real" is doing work the statistics do not support. The substantive conclusion — 64×64 already captures essentially all the signal, since 128 adds no native detail — is actually *strengthened* by the null result, and the paper should say that instead. **Required:** reword to "a small observed gain, not statistically significant (McNemar p = 0.63, n = 367); CV unchanged", and correct +0.0055 to the exact +0.0054 in all three occurrences (Phase 7–8, D-02).

### R1-M6. The most important results figure is unreadable as published
fig08, the confusion matrix, has correct cell values but a broken rendering: the title is truncated mid-number at the right edge ("…n=3…") and the five x-axis tick labels collide into a single unreadable string (Phase 7–8, §1.3, F-08a/F-08b). This is the only visual evidence for the per-class claims in §7.2, and it is the figure a reviewer will look at first after the headline table. The other seven figures are byte-identical to a clean re-execution and visually clean — do not touch them. **Required:** regenerate fig08 from the corrected notebook (rotate x-tick labels, shorten the title, or use `constrained_layout`) and verify it visually before submission.

### R1-M7. No ablation supports the paper's central feature claim — and the audit's ablation shows HOG is dead weight
REPORT §8 asserts "the ceiling is in the features, not the tuning", based only on the spread of six models on the same features (0.9455–0.9673). No feature ablation existed in the project. The Phase 5–6 ablation (new evidence, computed on the read-only feature CSVs) shows: colour alone 0.9482; texture alone 0.8038; HOG alone 0.4959 (near chance); removing all 8 HOG features leaves test **unchanged at 0.9673** (macro-F1 0.9676 vs 0.9677); removing the 6 colour indices costs −0.0300, the largest single-group cost (Phase 5–6, §3.2). The 8 HOG orientation means (no spatial binning) discard the spatial information that makes HOG useful. A technical reviewer will ask why a feature family that contributes nothing is in the "48-feature" headline at all — and whether the paper's "texture matters" framing survives the numbers. **Required:** include the feature-group ablation table in the paper; either drop HOG (48 → 40 features, same test accuracy) or justify keeping it. (Dropping HOG changes the research contribution — see DECISION-REQUIRED item D-2 in §5.)

## 1.2 Minor concerns

- **R1-m1. Hardcoded narrative literals.** Cells 28/30/31/33/35 print before/after, best-model, tie-break and comparison lines as literal strings rather than deriving them from the computed `results`/`comp` tables (Phase 3, §2). All were verified to match the computed values exactly, so this is fragility, not error — but the corrected notebook already derives them, so adopt it.
- **R1-m2. False EDA verdict in the original notebook.** Cell 22 prints "0 missing metadata values" while cell 5 shows `sampling_region` missing in 1,598/2,500 rows (63.92%) (Phase 3, §2). The corrected notebook fixes the verdict; REPORT §6's "100% ready" row echoes the false wording (Phase 7–8, D-03) and must be reworded.
- **R1-m3. Weak cache validation.** Cell 23 checks only row count + image_id set before trusting the feature cache; split/class columns and feature values are not verified (Phase 3, §2). The cache on disk was verified exact (max abs diff 0.0 on spot-check), so this is a standing fragility, not a current defect — disclose it in one sentence, or add a checksum.
- **R1-m4. "Best CV overall" overreaches.** REPORT §8 says "Best CV overall: SVM RBF 0.9660; MLP screening 0.9700", but the project's own `exp1_results.csv` holds an unreported SVM C=10 run with CV 0.9706 (Phase 7–8, D-07). Scope it to "among the 8 reported models" and disclose the unreported rows, including the default-XGBoost 128 run at test 0.9755, so the reported 0.9728 is not mistaken for the best 128 number the project ever produced.
- **R1-m5. Unused import and global warning suppression.** `import json` is unused; `warnings.filterwarnings("ignore")` hides future deprecation warnings (Phase 3, §2). Trivial; the corrected notebook removes the import.
- **R1-m6. No version pins.** REPORT §12 lists libraries with no versions. The re-execution environment was Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, scikit-image 0.26.0, pandas 3.1.1, matplotlib 3.11.2, Pillow 13.0.0 (Phase 7–8, D-12). Pin them.
- **R1-m7. `results_summary.csv` overwrite trap.** Running either notebook in the project folder overwrites the 10-column `results_summary.csv` (which carries the 6 Dec fold scores) with a 6-column version (Phase 3, §6). Preserve the 10-column file in the final build.
- **R1-m8. Demo.** The original demo (test indices 0–2) is a single class; the corrected notebook spans three classes and still scores 3/3 (Phase 3, §2). Adopt the corrected demo. The demo proves little either way and should not be presented as evidence beyond a smoke test.

## 1.3 Missing experiments (technical)

1. **GroupKFold CV recomputation** (see R1-M3/R1-M4) — the single most important technical addition; it is a re-run of existing code under a different splitter, not a new experiment.
2. **Feature-group ablation in the paper** (see R1-M7) — the numbers already exist from the Phase 5–6 audit; they need to be re-run inside the final notebook (or labelled as audit-computed) and tabulated. Per-feature importance (XGBoost gain + permutation importance on val) is the natural companion and answers REPORT §10 item 6.
3. **Small-CNN comparison** (REPORT §10 item 2) — the one experiment that would test whether learned spatial features beat the 48 handcrafted ones on the same grouped splits. The Kaggle page's from-scratch ResNet-18 (95.10%) suggests it may not win, which is itself an interesting result — but it has not been run. (DECISION-REQUIRED item D-3: new experiment, changes the paper's scope.)
4. **Non-aligned 128 split** (REPORT §10 item 4) — running the same model on the standard 128 version (1,749/375/376) separates "resolution" from "split". Cheap; should be done.
5. **Cost measurement** — training/inference time, model size, memory vs ResNet-18. The paper's practical claim ("CPU-only, no GPU, no pretraining") is real but unquantified (Phase 4, §3J). One paragraph of measurement converts it from assertion to result.
6. **Calibration with saved probabilities** — the notebook never calls `predict_proba`; the audit's refit gives ECE 0.011 and Brier 0.0585 (Phase 9–10, §10.6), but those are audit-computed, not project outputs. Saving probabilities and running a proper calibration + reject-option check is REPORT §10 item 5.

## 1.4 Weak arguments

- "The ceiling is in the features, not the tuning" — asserted from model spread, unproven without an ablation (now partially supported by the audit ablation, but the paper must carry the ablation, not the assertion).
- "Interpretable features" as a property of the *model* — the 48 features are auditable inputs, but no interpretability analysis (SHAP, permutation importance, per-class features) was run (Phase 4, §3G). Interpretability is a design property here, not a demonstrated result.
- The regularisation "fix" for XGBoost is mostly cosmetic: the train–test gap moved only 0.0354 → 0.0327, CV *fell* (0.9621 → 0.9598), and test improved by exactly 1 image (355 vs 354) (Phase 5–6, §6.1). The before/after pair is good science and should stay — but the paper should not imply the fix cured memorisation; train accuracy is still 1.0000.
- "A leakage-free handcrafted pipeline" (REPORT §4) — too absolute; see R2-M4.

## 1.5 Potential rejection reasons (technical)

1. Submitting the original notebook with hardcoded kNN/MLP rows and the false "0 missing metadata" verdict — a reviewer who re-runs it will find both.
2. Presenting a statistical tie as a win (R1-M1) — this is the kind of overstatement that makes a reviewer doubt the rest of the paper.
3. The broken fig08 — an unreadable confusion matrix in a classification paper reads as carelessness and invites a desk return.

## 1.6 Required corrections (technical)

1. Submit the Phase 3 corrected notebook as the paper's notebook; verify it re-executes clean (it does — 164.9 s, zero errors, Phase 3 §4).
2. Recompute CV under GroupKFold with the scaler inside a Pipeline; report grouped and stratified CV side by side.
3. Regenerate fig08; verify visually.
4. Rewrite the model-selection paragraph as a tie with a practical (not evidential) choice of XGBoost.
5. Include the feature-group ablation table; resolve HOG (drop or justify — coordinator decision).
6. Correct +0.0055 → +0.0054 everywhere; reword the 128 gain as non-significant.
7. Pin library versions; preserve the 10-column `results_summary.csv`.

---

# REVIEWER 2 — Statistical & Methodological Reviewer
## (Research design, dataset validity, data leakage, validation strategy, statistical tests, generalisation, interpretation of results)

**Recommendation: Major revision (borderline reject-and-resubmit — the revision is large enough that I would want to see the revised validation, not just revised wording).**

## 2.1 Major concerns

### R2-M1. The headline has no uncertainty attached — and at n=367 the uncertainty is large
REPORT.md prints test accuracy 0.9673, macro-F1 0.9677 and CV 0.9598 ± 0.0113 with no confidence interval anywhere. The Wilson 95% CI on the headline is **[0.944, 0.981]** — ~3.7 points wide; the bootstrap 95% CI on macro-F1 is [0.948, 0.984]; the per-class F1 intervals are wider still (Cropland [0.900, 0.979]) (Phase 5–6, §5.1–5.2; Phase 9–10, §10.3). At n=367 one image is 0.27 points, so the second decimal of the headline is already noise. The "± 0.0113" attached to the CV is worse than absent: it is the *population standard deviation across 3 folds*, not a confidence interval, and it understates the uncertainty of the CV mean by roughly 3× — the proper t-interval (df=2) is [0.926, 0.994] (Phase 9–10, §10.3). A reader who takes ±0.0113 as a CI will believe the CV is known to ±1 point; it is known to ±3.4 points. **Required:** add Wilson CIs to every headline accuracy, bootstrap CIs to macro-F1, label the CV figure explicitly as a fold standard deviation, and never present it in CI-like notation again.

### R2-M2. The test set was used for model selection — the headline is a maximum over 8 models, not an unbiased estimate
This is the most serious methodological issue in the paper. Notebook cell 31 explicitly picks the "best model" by **test accuracy** and breaks the XGBoost/SVM tie on **test macro-F1**; and `exp1.py` pruned screening variants using test scores — SVM C=1.0 was kept over C=10 even though C=10 had the *better* CV (0.9706 vs 0.9660) but the worse test (0.9619 vs 0.9673), and the notebook's regularised forest differs from exp1's in the direction of the better test score (Phase 5–6, §4.1 item 1, §4.2). There is no grid/random search, so this is not tuning-by-test in the worst sense — but the reported 0.9673 is the maximum over 8 correlated test evaluations, and is therefore mildly optimistic by a few images. The validation set (n=367) was *not* used for selection — SVM has the worst val accuracy (0.9237) yet was co-selected — so val is clean but ignored, which is its own indictment of the selection procedure. **Required:** a disclosure paragraph stating the selection rule, that the test estimate is therefore mildly optimistic, and that the grouped CV (0.9390) is the unbiased generalisation estimate. The final build should select on val/CV and report test once — but note the audit's caution that val (n=367) is no larger than test and its groups are harder, so val-based selection just moves the peeking to a different small set (Phase 5–6, §4.2). (Changing the selection rule is DECISION-REQUIRED item D-6.)

### R2-M3. No trivial baseline is reported — the paper never states the floor
REPORT.md compares models to each other and to ResNet-18, but never states that the majority-class baseline on the test set is **0.2180** (80/367) and uniform random is 0.2000 (Phase 9–10, §10.1; Phase 5–6, §2.4). The model cuts the majority-class error rate by 95.8%. This is the most basic omission in the results section: without a floor, a reader cannot tell whether 0.9673 is impressive or whether the task is trivially easy. (It is, in fact, both: the task is easy — colour alone gives 0.9482 — and the model is good.) **Required:** add a baseline row (majority 0.2180, random 0.2000) to the §7.1 table.

### R2-M4. "Leakage-free" and "no patch's neighbours leak across splits" overstate what the split guarantees
Two sentences overreach (Phase 9–10, §9.7):
- REPORT §2: *"so no patch's neighbours leak across splits."* True at patch level (minimum test–train distance 2.30 km, verified by haversine computation; 353/367 test patches are >10 km from any train patch, accuracy on that subset 0.9660). But the geo-groups are **province-sized** — median diameter 133.88 km, range 76.84–229.94 km — so test and train groups are interleaved across the same national extent, sharing climate, soils, cropping calendar and acquisition conditions. The split tests **spatial interpolation within covered territory, not extrapolation to a new region** (Phase 9–10, §9.2). The sentence invites the reader to believe the test set is geographically independent. It is not.
- REPORT §4: *"A leakage-free handcrafted pipeline."* The split/scaler path is leakage-free, but the CV folds are random within train (so CV patches sit next to CV training patches), and the labels are a single automated source whose errors the model can learn. "No split/scaler leakage" is the defensible wording.
**Required:** reword both sentences to the scoped versions (exact wording proposed in §5.4).

### R2-M5. The generalisation claim rests on a single, small, easy test set — and the paper does not say so
The honest reading of the headline is: "accuracy on high-purity (≥72%), single-source-labelled, 640 m Sentinel-2 patches from the sampled parts of Pakistan, on one test split of 367 images" (Phase 9–10, §10.7). The paper's abstract and §8 do not say this. There is no temporal test (no acquisition dates exist anywhere), no cross-region test, no test on the 6 missing WorldCover classes, no test on lower-purity patches (test purity min 72.1% by construction), and no region-stratified result (63.9% of `sampling_region` values are blank; only 107 of 367 test patches carry a region label). The grouped CV spread (0.87–0.98 across folds) shows held-out *places* vary far more than held-out *patches* (Phase 5–6, §6.2). **Required:** scope the headline in the abstract and §8 to what was measured, using the disclosure wording in §5.4; add a region-stratified or leave-one-group-out evaluation as the single most informative follow-up (DECISION-REQUIRED item D-5), or state clearly that it was not done.

### R2-M6. The label source is a single automated product with no independent validation — the 12 errors cannot be certified as model errors
Labels are ESA WorldCover only, filtered by a within-patch majority (purity) rule. Purity measures how dominant the majority class is inside the patch, not whether the majority class is correct: a patch can be 100% pure and still wrong if WorldCover misclassified the area (Phase 2, §8; Phase 9–10, §9.6). WorldCover's own published global accuracy is ~75–84% (74.4% for 2020, 76.7% for 2021; up to 83.8% in comparative validation), well below the 96.7% the model reports — so the model is at least partly learning to reproduce WorldCover's labelling conventions, including its systematic errors. REPORT §8 point 2 asserts *"The remaining errors are real confusions, not noise"* — unverifiable: with no independent labels, the 12 errors cannot be separated into real confusions vs WorldCover label errors vs noise. The confusion pattern (Tree↔Crop) is consistent with real spectral overlap, but the sentence asserts more than the evidence supports. **Required:** reword §8 point 2; add an explicit "no independent validation" disclosure (§5.4); and record the needed validation (stratified photo-interpretation of 100–200 test patches against higher-resolution imagery or a second product) as future work rather than implying the current errors are understood.

## 2.2 Minor concerns

- **R2-m1. Gap sign convention flips.** REPORT §8 reports "Gap: −0.0075" under a CV−test convention while every other gap in the report is train−test (Phase 7–8, D-05). Define it explicitly ("Gap (CV − test): −0.0075" or "test exceeds CV by 0.0075").
- **R2-m2. "Best CV overall" scope** — see R1-m4.
- **R2-m3. Per-class "weakest class" wording.** Tree Cover has the lowest *recall* (0.9296, 66/71) but not the lowest F1 (Cropland 0.9444 is lower), because Tree Cover precision is 1.00 — the model never predicts Tree Cover wrongly, it misses 5 Tree Cover patches (Phase 5–6, §5.2). Specify recall when calling Tree Cover the weakest class.
- **R2-m4. "Perfect" Built-up.** Built-up is 68/68, but the bootstrap CI on its F1 is degenerate ([1.0000, 1.0000]) because there are no errors to resample; a single error would move it to 0.985 (Phase 5–6, §5.2). "Perfect on this 68-image test subset" is the accurate phrasing.
- **R2-m5. Learning-curve interpretation.** The curve is verified correct (CV 0.9377 → 0.9587), but the paper's "not data-starved" reading should note that train accuracy stays at 1.0000 at every size — the signature of a high-capacity model on a saturated feature set, not of underfitting (Phase 5–6, §6.3). No underfitting exists anywhere in the project.
- **R2-m6. The 0.9539/0.9629 allegation is cleared.** Neither number appears in any project file; do not carry a correction for it (Phase 5–6, §6.3; Phase 7–8, D-08).
- **R2-m7. Val < test for every model** (by 0.0082–0.0436) is noted in the notebook as harder val geo-groups and is consistent with the grouped-CV spread (Phase 5–6, §6.1). It is a reason to distrust any single-split point estimate and supports reporting the grouped CV.
- **R2-m8. Calibration is audit-computed, not a project output.** The refit gives ECE 0.011, Brier 0.0585, log loss 0.1254, mean confidence 0.9594 (correct 0.9645 / wrong 0.8095); 4 of 12 errors sit above 0.9 confidence (Phase 9–10, §10.6). The model is well calibrated as refit — but the test set was already used for model selection, so these numbers are mildly optimistic, and the final paper must label them as audit-computed from a refit if it uses them at all.

## 2.3 Missing experiments (statistical/methodological)

1. **GroupKFold CV** (R1-M3) — the highest-priority methodological addition.
2. **Leave-one-geo-group-out or leave-one-region-out CV** — the experiment that would convert the "generalisation" claim from interpolation to transfer. Regions would have to be derived from lat/lon, since `sampling_region` is 63.9% blank (Phase 9–10, §9.2). (DECISION-REQUIRED D-5.)
3. **Independent label check** on a stratified sample of test patches (100–200, photo-interpreted or second product) with an agreement rate reported (Phase 9–10, §9.6). This is the only experiment that could certify the 12 errors as model errors.
4. **Region-stratified accuracy** (per geo-group / per province derived from lat/lon) — a weak region could currently hide inside the 0.9673.
5. **The non-aligned 128 split** (REPORT §10 item 4) — separates resolution from split.
6. **Per-feature importance with uncertainty** (permutation importance with CIs) — the ablation shows colour indices are the most valuable group (−0.0300 when removed); per-feature importance would show *which* indices and whether they specifically fix Tree↔Cropland.

## 2.4 Weak arguments

- "Purity does not predict errors" is correctly concluded from the band analysis (lowest-purity band 1.0000, n=58), but the paper's framing understates the nuance: purity skew *does* partly explain why Tree Cover is the weak class (73% of its test patches below 90% purity, lowest mean purity 85.58%), even though purity does not predict errors overall (Phase 9–10, §10.2). The correct statement is narrower than either the naive or the contrarian reading.
- "Six models land between 0.9455 and 0.9673, so the ceiling is in the features" — the spread argument is plausible but the ablation is the evidence; carry the ablation.
- The val set is presented as a validation split but is never used for any decision; a reviewer will ask why it exists. Either use it (for selection — see D-6) or say plainly it is a held-out diagnostic.

## 2.5 Potential rejection reasons (statistical/methodological)

1. **No uncertainty quantification** on the headline in a paper whose entire contribution is a measured accuracy — this alone would draw a major-revision verdict from most statistical reviewers.
2. **Test-set selection undisclosed** — if a reviewer notices cell 31 selects on test accuracy (it is in the notebook, in plain sight), the paper's credibility on all other claims drops.
3. **Stratified CV on spatially clustered data** — a spatial-statistics reviewer will treat this as the paper's central methodological error, and the 2-point grouped-CV gap gives them the number to prove it.
4. **Claiming generalisation from a single undated, single-source-labelled test set** — a domain-aware statistical reviewer will reject the generalisation framing even if they accept the number.

## 2.6 Required corrections (statistical/methodological)

1. Add Wilson CIs (test accuracy) and bootstrap CIs (macro-F1, per-class F1) everywhere the headline appears; relabel the CV "±" as a fold SD.
2. Disclose test-set selection and report grouped CV 0.9390 as the unbiased generalisation estimate.
3. Add the trivial-baseline row to §7.1.
4. Reword the four overreaching sentences (R2-M4, R2-M6) and scope the headline to what was measured.
5. Report the ResNet-18 comparison as "statistically indistinguishable" — the fine-tuned 0.9700 lies inside the Wilson CI [0.944, 0.981], and its test n/split are not stated on the Kaggle page, so no formal test against it is possible at all (Phase 5–6, §5.1).

---

# REVIEWER 3 — Domain Expert & Journal Editor
## (Research contribution, novelty, literature coverage, domain relevance, scientific significance, limitations, writing quality, journal suitability)

**Recommendation: Major revision; the paper is publishable only if reframed to its actual (narrow, dataset-scoped) contribution. I would desk-reject the current framing at a general remote-sensing journal and send the reframed version out for review at a methods/benchmark venue.**

## 3.1 Major concerns

### R3-M1. The contribution is narrow and the paper must say so — the current framing invites rejection for overclaiming
The verified novelty assessment (Phase 4) is clear: algorithmic innovation **weak** (off-the-shelf XGBoost/SVM/RF, textbook regularisation), architectural innovation **none**, domain contribution **weak**, generalisation **weak**, explainability **weak** (potential only). The single **strong** dimension is dataset-specific: the first classical-ML / handcrafted-feature result on this one 2,500-image Kaggle dataset (zimransohail, published 30 Oct 2026), where the only published results are three ResNet-18 numbers from the dataset owner. Everything else is moderate (methodological rigour, feature-recipe measurement, validation hygiene, practical CPU-only advantage) or weak. The paper as written does not consistently hold this scope: the title and abstract are appropriately narrow, but §4 claims "a leakage-free handcrafted pipeline" as if it were a general methodological advance, §8 claims the ceiling is in the features as if it were a general property of land-cover classification, and the "Pakistan" framing implies a national mapping contribution that the work does not make (it classifies curated patches; it does not map Pakistan, has no cross-region test, and covers 5 of 11 classes). A domain reviewer who knows the literature will read the Lahore 2026 paper (U-Net++ beats the best XGB by 24.82 mIoU points where spatial structure matters), Joshi et al. 2021 (HLAC+SVM 89.35% vs DL 98.69% on EuroSAT), and Seydi et al. 2024 (XGBoost 87% vs HSK-CNN 94%) and conclude, correctly, that this project's near-parity with ResNet-18 (one test image) is a property of *this* patch task — 5 classes, ≥70% purity, colour-separable, 640 m patches — not a general claim that handcrafted ML rivals deep learning. **Required:** reframe the contribution throughout to the dataset-scoped benchmark + diagnosis + cost claim, using the one-sentence contribution in Phase 4, §4.4 (quoted in §3.6 below). Delete or scope every broader phrasing listed in Phase 4, §4.3.

### R3-M2. The literature coverage is thin and the reference section is not a reference section
REPORT §11 lists five prose bullets naming tools and the dataset — no author, title, year, venue, DOI or URL for anything. The ResNet-18 baseline numbers appear in §2/§3/§8 with only "previously reported" and no source line, even though their source (the Kaggle dataset page) was verified. The dataset itself is never cited by author (Zimran Sohail) or slug except in §12 download instructions. There is no citation for ESA WorldCover or Copernicus, whose attribution is legally required (see R3-M3). And the paper's own prior-work section (§3) cites a "prior notebook (ResNeXt50 embeddings + logistic regression)" with no author, title or link — Phase 4 attempted to verify it with four targeted searches and found **no trace**; Phase 7–8 likewise could not verify it. As an editor I would return the manuscript for this alone: a paper cannot cite work its reviewers cannot locate. **Required:** build a real reference list (dataset page with author/slug/CC BY 4.0; WorldCover product + validation report; the Lahore 2026, Sensors 2022, EuroSAT, Joshi, Seydi and spatial-CV papers the audit actually read — Phase 4, §6); add a source line for the ResNet-18 numbers; and either verify the DeLong notebook via Kaggle's Code tab in a live browser or soften §3 to "a prior embedding-baseline notebook" with no author claim. Never invent a link.

### R3-M3. The licence/attribution gap is a publication blocker, not a formatting issue
The dataset is published under **CC BY 4.0** (attribution required), plus Copernicus Sentinel attribution ("Contains modified Copernicus Sentinel data") and ESA WorldCover attribution (CC BY 4.0). Neither README nor REPORT states any licence or gives any attribution, and the verification log records this as deliberate under the project's standing no-attribution rule (Phase 2, §7, HIGH finding). That rule and the licence directly conflict. As an editor, I cannot publish a paper built on a CC BY 4.0 dataset that does not attribute it; most journals' data-availability checks would flag it before review. **Required:** a user/coordinator ruling (DECISION-REQUIRED item D-4) and, subject to that ruling, a minimal attribution line naming the dataset, author Zimran Sohail, ESA WorldCover and Copernicus, with the CC BY 4.0 licence. Do not add or withhold attribution silently — the ruling must come from the user. Until it is resolved, the paper is not submittable.

### R3-M4. The paper's most honest finding is buried: 0.9673 vs ResNet-18's 97.00% is a tie, and the tie is the story
The difference at 64×64 is exactly one test image (355 vs 356 correct); at 128×128 the project leads by exactly one image (357 vs 356). The Wilson intervals overlap almost completely ([0.944, 0.981] vs [0.947, 0.983] for the implied ResNet count) (Phase 4, §4.2). Any sentence claiming to "beat" or "lose to" ResNet-18 on accuracy is statistically illiterate; the correct statement is "statistically indistinguishable". The paper mostly gets this right (§2, §8) — credit where due — but the framing still centres on the accuracy number rather than on what is actually interesting: a 48-feature CPU-only model with no pretraining matches a fine-tuned 45 MB ResNet-18 on this task, and the audit shows *why* (colour carries the signal; the task is colour-separable). The paper should lead with the cost/interpretability parity claim, not the accuracy number, and should explain the outlier status honestly: on EuroSAT the same kind of handcrafted approach trails DL by 9–28 points; here it does not, because the task is easier. **Required:** make "statistically indistinguishable from fine-tuned ResNet-18" the headline comparison everywhere, and add the one-paragraph explanation of why this task (not handcrafted features in general) produces near-parity.

### R3-M5. No domain validation: the paper reports agreement with WorldCover, not land-cover mapping
There is no independent validation of any kind — no field survey, no photo-interpretation check, no second product, no comparison against any reference map (Phase 9–10, §9.6). The 6 WorldCover classes excluded from the task (Shrubland, Grassland, Herbaceous Wetland, Mangroves, Snow/Ice, Moss/Lichen) are never mentioned, let alone justified — and they matter: Tree↔Cropland (3 errors) and Cropland→Bare (2 errors) are exactly the boundaries where the missing Shrubland and Grassland classes would sit, so a patch that is really shrubland has nowhere to go except into one of the five classes. There are no acquisition dates, seasons, tile IDs or cloud-cover values, so seasonal robustness is untestable — and Cropland vs Tree Cover is exactly the confusion seasonality would move. The paper never states any of this as a limitation in one place. **Required:** a consolidated Limitations section (new) covering: single-source labels with no independent validation; 5-of-11 classes with the exclusion stated and justified; undated imagery with no seasonal test; interpolation-only generalisation (province-sized geo-groups); clean-patch selection bias (≥72% purity); n=367 test set. The disclosure wording is proposed in §5.4.

### R3-M6. The "interpretable / explainable" claim is undemonstrated
"48 interpretable features" appears as a headline virtue, but the project runs no SHAP values, no permutation importance, no per-class feature analysis (REPORT §10 item 6, explicitly not done), and no decision-path inspection (Phase 4, §3G). The Lahore 2026 paper — the closest Pakistan-domain comparator — runs SHAP on XGB and Grad-CAM on its CNNs and can say what its models rely on; this paper cannot. Interpretability of *inputs* is not interpretability of *decisions*: a 48-number vector is auditable in a way a ResNet-18 is not, and that design property is defensible — but as a demonstrated contribution it is undone work. **Required:** either run SHAP/permutation importance + per-class top features (the audit ablation already shows colour indices are the most valuable group — a per-feature analysis would complete this) or downgrade every "interpretable/explainable" claim to a design property ("auditable inputs; model-level explanation not yet performed").

### R3-M7. The provenance claim in §12 is false, and it contradicts §8
REPORT §12 (last bullet): *"Every number in this report comes from the notebook's stored outputs or from that file."* False as written (Phase 7–8, D-01, Major): the ResNet-18 baselines, sensor/patch facts and the DeLong mention come from the Kaggle dataset page; the CV folds/std came from a 6 Dec 2026 verification re-run, which §8 itself discloses — so §8 and §12 contradict each other. An editor who spots an internal contradiction in the reproducibility section will doubt the reproducibility section. **Required:** replace with an accurate provenance statement (notebook outputs + `results_summary.csv` for modelled numbers; Kaggle dataset page for baselines and sensor/patch facts; 6 Dec re-run for CV folds/std).

## 3.2 Minor concerns (domain / writing)

- **R3-m1. "100% ready"** (REPORT §6) — see R1-m2. Reword to state the facts: 0 removed; all modelled columns complete; `sampling_region` 63.9% missing (unused as a feature); imagery undated; labels unvalidated.
- **R3-m2. Figure/table numbering.** Tables have no "Table N" labels and fig08 appears in the text before fig07 (Phase 7–8, §2.1, D-13). Cosmetic; numbering follows notebook cell order, which is self-consistent — but a journal will want numbered tables and figures in document order.
- **R3-m3. fig02 has no Pakistan outline** — the "map" is a lat/lon scatter only (Phase 7–8, F-02a). A boundary outline would let a reader verify the shape is Pakistan. Cosmetic enhancement.
- **R3-m4. Accuracy "0.97" vs "0.9673"** in §7.2 (Phase 7–8, D-06) — 2-dp vs 4-dp inconsistency in the same report. Standardise on 4 d.p. for the headline table.
- **R3-m5. `data/` vs `download` path** in §12 (Phase 7–8, D-11) — clarify in one clause that the GitHub package reads from `data/` and the original Kaggle notebook from `download/`.
- **R3-m6. The demo (§9) is honestly caveated** — credit: the single-class caveat is stated in both REPORT and README. Keep the caveat; adopt the corrected 3-class demo.
- **R3-m7. Verification-log errors must not propagate.** `verification_log.md` §4 wrongly attributes the 0.9728 to the exp1 `XGBoost_128` model (300 trees, depth 6; that model scored 0.9755) — the 0.9728 is the notebook cell-35 regularised model (Phase 7–8, §2.4). Do not copy the log's sentence into the paper. The log's "no stale literals" claim is also contradicted by Phase 3.
- **R3-m8. Writing quality overall is good.** The report's honest moves are genuine and unusual for a student project: it states plainly that it does not beat ResNet-18, discloses the single-class demo, reports the purity-band result that cuts against its own hypothesis, and discloses the two-128-splits trap. The revision should preserve that voice — it is the paper's best asset with reviewers.

## 3.3 Missing experiments (domain)

1. **Leave-one-region-out / region-stratified evaluation** (using lat/lon-derived regions) — the single experiment that would most strengthen the domain contribution (Phase 4, §4.5 item 5). (DECISION-REQUIRED D-5.)
2. **Independent label check** (stratified sample, second product or photo-interpretation) — the only route to a ground-truth claim (Phase 9–10, §9.6).
3. **Small CNN on the same grouped splits** (REPORT §10 item 2) — would test whether the handcrafted ceiling is real or an artefact of not trying a learned model on these splits. (DECISION-REQUIRED D-3.)
4. **SHAP / permutation importance + per-class top features** (REPORT §10 item 6) — converts the interpretability claim from potential to result.
5. **Cost measurement** (training/inference time, model size vs ResNet-18) — converts the practical claim from assertion to result (Phase 4, §3J).

## 3.4 Weak arguments (domain)

- "Pakistan-wide benchmark" — the patches span Pakistan geographically (lat 23.862–36.327, lon 60.950–75.147), but the project does not map Pakistan, has no regional breakdown, and cannot say whether Balochistan, KP or Gilgit-Baltistan are represented (region labels cover only 902/2,500 patches). Geographic coverage is a property of the *dataset*, not a contribution of the *project* (Phase 4, §3F).
- "First XGBoost land-cover classifier for Pakistan" or any unqualified "first" — false. The defensible claim is the dataset-scoped one only (Phase 4, §4.1).
- "The ceiling is in the features" as a general statement — the ablation supports it *for this dataset and this feature set*; the literature shows the ceiling reopens on harder benchmarks (Phase 4, §2).

## 3.5 Potential rejection reasons (domain / editorial)

1. **Overclaiming the contribution** — the most likely desk-reject trigger. A general remote-sensing journal will compare this against the Lahore 2026 and EuroSAT literatures and find no general advance.
2. **No formal references and no dataset attribution (CC BY 4.0)** — a data-availability/licence failure can stop the paper before review.
3. **Unverifiable prior-work claim (DeLong notebook)** — a reviewer who searches for it and finds nothing will question the literature review as a whole.
4. **No independent validation + undated imagery + 5-of-11 classes** — individually disclosable, jointly a thin domain contribution if the paper claims more than a benchmark.

## 3.6 The strongest defensible contribution (one sentence, from Phase 4, §4.4 — use as the paper's framing)

> **On the 2,500-image Pakistan Sentinel-2 patch dataset (zimransohail), a 48-feature handcrafted colour/texture model with regularised XGBoost matches the published fine-tuned ResNet-18 baseline within one test image (96.73% vs 97.00% at 64×64; 97.28% at 128×128) using no GPU, no pretraining, and a leakage-checked geo-grouped evaluation — the first classical-ML benchmark on this dataset, with the per-class, purity-band, and resolution diagnostics the deep baselines never reported.**

## 3.7 Journal suitability (venues verified to exist via web search, 7 Dec 2026)

The paper is a dataset-scoped benchmark + methods note, not a general remote-sensing advance. Target venues accordingly, in order of fit:

1. **Remote Sensing (MDPI)** — *best fit / recommended target.* Publishes Sentinel-2 land-cover classification work routinely (e.g. land-cover classification with spectral–spatial features and random forest, *Remote Sens.* 2017, 9, 1274; automated Sentinel-2 land-cover mapping, *Remote Sens.* 2020, 12, 3523 — both found in search 7 Dec 2026). Open access, broad scope, accepts benchmark/methods papers with modest novelty if the evaluation is rigorous. Caveat: APC applies (MDPI open access); the paper's current thin literature review and missing CIs would still draw major revision here. **Fit after revision: good.**
2. **Geomatics (MDPI)** — *strong alternative, closest comparator venue.* Published the directly comparable Lahore 2026 study ("A Comparison of Machine Learning and Deep Learning Architectures with Explainable AI for Mapping Land Cover Using Sentinel-2 Satellite Data", *Geomatics* 2026, 6, 111) and other Sentinel-2 LULC machine-learning work (e.g. *Geomatics* 2025, 5(3), 29, RF/CART on Sentinel-2). Smaller, newer journal; a Pakistan-domain benchmark with an explainability angle fits its scope well. Caveat: same APC consideration as Remote Sensing; lower visibility than (1). **Fit after revision: good.**
3. **IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (IEEE JSTARS)** — *stretch target.* The field's main applied venue (IEEE GRSS, published since 2008, fully open access since 2025, impact factor ~5.3, ~10-week review target — verified via GRSS/IEEE pages 7 Dec 2026); its scope explicitly includes land-cover/land-use change monitoring from satellite data. The paper's rigour (grouped splits, full diagnostics) would be respected here, but the narrow dataset scope and absence of a general methodological advance make acceptance unlikely without the small-CNN comparison (D-3) and the grouped-CV revision (D-1) — JSTARS reviewers will demand both. **Fit after revision: possible but the hardest of the three; submit here only if D-3 is run and shows a genuine finding.**

**Venues NOT recommended:** *IEEE Transactions on Geoscience and Remote Sensing* (foundational/methodological bar too high for a dataset-scoped benchmark with no new method); any general ML venue (the method is off-the-shelf classical ML); a data journal (the dataset is not the authors' own — it is zimransohail's, CC BY 4.0).

**Recommended target venue: Remote Sensing (MDPI)**, after the MUST-FIX revision. Geomatics (MDPI) is the fallback if the authors prefer the venue that published the closest comparator study.

## 3.8 Required corrections (domain / editorial)

1. Reframe the contribution to dataset scope throughout, using the §3.6 sentence as the framing.
2. Build a real reference list; cite the dataset, WorldCover, Copernicus and the ResNet-18 source; resolve the DeLong claim (verify or soften).
3. Resolve the licence/attribution blocker by user/coordinator ruling (D-4).
4. Add a consolidated Limitations section with the §5.4 disclosure wording.
5. Correct the §12 provenance claim; standardise number formatting; fix §6 "100% ready".
6. Downgrade "interpretable" to a design property unless SHAP/importance is run.

---

# 4. Cross-reviewer agreement table

| Issue | R1 (Technical) | R2 (Statistical) | R3 (Domain/Editor) | Consensus |
|---|---|---|---|---|
| XGBoost/SVM tie presented as a win | M1 | (supports) | M4 | **Unanimous — must fix** |
| No CIs / CV "±" misread as CI | m (via M3) | M1 | (supports) | **Unanimous — must fix** |
| Test-set selection undisclosed | (supports) | M2 | (supports) | **Must fix** |
| Stratified, not grouped, CV | M3 | M5 (via grouped CV) | (supports) | **Must fix** |
| fig08 unreadable | M6 | — | (supports) | **Must fix** |
| Licence / no attribution (CC BY 4.0) | — | — | M3 | **Blocker — ruling required** |
| No formal references; false §12 provenance | (m) | — | M2, M7 | **Must fix** |
| DeLong notebook unverifiable | — | — | M2 | **Must fix (verify or soften)** |
| HOG contributes nothing | M7 | (supports via ablation) | — | **Must fix (drop or justify)** |
| 128 gain "real" / +0.0055 | M5 | (supports) | — | **Must fix** |
| No independent validation; 5/11 classes; undated | — | M6 | M5 | **Disclose as limitation** |
| Interpretability undemonstrated | M (weak argument) | — | M6 | **Must fix (run it or downgrade)** |
| No trivial baseline | — | M3 | — | **Must fix** |
| Small CNN not run | Missing exp. | — | Missing exp. | **Decision-required, not a blocker** |

No reviewer disputes any verified number. No reviewer found an arithmetic error in the report. The disagreement is only about *how much* the revision must include before resubmission: R2 would want to see the revised validation (grouped CV, selection disclosure) rather than wording alone, and R3 would desk-reject the current framing at a general journal. All three agree the work itself is sound and reproducible.

---

# 5. Consolidated Revision Plan for Phase 12

All reviewer feedback consolidated into one prioritised plan. Each item cites its source (reviewer concern and audit phase). **DECISION-REQUIRED** items change the research contribution or a reported estimate and need a coordinator decision (with scientific justification) before implementation — they are flagged, not silently prescribed. Items that only correct wording, provenance or presentation need no decision.

## 5.1 MUST-FIX — blocks submission (12 items)

| # | Item | Source | What to do |
|---|---|---|---|
| M-1 | **Licence / attribution — publication blocker.** Dataset is CC BY 4.0 (attribution required) + Copernicus + WorldCover attribution; project carries none. | R3-M3; Phase 2 §7 (HIGH) | Obtain the user/coordinator ruling (see D-4). Subject to the ruling, add a minimal attribution line naming the dataset, author Zimran Sohail, ESA WorldCover and Copernicus, with the CC BY 4.0 licence, in README/REPORT and any submission. Do not submit anywhere until resolved. |
| M-2 | **Regenerate fig08 (confusion matrix).** Values correct; title truncated, x-tick labels collide. | R1-M6; Phase 7–8 F-08a/F-08b | In the corrected notebook's cell 33: rotate x-tick labels (e.g. `rotation=30, ha="right"`), shorten the title (e.g. "Confusion matrix — XGBoost regularised (test, n=367)") or use `constrained_layout`; re-render and **verify visually** before shipping. Do not regenerate figures 01–07. |
| M-3 | **Correct the §12 provenance claim and build real references.** "Every number comes from the notebook…" is false and contradicts §8; §11 has no formal citation for anything. | R3-M7, R3-M2; Phase 7–8 D-01, D-09 | Replace the §12 bullet with an accurate provenance statement (notebook outputs + `results_summary.csv` for modelled numbers; Kaggle dataset page for ResNet-18 baselines and sensor/patch facts; 6 Dec 2026 re-run for CV folds/std). Build a real §11 reference list: dataset (author Zimran Sohail, Kaggle slug, CC BY 4.0), ESA WorldCover product + validation report, Copernicus Sentinel-2, Chen & Guestrin (XGBoost) and the audit-read papers (Lahore 2026 Geomatics 6, 111; Sensors 2022, 22, 8750; Helber et al. EuroSAT 2019; Joshi et al. 2021; Seydi et al. 2024; spatial-CV literature). Add a source line for the ResNet-18 numbers. Do not invent any citation. |
| M-4 | **Add uncertainty to the headline.** No CI anywhere; CV "±0.0113" is a fold SD misreadable as a CI. | R2-M1; Phase 5–6 §5; Phase 9–10 §10.3 | Everywhere the headline appears, add: test accuracy 0.9673, Wilson 95% CI [0.944, 0.981] (n=367); macro-F1 0.9677, bootstrap 95% CI [0.948, 0.984]. Label CV as "0.9598 (fold SD 0.0113)" — never in CI-like "±" notation without the label. Add per-class F1 bootstrap CIs to §7.2 (Cropland [0.900, 0.979] etc.). |
| M-5 | **Report the XGBoost/SVM tie honestly.** Tie-break on 0.0004 macro-F1 is noise (McNemar p=1.0). | R1-M1; Phase 5–6 §5.3 | Rewrite REPORT §2 and §7.1: both models 355/367 (0.9673); McNemar exact p = 1.0; paired-difference 95% CI [−0.0163, +0.0163]; XGBoost carried forward for practical reasons (feature importance, probability output), not because it beat SVM. |
| M-6 | **Disclose test-set selection; report grouped CV.** Best model selected on test accuracy (cell 31); screening pruned on test scores in exp1.py. Stratified CV 0.9598 vs grouped CV 0.9390. | R2-M2; R1-M3; Phase 5–6 §4.1, §6.2 | Add a disclosure paragraph (wording in §5.4). Report grouped CV (3-fold GroupKFold on the 32 training geo-groups: 0.9390, folds [0.9510, 0.8945, 0.9715]) alongside stratified CV 0.9598, with grouped CV as the generalisation estimate. **Implementation of the grouped-CV recomputation inside the final notebook is DECISION-REQUIRED (D-1)** — see below. |
| M-7 | **Adopt the Phase 3 corrected notebook as the submission notebook.** Original has hardcoded kNN/MLP rows, false "0 missing metadata" verdict, single-class demo, hardcoded narrative literals. | R1-M2, R1-m1, R1-m2, R1-m8; Phase 3 §2, §7 | Submit `58-corrected.ipynb` (re-executed clean, 164.9 s, zero errors, all headline numbers identical). Update REPORT §5 step 16 / §7.1 to state all eight rows are trained in-notebook. Preserve the 10-column `results_summary.csv` (the notebook overwrites it with a 6-column version when run in the project folder — Phase 3 §6). |
| M-8 | **Correct the five overreaching sentences.** | R2-M4, R2-M6; R1-m2; Phase 9–10 §9.7 | Reword per §5.4: (a) abstract neighbour-leakage sentence; (b) "leakage-free handcrafted pipeline" (§4); (c) "small real test gain" (§3/§7.3); (d) "remaining errors are real confusions, not noise" (§8); (e) "100% ready" (§6). |
| M-9 | **Resolve the DeLong prior-notebook claim.** Unverifiable after four targeted searches (Phase 4 §1.2) and two more (Phase 7–8 D-10). | R3-M2; Phase 4 §1.2; Phase 7–8 D-10 | Either verify it via Kaggle's Code tab in a live browser (title + URL + score with test n/split) or soften REPORT §3 to "a prior embedding-baseline notebook" with no author, method or score claim. Never invent a link. |
| M-10 | **Scope the novelty/contribution claims to the dataset.** Broader phrasings are false (Phase 4 §4.3). | R3-M1, R3-M4; Phase 4 §4.3–4.4 | Delete/scope: "100% worldwide novelty"/"first ever" without the dataset qualifier; "beats deep learning"; "novel features/algorithm/architecture"; "interpretable/explainable model" as a result; "generalisable/robust across Pakistan"; accuracy "against ground truth". Frame the paper on the §3.6 one-sentence contribution. Present the ResNet-18 comparison as "statistically indistinguishable" (0.9700 inside Wilson CI [0.944, 0.981]; ResNet test n/split unstated, so no formal test is possible). |
| M-11 | **Correct the 128 gain: +0.0055 → +0.0054, and "not significant".** Exact gain is 2/367; McNemar p=0.625; CV flat. | R1-M5; Phase 5–6 §2.4; Phase 9–10 §10.5; Phase 7–8 D-02 | Change all three occurrences (§3, §7.3, §10 item 4) to "+0.0054 (2 images), not statistically significant (McNemar p = 0.63); CV unchanged (0.9598 → 0.9592)". Note the substantive conclusion stands and is strengthened: 64×64 already captures essentially all the signal. |
| M-12 | **Add the trivial baseline; scope "Best CV overall"; disclose unreported exp1 rows.** | R2-M3; R1-m4; Phase 9–10 §10.1; Phase 7–8 D-07 | Add to §7.1: majority class 0.2180 (80/367), uniform random 0.2000 (model = 95.8% error reduction vs majority). Change "Best CV overall" to "Best CV among the 8 reported models". Add one line in §7.3 noting `exp1_results.csv` also holds a default-XGBoost 128 run (test 0.9755) and a C=10 SVM run (CV 0.9706) outside the "same model" comparison, so 0.9728 is not mistaken for the best 128 number the project ever produced. |

## 5.2 SHOULD-FIX — materially strengthens the paper (10 items)

| # | Item | Source | What to do |
|---|---|---|---|
| S-1 | **Include the feature-group ablation table.** The audit ablation is the evidence for "ceiling is in the features"; the paper currently asserts it without one. | R1-M7; Phase 5–6 §3.2; Phase 9–10 §10.4 | Add the table: colour only 0.9455 / texture only 0.8038 (LBP 0.7520) / shape only 0.6894 / colour+grey 0.9455 / no-HOG 0.9673 / no-colour-indices 0.9373 / all 48: 0.9673 (XGBoost reg.; SVM shows the same pattern). State the honest summary: "28 colour features do almost all the work; 20 texture/shape features add ~2 points; HOG adds nothing." Note the caveat that the ablation reuses the test set that selected the model, so absolute values inherit the selection bias while group *differences* remain informative. |
| S-2 | **Per-feature importance + per-class top features.** Answers REPORT §10 item 6; converts the interpretability claim from potential to result. | R3-M6; Phase 4 §3G; Phase 5–6 §7 item 6 | XGBoost gain + permutation importance on val, top ~10–15 of 48 with values; per-class analysis of which features separate Tree Cover from Cropland. Add the feature-importance chart (Phase 7–8 §1.5 item 1 — highest-value missing figure). |
| S-3 | **Add a consolidated Limitations section.** | R3-M5; Phase 9–10 §9.6, §10.7 | New section using the exact disclosure wording in §5.4 (single-source labels, 5/11 classes, undated imagery, interpolation-only generalisation, clean-patch bias, n=367). |
| S-4 | **Fix the scaler-in-CV leakage.** Scaler fitted on all 1,766 train rows before CV for LR/SVM/kNN/MLP. | R1-M4; Phase 5–6 §4.1 item 2 | Put `StandardScaler` inside a `Pipeline` so each CV fold fits it on its own training part; recompute the four scaled models' CV numbers. (Small effect expected; part of the D-1 grouped-CV re-run.) |
| S-5 | **Add CV variability to fig07.** | Phase 7–8 F-07b | Shade ±1-std bands around the CV curve using the per-fold scores already computed in cell 32 (`val_scores`). Cheap; do it as part of the fig08 regeneration pass. Optionally use a 0–1 y-axis (F-07a) so the CV rise is not visually exaggerated. |
| S-6 | **Add a model-comparison chart.** | Phase 7–8 §1.5 item 3 | Grouped bar chart of test accuracy (with CV as secondary bars) for the 8 models — makes the SVM/XGBoost tie visible at a glance. Optional but high value for reviewers. |
| S-7 | **Pin library versions in §12.** | R1-m6; Phase 7–8 D-12 | Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, scikit-image 0.26.0, pandas 3.1.1, matplotlib 3.11.2, Pillow 13.0.0 (Phase 3 re-execution environment). |
| S-8 | **Define the §8 gap sign; standardise number formatting.** | R2-m1; R3-m4; Phase 7–8 D-05, D-06 | Write "Gap (CV − test): −0.0075" or "test exceeds CV by 0.0075". Use 0.9673 (4 d.p.) in the §7.2 accuracy row instead of 0.97. Clarify `data/` (GitHub package) vs `download/` (original Kaggle notebook) in one clause (D-11). |
| S-9 | **Quantify the practical (cost) claim.** | Phase 4 §3J; Phase 5–6 §7 | One paragraph: training/inference time, model size, memory vs ResNet-18 (full notebook re-runs in ~3 min CPU-only; model is kilobytes of trees vs ~45 MB of ResNet-18 weights — verify the ResNet size before printing it). Converts "CPU-only, no GPU, no pretraining" from assertion to result. |
| S-10 | **Run the non-aligned 128 split (REPORT §10 item 4).** | Phase 5–6 §3.3 A2; Phase 9–10 §10.7 | Same model on the standard 128 version (1,749/375/376) — separates "resolution" from "split". Cheap; report test + CV per split. |

## 5.3 NICE-TO-HAVE (7 items)

| # | Item | Source |
|---|---|---|
| N-1 | Pakistan country outline / basemap on fig02 (currently a lat/lon scatter only). | Phase 7–8 F-02a |
| N-2 | Filenames of the five sample patches in the fig03 caption (currently not identified). | Phase 7–8 F-03a |
| N-3 | Value labels on the fig05 excess-green bars; numeric annotations in the fig06 heatmap cells. | Phase 7–8 F-05a, F-06a |
| N-4 | Number all tables ("Table 1/2/…") and keep figure numbers in document order (fig07 before fig08 in the text). | Phase 7–8 §2.1, D-13 |
| N-5 | Per-class precision/recall/F1 chart and purity-band accuracy chart (tables are complete; charts are optional). | Phase 7–8 §1.5 items 4, 6 |
| N-6 | Specify "recall" when calling Tree Cover the weakest class (lowest recall 0.9296, not lowest F1 — Cropland F1 0.9444 is lower); phrase Built-up as "perfect on this 68-image test subset". | R2-m3, R2-m4 |
| N-7 | One sentence on why a ViT was not pursued (data-hungry; 1,766 training images; would forfeit interpretability for no expected gain). Do not add a ViT experiment. | Phase 5–6 §2.2 |

**Explicitly NOT to do in Phase 12** (per Phase 7–8 §4 and Phase 5–6 §7): do not regenerate figures 01–07; do not change any computed number (every notebook-traced value is already exact); do not add ROC/PR curves (no probabilities saved; several models lack them without refitting — a new experiment, not an audit fix); do not re-run fine-tuned ResNet-18 unless on the identical test split; do not add further classical models (LightGBM, CatBoost, ExtraTrees — expected gain ≈ 0); do not invent citations, links or a licence statement; do not copy `verification_log.md` §4's wrong 128-model attribution (0.9728 is the cell-35 regularised model, not exp1's XGBoost_128, which scored 0.9755).

## 5.4 CANNOT-FIX / DISCLOSE-AS-LIMITATION — with exact proposed disclosure wording

These cannot be fixed within this project (the data do not exist, or the fix is a new study). Each must appear verbatim-or-equivalent in the paper's Limitations section. **Do not soften these wordings in Phase 12 without a coordinator decision.**

| # | Limitation | Proposed disclosure wording (adapt to the paper's voice; keep the facts) |
|---|---|---|
| L-1 | **No independent validation of labels.** Labels are ESA WorldCover only; purity is a within-patch majority, not a correctness check. | "Labels are derived solely from ESA WorldCover (10 m global product, published overall accuracy ~75–84%) with a ≥70% within-patch purity filter. No independent ground-truth validation — field survey, photo-interpretation, or second land-cover product — was performed. Reported accuracy is therefore agreement with WorldCover labels on clean patches, not verified land-cover mapping, and the 12 test errors cannot be separated into model errors and WorldCover label errors." |
| L-2 | **Headline scope: clean patches, one test split, n=367.** | "The headline accuracy (0.9673, Wilson 95% CI [0.944, 0.981], n=367) is measured on high-purity (≥72%) 640 m Sentinel-2 RGB patches from the sampled parts of Pakistan, on a single test split. It supports no claim about arbitrary (unpurity-filtered) windows, other seasons or years, other countries, or held-out regions." |
| L-3 | **Geo-groups are province-sized: interpolation, not regional transfer.** | "The 50 geo-groups (median diameter ~134 km) are disjoint across splits, and no test patch lies within 2.3 km of a training patch, so the split prevents neighbour leakage at patch level. The groups are interleaved across the same national extent, however, so the test set measures spatial interpolation within covered territory, not extrapolation to a new region. No leave-one-region-out or region-stratified evaluation was run." |
| L-4 | **Undated imagery; no seasonal test.** | "The dataset provides no acquisition date, season, tile ID, or cloud-cover value per patch, and the Kaggle page states no date range. Seasonal or inter-annual robustness is therefore untested; Cropland vs Tree Cover — the main confusion — is exactly the boundary seasonality would move." |
| L-5 | **5 of 11 WorldCover classes; exclusion undocumented.** | "Only 5 of ESA WorldCover's 11 classes are present (Tree Cover 10, Cropland 40, Built-up 50, Bare/Sparse Vegetation 60, Permanent Water 80). Shrubland (20), Grassland (30), Herbaceous Wetland (90), Mangroves (95), Snow and Ice (70) and Moss/Lichen (100) are absent. The 5-class scheme therefore absorbs patches that would belong to the missing classes — most relevantly Shrubland and Grassland at the Tree↔Cropland and Cropland↔Bare boundaries, where the errors concentrate." |
| L-6 | **Purity-based selection = clean-patch bias.** | "Patches were selected for ≥70% label purity (observed minimum 72.1%); mixed/transition zones (urban fringes, forest edges, field boundaries) are systematically under-represented by design. Accuracy is therefore accuracy on clean patches, not on arbitrary 640 m windows of Pakistan." |
| L-7 | **Regional coverage only partially labelled.** | "Sampling region is blank for 1,598/2,500 patches (63.9%); only 902 patches carry a named region (Sindh 206, Lower Punjab 196, Upper Punjab 191, Central Punjab 158, Northern Pakistan 151). Whether Balochistan, Khyber Pakhtunkhwa and Gilgit-Baltistan are represented cannot be established from the region labels, and no region-stratified accuracy is reported." |
| L-8 | **ResNet-18 comparison is informal.** | "The fine-tuned ResNet-18 baseline (97.00%) is taken from the dataset page, which states neither its test-set size nor its split. No formal statistical comparison against it is possible; the reported 0.9673 (95% CI [0.944, 0.981]) is statistically indistinguishable from it, and the difference at 64×64 is one test image." |
| L-9 | **Test-set selection bias (mild).** | "The best model was selected on test accuracy and the screening variants were pruned using test scores, so the test estimate is the maximum over eight correlated evaluations and is mildly optimistic. The grouped cross-validation estimate (0.9390, 3-fold GroupKFold on the 32 training geo-groups) is the unbiased generalisation estimate and should be read alongside the test accuracy." |
| L-10 | **Licence (if the ruling is to disclose rather than attribute — otherwise M-1 governs).** | "The underlying dataset is published under CC BY 4.0. [Attribution as ruled — see M-1/D-4. If attribution is added, this item is closed; if the ruling is to proceed without it, the paper must state the licence and the basis for proceeding, and the coordinator must record the accepted risk.]" |

## 5.5 DECISION-REQUIRED — coordinator decision before implementation

These items would **change the research contribution or a reported estimate**. Each needs scientific justification and a coordinator decision; they are listed here, not prescribed. Phase 12 must not implement them silently.

| # | Item | What would change | Why it needs a decision | Reviewer/audit source |
|---|---|---|---|---|
| D-1 | **Switch the headline CV to GroupKFold (0.9598 → 0.9390) and recompute all CV numbers under GroupKFold + Pipeline scaler.** | A reported estimate changes by ~2 points; the "CV 0.9598" figure that appears in the abstract, §7.1 and §8 would be replaced or demoted. | It is the honest generalisation estimate, but it reframes the paper's second headline number and invalidates the stratified-CV comparisons (SVM "best CV", MLP 0.9700) as currently stated. The coordinator must decide whether grouped CV becomes the headline CV, is reported alongside, or is reported as a sensitivity analysis only. | R1-M3, R1-M4, R2-M2; Phase 5–6 §6.2 |
| D-2 | **Drop HOG from the feature set (48 → 40 features).** | The research contribution changes: the headline becomes a 40-feature model; the "48 handcrafted features" framing, title-adjacent claims and the cached feature tables change. | Removing HOG costs nothing on test (0.9673 unchanged, macro-F1 0.9676 vs 0.9677) and removes a dead-weight feature family — but it changes what the paper *is* (a 48-feature recipe vs a 40-feature recipe) and requires re-running the notebook end-to-end with the new feature definition, new cache, and re-verified numbers. Keeping HOG needs a justification (e.g. completeness, comparability with the published Kaggle notebook) rather than silence. | R1-M7; Phase 5–6 §3.2 |
| D-3 | **Add a small-CNN experiment (REPORT §10 item 2).** | New experiment; could change the paper's conclusion (if a from-scratch CNN beats 0.9673 on the same grouped splits, the "handcrafted ceiling" claim weakens; if it loses, the claim strengthens). | It is the single most informative follow-up and the experiment a JSTARS reviewer would demand — but it is new research, not a revision, and its outcome is uncertain (the page's from-scratch ResNet-18 scored 95.10%, below this project). The coordinator must decide whether Phase 12 runs it or leaves it as future work, and the paper must not strengthen the ceiling claim until it is run. | R1 §1.3 item 3; R3 §3.3 item 3; Phase 5–6 §3.3 A5 |
| D-4 | **Licence/attribution ruling (CC BY 4.0 vs the standing no-attribution rule).** | Determines whether the paper can be published at all, and what attribution text it carries. | Legal/compliance question, not a scientific one; the user/coordinator must rule. Options per Phase 2 §7: (a) add minimal attribution (dataset, author Zimran Sohail, ESA WorldCover, Copernicus, CC BY 4.0); (b) keep the rule and accept the licence-breach risk; (c) drop/replace the dataset. Do not decide this in Phase 12. | R3-M3; Phase 2 §7 (HIGH) |
| D-5 | **Leave-one-geo-group-out / leave-one-region-out evaluation.** | New validation; would replace the grouped-CV generalisation estimate with a stronger (likely lower) transfer estimate and could change the paper's generalisation claims. | It is the experiment that would most strengthen the domain contribution, but regions must be derived from lat/lon (sampling_region is 63.9% blank), it is a substantial new computation, and a poor transfer result would force a further narrowing of the claims. The coordinator must decide whether to run it in Phase 12 or disclose its absence (L-3). | R2-M5; R3 §3.3 item 1; Phase 9–10 §9.2 |
| D-6 | **Change the model-selection rule (select on val/CV, report test once).** | The "best model" could change: SVM has the best reported CV (0.9660) and the regularised forest has the best val (0.9455); XGBoost was selected on test. Re-selecting could change which model the paper carries forward. | The current rule (select on test) is the source of the selection bias (R2-M2). But val (n=367) is no larger than test and its groups are harder (val < test for every model), so val-based selection just moves the peeking to a different small set (Phase 5–6 §4.2). The coordinator must decide the selection rule for the final build — or decide to keep the current model and disclose the rule (L-9) instead. | R2-M2; Phase 5–6 §4.2 |
| D-7 | **Include audit-computed numbers (ablation table, calibration ECE/Brier) in the paper.** | Numbers not produced by the submitted notebook would enter the paper. | The ablation (§3.2 of Phase 5–6) and calibration (Phase 9–10 §10.6) were computed by audit scripts on the read-only feature CSVs, not by the notebook. Including them strengthens the paper, but they must either be re-run inside the final notebook (preferred — makes them reproducible) or labelled explicitly as audit-computed from a refit. The coordinator must decide which route, because it affects the provenance claim (M-3) the paper makes. | R1-M7; R2-m8; Phase 5–6 §3.2; Phase 9–10 §10.6 |

## 5.6 Revision effort estimate (for the coordinator)

- **MUST-FIX wording/provenance items (M-3, M-4, M-5, M-8, M-9, M-10, M-11, M-12):** text edits only; half a day. No new computation.
- **MUST-FIX figure/code items (M-2, M-7):** regenerate fig08 from the corrected notebook; adopt the corrected notebook. Under an hour of compute plus visual verification.
- **MUST-FIX blocker (M-1/D-4):** waits on the user/coordinator ruling; no work can substitute for it.
- **DECISION-REQUIRED recomputations (D-1, D-2, D-5, D-6):** each is a bounded re-run (GroupKFold CV ~minutes; HOG removal = full notebook re-run ~3 min + verification; leave-one-group-out = a new CV loop, hours of design + compute). Decide first, run second.
- **SHOULD-FIX additions (S-1, S-2, S-9, S-10):** ablation tabulation is copy-in of existing audit numbers (with the D-7 decision); per-feature importance and cost measurement are small new computations; the non-aligned 128 run is a single model fit.
- **New research (D-3 small CNN):** the only item that is a genuinely new experiment (design, train, evaluate on identical grouped splits, McNemar + CIs). Budget separately; do not block submission of the revised benchmark on it — the paper is submittable to Remote Sensing / Geomatics without it, and not submittable to JSTARS without it (see §3.7).

## 5.7 What a resubmission cover letter should say (draft, for the coordinator)

> "We thank the reviewers. The headline result is unchanged (XGBoost regularised test 0.9673, n=367) and reproduces exactly from a clean-kernel re-execution. The revision (1) reports the XGBoost/SVM result as a statistical tie (McNemar p=1.0) rather than a win; (2) adds Wilson and bootstrap confidence intervals to all headline figures and labels the CV spread as a fold standard deviation; (3) discloses that the best model was selected on test accuracy and reports the grouped cross-validation estimate (0.9390) alongside the stratified CV (0.9598); (4) includes the feature-group ablation, showing colour carries the signal and HOG contributes nothing [dropped/retained — per D-2 decision]; (5) regenerates the confusion-matrix figure; (6) replaces the reference section with formal citations including the CC BY 4.0 dataset attribution [per D-4 ruling]; and (7) scopes the contribution to the first classical-ML benchmark on this dataset, with a consolidated Limitations section covering single-source labels, 5-of-11 classes, undated imagery, and interpolation-only generalisation."

---

## 6. Sources and method note

- Every finding cited above is traceable to: Phase 2 (`phase2_dataset_audit.md`), Phase 3 (`phase3_code_audit.md` + `58-reexecuted.ipynb` + `58-corrected.ipynb`), Phase 4 (`phase4_novelty.md`), Phases 5–6 (`phase5_6_model_validation.md` + `phase5_6_compute.py` + `phase5_6_ablation.csv`), Phases 7–8 (`phase7_8_graphs_consistency.md`), Phases 9–10 (`phase9_10_domain_robustness.md` + `phase9_10_compute.py`), and `github/REPORT.md` (read in full). No new computation was run in this phase; no number was invented.
- Journal venues in §3.7 were verified to exist via `browser.search` on 7 Dec 2026: *Remote Sensing* (MDPI) — land-cover/Sentinel-2 papers found at mdpi.com; *Geomatics* (MDPI) — the Lahore 2026 comparator paper (*Geomatics* 2026, 6, 111) and *Geomatics* 2025, 5(3), 29 found; *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing* — verified via IEEE GRSS pages (launched 2008, fully open access since 2025, impact factor ~5.3, ~10-week review target). No journal name was invented. APC/fee information is noted only where the search results stated it; fees were not independently verified and should be checked at submission time.
- No original project file was modified. No submission was made to Kaggle or GitHub. No Alg/ deliverables were created. This simulation does not guarantee acceptance.

*End of Phase 11 report.*

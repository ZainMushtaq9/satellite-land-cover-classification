# Code Audit — Project 58: Satellite Land Cover Classification (Pakistan, Sentinel-2)

- **Project:** 58 — Satellite Land Cover Classification (Pakistan, Sentinel-2)
- **Sources:** Phase 3 code audit (`working/58/phase3_code_audit.md`, 7 Dec 2026) and Phase 12 verification log (`working/58/final/phase12_verification_log.md`).
- **Originals:** READ-ONLY throughout — nothing under `~/workspace/kaggle-original/58-satellite-land-cover/` was edited, overwritten, or deleted. Nothing was submitted to or modified on Kaggle or GitHub.
- **Environment (re-execution):** `~/workspace/venv_nb/bin/python`, Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, scikit-image 0.26.0, pandas 3.1.1, matplotlib 3.11.2, Pillow 13.0.0, SciPy 1.18.1.

## 1. Verdict

The notebook is **sound and fully reproducible**: clean-kernel Run All passes with zero errors and reproduces every stored text output and every figure byte-for-byte, and every headline number in the original report matches exactly (XGBoost regularised test 0.9673, CV 0.9598, macro-F1 0.9677; 128×128 test 0.9728; demo 3/3). No missing imports, undefined variables, wrong paths, wrong targets/features, invalid transforms, wrong model/validation/metric logic, deprecated calls, wrong seeds, or manually inserted outputs were found. **9 issues** were found in the original notebook, all in narrative/verdict print strings or in provenance, none of which changes any computed number: **2 moderate, 4 low, 3 trivial**. A corrected notebook was built (only justified fixes, still 0 markdown / 0 comments) and re-executed clean — it reproduces all headline numbers exactly.

## 2. The 9 Phase 3 issues and their fixes

Severity: **M** = moderate (wrong claim / not reproducible from the notebook), **L** = low (fragile or unrepresentative but numerically correct), **T** = trivial (hygiene).

| # | Cell | Original code (short quote) | Problem | Fix in the corrected / final notebook | Test result |
|---|---|---|---|---|---|
| 1 | 0 | `import json` | **T — unused import.** `json` occurs once in the whole notebook (the import itself); never used. | Removed the import. | Corrected notebook runs clean; no behavioural change. |
| 2 | 0 | `warnings.filterwarnings("ignore")` | **T — warnings globally suppressed.** Hides any deprecation/future warning from sklearn/xgboost/skimage, so a future library upgrade could break silently. No warning is currently being hidden that affects results (re-execution produced no errors). | Left as-is (removing it would only add warning noise; no result changes). Noted for the final build. | — |
| 3 | 15 | `print("noise verdict: ... (mean 250.6-254.8, std 1.5-10.6, not blank) ...")` | **L — verdict numbers not computed by the cell.** The cell computes only mean brightness per image; per-image std is never computed, so the "std 1.5-10.6" range is asserted, not derived. Externally verified true: recomputed per-image std range over the 10 near-white images is 1.445–10.554 (rounds to 1.5–10.6). | Corrected cell computes per-image std in the loop, prints it per image, and derives the verdict range from the computed values (combined over both versions, 2 d.p.: mean 250.55–254.81, std 1.45–10.55). | Corrected run prints the derived range; matches the independent recomputation exactly. |
| 4 | 22 | `print("EDA verdict: dataset is 100% ready - 0 missing metadata values, ...")` | **M — false claim, contradicted by the notebook's own output.** Cell 5 shows `sampling_region` missing in 1,598/2,500 rows (63.92%). The verdict's "0 missing metadata values" is wrong. All *modelled* columns do have 0 missing values, so the modelling is unaffected — the sentence is wrong, not the analysis. | Corrected verdict states the fact: sampling_region missing 1,598/2,500 (63.9%), not used as a feature; every modelled column has 0 missing values. | Corrected run prints the true counts, computed from the metadata. |
| 5 | 23 | `if len(cached) == len(inv) and set(cached["image_id"]) == set(...)` | **L — weak cache validation.** Only row count + image_id set are checked; split/class columns and feature values are not verified, so a stale or mismatched cache would be silently trusted. `build_features` also writes the cache CSV into the working directory. Mitigated in practice (see test result). | Left as-is (no code change justified: the cache on disk is verified correct; adding a full re-hash would defeat the cache's purpose). Flagged as a standing fragility. | Cache integrity verified independently: fresh `extract_features` on 6× 64×64 + 1× 128×128 sample images matches cached values with **max abs diff 0.0**; feature count is 48 in both files. |
| 6 | 25–30 | `f1 = f1_score(yte, model.predict(Xte_in), ...)` inside `validate()` | **T — redundant recomputation.** `model.predict(Xte_in)` is called three times per model (test accuracy, F1, and again inside the f1 call). Cosmetic only; no result impact. | Left as-is. | — |
| 7 | 28, 30, 31, 33, 35 | `print("before fix (default forest): train 1.0000, CV 0.9581, ...")`, `print("3-fold CV on the 1766-image train set: 0.9598")`, etc. | **L — hardcoded narrative literals.** The before/after, best-model, tie-break, best-CV and 64×64 comparison lines are literal strings, not derived from the computed `results`/`comp` tables. All were verified to match the computed values exactly in re-execution, so they are accurate — but if any upstream number changed, the narrative would silently disagree with the computed output. | Corrected cells derive every such line from `results` / `comp` (e.g. cell 28 uses `results[2]`/`results[3]`; cell 33 uses `results[5]["cv"]`; cell 31 computes best test / tied models / best CV from `comp`). | Corrected run reproduces the original wording **exactly** for cells 28, 30, 31, 33. Cell 35 differs only in the gain: +0.0054 instead of +0.0055 (full-precision subtraction, 2/367). |
| 8 | 36 | `summary_rows.append({"model": "kNN_k5_screening", "train": 0.9660, "cv": 0.9479, ...})` (same for `MLP_screening`) | **M — hardcoded results from outside the notebook.** Neither kNN nor MLP is trained anywhere in the notebook; the two rows are literals written into `results_summary.csv` alongside computed rows, with no in-notebook provenance. The values are **not fabricated**: they are exact 4-d.p. roundings of `exp1.py` / `exp1_results.csv` (kNN 0.96602/0.94791/0.89101/0.93188/0.93304; MLP 1.00000/0.96999/0.94550/0.95640/0.95666). But the notebook alone cannot reproduce them. Note also `exp1.py`'s regularised forest (max_depth 12, min_samples_leaf 2) differs from the notebook's (10/5), so exp1 is not a 1:1 mirror of the notebook. | Corrected cell 36 trains both models in the notebook with the exp1 hyperparameters (`KNeighborsClassifier(5)` and `MLPClassifier((128, 64), max_iter=500, random_state=42)`, both on the scaled features via the existing `validate()`), and writes the computed rows. Imports added to cell 0. | Corrected run reproduces the exact same 4-d.p. values (kNN 0.9660/0.9479/0.8910/0.9319/0.9330; MLP 1.0000/0.9700/0.9455/0.9564/0.9567). `results_summary.csv` is now fully reproducible from the notebook. |
| 9 | 37 | `demo_idx = [0, 1, 2]` | **L — unrepresentative demo.** Test rows are stored class-by-class, so indices 0–2 are all Bare_Sparse_Vegetation. "3 of 3 correct" is a single-class demo. It reproduces exactly, but proves little. | Corrected demo picks the first test sample of the first three classes (indices 0, 78, 146 — Bare_Sparse_Vegetation, Built_Up, Cropland). | Corrected run: 3 of 3 correct across three classes (sample 0 Bare ✓, 78 Built_Up ✓, 146 Cropland ✓). Headline "demo 3/3" preserved. |

### Cells checked with NO issues (25-item sweep, Phase 3)

Cells 1–14, 16–21, 24–27, 29, 32, 34: imports all used except `json` (cell 0); no undefined variables; paths resolve (`download/` root detection works, falls back correctly); targets/features correct (48 features = 18 channel stats + 6 colour indices + 4 grey stats + 10 LBP-hist bins + 8 HOG means + 2 Sobel stats — count verified against the returned vector length); scaler fit on train only (cell 24); CV is 3-fold stratified on the train split only (cells 25, 32, 35); metrics correct (accuracy + macro-F1 on the held-out test; classification report + confusion matrix consistent with the recomputed matrix); seeds consistent (`SEED = 42` everywhere, incl. `StratifiedKFold(shuffle=True, random_state=42)` and the LBP sampling RNG in cell 21); LBP uniform-share logic correct (uniform = values 0–8 of 0–9, non-uniform = 9); learning-curve `shuffle=True` correctly justified in the printed note (train rows are class-grouped); purity-band analysis correct (band (90,101) correctly includes purity = 100; merge on stripped `image_id` verified, 367 rows, 0 missing purity); no deprecated APIs under sklearn 1.9.1 / skimage 0.26.0 / xgboost 3.4.1; no hidden dependencies beyond the on-disk feature cache (verified exact, §3); no duplicate code of consequence; no manually inserted outputs (all stored outputs reproduce from a clean kernel).

Cell 33's confusion claims were verified separately (not an issue): Tree_Cover→Cropland = 3, Tree_Cover→Permanent_Water = 2, Cropland→Bare = 2, Built_Up = 68/68 — exact match against the recomputed confusion matrix.

## 3. Clean-kernel re-execution record (Phase 3, original notebook)

| Run | Result | Duration | Notes |
|---|---|---|---|
| Original, clean kernel (Run All) | PASS | 3 min 4 s | Exit 0, zero cell errors; 38 cells, execution counts 1–38. After normalising only timing strings and stream-block splitting, **0 real text differences** across all 38 cells and **0 image-byte differences** (all figure PNGs byte-identical). One benign difference: cell 18 runtime 1.2 s (stored) vs 2.3 s (re-run) — machine timing only. |
| Corrected notebook, attempt 1 | FAILED (environment, not code) | ~9 s | `FileNotFoundError: dataset root not found` — nbconvert sets kernel cwd to the notebook's folder (`working/58/`), where no `download/` exists. No project file touched. |
| Corrected notebook, attempt 2 | PASS | 185.4 s | ExecutePreprocessor API with kernel cwd = project folder. Zero cell errors. |
| Corrected notebook, attempt 3 (final) | PASS | 164.9 s | After a cell-15 refinement (combined-range verdict). Zero cell errors. This is the run whose outputs are in the delivered `58-corrected.ipynb`. |

**Side effect handled in every run:** cell 36 writes `results_summary.csv` into the cwd (the project folder). The on-disk file has 10 columns (incl. CV fold scores for XGBoost_regularised only, added by the 6 Dec verification re-run); the notebook writes 6 columns. The file was backed up before each run (`results_summary.csv.before-run`) and restored byte-identical afterwards; md5 verified after every run. No other original file is written by the notebook (feature caches are loaded, not rewritten).

## 4. Reproducibility comparison (original stored outputs vs clean-kernel re-execution vs REPORT.md)

| Metric | Original stored | Re-executed | REPORT.md headline | Delta |
|---|---|---|---|---|
| LogisticRegression — train / CV / val / test / macro-F1 | 0.9813 / 0.9632 / 0.9292 / 0.9455 / 0.9463 | identical | — | 0 |
| SVM_RBF_C1 — train / CV / val / test / macro-F1 | 0.9836 / 0.9660 / 0.9237 / 0.9673 / 0.9673 | identical | 0.9673 test (tie) | 0 |
| RandomForest_default | 1.0000 / 0.9581 / 0.9401 / 0.9510 / 0.9517 | identical | — | 0 |
| RandomForest_regularised | 0.9813 / 0.9507 / 0.9455 / 0.9537 / 0.9540 | identical | — | 0 |
| XGBoost | 1.0000 / 0.9621 / 0.9264 / 0.9646 / 0.9650 | identical | — | 0 |
| **XGBoost_regularised** | **1.0000 / 0.9598 / 0.9292 / 0.9673 / 0.9677** | identical | **0.9673 / 0.9598 / 0.9677 (n=367)** | **0** |
| XGBoost_regularised CV folds (REPORT.md §8, from 6 Dec verification re-run) | not printed by notebook | — | 0.9440, 0.9694, 0.9660, std 0.0113 | Independently recomputed in Phase 3: folds [0.9440, 0.9694, 0.9660], mean 0.9598, population std 0.0113 — **exact match** |
| 128×128 aligned — train / CV / val / test | 1.0000 / 0.9592 / 0.9319 / 0.9728 | identical | 0.9728 | 0 |
| Learning curve (train sizes 235→1177; CV 0.9377→0.9587) | as stored | identical | 0.9377→0.9587 | 0 |
| Purity bands: 90–101% / 80–90% / 72–80% | 0.9669 (n=242) / 0.9403 (n=67) / 1.0000 (n=58) | identical | — | 0 |
| Demo | 3 of 3 correct | identical | 3 of 3 | 0 |
| Confusion-matrix claims (cell 33) | TC→Cropland 3, TC→Water 2, Cropland→Bare 2, Built_Up 68/68 | recomputed matrix `[[76,0,1,1,0],[0,68,0,0,0],[2,0,68,0,0],[1,0,2,77,0],[0,0,3,2,66]]` — **exact match** | — | 0 |
| EDA counts (2500 images, 500/class, splits 1766/367/367, 50 geo-groups, 0 overlap, 0 duplicates, 0 corrupt) | as stored | identical | — | 0 |
| Feature cache integrity | — | fresh extraction vs cache, max abs diff **0.0** (6× 64×64 + 1× 128×128 samples); 48 features | — | 0 |

**Corrected notebook vs original (all other numbers):** every computed metric above is reproduced exactly by the corrected notebook. The only output differences from the original are in the five fixed cells (15, 22, 35, 36, 37) — see §2 rows 3, 4, 7, 8, 9. In particular, cell 35 prints **+0.0054** instead of +0.0055: the corrected code subtracts full-precision accuracies (357/367 − 355/367 = 2/367 = 0.00545 → 0.0054); the original subtracted the rounded 4-d.p. values (0.9728 − 0.9673 = 0.0055). The headline accuracies (0.9728, 0.9673) are unchanged; the corrected figure is the exact one.

## 5. GitHub-copy diff (original vs `github/58-satellite-land-cover-classification-github.ipynb`)

**5 cells differ in source; 0 cells differ in outputs** (all 38 cells' text outputs and all figure PNG bytes are identical between the two files).

| Cell | Difference (original → GitHub copy) | Assessment |
|---|---|---|
| 1 | `DATASET_SLUG = "zimransohail/..."` removed | Cosmetic; the slug is never used elsewhere in the notebook. |
| 2 | Candidates `["/kaggle/input/...", "download", "."]` → `["data", "."]`; fallback glob `/kaggle/input/**/…` → `**/…` | Kaggle→local path adaptation for the GitHub layout. No logic change. |
| 3 | Guard added: if a version dir is not staged, print "not staged locally …" and `continue` | Defensive only; with data present the output is identical. |
| 14 | Guards added: if `inv128` is empty, print "not checked - 128 images not staged locally" instead of comparing | Defensive only; with data present the output is identical. |
| 23 | Guard added in `build_features`: if the inventory is empty but the cache file exists, load the cache with a "(image folder not staged)" note | Defensive only; with data present the output is identical. Same weak cache validation as the original (see §2 row 5). |

No model, feature, metric or verdict code differs. The GitHub copy is a faithful port of the original for a no-images local layout.

## 6. Original-files integrity (Phase 3)

Pre-run md5s recorded in `pre_run_md5.txt` before any execution and re-checked after every run:

```
0b52aa48d524f49742fec19f5800b8e1  58-satellite-land-cover-original.ipynb
c67525e0f216d611d0e1fb72b31f75f1  features_64.csv
2c8b5ab082ae36a9ea71841a75f3c394  features_128.csv
3ea5367e50abda36870b557a5f177053  results_summary.csv
```

All four verified **OK** after the final run. The original notebook was never edited, overwritten or deleted; no file was submitted to or modified on Kaggle or GitHub.

## 7. Corrected-notebook verification (Phase 12 — the delivered final notebook)

The final notebook `58-final.ipynb` in this delivery folder was built from the Phase 3 corrected notebook (38 cells) by adding cells 38–44 (uncertainty, ablation, calibration, LOGO, feature importance, non-aligned 128 run, cost measurement — all computed in-notebook, still 0 markdown / 0 comments) and re-executing from a clean kernel. Phase 12 verification:

| Check | Result |
|---|---|
| Notebook format | 45 code cells, 0 markdown cells, 0 comment lines (verified programmatically) |
| Clean-kernel re-execution (delivered run, attempt 6) | PASS, 531.3 s, execution counts 1–45 sequential, 0 error outputs |
| Attempt history | (1) FAILED ~77 s — `TypeError: str.replace()` at cell 24, fixed in cells 24 and 43; (2) FAILED 314.5 s — `SyntaxError: unmatched ')'` at cell 40, fixed; (3) KILLED ~409 s by VM/runtime restart; (4) NO-START — exec script wiped by restart, recreated; (5) PASS 587.9 s but fig08 single-line title still truncated; (6) PASS 531.3 s after two-line-title fix — delivered |
| Figures | fig01–fig07 byte-identical to the clean-kernel re-execution of the original notebook and to `github/figures/`; fig08 regenerated (rotated x-tick labels, two-line title) and visually verified; fig09 new (XGBoost gain importance, top 15 of 48), visually verified |
| Report-number cross-check | 81 numeric spot-checks against the delivered notebook's outputs — all matched (except explained rounding/provenance items: CI rounding to 3 d.p., comma formatting, stratified fold scores from the 6 Dec 2026 re-run, exp1 screening rows from `exp1_results.csv`) |
| Originals after the delivered run | All four md5s OK after restoring the 10-column `results_summary.csv` from backup |

**One correction found in Phase 22 and applied in this delivery folder:** the single-fit time is **2.26 s, not 1.94 s**. REPORT-corrected.md §8 and the Phase 12 log state 1.94 s, but the delivered notebook's own stored output (cell index 44, execution count 45) prints "single fit on 1766 training images: 2.26 seconds". The Phase 22 paper uses 2.26 s everywhere; the Alg/ copy of REPORT-corrected.md in this folder is corrected to 2.26 s (see Verification_Checklist.md). The working/58/final/ source copy was not edited.

## 8. Open items / standing fragilities (not defects in the delivered notebook)

1. Cell 36 in either notebook overwrites the project's 10-column `results_summary.csv` with a 7-column version when run in the project folder (fold scores lost from the file, though preserved in REPORT-corrected.md §8 and reproduced in Phase 3). The final build preserves the 10-column file separately; the delivered notebook's own `results_summary.csv` output is not shipped in this folder.
2. The cache-validation weakness (cell 23) is a standing fragility, not a current defect — the cache on disk is verified exact (max abs diff 0.0).
3. The GitHub copy's cell-23 guard means a GitHub user without staged images silently trusts the feature cache; same caveat as (2).
4. `warnings.filterwarnings("ignore")` (cell 0) remains in the delivered notebook; no warning currently hidden affects results.

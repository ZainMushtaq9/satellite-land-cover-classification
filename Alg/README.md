# Project 58 — Satellite Land Cover Classification (Pakistan, Sentinel-2): Delivery Index

Final delivery folder for the Master Research Audit program, Phases 13–15 (7 December 2026).
This folder (`Alg/`) is the audited, final package for Project 58. Nothing in it was submitted
to or modified on Kaggle or GitHub. The original project files under
`~/workspace/kaggle-original/58-satellite-land-cover/` were never edited, overwritten, or deleted.

## Headline results (verified — see Verification_Checklist.md)

- **Model:** 48 handcrafted colour/texture features + regularised XGBoost (200 trees, max depth 4, reg_lambda 5.0), CPU-only, no GPU, no pretraining.
- **Test accuracy: 0.9673 (355/367), Wilson 95% CI [0.944, 0.981]; macro-F1 0.9677 (bootstrap 95% CI [0.948, 0.984]).**
- **Grouped CV (primary generalisation estimate): 0.9390** (3-fold GroupKFold on the 32 training geo-groups); stratified CV 0.9598 (fold SD 0.0113) is the secondary, optimistic comparison.
- **SVM RBF ties exactly** (355/367; McNemar exact p = 1.0) — XGBoost is the *reported* model for practical reasons (feature importance, probabilities), not the proven better model.
- **128×128 aligned: 0.9728** (+0.0054, 2 images; **not statistically significant**, McNemar p = 0.63; CV flat). Non-aligned 128 split: 0.9601 — the aligned gain is partly a split effect.
- **Dataset:** 2,500 Sentinel-2 RGB patches, Pakistan, 5 classes × 500, splits 1,766 / 367 / 367 on 50 geo-groups with zero overlap; labels are ESA WorldCover only (no independent validation).
- **Cost (measured):** single fit **2.26 s**; 367 test predictions 0.004 s; pickled model 1,291,001 bytes; full notebook re-execution 531.3 s CPU-only.
- **Scope:** the contribution is the first classical-ML / handcrafted-feature benchmark **on this dataset** — not a general claim about land-cover classification, not a Pakistan-wide map, and not accuracy "against ground truth".

## ⚠️ Licence placeholder — paper NOT submittable until the user rules

> [LICENCE/ATTRIBUTION — PENDING USER RULING: dataset is CC BY 4.0, attribution required; see Phase 2 audit]

The underlying dataset is published under **CC BY 4.0** (attribution required), with Copernicus Sentinel and ESA WorldCover attribution also required. No attribution is added anywhere in this package pending the user's ruling (coordinator decision D-4). The placeholder appears in the report, the paper (6 occurrences each in DOCX and PDF), and the audit documents. **Do not submit or publish the paper until the user rules.** No attribution was invented and nothing was silently omitted.

## Contents

| File | What it is |
|---|---|
| `58-final.ipynb` | Final notebook — 45 code cells, 0 markdown cells, 0 comments, clean-kernel executed (counts 1–45, 0 errors, 531.3 s). Byte-identical to `working/58/final/58-final.ipynb` (md5 `eb5c804b11e3dc4df16edd48c208383e`). |
| `Project_Final_Report.docx` | Final research paper (Phase 22) — 14 sections, ~12,000 words, 12 tables, 9 figures, 30 references. 443,324 bytes. |
| `Project_Final_Report.pdf` | Same paper as PDF — 35 pages A4, 9 unique embedded images. 525,605 bytes. |
| `REPORT-corrected.md` | Corrected report (Phase 12) — delivery copy with one correction applied: single-fit time **1.94 s → 2.26 s** (notebook cell index 44, execution count 45, prints 2.26 s). The `working/58/final/` source copy is unchanged. |
| `graphs/` | Figures fig01–fig09 (PNG). fig01–fig07 byte-identical to the clean-kernel re-execution of the original notebook; fig08 regenerated (two-line title, rotated x-tick labels) and visually verified; fig09 new (XGBoost gain importance, top 15 of 48). |
| `Literature_Review.md` | Critical synthesis of the 16 papers actually found and read in Phase 4, incl. the DeLong unverified note. |
| `Gap_Analysis.md` | Dataset-scope gap only (three unanswered questions, now answered; what the gap is not; remaining open gaps). |
| `Novelty_Assessment.md` | Novelty verdicts A–J; strongest defensible contribution statement; what is NOT novel. |
| `Code_Audit.md` | The 9 Phase 3 code issues + fixes; corrected-notebook verification; Phase 12 final-notebook verification. |
| `Statistical_Audit.md` | CIs, McNemar tests, grouped CV, LOGO, ablation, calibration, baselines; test-selection disclosure; the CV ±0.0113-is-a-fold-SD correction. |
| `Methodology_Audit.md` | Dataset, splitting, leakage controls, validation design, limitations (single-source labels, purity skew, no temporal test, 5/11 classes, province-sized groups). |
| `Reviewer_Simulation.md` | Phase 11 simulated peer review (three reviewers, all Major revision pre-revision) reproduced in full, with a delivery header recording what Phase 12 fixed. |
| `Verification_Checklist.md` | Phase 14 QC results per deliverable (PASS/FAIL with counts), the 1.94→2.26 correction record, licence status, and the Section 18 status recommendation. |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in this folder except itself (a file cannot contain its own hash). Verify with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`. |

## How to reproduce

1. Download the dataset (zimransohail/satellite-land-cover-classification, CC BY 4.0 — attribution pending, see above) into `data/` beside the notebook. In the original Kaggle notebook the data live under `download/`.
2. Open `58-final.ipynb` and run all cells top to bottom (clean kernel; ~9 min CPU-only in the audit environment: Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, scikit-image 0.26.0, pandas 3.1.1, matplotlib 3.11.2, Pillow 13.0.0, SciPy 1.18.1; all randomness seeded, seed 42).
3. The notebook was already executed clean from a clean kernel in Phase 12 (531.3 s, 0 errors); re-execution is **not** required to use this package, and was not repeated in Phase 14.
4. Note: running the notebook in the project folder overwrites `results_summary.csv` with the notebook's 7-column version; the original 10-column file (which carries the 6 Dec 2026 verification fold scores) is preserved separately and is not shipped here — the fold scores are in REPORT-corrected.md §8.
5. Verify integrity: `cd Alg && sha256sum -c SHA256SUMS.txt` (all files must report OK).

## Status

Recommended Section 18 status: **VERIFIED WITH LIMITATIONS** — see Verification_Checklist.md §6 for the justification (licence placeholder open + disclosed limitations; notebook executes clean and every headline number reproduces).

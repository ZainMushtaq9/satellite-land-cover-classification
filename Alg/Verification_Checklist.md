# Verification Checklist — Project 58: Satellite Land Cover Classification (Pakistan, Sentinel-2)

- **Project:** 58 — Satellite Land Cover Classification (Pakistan, Sentinel-2)
- **Phase:** 14 — Final Quality Control (Phases 13/14/15 worker, 7 December 2026)
- **Delivery folder:** `~/workspace/master-research-audit/Project_58_Satellite_Land_Cover/Alg/`
- **Sources verified against:** `~/workspace/master-research-audit/working/58/final/` (executed final notebook, figures, Phase 22 DOCX/PDF, REPORT-corrected.md, phase12_verification_log.md, phase22_build_log.md).
- **Method:** every check below was run programmatically against the Alg/ copies on 7 December 2026 (nbformat/AST/tokenize for the notebook; PIL for the PNGs; python-docx and PyMuPDF/`pdftotext` for DOCX/PDF; md5/sha256 for byte-identity). No check result below is asserted from memory.

## 1. Per-deliverable QC results

### Deliverable 1 — Final notebook: `58-final.ipynb` — PASS

| Check | Result |
|---|---|
| Opens (nbformat parse) | PASS — parses cleanly |
| Cell count / types | PASS — 45 cells, all code; **0 markdown cells** |
| Comments (programmatic count) | PASS — **0 comment tokens** (Python `tokenize`, all 45 cells, incl. inline comments); **0 docstring-expression statements** (AST check); 0 source lines containing `#` |
| Execution counts | PASS — 1–45 sequential, no gaps, no repeats |
| Error outputs | PASS — **0 error outputs** |
| Byte-identical to the executed final notebook | PASS — md5 `eb5c804b11e3dc4df16edd48c208383e`, identical to `working/58/final/58-final.ipynb`; size 652,284 bytes |
| Cost output (correction evidence) | PASS — cell index 44 (execution count 45, final cell) prints: "single fit on 1766 training images: **2.26 seconds**; predicting 367 test patches: 0.004 seconds (0.01 ms per patch). pickled fitted model size: 1291001 bytes (1260.7 KB); 200 trees, max depth 4." |
| Re-execution in this phase | **NOT performed, by design** — the notebook already passed a full clean-kernel run in Phase 12 (delivered run, attempt 6: PASS, 531.3 s, 0 errors; see Code_Audit.md §7). A re-execution is not required by the Phase 13/14/15 task and was not repeated here. |

### Deliverable 2 — `Project_Final_Report.docx` — PASS

| Check | Result |
|---|---|
| Opens (python-docx) | PASS — 186 paragraphs, 12 tables, 9 inline shapes |
| Sections | PASS — **14/14** numbered sections present (1. Title … 14. References), plus Data Availability |
| Figures embedded | PASS — **9** inline shapes |
| Figure captions | PASS — **9/9** ("Figure 1" … "Figure 9") |
| Table captions | PASS — **12/12** ("Table 1" … "Table 12") |
| References | PASS — **30** reference entries (`[1]` … `[30]`); in-text citations cover exactly [1]–[30] (ranges/lists expanded; CI brackets excluded from the parse) |
| Key numbers | PASS — the Phase 22 builder's key-number list (48 entries; see note below) has **0 missing** in the DOCX; McNemar p = 1.0 present |
| Single-fit time | PASS — "2.26" occurs 6 times; "1.94" occurs **0** times |
| Byte-identical to Phase 22 DOCX | PASS — md5 `a98ad7121f825e8393bbe65a116cc998`; size 443,324 bytes |

### Deliverable 3 — `Project_Final_Report.pdf` — PASS

| Check | Result |
|---|---|
| Pages | PASS — **35 pages** A4 (WeasyPrint) |
| Embedded images | PASS — **9 unique embedded images** (PyMuPDF xref count; the raw per-page count of 315 is an artefact of the 9 images sitting in a resource dictionary shared by all 35 pages — the unique-xref count of 9 is the correct figure count, per the Phase 22 build log) |
| Sections | PASS — **14/14** present |
| Figure captions | PASS — **9/9** |
| Table captions | PASS — **12/12** |
| Key numbers | PASS — same 48-item list, **0 missing** in the PDF; McNemar p = 1.0 present |
| DOCX↔PDF agreement | PASS — all 48 key numbers present identically in both; spot-check confirms the DOCX and PDF agree (the two outputs were built from one structured content list in `build_phase22.py`, so they cannot drift apart) |
| Single-fit time | PASS — "2.26" occurs 6 times; "1.94" occurs **0** times |
| Byte-identical to Phase 22 PDF | PASS — md5 `ecf4f30857aa8e0a9c393ed3ad959829`; size 525,605 bytes |

**Note on the "50 key numbers" count:** the Phase 22 build log describes a 50-item key-number list. The actual `keys` list in `build_phase22.py` (function `verify()`) contains **48 entries**, with McNemar p = 1.0 checked separately — 49 checks in total. This phase re-ran that exact builder list (48 entries, 0 missing in DOCX, 0 missing in PDF) plus the McNemar check (present in both). Nothing is missing; the "50" in the build log is a count of the list as described, not a discrepancy in the deliverables.

### Deliverable 4 — `graphs/` (fig01–fig09) — PASS

| Figure | Size (bytes) | Dimensions (px) | md5 vs `working/58/final/figures/` | Verdict |
|---|---|---|---|---|
| fig01_purity_distribution.png | 18,335 | 690 × 390 | 66e1ea1fc4e4df5e792b7c658a834750 — identical | PASS — present, readable (PIL), byte-identical |
| fig02_patch_locations.png | 108,113 | 690 × 490 | d220d8871631b4e2b1a5120052db919e — identical | PASS |
| fig03_sample_patches.png | 73,780 | 1190 × 291 | de5ad444217972bc68cf5f6035d33433 — identical | PASS |
| fig04_mean_rgb_by_class.png | 27,870 | 783 × 390 | b8011fdcb2de98ccd9b9d436f788482a — identical | PASS |
| fig05_excess_green_by_class.png | 22,948 | 790 × 390 | 0e0d59e66adefac21fd40438e6104b1f — identical | PASS |
| fig06_correlation_heatmap.png | 45,529 | 709 × 590 | 821fc0baa3e6958d10ee5c4e766fd494 — identical | PASS |
| fig07_learning_curve.png | 26,017 | 688 × 390 | 9643626cb8db50c49813f75240d1b24b — identical | PASS |
| fig08_confusion_matrix.png | 48,689 | 668 × 567 | 893dd02c880fa20a761dab5a72ab6186 — identical | PASS — regenerated in Phase 12 |
| fig09_feature_importance.png | 33,736 | 790 × 590 | 40a96677ce16946c7a33ada9ff95544e — identical | PASS — new in Phase 12 |

**fig08 title/legibility:** visually verified in Phase 12 (recorded here, not re-verified by image-reading in this phase): title renders in full on two lines — "Confusion matrix - XGBoost regularised / (test set, n=367)" — nothing truncated; all five x-tick labels rotated 30° and fully legible (Bare Sparse Vegetation, Built Up, Cropland, Permanent Water, Tree Cover); all 25 cell values correct and matching the recomputed confusion matrix (rows Bare [76, 0, 1, 1, 0], Built-up [0, 68, 0, 0, 0], Cropland [2, 0, 68, 0, 0], Water [1, 0, 2, 77, 0], Tree [0, 0, 3, 2, 66]); colourbar 0–~78 present; axis labels "True label" / "Predicted label" present. fig09 was likewise visually verified in Phase 12 (horizontal bar chart, title "XGBoost feature importance (gain) - top 15 of 48", all 15 labels legible, bars descending, grey_mean 0.1108 at top, min_G 0.0156 at bottom). Both figures' bytes in this folder are md5-identical to the Phase 12 verified figures, so the Phase 12 visual verification carries over to these copies.

### Deliverable 5 — `Literature_Review.md` — PASS

Written from Phase 4 (`phase4_novelty.md`): critical synthesis of the 16 verified papers only; every paper carries its Phase 4 URL and read status (4 full-text, 12 abstract); no fabricated citations. The DeLong unverified note is carried verbatim in substance (five targeted searches, no trace found; claim unverified, not disproved; defensible wording given). Two sources checked but not tabulated in Phase 4 (Sierra et al. 2025; Papoutsis et al. 2022) are recorded as such. Spot-check: no paper beyond the Phase 4 list of 16 appears. PASS.

### Deliverable 6 — `Gap_Analysis.md` — PASS

Written from Phase 4 / Phase 11: dataset-scope gap only (three unanswered questions — handcrafted reach, per-class errors, resolution — each now answered with in-notebook numbers); explicit "what the gap is NOT" section (no general land-cover gap, no Pakistan-mapping gap, no methods gap, no explainability gap closed, no generalisation gap closed); remaining open gaps listed as future work. No broader novelty claims. PASS.

### Deliverable 7 — `Novelty_Assessment.md` — PASS

Novelty verdicts A–J reproduced from Phase 4 §3/§5 (A Weak, B None, C Moderate, D Moderate-narrow, E **Strong-narrow**, F Weak, G Weak, H Moderate, I Weak, J Moderate), with Phase 12 updates explicitly flagged (D: ablation now run in-notebook; G: gain + permutation importance now measured, no SHAP; H: grouped CV now computed in-notebook; J: cost now measured). Strongest defensible contribution statement quoted verbatim from Phase 4 §4.4. "What the project must NOT claim" list reproduced (7 barred phrasings + the SVM-tie bar). PASS.

### Deliverable 8 — `Code_Audit.md` — PASS

Written from Phase 3 + Phase 12 log: all 9 Phase 3 issues (2 moderate, 4 low, 3 trivial) with cells, problems, fixes, and test results; the 25-item no-issue sweep; clean-kernel re-execution record (original PASS 3 min 4 s; corrected PASS 164.9 s); reproducibility table (all headline deltas 0); GitHub-copy diff (5 cells source, 0 cells outputs); original-file md5s; Phase 12 final-notebook verification (45 cells, 531.3 s, 81 spot-checks). PASS.

### Deliverable 9 — `Statistical_Audit.md` — PASS

Written from Phases 5–6 + 9–10 + Phase 12: Wilson CIs ([0.944, 0.981]) and bootstrap macro-F1/per-class CIs; McNemar XGBoost vs SVM p = 1.0 and 128 vs 64 p = 0.625; grouped CV 0.9390 vs stratified 0.9598; LOGO 0.9476 ± 0.0710; 12-row ablation; calibration (Brier 0.0585, ECE 0.0106); baselines (majority 0.2180, random 0.2000); test-selection disclosure; the CV ±0.0113-is-a-fold-SD correction (proper t-interval [0.926, 0.994]); scaler-in-Pipeline fix; the cleared 0.9539/0.9629 allegation recorded as not found. All numbers cross-checked against the final notebook's outputs (Phase 12 §5) and the audit compute logs. PASS.

### Deliverable 10 — `Methodology_Audit.md` — PASS

Written from Phase 2 + Phases 5–6 + Phases 9–10: dataset table, 23-step method, splitting/leakage controls table (incl. the province-sized geo-group finding, median diameter 133.88 km), validation design, the five known traps/provenance notes, and the 10 CANNOT-FIX limitations L-1–L-10 with the Phase 11 §5.4 disclosure wording (incl. single-source labels, purity skew, no temporal test, 5/11 classes). PASS.

### Deliverable 11 — `Reviewer_Simulation.md` — PASS

Phase 11 simulation (`working/58/phase11_reviewer_simulation.md`, 393 lines) reproduced in full below a short Phase 13 delivery header. Body verified intact (byte-comparison of the body after the header against the source file). All three verdicts present: R1 Major revision; R2 Major revision (borderline reject-and-resubmit); R3 Major revision with desk-reject framing note for a general remote-sensing journal. Counts present: 12 MUST-FIX / 10 SHOULD-FIX / 7 NICE-TO-HAVE / 10 CANNOT-FIX. The header records what Phase 12 fixed and what it did not (S-5/S-6 not implemented; licence blocker still open). PASS.

### Deliverable 12 — `Verification_Checklist.md` — PASS (this document)

Per-deliverable QC results recorded above with PASS/FAIL; 0-md/0-comments counts (§1, deliverable 1); the 1.94→2.26 correction (§2); licence placeholder status (§3); Section 18 status recommendation (§6).

### Deliverable 13 — `README.md` — PASS

Short delivery index: what each file is, headline results, licence placeholder notice, how to reproduce (including the `results_summary.csv` overwrite note and the `sha256sum -c` verification command). Headline numbers in the README were checked against the notebook/paper (0.9673, [0.944, 0.981], 0.9390, 2.26 s, 531.3 s). PASS.

### Deliverable 14 — `SHA256SUMS.txt` — PASS

SHA-256 checksums computed after all files were final, covering every file in `Alg/` except `SHA256SUMS.txt` itself (a file cannot contain its own hash — standard practice, stated in the README). Verification: `cd Alg && sha256sum -c SHA256SUMS.txt` — **all files report OK** (see §5).

### Additional file in `Alg/` (beyond the 14 numbered deliverables)

**`REPORT-corrected.md`** — delivery copy of the Phase 12 corrected report, with the §2 correction applied (see §2). Included because the Phase 22 audit-log section for this project explicitly requires an Alg/ copy of REPORT-corrected.md with 1.94 → 2.26 corrected, and the correction instruction in the Phase 13 task names that copy. It is covered by `SHA256SUMS.txt` and by the ZIP verification (§5). The `working/58/final/` source copy was **not** edited (it still reads 1.94 s; verified — see §2).

## 2. Correction record — single-fit time 1.94 s → 2.26 s

| Item | Detail |
|---|---|
| **What was wrong** | `REPORT-corrected.md` §8 Cost (and the Phase 12 log §4.2 S-9 and §5) state a single fit of the regularised XGBoost takes **1.94 s**. |
| **Evidence for the correct value** | The delivered notebook's own stored output — cell index 44 (execution count 45, the final cell), verified programmatically in this phase from the Alg/ copy: "single fit on 1766 training images: **2.26 seconds**; predicting 367 test patches: 0.004 seconds (0.01 ms per patch). pickled fitted model size: 1291001 bytes (1260.7 KB); 200 trees, max depth 4." The same output appears in `working/58/final/cell_outputs.txt` (CELL 44). The notebook is the only source of numbers. |
| **What was changed** | In the Alg/ copy of `REPORT-corrected.md` only: the §8 Cost sentence now reads "takes **2.26 s**". A Phase 13 correction header was prepended to that copy recording the change and its evidence. No other text in the file was altered. |
| **What was NOT changed** | The `working/58/final/REPORT-corrected.md` source copy (verified: it still contains exactly one occurrence of "1.94", in the §8 Cost sentence). The DOCX and PDF already used 2.26 s everywhere (6 occurrences each, 0 occurrences of 1.94) and needed no change. |
| **Residual occurrences of the string "1.94" in Alg/** | The string "1.94" survives only inside correction-notice text that names the old value: the prepended header of the Alg/ `REPORT-corrected.md` copy (1 occurrence), `Code_Audit.md` §7 (2 occurrences, explaining old vs new), and `README.md` (2 occurrences, same explanation). The **body** of the Alg/ `REPORT-corrected.md` contains the wrong value **0 times**; its §8 Cost sentence reads 2.26 s. |
| **Cross-check** | Phase 22 already found and fixed this discrepancy in the paper (build log §4: "1.94 s appears 0 times in either deliverable"). This Phase 13 correction brings the Alg/ report copy into line with the paper and the notebook. |

## 3. Licence placeholder status (D-4) — PAPER NOT SUBMITTABLE

- The dataset is published under **CC BY 4.0** (attribution required), plus Copernicus Sentinel attribution ("Contains modified Copernicus Sentinel data") and ESA WorldCover attribution (CC BY 4.0). Neither the original README/REPORT nor any file in this package states a licence or gives attribution.
- The placeholder "[LICENCE/ATTRIBUTION — PENDING USER RULING: dataset is CC BY 4.0, attribution required; see Phase 2 audit]" (and the paper's variant "[LICENCE/ATTRIBUTION — PENDING USER RULING: dataset is CC BY 4.0, attribution required; see audit]") appears in the corrected report (title notice, §6, §11, §13.10), in the paper (6 occurrences each in DOCX and PDF: title-page notice, §7.1, §11 item 10, §12, §14 headnote, Data Availability), and in this folder's audit documents (Methodology_Audit.md limitation L-10; README.md licence notice).
- **No attribution was invented and nothing was silently omitted.** The user/coordinator ruling (D-4) is still pending. **The paper is not submittable until the user rules.** This is a publication blocker, not a formatting issue, and it is the principal reason the Section 18 status is not VERIFIED (see §6).
- Authorship/affiliation were not specified in the Phase 22 task: the paper's author line names the project owner (Muhammad Zain Mushtaq); affiliation, corresponding-author contact and funding statements are left blank for the author to supply, not invented.

## 4. QC failures — NONE

**Nothing failed QC in this phase.** All 14 deliverables (plus the additional REPORT-corrected.md copy) passed every check in §1. No file was re-done, no number was altered to pass a check, and no check was waived. The only defect found anywhere in the Phase 13/14 work was the pre-existing 1.94 s error in the source report, corrected as recorded in §2 (the correction was required by the task and the audit log, not discovered by a failed QC check — the DOCX/PDF already carried the correct value).

Known non-failures recorded for completeness (all previously disclosed, none blocking):

- S-5 (CV variability bands on fig07) and S-6 (model-comparison chart) were not implemented in Phase 12 (figure scope: only fig08 regeneration + new fig09). The comparison is fully tabulated in the report §7.1 and the paper §9.1 instead. Not a QC failure — a scoped omission, recorded in the Phase 12 log §6 and the Reviewer_Simulation.md delivery header.
- The stratified fold scores/SD (0.9440, 0.9694, 0.9660, SD 0.0113) rest on the 6 December 2026 verification re-run, not on the notebook's stored outputs, and the two exp1 screening rows come from `exp1_results.csv` — both labelled as such in the report/paper (see Statistical_Audit.md §10). Not a QC failure — disclosed provenance.
- DOCX renders as 34 pages in LibreOffice vs 35 pages for the PDF (WeasyPrint) — renderer pagination only; content is identical by construction (single source list). Not a QC failure.
- The Phase 22 "50 key numbers" description vs the 48-entry builder list (see §1, deliverable 3 note). Not a QC failure — the full builder list was verified with 0 missing in both outputs.

## 5. Checksums and ZIP verification

- `SHA256SUMS.txt` was computed after all files in `Alg/` were final (including this checklist), covering every file in `Alg/` except itself. Re-verification with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`: **all files OK**.
- ZIP (Phase 15): `~/workspace/master-research-audit/Project_58_Satellite_Land_Cover.zip` contains the `Alg/` folder itself (extracts to `Project_58_Satellite_Land_Cover/Alg/...`). The ZIP was extracted to a temp dir and verified: all 14 deliverables + the additional REPORT-corrected.md copy + the 9 graphs present, and `sha256sum -c SHA256SUMS.txt` re-verified **all OK** inside the extracted copy. ZIP size and SHA-256 are recorded in the Phase 15 report to the parent agent (they are not repeated here because this checklist is itself inside the ZIP and cannot contain the ZIP's hash of itself — the ZIP hash is in the delivery report).
- Originals untouched: nothing under `~/workspace/kaggle-original/58-satellite-land-cover/` was edited, overwritten, or deleted in Phases 13–15 (no notebook execution was performed in this phase, so no `results_summary.csv` side effect could occur). Nothing was submitted to or modified on Kaggle or GitHub.

## 6. Section 18 status recommendation — VERIFIED WITH LIMITATIONS

**Recommended label: VERIFIED WITH LIMITATIONS** (from the allowed set: VERIFIED, VERIFIED WITH LIMITATIONS, NEEDS CORRECTION, NOT VERIFIED, BLOCKED).

**Justification.** The work itself is verified to the full extent the audit program can verify it:

- The final notebook (45 code cells, 0 markdown, 0 comments) executes clean from a clean kernel (Phase 12, 531.3 s, 0 errors) and is byte-identical in this folder to the executed final notebook.
- Every headline number reproduces exactly (Phase 3 clean-kernel re-execution, 0 deltas; Phase 12 81 spot-checks, all matched; Phase 22 DOCX↔PDF 48-item key-number cross-check, 0 missing).
- All 12 MUST-FIX and 8/10 SHOULD-FIX reviewer items were implemented; the two unimplemented SHOULD-FIX items (S-5, S-6) are scoped omissions, not defects.
- The 1.94 s error is corrected in this delivery folder with notebook evidence (§2).

**Why not VERIFIED:** two limitations prevent an unqualified label, and marking VERIFIED just because the notebook executes would misrepresent them:

1. **Licence blocker (D-4, open).** The dataset is CC BY 4.0 with attribution required; the package carries no attribution, only a placeholder, pending the user's ruling. The paper is not submittable until ruled. A package that cannot be published as-is is not unqualifiedly verified.
2. **Disclosed scientific limitations (L-1–L-10).** The headline (0.9673, n=367) is agreement with single-source WorldCover labels on clean, high-purity patches from sampled parts of Pakistan, on one test split, with no independent validation, no temporal test, no cross-region test, 5 of 11 WorldCover classes, and a mild test-set selection bias in the original build (disclosed; grouped CV 0.9390 is the unbiased estimate). The result is honest and reproduced, but its scope is narrow and every limitation is carried in the deliverables rather than resolved.

**Why not a lower label:** NEEDS CORRECTION would require an uncorrected defect in the deliverables — there is none (the one known error, 1.94 s, is corrected here). NOT VERIFIED / BLOCKED would misrepresent a package whose numbers, code, figures, and paper all pass QC; the licence item blocks *submission*, not verification of the work. VERIFIED WITH LIMITATIONS is the honest label: the audit is complete, the numbers are verified, and the limitations that remain are disclosed, not hidden.

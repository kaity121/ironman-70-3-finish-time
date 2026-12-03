# RQ2 Validation & Reproducibility Report

- **Branch:** `task/rq2-eventname`
- **Validation Script:** `tools/run_rq2_eventname.py`
- **Configuration:** `config/rq2_eventname_config.json`
- **Automated Check Output:** `reports/RQ2/tables/rq2_validation_checks.json`
- **Overall Automated Validation Status:** **PASS (11 / 11 checks passed)**

---

## 1. Code & Scope Verification

| Check Area | Verification Method | Result | Notes |
|---|---|---|---|
| **Branch isolation** | `git branch -vv`, `git status` | **PASS** | All edits confined to `task/rq2-eventname` branched from `origin/main` (`412dccd`). `main` untouched. |
| **RQ2 script execution** | `python tools/run_rq2_eventname.py` & `--validate-only` | **PASS** | Exit code 0; zero import errors; zero path errors; deterministic output generation. |
| **Syntax check on modified code** | `python -m py_compile tools/run_rq2_eventname.py pipeline/V24_V40/scripts/report_locked.py` | **PASS** | Both Python scripts compile cleanly. |
| **Targeted fix in shared file (`report_locked.py`)** | Line-by-line diff review + unit test | **PASS** | Fixed line 25 (`ci_zero = str(row.ci_contains_zero).strip().lower() == "true"`) inside the RQ2-only loop (`for row in geography.itertuples()`). Zero impact on RQ1, RQ3, V37, or poster logic. |
| **No overwrite of original results / RQ1 / RQ3** | `git diff --name-status origin/main` | **PASS** | Zero modifications to `reference/results/**`, `config/design_lock_reference.json`, `reports/Bao_cao_*.docx`, `reports/poster_V40.pdf`, or any RQ1/RQ3 tables. |
| **No stale `EventLocation` headers in standardized RQ2 outputs** | Automated schema scan across all 10 generated CSVs | **PASS** | 0 columns containing `eventlocation` in `reports/RQ2/data/*.csv` or `reports/RQ2/tables/*.csv`. |

---

## 2. Data & Metric Integrity Checks (Section 4.2 Compliance)

| Integrity Criterion | Expected | Verified Result | Status |
|---|---|---|---|
| **Row counts** | `location_map`: 1,028; `location_tiers`: 385; `name_holdout`: 323 | `1,028`, `385`, `323` | **PASS** |
| **Cell-by-cell value identity (`EventName == eventlocation`)** | 100% exact string match; no strip/casefold/alias | `np.array_equal` = `True` on all 3 datasets; 0 empty; 0 whitespace diffs | **PASS** |
| **Race IDs** | Identical IDs & ordering | `np.array_equal` = `True` on all 1,028 map races & 385 test races | **PASS** |
| **Training / Calibration / Test splits** | Locked V24 dimensions (`I`: 125,912 / 127; `II`: 329,366 / 258) | Exact match with `config/design_lock_reference.json` | **PASS** |
| **Competition-name tier assignment (`raw_tier` → `EventName_tier`)** | Independent recomputation from `EventName` matches `location_tiers.csv` 100%; mutually exclusive; zero temporal leakage | Exact match for Eval I & II; 0 cross-tier overlaps of `raceid` or `EventName` | **PASS** |
| **MAE parity before vs. after standardization** | Exact match (`0.0` drift) against `final_rq2_numbers.csv` and `rq2_final.csv` | Max diff = `0.0e+00` across all 24 primary rows & 72 total rows | **PASS** |
| **Arithmetic & CI consistency** | `MAE_left − MAE_right == Delta_MAE`; `lo95 <= Delta_MAE <= hi95`; `ci_contains_zero == (lo95 <= 0 <= hi95)` | Max arithmetic diff = `1.34e-14`; 36/36 scored rows exact | **PASS** |
| **Pooled overall MAE cross-check** | Record-weighted tier average matches `v28_prediction_checks.csv` and `tables_rq1_final.csv` | Max diff = `7.11e-15` min across all 18 evaluation × checkpoint × contrast rows | **PASS** |
| **Derived CI cross-check (`Hier vs LR_name`)** | Exact match with `ci_dmae_final.csv` (`group=P`, `Hier vs LR`) | Max diff `< 1e-12` across all 6 evaluation × checkpoint rows | **PASS** |
| **No fabricated data or CIs** | Missing Eval II tiers (`Seen in Training`, `Calibration-only`) and unavailable pooled Eval I CIs explicitly marked `N/A` / empty | Verified in `rq2_tier_primary_catboost.csv`, `rq2_mae_overall.csv`, and `RQ2_REPORT.md` | **PASS** |

---

## 3. Report & Figure Audit

- **Number traceability:** Every MAE, $\Delta\text{MAE}$, 95% CI, record count, race count, and unique `EventName` count in `RQ2_REPORT.md` and `RQ2_SUMMARY_VI.md` traces directly to `reports/RQ2/tables/*.csv`, which in turn trace to frozen `reference/results/evaluation/out/{rq2_final,final_rq2_numbers,v28_prediction_checks,ci_dmae_final,qc_sensitivity_pairs}.csv` and `reference/results/V06_V15/{location_map,location_tiers}.csv`.
- **Visual inspection of figures:** All 4 generated PNG figures (`fig1`–`fig4`) were visually inspected to verify legibility, non-overlapping annotations, accurate units (minutes), exact sample sizes, and `EventName` terminology.
- **Scientific scope checks:**
  - Confirmed zero conflation between unseen competition name (`EventName`) and unseen physical city/venue.
  - Confirmed zero causal-identification claims (paired ablation explicitly framed as *incremental predictive contribution*).
  - Confirmed explicit disclosure that all 95% cluster-bootstrap CIs are **nominal (unadjusted)** with no multiple-comparison adjustment, and that CI exclusion of zero provides evidence for an individual contrast rather than proof of a globally confirmed hypothesis.
  - Confirmed all untested mechanistic explanations (variance absorption, CatBoost tree capacity, random-effect conditioning, run-course difficulty, heat/weather profiles) are explicitly labeled as plausible working hypotheses.
  - Confirmed deployment/usage implications are restricted to the evaluated V2 test conditions without overly absolute claims.
  - Confirmed strict separation between contrasts whose nominal 95% CI excludes zero, observed directional effects whose nominal 95% CI spans zero, and inconclusive/empty strata.

---

## 4. Checks That Could Not Be Executed Locally (External Restricted Data)

Per `IRONMAN_70_3_GiaHoi/data/README.md`, 17 required raw/prediction files (`data/dao/*.csv`, `data/legacy_cleaned/*.csv`, `data/v1/ironman_cleaned_final.csv`, `reference/khue/predictions.parquet`, `cohort_manifest.parquet`, `models/*.cbm`) and per-record locked prediction Parquets (`pred_locked_*.parquet`) are excluded from the Git repository. Consequently:

1. **Full end-to-end model retraining (`run_all.ps1 -Stage Full`)** was not executed locally.
2. **Independent replay of the 10,000-iteration cluster bootstrap from per-record residuals** was not executed locally; instead, full arithmetic, hash, and cross-table consistency of the frozen V30 bootstrap outputs was verified.
3. **Pooled Evaluation I overall 95% CIs** for `CB_point − CB_F2` and `Hier − OLS` cannot be computed without per-record Parquets and are therefore documented as `N/A`.

---

## 5. Known Upstream / Repository-Level Issues Documented (Not Introduced by RQ2)

1. **Frozen `final_numbers.json` `ci_contains_zero` Bug (Documented & Code Patched):**
   - Both `reference/results/evaluation/out/final_numbers.json` and `reference/results/evaluation/V37_moi/out/final_numbers.json` erroneously record `"ci_contains_zero": true` for 5 RQ2 rows where the 95% CI excludes zero (`Eval I C0 Unseen`, `Eval I C1 Unseen`, `Eval I C2 Seen in Training`, `Eval II C0 Unseen`, `Eval II C1 Unseen`), catalogued in `reports/RQ2/tables/rq2_audit_discrepancies.csv`.
   - **Action taken:** Frozen reference JSONs were preserved untouched per no-overwrite policy; the root cause in `pipeline/V24_V40/scripts/report_locked.py` (line 25) was fixed so all future pipeline runs serialize the exact boolean values.
2. **Pre-existing `tools/verify_package.py` Failure (Out of RQ2 Scope):**
   - Running `python tools/verify_package.py` currently raises `ValueError: Missing packaged source alternatives/nhanh2_v2/README_RUN.md` because commit `abe73b9` deleted `IRONMAN_70_3_GiaHoi/alternatives/nhanh2_v2/` without updating `reference/source_provenance.csv`. Left untouched as it is outside RQ2 scope.

---

## 6. Reproducibility Guide

### 6.1 Reproducing Standardized RQ2 Tables, Figures, and Validation (No Raw Data Required)

From `IRONMAN_70_3_GiaHoi/`:

```powershell
# 1. Regenerate all standardized EventName datasets, tables, figures, and run 11/11 checks
python tools/run_rq2_eventname.py

# 2. Run validation checks only (without rewriting figures/tables)
python tools/run_rq2_eventname.py --validate-only

# 3. Verify Python syntax of updated scripts
python -m py_compile tools/run_rq2_eventname.py pipeline/V24_V40/scripts/report_locked.py
```

**Expected runtime:** ~5–10 seconds on Python 3.13+ with `pandas`, `numpy`, and `matplotlib`.

### 6.2 Reproducing the Full Upstream V01–V40 Pipeline (When Restricted Raw Data Is Available)

Follow `IRONMAN_70_3_GiaHoi/README.md` and `data/README.md`:
1. Place the 17 required input files verified against `data/inputs.csv` (SHA-256).
2. Run `& '.\run_all.ps1' -Stage Check`, then `& '.\run_all.ps1' -Stage Full -Threads 4`.
3. With the patched `pipeline/V24_V40/scripts/report_locked.py`, V38 will now serialize accurate `ci_contains_zero` booleans in `final_numbers.json`.
4. Run `python tools/run_rq2_eventname.py` to regenerate standardized `EventName` RQ2 deliverables.

---

## 7. Scientific-Quality Revision Log (Post-Review Audit)

Following scientific peer review on branch `task/rq2-eventname`, a targeted prose-and-rigor revision was applied strictly to `RQ2_REPORT.md`, `RQ2_SUMMARY_VI.md`, and `RQ2_VALIDATION.md` without modifying any data, predictions, frozen reference results, configs, figures, or numerical tables:

1. **Causal language removed:** Replaced *"causal contribution of `EventName`"* with *"incremental predictive contribution of `EventName`"* in `RQ2_REPORT.md` (Section 2.2) and added explicit disclaimers in both `RQ2_REPORT.md` and `RQ2_SUMMARY_VI.md` that the paired ablation does not establish causal identification.
2. **Multiple-comparison disclosure added:** Explicitly stated in `RQ2_REPORT.md` (Section 2.4, Tables 2–4, Limitations, Conclusion) and `RQ2_SUMMARY_VI.md` that all 95% cluster-bootstrap CIs are **nominal (unadjusted)** intervals without multiple-comparison adjustment, and that CI exclusion of zero represents evidence for an individual contrast under the locked bootstrap procedure rather than proof of a globally confirmed hypothesis. No adjusted p-values or adjusted CIs were invented.
3. **Mechanistic explanations labeled as hypotheses:** Explicitly relabeled untested explanations regarding variance absorption, CatBoost tree capacity, random-effect conditioning, run-course difficulty, and local heat/weather profiles as plausible working hypotheses rather than empirically established findings in both `RQ2_REPORT.md` (Section 4 & Limitations) and `RQ2_SUMMARY_VI.md` (Sections 4–5).
4. **Deployment wording bounded to evaluated conditions:** Replaced *"strictly safer"* and overly absolute operational statements with scope-restricted conclusions grounded specifically in the evaluated IRONMAN 70.3 V2 test conditions while preserving exact MAE and nominal 95% CI evidence.
5. **Post-revision verification:**
   - `python tools/run_rq2_eventname.py --validate-only` → **PASS (11/11 checks)**.
   - `python -m py_compile tools/run_rq2_eventname.py pipeline/V24_V40/scripts/report_locked.py` → **PASS (exit code 0)**.
   - `git diff --name-only` confirmed **zero modifications** to any `.csv`, `.json`, `.png`, `.py`, or frozen reference artifact (`reference/results/**`, `config/**`).

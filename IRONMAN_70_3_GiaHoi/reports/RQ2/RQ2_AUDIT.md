# RQ2 Audit Report — IRONMAN 70.3 V2 (`EventName` Generalization)

- **Repository:** `https://github.com/kaity121/ironman-70-3-finish-time`
- **Research directory:** `IRONMAN_70_3_GiaHoi/`
- **Working branch:** `task/rq2-eventname` (branched from `origin/main` @ `412dccd`)
- **RQ2 Research Question:** *"Does including `EventName` improve IRONMAN 70.3 finish-time prediction, particularly for competition names unseen in training?"*
- **Owner:** Thảo (RQ2)
- **Audit Scope:** Read-only inspection of existing documentation, pipeline code, locked configurations, and packaged V2 experimental tables prior to making any modifications.

---

## 1. Executive Summary of Audit Findings

The existing IRONMAN 70.3 V2 repository (`IRONMAN_70_3_GiaHoi/`) implements a rigorous, locked experimental pipeline (**V01–V40**, with **V37_moi**). RQ2 was already executed under the frozen V24 design lock (`IRONMAN-70.3-V2-V24-1`) and evaluated at step **V30** (`pipeline/V24_V40/scripts/score_locked.py`), producing stratified test results in `reference/results/evaluation/out/rq2_final.csv` and `final_rq2_numbers.csv`.

However, this audit identified **six critical findings** that must be addressed to standardize, verify, and complete RQ2 scientifically:

1. **Source Variable Misnomer (`eventlocation` → `EventName`):** The source column `EventLocation` (from `dbo.Races` / `races_rows.csv`) contains **competition / event names** (e.g., `"IRONMAN 70.3 Florida"`, `"IRONMAN 70.3 World Championship"`, `"Ironman 70.3 Alcúdia-Mallorca"`), not standardized physical cities or venues. Physical city verification (V13) covered only 20 of 1,028 races, so V24–V40 already restricted RQ2 to verbatim competition strings (`raw_tier`), but all configs, tables, and code still name the variable `eventlocation`.
2. **Verified Bug in Published `final_numbers.json` (`ci_contains_zero`):** In `pipeline/V24_V40/scripts/report_locked.py` (line 25), `ci_zero = bool(row.ci_contains_zero)` was applied to CSV string values read with `keep_default_na=False`. In Python, `bool("False") == True`. Consequently, **5 of 12** scored CatBoost RQ2 entries in `reference/results/evaluation/out/final_numbers.json` (and `V37_moi/out/final_numbers.json`) erroneously report `"ci_contains_zero": true`, directly contradicting the authoritative `rq2_final.csv` and `final_rq2_numbers.csv` where `ci_contains_zero == False` and 95% CIs exclude zero.
3. **Structural Cause of 100% `Unseen` (`new`) in Evaluation II:** All 770 Kaggle (2004–2020) races use uppercase prefixes (`"IRONMAN 70.3 ..."` for 767 races; 3 legacy `"IRONMAN ..."` strings), whereas all 258 Endurance (2021–2023) races use title-case prefixes (`"Ironman 70.3 ..."`). Because the locked protocol uses exact case-sensitive string matching with no normalization or aliasing, exact overlap between Evaluation II fit/calibration and test is **0** — placing all 329,366 test records (258 races, 128 unique strings) in `new` (`Unseen`), even though **154 of 258 races (195,085 records; 59.2%)** match fit or calibration under simple case-folding and **164 of 258 races (206,024 records; 62.6%)** match under normalized `candidate_name`.
4. **Alias / Formatting Leakage into Evaluation I `Unseen` (`new`):** Even within Kaggle (Evaluation I), the 21 `new` test races (18 unique strings, 20,519 records) include formatting variants of previously seen competitions — e.g., `"IRONMAN 70.3 Zell am See Kaprun"` (missing hyphen vs fit's `"IRONMAN 70.3 Zell am See-Kaprun"`), `"IRONMAN 70.3 Subic Bay"` (vs `"IRONMAN 70.3 Subic Bay Philippines"`), and `"IRONMAN 70.3 Luxembourg - RÃ©gion Moselle"` (UTF-8 mojibake vs `"IRONMAN 70.3 Luxembourg"`). This confirms empirically that *unseen competition name ≠ unseen city/venue*.
5. **Restricted External Files Not Packaged in Git:** Per `data/README.md`, all 17 required raw/prediction files (including `results.csv`, `races_rows.csv`, `sample_master.csv`, `pred_locked_catboost.parquet`, and Khuê's `predictions.parquet`) are external and absent from the Git checkout. Therefore, per-tier RQ2 metrics and 95% CIs are verified directly from the locked V28/V30/V32 outputs (`rq2_final.csv`, `final_rq2_numbers.csv`, `v28_prediction_checks.csv`, `qc_sensitivity_pairs.csv`), and pooled Evaluation I overall ΔMAE is recovered exactly by record-weighted aggregation (verified to `< 1e-14` against `v28_prediction_checks.csv`), while pooled Evaluation I overall 95% CIs for `CB_point − CB_F2` and `Hier − OLS` cannot be recomputed without per-record Parquets and must be reported as `N/A`.
6. **Pre-existing Non-RQ2 Repository Issue:** `tools/verify_package.py` currently fails at line 52 because commit `abe73b9` removed `alternatives/nhanh2_v2/` while `reference/source_provenance.csv` still lists files under `alternatives/nhanh2_v2/`. This is outside RQ2 scope and left untouched.

---

## 2. Inventory of Inspected Files Related to RQ2

### 2.1 Documentation & Design Specifications
| File | Role in RQ2 |
|---|---|
| `IRONMAN_70_3_GiaHoi/README.md` | High-level overview of V01–V40, links to `final_rq2_numbers.csv`, states `eventlocation` in F3 and `raw_tier` from V14. |
| `IRONMAN_70_3_GiaHoi/PROJECT_STRUCTURE.md` | Directory map listing V06–V15 (`location_map`, `location_tiers`), V16–V23 (`dev_geo_deltas`), and Evaluation (`rq2_final.csv`, `final_rq2_numbers.csv`). |
| `IRONMAN_70_3_GiaHoi/data/README.md` | Documents external 17 required + 6 inventory-only files and clarifies why per-record Parquets are excluded from Git. |
| `IRONMAN_70_3_GiaHoi/docs/Ke_hoach_thuc_nghiem_01-17_V2.txt` | Section 10 defines RQ2: `F3 − F2` on CatBoost (primary) and `Hier` vs `LR_name` / `OLS` (linear contrast), stratified by V14 `raw_tier`. |
| `IRONMAN_70_3_GiaHoi/docs/Checklist_V01-V40_V2.txt` | Operational checklist for V13, V14, V20, V21, V24, V28, V30, V34, V38, V40. |
| `IRONMAN_70_3_GiaHoi/docs/VERIFICATION.md` | Records prior V01–V40 verification runs and test coverage. |

### 2.2 Configurations & Schemas
| File | Content & RQ2 Relevance |
|---|---|
| `IRONMAN_70_3_GiaHoi/config/design_lock_reference.json` | Frozen V24 design lock (`IRONMAN-70.3-V2-V24-1`): exact windows, SHA-256 sample IDs, F2 vs F3 features, CatBoost/RF/REML settings, `raw_tier` rule, 10,000-iteration cluster bootstrap spec. |
| `IRONMAN_70_3_GiaHoi/pipeline/V01_V06/evidence/Triathlon_Schema.sql` | Original SQL schema showing `dbo.Races(RaceID, EventYear, EventLocation VARCHAR(150))`. |
| `config/run.json` & `IRONMAN_70_3_GiaHoi/reference/khue/config/run.json` | Khuê's legacy V2 reference config (F3 only, whitespace-trimmed `eventlocation`, single seed; **no F2 ablation or RQ2 tiers**). |

### 2.3 Pipeline Code
| File | RQ2 Functionality | Shared with RQ1/RQ3? |
|---|---|---|
| `IRONMAN_70_3_GiaHoi/pipeline/V06_V15/scripts/run_v06_v15.py` | Lines 187–196 (`F0`–`F3` allowlist), lines 224–241 (V12 splits), lines 243–277 (V13 `location_map.csv`), lines 279–298 (V14 `location_tiers.csv` & `raw_tier`). | **Yes** (Data prep for all RQs) |
| `IRONMAN_70_3_GiaHoi/pipeline/V16_V23/scripts/run_development.py` | Lines 287–337 (V20 REML hierarchical), lines 339–358 (V21 development geo ladder `F0→F1→F2→F3`, `Hier_REML` vs `LR_name`/`OLS_no_name`). | **Yes** (Dev tuning for all RQs) |
| `IRONMAN_70_3_GiaHoi/pipeline/V24_V40/scripts/locked_eval.py` | V24 lock verification, `FEATURE` (`F2`/`F3`), `eval_train`, `hierarchical` REML (lines 287–328), `jobs()` scheduling `CB_point` on `F3` & `F2` plus `LR_name`, `OLS`, `Hier`. | **Yes** (Core locked runner) |
| `IRONMAN_70_3_GiaHoi/pipeline/V24_V40/scripts/score_locked.py` | V28 validation (lines 23–69, verifying `F2/F3` differ only by `eventlocation`), `bootstrap()` (lines 85–96), `rq2()` (lines 132–152), V32 QC-144 sensitivity including `RQ2` group (lines 238–247). | **Yes** (Scores RQ1, RQ2, RQ3, V32, V33) |
| `IRONMAN_70_3_GiaHoi/pipeline/V24_V40/scripts/extra_locked.py` | Lines 212–230: V34 5-group `name_holdout` splitting all 323 unique `eventlocation` strings. | **Yes** (V34–V36) |
| `IRONMAN_70_3_GiaHoi/pipeline/V24_V40/scripts/report_locked.py` | Lines 20–29 & 38: extracts `CB_point vs CB_F2` into `final_rq2_numbers.csv` and `final_numbers.json` (**contains `bool("False") == True` bug at line 25**); lines 100–111 plot RQ2 panel on poster. | **Yes** (Line 25 is RQ2-only) |
| `IRONMAN_70_3_GiaHoi/pipeline/V24_V40/scripts/report_doc.py` | Lines 207–229: generates Vietnamese Word section V30 (RQ2). | **Yes** |

### 2.4 Packaged Data & Experimental Output Tables
| File | Contains RQ2 Data? | Actual Content Verified |
|---|---|---|
| `reference/results/evaluation/out/rq2_final.csv` | **Yes (Primary)** | 72 rows: 2 evaluations × 3 checkpoints × 4 `raw_tier` levels × 3 contrasts (`CB_point vs CB_F2`, `Hier vs LR_name`, `Hier vs OLS`), with `rows`, `races`, `mae_left_minutes`, `mae_right_minutes`, `delta_mae_minutes`, `lo95`, `hi95`, `ci_contains_zero`, `id_sha256`, `status`. |
| `reference/results/evaluation/out/final_rq2_numbers.csv` | **Yes (Primary subset)** | 24 rows: exact subset of `rq2_final.csv` where `left == "CB_point"` and `right == "CB_F2"`. |
| `reference/results/evaluation/out/v28_prediction_checks.csv` | **Yes (Overall MAE)** | 304 rows (59,505,568 prediction rows audited); includes per-seed test & calibration MAE for `CB_point (F3)`, `CB_point (F2)`, `Hier (F2)`, `LR_name (F3)`, `OLS (F2)`. |
| `reference/results/evaluation/out/tables_rq1_final.csv` | **Partial (F3 & Hier)** | Full-test RQ1 metrics for `CB_point`, `LR`, `Hier`, etc. (does **not** contain `CB_F2` or `OLS`). |
| `reference/results/evaluation/out/ci_dmae_final.csv` | **Partial (`Hier vs LR`)** | Full-test 95% CIs for RQ1 T/P/B2/checkpoint pairs; includes full-test `Hier vs LR` (equivalent to `Hier vs LR_name`), but **not** `CB_point vs CB_F2` or `Hier vs OLS`. |
| `reference/results/evaluation/out/qc_sensitivity_pairs.csv` & `qc_sensitivity_final.csv` | **Yes (Eval II QC-144)** | Evaluation II main (329,366) vs drop-144 (329,222) MAE and ΔMAE for `CB_point`, `CB_F2`, `Hier`, `LR_name`, `OLS` (`group == "RQ2"`). |
| `reference/results/evaluation/out/final_numbers.json` & `V37_moi/out/final_numbers.json` | **Yes (Buggy `ci_contains_zero`)** | JSON summary of V38; `rq2` list has all 12 scored rows erroneously flagged `ci_contains_zero: true`. |
| `reference/results/V06_V15/location_map.csv` | **Yes (Race metadata)** | 1,028 active races with `raceid`, `eventyear`, `eventlocation`, `candidate_name`, `source`, V13 verification fields. |
| `reference/results/V06_V15/location_tiers.csv` & `location_tier_summary.csv` | **Yes (Tier mapping)** | 385 test races (127 Eval I + 258 Eval II) with `rows`, `eventlocation`, `tier` (V13 verified), and `raw_tier` (V14 verbatim). |
| `reference/results/V16_V23/dev_geo_deltas.csv` | **Yes (Development D1/D2)** | 36 rows of V21 development ΔMAE across `F0/F1/F2/F3` and `Hier_REML` vs `LR_name`/`OLS_no_name`. |
| `reference/results/evaluation/out/name_holdout_groups.csv` & `robustness.csv` | **Supplementary (V34)** | 323 unique `eventlocation` strings partitioned into 5 holdout groups; V34 evaluates `B2`, `RF_fixed`, `CB_point` (F3 only — no `CB_F2` contrast). |
| `metrics/all_models.csv` & `reference/khue/metrics/all_models.csv` | **No (Legacy F3 only)** | Khuê's legacy benchmark (`B0, B1, B2, LR, RF, CatBoost_ref`); contains no `F2` ablation, no `Hier`/`OLS`, and no RQ2 tiers. |
| `predictions.parquet` (root / `reference/khue/`) | **Absent from Git** | External restricted artifact per `data/inputs.json`; not present in repository checkout. |

---

## 3. Answers to the 10 Mandatory Audit Questions (Section 3.3)

### Q1. Where is `EventLocation` sourced from?
From `dbo.Races.EventLocation` (`Triathlon_Schema.sql`, line 81) via `data/dao/races_rows.csv`, merged onto `data/dao/results.csv` on `raceid` (`validate="many_to_one"`) in `run_v06_v15.py` (line 58) to produce `sample_master.csv`, and archived at the race level in `reference/results/V06_V15/location_map.csv` (1,028 races).

### Q2. Do the column values represent competition names or physical locations?
They represent **competition / event names** (`EventName`), not physical cities or standardized venues:
- Examples include championship titles (`"IRONMAN 70.3 World Championship"`, `"IRONMAN 70.3 European Championship"`, `"IRONMAN 70.3 Asia-Pacific Championship"`), regional/country titles (`"IRONMAN 70.3 Canada"`, `"IRONMAN 70.3 Italy"`, `"IRONMAN 70.3 Brazil Paraguay"`), multi-variant naming of the same venue (`"IRONMAN 70.3 Oceanside"`, `"IRONMAN 70.3 Oceanside California"`, `"IRONMAN Oceanside"`, `"Ironman 70.3 Oceanside"`), and encoding artifacts (`"IRONMAN 70.3 Luxembourg - RÃ©gion Moselle"`, `"IRONMAN 70.3 Foz do IguaÃ§u"`).
- Across all 1,028 races: 323 unique strings, 0 missing/empty strings, 0 leading/trailing whitespace discrepancies.
- Only 20/1,028 races (Augusta, GA and Oceanside, CA) have externally verified physical `location_id` values (`location_review.csv`), leaving 98.1% of races `unverified` at the physical-location level.

### Q3. Which models are compared WITH vs WITHOUT this variable?
1. **Primary contrast:** `CB_point` (CatBoost RMSE, family `F3`, **WITH `EventName`**) vs `CB_F2` (CatBoost RMSE, family `F2`, **WITHOUT `EventName`**).
   - Identical V19 hyperparameters per checkpoint:
     - `C0`: `depth=4, learning_rate=0.03, l2_leaf_reg=10, iterations=457`
     - `C1`: `depth=4, learning_rate=0.08, l2_leaf_reg=10, iterations=235`
     - `C2`: `depth=4, learning_rate=0.03, l2_leaf_reg=10, iterations=764`
   - Identical seeds: `(42, 2026, 31415)`, native CatBoost categorical handling, no string stripping or aliasing.
2. **Secondary linear contrasts (seed 42, Fit-only `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler`):**
   - `Hier` (profiled exact REML random intercept on `EventName` with `F2` fixed effects; unseen names receive random effect `u = 0`) vs `OLS` (`LinearRegression`, family `F2`, **WITHOUT `EventName`**).
   - `Hier` vs `LR_name` (`LinearRegression`, family `F3`, **WITH one-hot `EventName`**; identical predictions to RQ1 `LR`).
   - Implied derived contrast `LR_name − OLS` (point difference exact from `rq2_final.csv`, though no separate bootstrap CI is stored).

### Q4. Are all other input features held fixed?
**Yes.** Strictly verified in `score_locked.py` (line 48) and `design_lock_reference.json` (lines 221–245):
- `F2` (WITHOUT `EventName`): `gender`, `ageband`, `eventyear`, `countryiso` + checkpoint splits (`C0`: none; `C1`: `swimtime`; `C2`: `swimtime`, `biketime`).
- `F3` (WITH `EventName`): `F2` + `eventlocation` (`EventName`) + identical checkpoint splits.
- Identical training sets, test sets, `resultid` ordering (`id_sha256`), hyperparameters, tree counts, and random seeds.

### Q5. How are training, calibration, and test splits defined?
Chronological race-grouped splits (zero `raceid` overlap across roles) on the main-scoring-eligible Age-Group cohort (`1,152,545` eligible records out of `1,152,658` manifest records; `113` Endurance records with `FinishTime <= SwimTime + BikeTime` excluded via `QC113`):

| Period | Fit (Training) | Calibration | Test | Data Source Shift |
|---|---|---|---|---|
| **Development D1** | 2004–2012 (172,335 rows / 154 races) | Validation: 2013–2014 (138,606 / 113) | — | Within Kaggle |
| **Development D2** | 2004–2014 (310,941 rows / 267 races) | Validation: 2015–2016 (184,548 / 173) | — | Within Kaggle |
| **Evaluation I** | 2004–2016 (495,489 rows / 440 races) | 2017–2018 (201,778 / 203) | 2019–2020 (125,912 / 127) | Within Kaggle |
| **Evaluation II** | 2004–2018 (697,267 rows / 643 races) | 2019–2020 (125,912 / 127) | 2021–2023 (329,366 / 258) | Kaggle → Endurance |

Calibration sets are **not** used in point-model fitting; they serve interval calibration (RQ3) and define the `Calibration-only` appearance tier (V14).

### Q6. How are competition-name history tiers defined?
In V14 (`run_v06_v15.py` lines 280–298) and re-verified in V24 (`locked_eval.py` lines 134–139), each test race is assigned a mutually exclusive `raw_tier` using **exact verbatim string matching** against the period's `fit` and `calibration` sets:
1. **`Seen in Training` (`seen_fit`):** `EventName` appeared in `fit` of that evaluation period.
2. **`Calibration-only` (`calibration_only`):** `EventName` did not appear in `fit`, but appeared in `calibration` of that period.
3. **`Unseen` (`new`):** `EventName` appeared in neither `fit` nor `calibration` of that period.
4. **`Unverified` (`unverified`):** Empty string (`""`); 0 rows in both periods.

Audit verification confirmed 100% agreement when recomputing `raw_tier` directly from `location_map.csv` against `location_tiers.csv` for both Evaluation I and II, zero cross-tier overlaps, and zero temporal leakage (only fit/cal years strictly preceding test years are inspected).

### Q7. How are Evaluation I and II distinguished?
- **Evaluation I (2019–2020 test, 125,912 records / 127 races / 110 unique `EventName`s):** Same-source temporal evaluation within Kaggle. All three active tiers are populated (`Seen in Training`: 77,565 / 72 races / 62 names; `Calibration-only`: 27,828 / 34 races / 30 names; `Unseen`: 20,519 / 21 races / 18 names).
- **Evaluation II (2021–2023 test, 329,366 records / 258 races / 128 unique `EventName`s):** Simultaneous temporal and source-regime shift (Kaggle → Endurance). Because of the `"IRONMAN 70.3 ..."` vs `"Ironman 70.3 ..."` casing shift, 100% of test records fall into `Unseen` (`new`), with 0 records in `Seen in Training` and 0 in `Calibration-only`.

### Q8. What are the observed results across C0, C1, and C2?
Primary CatBoost (`ΔMAE = MAE[With EventName] − MAE[Without EventName]`, in minutes):
- **Evaluation I (Overall pooled, 125,912 rows):** C0 `+0.094`, C1 `-0.161`, C2 `-0.593`.
  - `Seen in Training` (77,565 / 72 races / 62 names): C0 `-0.457` (CI includes 0), C1 `-0.495` (CI includes 0), **C2 `-1.019` (95% CI `[-1.709, -0.379]`, excludes 0)**.
  - `Calibration-only` (27,828 / 34 races / 30 names): C0 `+0.150`, C1 `-0.034`, C2 `+0.368` (all 95% CIs include 0).
  - `Unseen` (20,519 / 21 races / 18 names): **C0 `+2.101` (95% CI `[+0.818, +3.565]`, excludes 0)**, **C1 `+0.929` (95% CI `[+0.014, +1.974]`, excludes 0)**, C2 `-0.284` (95% CI `[-0.889, +0.368]`, includes 0).
- **Evaluation II (All `Unseen`, 329,366 rows / 258 races / 128 names):**
  - **C0 `+0.829` (95% CI `[+0.561, +1.088]`, excludes 0)**, **C1 `+0.873` (95% CI `[+0.570, +1.179]`, excludes 0)**, C2 `+0.136` (95% CI `[-0.077, +0.355]`, includes 0).

### Q9. On which dataset is MAE computed?
On the exact locked test cohorts of Evaluation I (`id_sha256 = 5fa6eece...`, 125,912 rows) and Evaluation II (`id_sha256 = 1768a6cf...`, 329,366 rows), partitioned by `raw_tier` with per-tier `id_sha256` hashes locked in `rq2_final.csv`. For multi-seed CatBoost (`42, 2026, 31415`), per-record absolute error (in minutes) is averaged across the 3 seeds per `resultid`, then averaged over records. Record-weighted sums across the 3 Evaluation I tiers match `v28_prediction_checks.csv` and `tables_rq1_final.csv` to `< 1.5e-14` minutes. QC-144 sensitivity in Evaluation II (`329,222` rows) shifts RQ2 `ΔMAE` by at most `0.0029` min with zero sign changes.

### Q10. How is the Confidence Interval calculated?
Stratified cluster percentile bootstrap (`score_locked.py` lines 85–96):
- **Method:** 2.5th / 97.5th percentiles of `10,000` bootstrap replicates (`seed = 42`).
- **Resampling unit:** Entire `raceid` clusters resampled with replacement within each `eventyear`.
- **Pairing:** Record-level paired absolute-error difference `e_left(i) − e_right(i)` summed per race.
- **Weighting:** Record-weighted ratio estimator `sum(resampled delta sums) / sum(resampled record counts)`.

---

## 4. Issues Identified & Unverified Items

### 4.1 Verified Issues
1. **Variable Naming (`eventlocation` → `EventName`):** Source column name implies physical geography, whereas values are verbatim competition names. Must be standardized to `EventName` across all RQ2 configs, analysis code, tables, figures, and reports while preserving source-column traceability.
2. **`final_numbers.json` Boolean Serialization Bug (`report_locked.py` line 25):** `bool(row.ci_contains_zero)` casts `"False"` to `True`, corrupting 5 of 12 scored RQ2 CI flags in `final_numbers.json` (both `evaluation/out/` and `V37_moi/out/`).
3. **Missing Unique-EventName Counts in RQ2 Tables:** `rq2_final.csv` and `final_rq2_numbers.csv` report `rows` and `races` (race-year editions), but omit the number of **unique `EventName` strings** per tier (62, 30, 18 in Eval I; 128 in Eval II).
4. **Missing Pooled Overall RQ2 Table:** No dedicated table consolidates pooled full-test MAE With vs Without `EventName` alongside stratified per-tier results.
5. **Pre-existing `verify_package.py` Broken Reference (Out of Scope):** `reference/source_provenance.csv` still references deleted `alternatives/nhanh2_v2/*` files (commit `abe73b9`).

### 4.2 Items Unverifiable Without Restricted External Files
- Per-record prediction Parquet files (`pred_locked_catboost.parquet`, `pred_locked_a.parquet`, `reference/khue/predictions.parquet`) and raw CSVs (`results.csv`, `races_rows.csv`) are excluded from Git (`data/README.md`).
- Consequently:
  - Pooled Evaluation I overall 95% CIs for `CB_point − CB_F2` and `Hier − OLS` cannot be computed and are explicitly marked `N/A`.
  - Re-fitting models with normalized/case-folded `EventName` or physical city `location_id` cannot be performed in this environment (and would constitute a new protocol outside the locked V2 study).
  - Exact bootstrap replay from per-record residuals cannot be re-executed locally; instead, full arithmetic, hash, and cross-table consistency against V28/V29/V30/V32 packaged outputs is verified.

---

## 5. Remediation & Execution Plan

To standardize and complete RQ2 without modifying `main`, altering RQ1/RQ3, or overwriting any frozen V24–V40 experimental outputs:

1. **Preserve Immutable Artifacts:** Keep `reference/results/**`, `config/design_lock_reference.json`, `reports/Bao_cao_*.docx`, and `reports/poster_V40.pdf` completely untouched.
2. **Fix Targeted RQ2 Bug in `report_locked.py` (Line 25):** Parse `ci_contains_zero` explicitly (`str(row.ci_contains_zero).strip().lower() == "true"`) so future pipeline runs produce accurate RQ2 JSON booleans without affecting RQ1/RQ3.
3. **Create Formal RQ2 Config (`config/rq2_eventname_config.json`):** Lock the `eventlocation → EventName` mapping, feature sets (`F2` vs `F3`), model contrasts, tier definitions, scoring thresholds, and bootstrap specification.
4. **Build Reproducible RQ2 Standardization, Analysis & Validation Script (`tools/run_rq2_eventname.py`):**
   - Standardize `eventlocation → EventName` across race maps, test tiers, and V34 holdout tables without altering any values.
   - Generate all standardized RQ2 datasets, overall MAE tables, per-tier tables (including unique `EventName` counts), QC-144 sensitivity, development ladder, and audit discrepancy logs under `reports/RQ2/`.
   - Generate publication-quality figures (`reports/RQ2/figures/`) using `EventName` terminology, exact sample sizes, and 95% CIs.
   - Run automated integrity checks verifying row counts, Race IDs, exact value identity, tier disjointness, MAE parity, and absence of stale `EventLocation` labels in standardized outputs.
5. **Deliver Scientific Reports & Validation:**
   - `reports/RQ2/RQ2_REPORT.md` (academic English research report).
   - `reports/RQ2/RQ2_SUMMARY_VI.md` (Vietnamese executive summary for advisor presentation).
   - `reports/RQ2/RQ2_VALIDATION.md` (complete technical verification & reproducibility report).
6. **GitHub Handoff:** Commit all RQ2 work strictly on `task/rq2-eventname`, push to origin, and open a Pull Request targeting `main` (without merging).

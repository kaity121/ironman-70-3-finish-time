# RQ2 Validation & Reproducibility Report

- **Baseline Branch (Preserved Untouched — PR #8):** `task/rq2-eventname` (`88bf981`)
- **Updated Location + Weather Branch:** `task/rq2-location-weather`
- **Validation Scripts:**
  - `tools/run_rq2_eventname.py` (Layer A — Verbatim `EventName` baseline: **11 / 11 PASS**)
  - `tools/run_rq2_location_weather.py` (Layers B & C — Verified `location_id` + Retrospective ERA5 4-way ablation: **10 / 10 PASS**)
- **Configurations:**
  - `config/rq2_eventname_config.json`
  - `config/rq2_location_weather_config.json`
- **Automated Check Outputs:**
  - `reports/RQ2/tables/rq2_validation_checks.json` (`11 / 11 PASS`)
  - `reports/RQ2/tables/rq2_location_weather_validation.json` (`10 / 10 PASS`)

---

## 1. Code, Branch Isolation & Scope Verification

| Check Area | Verification Method | Result | Notes |
|---|---|---|---|
| **Branch isolation** | `git branch -vv`, `git log --oneline -5`, `git diff --name-status` | **PASS** | `main` (`412dccd`), `task/rq2-eventname` (PR #8 @ `88bf981`), and `rq2-catboost-handoff-20261204-175918` (PR #12 @ `36f5b54`) are untouched. All Location+Weather additions live strictly on `task/rq2-location-weather`. |
| **Layer A baseline script** | `python tools/run_rq2_eventname.py --validate-only` | **PASS** | `11 / 11` checks pass; zero drift in any original `EventName` table, config, or figure. |
| **PR #12 handoff independent audit** | `python -B tai_lap.py all --output <scratch>/verify_out` on extracted PR #12 archive | **PASS** | Exit code 0: `PASS: location, 24 result rows and all scored intervals` (re-scored from all 36 saved prediction Parquets) and `PASS: ERA5, three checkpoints and paired intervals`. |
| **Layer B & C full retraining + validation** | `python tools/run_rq2_location_weather.py --retrain --handoff-dir <scratch>/Ban_giao_Thao_RQ2_CatBoost_diem --threads 8` | **PASS** | All `36` CatBoost `1.2.10` point fits (`4` configs × `3` checkpoints × `3` seeds) completed on matched `640`-fit / `85`-test cohort; **10 / 10 checks pass**. |
| **Layer B & C standalone verification** | `python tools/run_rq2_location_weather.py --validate-only` | **PASS** | Independently recomputes all `15` prespecified matched pairwise contrasts (5 per checkpoint out of 18 mathematically possible pairs; excludes non-nested cross-modality `F2+Location − F2+ERA5`) and `10,000`-rep cluster-bootstrap 95% CIs from committed `rq2_four_way_paired_clusters.csv` without requiring ~170 MB handoff binaries (`10 / 10 PASS`). |
| **Python syntax checks** | `python -m py_compile tools/run_rq2_eventname.py tools/run_rq2_location_weather.py pipeline/V24_V40/scripts/report_locked.py` | **PASS** | All three scripts compile cleanly with exit code 0. |
| **No overwrite of frozen reference / RQ1 / RQ3 / poster** | `git diff --name-status task/rq2-eventname` & `git diff --name-status origin/main` | **PASS** | Zero modifications to `reference/results/**`, `config/design_lock_reference.json`, `reports/Bao_cao_*.docx`, `reports/poster_V40.pdf`, or any RQ1/RQ3 tables. |

---

## 2. Layer A Integrity Checks — Verbatim `EventName` Baseline (11 / 11 PASS)

| Integrity Criterion | Expected | Verified Result | Status |
|---|---|---|---|
| **Row counts** | `location_map`: 1,028; `location_tiers`: 385; `name_holdout`: 323 | `1,028`, `385`, `323` | **PASS** |
| **Cell-by-cell value identity (`EventName == eventlocation`)** | 100% exact match; zero alteration | `np.array_equal = True` across all 3 datasets; 0 empty; 0 whitespace diffs | **PASS** |
| **Race IDs & V24 splits** | `I`: 125,912 / 127; `II`: 329,366 / 258 | Exact match with `config/design_lock_reference.json` | **PASS** |
| **Tier assignment (`EventName_tier`)** | Independent recomputation matches `location_tiers.csv` 100% | Zero cross-tier overlaps of `raceid` or `EventName` | **PASS** |
| **MAE parity before vs. after standardization** | `0.0` drift vs. `final_rq2_numbers.csv` and `rq2_final.csv` | Max diff = `0.0e+00` across all 24 primary & 72 total rows | **PASS** |
| **Arithmetic & CI consistency** | `MAE_left − MAE_right == Delta_MAE`; exact CI flags | Max arithmetic diff = `1.34e-14`; 36/36 scored rows exact | **PASS** |
| **Pooled overall MAE cross-check** | Matches `v28_prediction_checks.csv` and `tables_rq1_final.csv` | Max diff = `7.11e-15` min across all 18 rows | **PASS** |
| **Derived CI cross-check (`Hier vs LR_name`)** | Matches `ci_dmae_final.csv` (`group=P`, `Hier vs LR`) | Max diff `< 1e-12` across all 6 rows | **PASS** |
| **No stale `EventLocation` headers** | 0 columns containing `eventlocation` in standardized CSVs | Verified across all 10 Layer A CSVs | **PASS** |
| **No fabricated data or CIs** | Missing Eval II tiers & pooled Eval I CIs explicitly `N/A` | Verified in CSVs and reports | **PASS** |

---

## 3. Layers B & C Integrity Checks — Verified Location & Retrospective ERA5 (10 / 10 PASS)

Recorded in `reports/RQ2/tables/rq2_location_weather_validation.json`:

| Check ID | Verification Scope | Verified Result | Status |
|---|---|---|---|
| `pr8_eventname_baseline_preserved` | Layer A `rq2_tier_primary_catboost.csv` untouched | 24 rows, 12 scored strata intact | **PASS** |
| `pr12_location_branch_integrity` | Layer B `rq2_location_verified_tiers.csv` arithmetic & CI flags | 24 rows (12 scored); max arithmetic diff = `9.77e-15`; exact CI flags | **PASS** |
| `four_way_cluster_cohort_dimensions` | Matched Eval II `new` 4-way cohort dimensions | `3` checkpoints × `85` test editions = `92,966` rows; `36` seed runs; `15` prespecified matched pairwise contrasts (out of `18` possible pairs) | **PASS** |
| `four_way_bootstrap_exact_recomputation` | Standalone `10,000`-rep cluster bootstrap (seed `42`) from `rq2_four_way_paired_clusters.csv` | Max MAE diff = `7.11e-15`, ΔMAE diff = `6.66e-16`, CI diff = `5.55e-16` across all 15 prespecified contrasts | **PASS** |
| `exact_reproduction_of_pr12_era5_branch` | Retrained `F2` and `F2+ERA5` vs. PR #12 Branch 02 `mae.csv` | Exact reproduction across `C0`, `C1`, `C2` (`max diff = 1.42e-14` min) | **PASS** |
| `seed_mean_mae_consistency` | Mean across seeds `42, 2026, 31415` matches cluster MAE | Max diff = `7.11e-15` min across all 12 model × checkpoint pairs | **PASS** |
| `identical_fit_test_cohort_sha256` | Exact cohort identity across all 4 configurations | Identical `fit_sha256 = b1a9b4936cc612a098d2f98d045e02f105b79d47d32eab47bf43d4c01ffeece1` (`689,346` rows) and `test_sha256 = f8152073cdf4b6b146456b24b62a672ab2365d7ef7f7aedc7ac0c2a50979f141` (`92,966` rows) | **PASS** |
| `retrospective_weather_properly_flagged` | Temporal availability metadata | All ERA5 models/contrasts flagged `retrospective = True`; `location_id` flagged `prospective_available = True` | **PASS** |
| `no_target_leakage_in_feature_config` | Feature schema check | Zero target or post-bike split columns (`finishtime`, `runtime`, `transition*`, `gap_min`, `percentilerank`) in feature lists | **PASS** |
| `coverage_audit_verified` | `rq2_location_weather_coverage_audit.csv` completeness | Confirms `85/85` Eval II `new` races (`92,966` rows) have 100% verified `location_id` + 100% single-day ERA5 | **PASS** |

**Training Environment Record (Layer C Retraining):**
- Python `3.14`, `catboost == 1.2.10` (exact match to PR #12 `requirements.txt`), `pandas == 3.0.3`, `numpy == 2.4.6`, `pyarrow == 26.0.1`, `matplotlib == 3.11.0`, `--threads 8`.
- **Feature-ordering verification note:** During initial Layer C retraining, placing ERA5 columns before checkpoint splits (`swimtime`/`biketime`) caused a minor CatBoost tie-breaking shift at `C1` (`0.172` min) and `C2` (`0.005` min) relative to PR #12 Branch 02, immediately caught by `exact_reproduction_of_pr12_era5_branch`. Aligning feature order strictly to PR #12 (`base_f2 [+ location_id] + splits[cp] [+ weather]`) reduced the discrepancy across all checkpoints to machine precision (`1.42e-14` min).

---

## 4. Report & Figure Audit

- **Number traceability:** Every MAE, $\Delta\text{MAE}$, nominal 95% CI, record count, race count, and unique location count in `RQ2_REPORT.md`, `RQ2_SUMMARY_VI.md`, and `RQ2_LOCATION_WEATHER_AUDIT.md` traces directly to `reports/RQ2/tables/*.csv`.
- **Visual inspection of all 7 figures:** Original figures `fig1`–`fig4` remain preserved; new figures `fig5_rq2_verified_location_delta_by_tier.png`, `fig6_rq2_four_way_ablation_eval2_new.png`, and `fig7_rq2_four_way_mae_bars.png` were visually inspected to verify crisp legibility, zero overlapping annotations, explicit nominal 95% CI labels, and prominent retrospective-weather disclosures.
- **Scientific-rigor & post-audit refinement checks:**
  - Zero causal-identification claims (all paired comparisons framed as *incremental predictive contribution*).
  - Explicit disclosure that all 95% CIs are **nominal (unadjusted)** without multiple-comparison adjustment, with contrast counts cleanly distinguished (`15` prespecified Layer C contrasts out of `18` possible pairs; `39` scored CatBoost contrasts across Layers A–C vs. `63` total per-tier/ablation contrasts when including the `24` Layer A linear/hierarchical contrasts across distinct model families).
  - Explicit **retrospective / post-hoc temporal leakage disclosure** for full-local-day (`00:00–23:00`) ERA5 weather at all checkpoints (`C0`, `C1`, `C2`), separating future causal weather research into `C0` pre-race forecasts vs. `C1`/`C2` strictly up-to-checkpoint weather observations.
  - Explicit scope boundary distinguishing unseen categorical `location_id` generalization under CatBoost from general geographic or structured physical course attributes.
  - Explicit documentation of bootstrap stratum sparsity (`Eval I calibration_only` has only `3` race clusters in `2020`), seed-to-seed variation (`~0.545` min across 3 seeds on `C1 F2+Location+ERA5` vs. `0.009–0.050` min for `F2`), DST non-24-hour local days (`3` races: two `25h` fit days and one `23h` test day), `545/640` fit `local_day_low_resolution` batch labels, `city_proxy` vs. `start_area` granularity, `1,026/1,028` active vs. `1,038/1,040` catalogued races, and `status == "verified"` filtering (excluding `raceid 980` despite its non-empty raw `location_id`).
  - Explicit warning not to compare raw MAE across different test populations (Layer A Eval II `258` races vs. Layer B/C Eval II `new` `85` races), plus note on the expected `0.038–0.055` min `F2` MAE shift between Layer B (`642` fit) and Layer C (`640` fit).
  - All untested mechanistic explanations labeled explicitly as working hypotheses; conclusions bounded strictly to evaluated V2 test conditions.
  - **Zero numerical or artifact modification during refinement:** All CSVs, JSONs, figures (`fig1`–`fig7`), model configurations, and PR #8/PR #12 reference outputs remain byte-for-byte unchanged; post-refinement checks pass (`run_rq2_eventname.py --validate-only` `11/11 PASS`, `run_rq2_location_weather.py --validate-only` `10/10 PASS`, `py_compile` exit `0`).

---

## 5. Limitations on What Could Not Be Executed / Re-run

1. **Layer A original V01–V40 full upstream retraining (`run_all.ps1 -Stage Full`)** was not re-executed because the 17 restricted upstream files (`data/README.md`) are absent from Git; Layer A tables remain locked and verified (`11/11 PASS`) against frozen `reference/results/`.
2. **ERA5 weather on Eval I (`106/127` races), Eval II `seen_fit` (`133/154`), and Eval II `calibration_only` (`14/18`)** was intentionally **not** trained because incomplete weather coverage across those tiers would create non-random subset bias; full-coverage weather modeling is therefore scoped strictly to Eval II `new` (`85/85` races).
3. **Linear/Hierarchical (`Hier`, `OLS`, `LR_name`) retraining with ERA5 weather** was not part of PR #12's CatBoost point handoff and was not added; Layer B/C focus strictly on locked CatBoost point comparisons, while Layer A linear/hierarchical contrasts are preserved intact.
4. **Repository binary size hygiene:** PR #12's ~170 MB binary/raw artifacts (`sample_master.csv.gz`, `36` `.parquet` files, `era5_phan_hoi_goc.zip`) are NOT duplicated into `task/rq2-location-weather`; instead, compact per-edition cluster sums (`rq2_four_way_paired_clusters.csv`, ~25 KB) enable full exact `10,000`-rep bootstrap verification in `<1` second directly from Git.

---

## 6. Known Pre-Existing Upstream Issues (Not Introduced by RQ2)

1. **Frozen `final_numbers.json` `ci_contains_zero` bug (Layer A):** Preserved untouched in frozen reference JSONs; root cause patched in `pipeline/V24_V40/scripts/report_locked.py` (line 25).
2. **Pre-existing `tools/verify_package.py` failure (out of RQ2 scope):** Raises `ValueError: Missing packaged source alternatives/nhanh2_v2/README_RUN.md` due to commit `abe73b9` on `main`. Left untouched.

---

## 7. Reproducibility Commands

From `IRONMAN_70_3_GiaHoi/`:

```powershell
# 1. Standalone validation of original EventName baseline (PR #8) — 11/11 PASS
python tools/run_rq2_eventname.py --validate-only

# 2. Standalone validation of Verified Location + 4-way ERA5 ablation (recomputes 10,000-rep CIs) — 10/10 PASS
python tools/run_rq2_location_weather.py --validate-only

# 3. Regenerate figures fig5-fig7 without retraining (uses committed tables)
python tools/run_rq2_location_weather.py

# 4. Full 36-model CatBoost 1.2.10 retraining from PR #12 handoff directory
python tools/run_rq2_location_weather.py --retrain --handoff-dir "<path-to>/Ban_giao_Thao_RQ2_CatBoost_diem" --threads 8

# 5. Python syntax checks
python -m py_compile tools/run_rq2_eventname.py tools/run_rq2_location_weather.py pipeline/V24_V40/scripts/report_locked.py
```

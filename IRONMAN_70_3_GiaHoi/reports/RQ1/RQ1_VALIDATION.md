# RQ1 Validation & Reproducibility Report

- **Branch:** `task/rq1-split-value`
- **Build & Validation Script:** [`tools/run_rq1_report.py`](../../tools/run_rq1_report.py)
- **Validation Output:** [`tables/rq1_validation_checks.json`](tables/rq1_validation_checks.json)
- **Overall Automated Validation Status:** **PASS (9 / 9 checks passed)**

---

## 1. Source Provenance & Branch Isolation

| Artifact Group | Authoritative Source | Branch / Commit |
|---|---|---|
| **Standardized `location_id` Primary V2 Suite (`125,912` / `323,319`)** | `reports/RQ1/data/{v2_loc_point_metrics,v2_loc_ci_10k,v2_loc_qc144}.csv`, `v2_loc_config.json` generated across unified Kaggle CPU (`Python 3.13.18`, `sklearn 1.6.1`, `pandas 2.3.3`, `numpy 2.1.3`, `pyarrow 23.0.1`, `catboost 1.2.10`; `10,000`-rep `rng.multinomial` paired bootstrap, `seed=42`) | Unified `location_id` evaluation (`100` main Parquets + `12` `F2`/`F3name` ablations verified) |
| **Historical Locked V24–V40 `eventlocation` Outputs** | `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/{tables_rq1_final,final_rq1_numbers,ci_dmae_final,rq1_old_new,b2_check,qc_sensitivity_final,qc_sensitivity_pairs}.csv`, `final_numbers.json`, `qc_sensitivity_decision.json` | `origin/main` (`412dccd`, untouched historical ablation reference) |
| **Thuany et al. (2025) RF Baseline** | Snapshots in `reports/RQ1/data/thuany_*.{csv,json}` (`verified_overall` in `thuany_rq2_tiers.csv`: `125,912` I / `323,319` II) + `10,000`-rep paired CIs in `v2_loc_ci_10k.csv` | `origin/feat/thuany-rf-baseline` (`26383b6`) |
| **Nikolaidis et al. (2023) Baseline** | Verified OLS refits & `10,000`-rep paired CIs on `location_id` verified fit/test splits (`v2_loc_config.json`, `v2_loc_point_metrics.csv`, `v2_loc_ci_10k.csv`) plus historical `nikolaidis_*.{csv,json}` | `origin/giahoi/nikolaidis-rq1-20261203-223725` (`cc5455b`) + verified `location_id` refit |
| **Verified `RF_fixed` (`3-seed F3id`; `1-seed F2/F3name`) & `B2_verified` Supplement** | Tables in `reports/RQ1/tables/{rf_location_gains,b2_verified_gains,rf_vs_b2_verified,rf_variant_contrasts_verified,rf_vs_thuany_cb_verified}_multinomial.csv` (`B=10,000`) and historical parity/CI audits in `reports/RQ1/data/{parity_local_vs_kaggle_4files,ci_diff_multinomial_vs_analyze}.csv` | Unified Kaggle `sklearn 1.6.1` (`3` seeds `42,2026,31415` for `F3id`; `seed=42` for `F2`/`F3name` ablations) |

All edits on `task/rq1-split-value` are confined to `IRONMAN_70_3_GiaHoi/reports/RQ1/` and RQ1 tooling under `IRONMAN_70_3_GiaHoi/tools/`. Zero files in `reference/results/**`, `config/design_lock_reference.json`, `reports/Bao_cao_*.docx`, `reports/poster_V40.pdf`, or RQ2/RQ3 directories were modified.

---

## 2. Automated Verification Summary

| Check | Result | Verified Evidence |
|---|---|---|
| `cohort_and_sha256_alignment` | **PASS** | Standardized verified cohorts (`125,912 / 127` Phase I, `fit 494,618 / 439`, `id_sha256 = 5fa6eecef84a25bcced78e5e99ac528ca45f3b4ea53047b5a28e517a43f8d56b`; `323,319 / 257` Phase II, `fit 696,396 / 642`, `id_sha256 = a83567c6c588e7d3e846d6f02d2c7118a5fdb984642e490b520b529120f7d0a3`), locked historical cohorts (`329,366 / 258`), `design_lock_reference.json`, `thuany_rq2_tiers.csv`, and `nikolaidis_config_and_checks.json` all verified. |
| `v2_table_and_ablation_parity` | **PASS** | Locked historical `tables_rq1_final.csv` vs `final_rq1_numbers.csv` max `\|MAE diff\|` = `3.553e-15` min; `48/48` `eventlocation` vs `location_id` rows verified (Phase I `same_test_cohort = True`, `125,912`; Phase II `same_test_cohort = False` cross-cohort `329,366` vs `323,319` with `delta_locid_minus_eventloc = NaN`). |
| `checkpoint_delta_arithmetic` | **PASS** | Max arithmetic diff (`MAE_to - MAE_from - delta`) across standardized V2, `RF_Thuany` (with paired 10k CIs), and Nikolaidis transitions is `1.421e-14` min; all reported 95% CIs bracket their point estimates. |
| `leader_parity_and_rankings` | **PASS** | All `12` standardized `location_id` rankings (`6` `all_6_v2_learned` + `6` `primary_T_group`) include verified `10,000`-rep paired CIs; locked `final_numbers.json` historical leaders also verified. |
| `thuany_v2_parity` | **PASS** | Max `|MAE / delta diff|` across `42` paired verified `Thuany_loc` comparisons (`125,912` / `323,319` in `v2_loc_ci_10k.csv` and `thuany_rq2_tiers.csv` `verified_overall`) is `9.326e-15` min; `8/8` `thuany_c1_unseen_diagnostics.csv` combinations and `thuany_config.json` verified. |
| `nikolaidis_lr_parity` | **PASS** | Max `|LR / Nikolaidis MAE / delta diff|` on verified `location_id` cohorts is `2.054e-15` min; all 4 verified OLS fits recorded in `v2_loc_config.json`. |
| `qc144_sensitivity` | **PASS** | Max verified `location_id` RQ1 `|MAE shift|` when excluding the 144 flagged Endurance records is `0.026013` min (`< 0.03` min, `II C2 LR`), with `0` `sign_changes`, `0` `pair_order_changes` (verified across `48` pairs in `data/v2_loc_qc144_pairs.csv`), `0` `T_rank_changes`, and `0` `P_rank_changes`. |
| `location_checkpoint_gains` | **PASS** | Four Table 5 cohorts verified; new standardized `CB_point` matches 6-decimal PR #12 Table 5 `LOCATION_MAES` with max diff = `4.852e-07` min. |
| `rf_verified_multinomial_parity` | **PASS** | Validates **`167`** evaluated unadjusted `B = 10,000` nominal 95% CIs across Tables 1–9 (`18+7+42+4+12+24+18+18+24 = 167`: `125` printed `[lo, hi]` + `42` `*`-tested Table 3 contrasts [`36` in-table + `6` `Hier` note]; `84` in Tables 6–9; `270` in `v2_loc_ci_10k.csv`), `112`-file SHA-256 manifest (`100` main + `12` ablations, `Python 3.13.18` on Kaggle vs `3.12.10` in PR #10 `thuany_config.json` & `3.13.7` local, `sklearn 1.6.1`, `catboost 1.2.10`, locked hyperparameters & `LR` `tol=1e-9` sensitivity `max |ΔMAE| = 0.012402` min; ranking impact not re-tested; difference combines solver tolerance and sklearn version (1.9.1 vs 1.6.1)), `F3id` upgraded to `Primary (3-seed)` & `Primary (3-seed vs 3-seed)` in Tables 6 & 9 (`F2`/`F3name` as 1-seed ablations), `18 / 18` negative `RF_fixed - B2_verified` pairs (`2.11%–31.73%` skill), Phase I & II `Thuany_loc_3seed` parity, `4-file` seed-42 parity (`max |pred diff| = 1.455e-11` s), and `0` historical `B=2,000` multinomial-vs-integers CI flips (`max diff = 0.0672` min). |

---

## 3. Deliverable Files & Verification Boundaries

### Generated Tables (`IRONMAN_70_3_GiaHoi/reports/RQ1/tables/`)
- `rq1_v2_point_metrics.csv`: Unified MAE, RMSE, Bias, $P_{90}$, Equal-Race MAE, seed SD, and Skill vs. `B2` across all standardized `location_id` V2 models (`B0`, `B2`, `LR`, `Hier`, `RF_fixed`, `RF_tuned`, `CB_point`, `q50`) and both literature baselines (`RF_Thuany`, `Nikolaidis_2023`) on verified `125,912` / `323,319` cohorts (`58` rows).
- `rq1_checkpoint_deltas.csv`: Sequential transitions (`C0 -> C1`, `C1 -> C2`, `C0 -> C2`) with `10,000`-rep paired 95% CIs for V2 models and `RF_Thuany`, plus Nikolaidis replacement note (`50` rows).
- `rq1_same_checkpoint_rankings.csv`: #1 vs #2 model margins and `10,000`-rep 95% CIs under both `all_6_v2_learned` and `primary_T_group` scopes (`12` rows).
- `rq1_nikolaidis_reconciled.csv`: Dedicated Nikolaidis vs. V2 `LR` and best-V2 reconciliation on verified `location_id` cohorts (`4` rows).
- `rq1_literature_baselines_comparison.csv`: Complete 70-row V2 vs. `Thuany_2025_RF` (`42` rows, all with `10,000`-rep paired CIs) & `Nikolaidis_2023_Univariate_LR` (`28` rows) comparison table.
- `rq1_qc144_sensitivity.csv`: Verified `location_id` Phase II QC-144 sensitivity (`26` rows: `B0, B2, LR, Hier, RF_fixed, RF_tuned, CB_point, q50` across `C0–C2` + `Nikolaidis` at `C1–C2`).
- `rq1_eventlocation_vs_location_id_ablation.csv`: Cross-cohort historical reference comparing frozen verbatim `eventlocation` (`125,912` / `329,366`) vs standardized `location_id` (`125,912` / `323,319`) across `48` `(Phase, Checkpoint, Model)` rows (`same_test_cohort = False` and `delta_locid_minus_eventloc = NaN` in Phase II).
- `rq1_location_gains.csv`: Entry-weighted MAE averaged over three seed-specific absolute errors and paired checkpoint gains for Table 5 (`4` rows).
- `rf_location_gains_multinomial.csv`, `b2_verified_gains_multinomial.csv`: Verified-cohort checkpoint MAEs and paired `10,000`-rep multinomial gains for 3-seed `RF_fixed (F3id)`, 1-seed `F2`/`F3name` ablations, and `B2_verified` (Table 6).
- `rf_vs_b2_verified_multinomial.csv`, `rf_variant_contrasts_verified_multinomial.csv`, `rf_vs_thuany_cb_verified_multinomial.csv`: Paired `RF_fixed - B2_verified` (`18` pairs, Table 7), `RF_fixed` location contrasts (`18` contrasts, Table 8; `F3id - F3name` is same-cohort on `323,319`), and `RF_fixed` vs 3-seed `Thuany_loc / CatBoost` (`24` pairs, Table 9; `RF_F3id` pairs are `Primary (3-seed vs 3-seed)`).
- `data/v2_loc_{point_metrics,ci_10k,qc144,qc144_pairs,112_manifest}.csv`, `data/v2_loc_config.json`, `data/parity_local_vs_kaggle_4files.csv`, `data/ci_diff_multinomial_vs_analyze.csv`: Committed standardized `location_id` summaries, `112`-file manifest, `48`-pair QC-144 comparison table, and parity audits.
- `tools/run_v2_location_kaggle.py`, `tools/score_v2_location_full.py`: Committed unified Kaggle runner and repo-portable `B = 10,000` scoring script.
- `rq1_validation_checks.json`: Machine-readable check status.

### Generated Figures (`IRONMAN_70_3_GiaHoi/reports/RQ1/figures/`)
- `fig1_rq1_mae_progression.png`: Two-panel checkpoint MAE curves (Standardized `location_id` V2 + `RF_Thuany` + `Nikolaidis` on `125,912` / `323,319`).
- `fig2_rq1_checkpoint_gains_and_gaps.png`: Two-panel chart of sequential split gains (with paired CIs including `RF_Thuany`) vs. same-checkpoint 95% CI forest plot.

### Verification Scope Boundaries
1. Per-record `.parquet` prediction files are excluded by `.gitignore`; pre-aggregated point metrics, `10,000`-rep paired CIs (`seed=42`, `rng.multinomial`), QC-144 checks, and metadata from the verified Kaggle CPU (`sklearn 1.6.1 / catboost 1.2.10`) run are committed under `reports/RQ1/data/` and verified by `tools/run_rq1_report.py`.
2. Nominal `95%` CIs across all reported contrasts are unadjusted for multiplicity; `II C0 F3id - F2` (`+0.235 [0.070, 0.422]`), `F3name` contrasts (`0%` `0/323,319` fit-name overlap in Phase II), and `1-seed F2` contrasts in Table 9 are labeled exploratory with no causal claims.
3. `sample_master` has no `athleteid` identifier, so repeat athletes competing across years cannot be tracked or separated in evaluation; race-cluster resampling accounts for within-edition correlation (`127` and `257` verified clusters).

---

## 4. Quick Reproduction

From `IRONMAN_70_3_GiaHoi/`, run:

```powershell
python tools/run_rq1_report.py
```

The default run validates nine checks, regenerates the core tables and figures, and renders Tables 5–9 from the committed CSVs. The surrounding report prose is edited by hand. Use `--validate-only` to check the CSVs and Markdown tables (5–9) without writing files.

To rebuild Table 5 from the 36 prediction files, supply the local location handoff from PR #12, commit `47f1688` (requires a Parquet reader such as PyArrow):

```sh
python tools/run_rq1_report.py --location-handoff /path/to/01_CatBoost_diem_ma_dia_diem
```

Adding `--validate-only` to that command also compares the full replay, including all CI bounds, with the committed CSV. The raw replay verifies test IDs and finish times and reproduces published PR #12 MAEs for every scored tier within 1e-9 minutes.

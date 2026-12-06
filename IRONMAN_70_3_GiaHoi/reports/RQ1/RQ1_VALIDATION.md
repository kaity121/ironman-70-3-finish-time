# RQ1 Validation & Reproducibility Report

- **Branch:** `task/rq1-split-value`
- **Build & Validation Script:** [`tools/run_rq1_report.py`](../../tools/run_rq1_report.py)
- **Validation Output:** [`tables/rq1_validation_checks.json`](tables/rq1_validation_checks.json)
- **Overall Automated Validation Status:** **PASS (9 / 9 checks passed)**

---

## 1. Source Provenance & Branch Isolation

| Artifact Group | Authoritative Source | Branch / Commit |
|---|---|---|
| **Locked V24–V40 RQ1 Outputs** | `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/{tables_rq1_final,final_rq1_numbers,ci_dmae_final,rq1_old_new,b2_check,qc_sensitivity_final,qc_sensitivity_pairs}.csv`, `final_numbers.json`, `qc_sensitivity_decision.json` | `origin/main` (`412dccd`) |
| **Thuany et al. (2025) RF Baseline** | Snapshots in `reports/RQ1/data/thuany_*.{csv,json}` copied byte-for-byte from `thuany_baseline/{metrics_thuany,checkpoint_deltas_thuany,comparison_vs_v2,c0_diagnostics,c1_unseen_diagnostics,rank_audit,rq2_tiers_thuany}.csv` and `config_thuany.json` | `origin/feat/thuany-rf-baseline` (`26383b6`) |
| **Nikolaidis et al. (2023) Baseline** | Snapshots in `reports/RQ1/data/nikolaidis_*.{csv,json}` copied byte-for-byte from `IRONMAN_70_3_GiaHoi/reference/results/Nikolaidis_2023/{nikolaidis_rq1_comparison,coefficients}.csv` and `config_and_checks.json` | `origin/giahoi/nikolaidis-rq1-20261203-223725` (`cc5455b`) |
| **Verified Unified `RF_fixed` & `B2_verified` Supplement** | Tables in `reports/RQ1/tables/{rf_location_gains,b2_verified_gains,rf_vs_b2_verified,rf_variant_contrasts_verified,rf_vs_thuany_cb_verified}_multinomial.csv` and diagnostics in `reports/RQ1/data/{parity_local_vs_kaggle_4files,ci_diff_multinomial_vs_analyze}.csv` generated from 18 Kaggle `sklearn 1.6.1` `RF_fixed` (`seed=42`) Parquets (local `sklearn 1.9.1` parity checked strictly on the 4 re-run `F3id` files; remaining 14 files run only on Kaggle `1.6.1`) and `score_locked.py` multinomial bootstrap (`B=2,000`) | Unified Task 4 evaluation (`18/18` Kaggle `sklearn 1.6.1`; `4-file` local `sklearn 1.9.1` parity check, `seed=42`) |

All edits on `task/rq1-split-value` are confined to `IRONMAN_70_3_GiaHoi/reports/RQ1/` and its two RQ1 scripts under `IRONMAN_70_3_GiaHoi/tools/`. Zero files in `reference/results/**`, `config/design_lock_reference.json`, `reports/Bao_cao_*.docx`, `reports/poster_V40.pdf`, or RQ2/RQ3 directories were modified.

---

## 2. Automated Verification Summary

| Check | Result | Verified Evidence |
|---|---|---|
| `cohort_and_sha256_alignment` | **PASS** | Phase I (`125,912` rows, `127` races, `id_sha256 = 5fa6eecef84a25bcced78e5e99ac528ca45f3b4ea53047b5a28e517a43f8d56b`) and Phase II (`329,366` rows, `258` races, `id_sha256 = 1768a6cff9155648d155f82e9ba0d67ec494e12c63e533fe8f5989fb97372893`) match `design_lock_reference.json`, `tables_rq1_final.csv`, `ci_dmae_final.csv`, `b2_check.csv`, `thuany_metrics.csv`, and `nikolaidis_config_and_checks.json` (all 4 Nikolaidis combinations `status = passed`, `test_truth_matches_v28 = true`). |
| `v2_table_parity` | **PASS** | Max `|MAE diff|` between `tables_rq1_final.csv` and `final_rq1_numbers.csv` is `3.553e-15` min. |
| `checkpoint_delta_arithmetic` | **PASS** | Max arithmetic diff (`MAE_to - MAE_from - delta`) across V2, Thuany, and Nikolaidis transitions is `1.599e-14` min; all reported 95% CIs bracket their point estimates. |
| `leader_parity_final_numbers_json` | **PASS** | All 6 primary `T`-group leaders match `final_numbers.json` (`rq1_leaders`) identically. |
| `thuany_v2_parity` | **PASS** | Max `|V2 MAE diff|` between `tables_rq1_final.csv` and `thuany_comparison_vs_v2.csv` is `3.553e-15` min; `8/8` `thuany_c1_unseen_diagnostics.csv` combinations verified and `thuany_config.json` source lock checked in `resolve_baseline_file()`. |
| `nikolaidis_lr_parity` | **PASS** | Max `|MAE / delta diff|` between `tables_rq1_final.csv` (`LR`) and `nikolaidis_rq1_comparison.csv` is `9.104e-15` min; all 4 `95%` CIs bracket `delta_mae_minutes`. |
| `qc144_sensitivity` | **PASS** | Max RQ1 `|MAE shift|` when excluding the 144 flagged Endurance records is `0.025377` min (`< 0.1` min), with `0` `sign_changes`, `0` `pair_order_changes`, `0` `T_rank_changes`, and `0` `P_rank_changes`. |
| `location_checkpoint_gains` | **PASS** | Four phase/feature pairs, exact cohort sizes, 12 pooled checkpoint MAEs within 0.000001 min of the locked PR #11 reconciliation values, three gain identities and their intervals. |
| `rf_verified_multinomial_parity` | **PASS** | Validates 84 unadjusted multinomial 95% CIs across the verified cohort (`125,912` / `127` Phase I; `323,319` / `257` Phase II), `18 / 18` negative `RF_fixed - B2_verified` pairs, arithmetic & CI bracketing, Phase I (`thuany_metrics.csv`) & Phase II (`thuany_rq2_tiers.csv`, `323,319`) `Thuany_loc_3seed` parity, `4-file` re-run `F3id` parity only (local `sklearn 1.9.1` vs. Kaggle `sklearn 1.6.1`: `max |pred diff| = 1.455e-11` s, `|ΔMAE| <= 1.776e-15` min; the remaining 14 unified files were run only on Kaggle `sklearn 1.6.1` without local re-runs), max `0.0672` min multinomial-vs-integers CI diff (`0` flips), and `Exploratory` labeling of `II C0 F3id - F2` and `1-seed vs 3-seed` benchmarks. |

---

## 3. Deliverable Files & Verification Boundaries

### Generated Tables (`IRONMAN_70_3_GiaHoi/reports/RQ1/tables/`)
- `rq1_v2_point_metrics.csv`: Unified MAE, RMSE, Bias, $P_{90}$, Equal-Race MAE, seed SD, and Skill vs. `B2` across all V2 models and both literature baselines (`60` rows).
- `rq1_checkpoint_deltas.csv`: Sequential transitions (`C0 -> C1`, `C1 -> C2`, `C0 -> C2`) with 95% CIs for V2 models, Thuany point transitions, and Nikolaidis replacement note (`50` rows).
- `rq1_same_checkpoint_rankings.csv`: #1 vs #2 model margins and 95% CIs under both `all_6_v2_learned` and `primary_T_group` scopes (`12` rows).
- `rq1_nikolaidis_reconciled.csv`: Dedicated Nikolaidis vs. V2 `LR` and best-V2 reconciliation (`4` rows).
- `rq1_literature_baselines_comparison.csv`: Complete 70-row V2 vs. Thuany (`42` rows) & Nikolaidis (`28` rows) comparison table.
- `rq1_qc144_sensitivity.csv`: RQ1 subset of QC-144 sensitivity (`25` rows).
- `rq1_location_gains.csv`: Entry-weighted MAE averaged over three seed-specific absolute errors and paired checkpoint gains for Table 5.
- `rf_location_gains_multinomial.csv`, `b2_verified_gains_multinomial.csv`: Verified-cohort checkpoint MAEs and paired multinomial gains for 1-seed unified Kaggle `RF_fixed` (`F2`, `F3id`, `F3name`, `seed=42`) and `B2_verified` (Table 6).
- `rf_vs_b2_verified_multinomial.csv`, `rf_variant_contrasts_verified_multinomial.csv`, `rf_vs_thuany_cb_verified_multinomial.csv`: Paired `RF_fixed - B2_verified` (`18` pairs, Table 7), `RF_fixed` location contrasts (`18` contrasts, Table 8), and exploratory `1-seed RF_fixed` vs `3-seed Thuany_loc / CatBoost` (`24` pairs, Table 9).
- `data/parity_local_vs_kaggle_4files.csv`, `data/ci_diff_multinomial_vs_analyze.csv`: Task 4A 4-file `F3id` local-vs-Kaggle parity table and `score_locked.py` multinomial vs `analyze.py` integers bootstrap sensitivity comparison (`18` intervals).
- `rq1_validation_checks.json`: Machine-readable check status.

### Generated Figures (`IRONMAN_70_3_GiaHoi/reports/RQ1/figures/`)
- `fig1_rq1_mae_progression.png`: Two-panel checkpoint MAE curves (V2 + Thuany + Nikolaidis).
- `fig2_rq1_checkpoint_gains_and_gaps.png`: Two-panel chart of sequential split gains vs. same-checkpoint 95% CI forest plot.

### Verification Scope Boundaries
1. Per-record `.parquet` prediction files (`predictions_thuany.parquet` and V2 `cache/V25–V27/*.parquet`) are excluded by `.gitignore`, preventing computation of new paired bootstrap CIs for `RF_Thuany` vs. V2 or `RF_fixed` vs. `RF_tuned` from raw predictions in Git.
2. The main V2 and literature comparisons use intervals from the locked `ci_dmae_final.csv` (`V29` bootstrap) and `nikolaidis_rq1_comparison.csv` (`10,000` race-within-year replicates, `seed=42`). Table 5 uses a fresh paired bootstrap on PR #12 predictions.
3. Section 3.6 (Tables 6–9) uses `score_locked.py`'s exact `rng.multinomial + np.quantile` paired race-cluster bootstrap (`B=2,000`) on unified Kaggle `sklearn 1.6.1` `RF_fixed` (`seed=42`) and `B2_verified` predictions. `84` nominal 95% CIs are unadjusted for multiplicity; `II C0 F3id - F2` (`+0.231 [0.064, 0.421]`), `F3name` contrasts (`0%` `0/323,319` fit-name overlap in Phase II), and `1-seed RF vs 3-seed Thuany/CatBoost` comparisons are classified as exploratory observational comparisons with no causal claims. Verified-cohort `RF_fixed` (`F2`, `F3id`, `F3name`) ran only `1` seed (`42`) and seed-to-seed variance was not re-measured on the verified cohort; the external reference is `seed_sd_mae_minutes` from locked V2 `RF_fixed` (`3` seeds `42, 2026, 31415`, full cohort, `F3` `eventlocation`) across all 6 `Phase × Checkpoint` cells (`0.002939`, `0.003662`, `0.001331` min in Phase I; `0.001729`, `0.003283`, `0.001734` min in Phase II; max **`0.003662` min ≈ `0.0037` min** at Phase I `C1` in `tables_rq1_final.csv`). Consequently, `RF` vs. `Thuany`/`CatBoost` comparisons remain strictly exploratory.
4. `sample_master` has no `athleteid` identifier, so repeat athletes competing across years cannot be tracked or separated in evaluation; race-cluster resampling accounts for within-edition correlation (`127` and `257` verified clusters).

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

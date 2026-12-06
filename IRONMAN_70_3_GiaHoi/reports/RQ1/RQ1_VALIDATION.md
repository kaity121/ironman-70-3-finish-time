# RQ1 Validation & Reproducibility Report

- **Branch:** `task/rq1-split-value`
- **Build & Validation Script:** [`tools/run_rq1_report.py`](../../tools/run_rq1_report.py)
- **Validation Output:** [`tables/rq1_validation_checks.json`](tables/rq1_validation_checks.json)
- **Overall Automated Validation Status:** **PASS (8 / 8 checks passed)**

---

## 1. Source Provenance & Branch Isolation

| Artifact Group | Authoritative Source | Branch / Commit |
|---|---|---|
| **Locked V24–V40 RQ1 Outputs** | `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/{tables_rq1_final,final_rq1_numbers,ci_dmae_final,rq1_old_new,b2_check,qc_sensitivity_final,qc_sensitivity_pairs}.csv`, `final_numbers.json`, `qc_sensitivity_decision.json` | `origin/main` (`412dccd`) |
| **Thuany et al. (2025) RF Baseline** | Snapshots in `reports/RQ1/data/thuany_*.{csv,json}` copied byte-for-byte from `thuany_baseline/{metrics_thuany,checkpoint_deltas_thuany,comparison_vs_v2,c0_diagnostics,c1_unseen_diagnostics,rank_audit,rq2_tiers_thuany}.csv` and `config_thuany.json` | `origin/feat/thuany-rf-baseline` (`26383b6`) |
| **Nikolaidis et al. (2023) Baseline** | Snapshots in `reports/RQ1/data/nikolaidis_*.{csv,json}` copied byte-for-byte from `IRONMAN_70_3_GiaHoi/reference/results/Nikolaidis_2023/{nikolaidis_rq1_comparison,coefficients}.csv` and `config_and_checks.json` | `origin/giahoi/nikolaidis-rq1-20261203-223725` (`cc5455b`) |

All edits on `task/rq1-split-value` are confined to `IRONMAN_70_3_GiaHoi/reports/RQ1/` and its two RQ1 scripts under `IRONMAN_70_3_GiaHoi/tools/`. Zero files in `reference/results/**`, `config/design_lock_reference.json`, `reports/Bao_cao_*.docx`, `reports/poster_V40.pdf`, or RQ2/RQ3 directories were modified.

---

## 2. Automated Verification Summary

| Check | Result | Verified Evidence |
|---|---|---|
| `cohort_and_sha256_alignment` | **PASS** | Phase I (`125,912` rows, `127` races, `id_sha256 = 5fa6eecef84a25bcced78e5e99ac528ca45f3b4ea53047b5a28e517a43f8d56b`) and Phase II (`329,366` rows, `258` races, `id_sha256 = 1768a6cff9155648d155f82e9ba0d67ec494e12c63e533fe8f5989fb97372893`) match across `tables_rq1_final.csv`, `ci_dmae_final.csv`, `b2_check.csv`, `thuany_metrics.csv`, and `nikolaidis_config_and_checks.json` (all 4 Nikolaidis combinations `status = passed`, `test_truth_matches_v28 = true`). |
| `v2_table_parity` | **PASS** | Max `|MAE diff|` between `tables_rq1_final.csv` and `final_rq1_numbers.csv` is `3.553e-15` min. |
| `checkpoint_delta_arithmetic` | **PASS** | Max arithmetic diff (`MAE_to - MAE_from - delta`) across V2, Thuany, and Nikolaidis transitions is `1.599e-14` min; all reported 95% CIs bracket their point estimates. |
| `leader_parity_final_numbers_json` | **PASS** | All 6 primary `T`-group leaders match `final_numbers.json` (`rq1_leaders`) identically. |
| `thuany_v2_parity` | **PASS** | Max `|V2 MAE diff|` between `tables_rq1_final.csv` and `thuany_comparison_vs_v2.csv` is `3.553e-15` min. |
| `nikolaidis_lr_parity` | **PASS** | Max `|MAE / delta diff|` between `tables_rq1_final.csv` (`LR`) and `nikolaidis_rq1_comparison.csv` is `9.104e-15` min; all 4 `95%` CIs bracket `delta_mae_minutes`. |
| `qc144_sensitivity` | **PASS** | Max RQ1 `|MAE shift|` when excluding the 144 flagged Endurance records is `0.025377` min (`< 0.1` min), with `0` sign changes and `0` rank changes. |
| `location_checkpoint_gains` | **PASS** | Four phase/feature pairs, exact cohort sizes, 12 pooled checkpoint MAEs within 0.000001 min of the locked PR #11 reconciliation values, three gain identities and their intervals. |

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
- `rq1_validation_checks.json`: Machine-readable check status.

### Generated Figures (`IRONMAN_70_3_GiaHoi/reports/RQ1/figures/`)
- `fig1_rq1_mae_progression.png`: Two-panel checkpoint MAE curves (V2 + Thuany + Nikolaidis).
- `fig2_rq1_checkpoint_gains_and_gaps.png`: Two-panel chart of sequential split gains vs. same-checkpoint 95% CI forest plot.

### Verification Scope Boundaries
1. Per-record `.parquet` prediction files (`predictions_thuany.parquet` and V2 `cache/V25–V27/*.parquet`) are excluded by `.gitignore`, preventing computation of new paired bootstrap CIs for `RF_Thuany` vs. V2 or `RF_fixed` vs. `RF_tuned` from raw predictions in Git.
2. The main V2 and literature comparisons use intervals from the locked `ci_dmae_final.csv` (`V29` bootstrap) and `nikolaidis_rq1_comparison.csv` (`10,000` race-within-year replicates, `seed=42`). Table 5 uses a fresh paired bootstrap on PR #12 predictions.

---

## 4. Quick Reproduction

From `IRONMAN_70_3_GiaHoi/`, run:

```powershell
python tools/run_rq1_report.py
```

The default run validates eight checks, regenerates the original tables and figures, and renders Table 5 from the committed CSV. The surrounding report prose is edited by hand. Use `--validate-only` to check the CSV and Markdown table without writing files.

To rebuild Table 5 from the 36 prediction files, supply the local location handoff from PR #12, commit `47f1688` (requires a Parquet reader such as PyArrow):

```sh
python tools/run_rq1_report.py --location-handoff /path/to/01_CatBoost_diem_ma_dia_diem
```

Adding `--validate-only` to that command also compares the full replay, including all CI bounds, with the committed CSV. The raw replay verifies test IDs and finish times and reproduces published PR #12 MAEs for every scored tier within 1e-9 minutes.

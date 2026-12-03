# Research Question 2 (RQ2): Does Including `EventName` Improve IRONMAN 70.3 Finish-Time Prediction, Particularly for Competition Names Unseen in Training?

**Project:** IRONMAN 70.3 Finish-Time Prediction V2 (`IRONMAN_70_3_GiaHoi/`)  
**Protocol Lock:** `IRONMAN-70.3-V2-V24-1` (`config/design_lock_reference.json`, `config/rq2_eventname_config.json`)  
**RQ2 Lead:** Thảo  
**Status:** Audited, Standardized (`EventLocation → EventName`), and Validated

---

## 1. Research Question

> **RQ2:** *Does including `EventName` improve IRONMAN 70.3 finish-time prediction, particularly for competition names unseen in training?*

Endurance triathlon finish times vary substantially across competitions due to course elevation, swim conditions (ocean vs. river vs. lake), road surfaces, typical weather, and field composition. Including an event identifier as a predictor is therefore intuitively appealing. However, in real-world prospective deployment, new competition editions, rebranded events, and cross-source naming shifts routinely introduce event names that never appeared during model training. If a model relies heavily on memorizing event-specific string identities, performance may improve on recurring events while degrading when encountering unseen competition names.

This study evaluates the net predictive impact of adding `EventName` under the frozen IRONMAN 70.3 V2 experimental protocol, comparing identical model specifications **with** versus **without** `EventName` on the exact same test records across two prospective evaluation periods, three race checkpoints (`C0`, `C1`, `C2`), and three mutually exclusive competition-name appearance tiers (`Seen in Training`, `Calibration-only`, and `Unseen`).

---

## 2. Methodology

### 2.1 Variable Provenance and Standardization (`EventLocation → EventName`)

In the upstream relational schema (`pipeline/V01_V06/evidence/Triathlon_Schema.sql`, `dbo.Races.EventLocation`; exported in `data/dao/races_rows.csv`), the race-level string attribute is named `EventLocation`. Audit of all 1,028 active races (`reference/results/V06_V15/location_map.csv`) established that this column actually stores **verbatim competition names** (e.g., `"IRONMAN 70.3 Florida"`, `"IRONMAN 70.3 Middle East Championship Bahrain"`, `"IRONMAN 70.3 World Championship"`, `"Ironman 70.3 Alcúdia-Mallorca"`), rather than standardized physical cities or geographic coordinates. Independent physical-venue verification (V13) covered only 20 of 1,028 races (Augusta, GA and Oceanside, CA), leaving 98.1% of races unverified at the city level.

Accordingly, for RQ2 standardization:
- Upstream source tables retain `eventlocation` for full compatibility with frozen V24–V40 artifacts.
- All RQ2 analytical configs, datasets, tables, figures, and reports standardize the analytical variable name to **`EventName`**.
- **Zero value alteration:** Cell values are preserved byte-for-byte with no whitespace stripping, case-folding, alias merging, or record dropping (323 unique `EventName` strings across 1,028 races; 0 empty strings; 0 whitespace discrepancies).

### 2.2 Controlled Paired Comparison Design (With vs. Without `EventName`)

To isolate the causal contribution of `EventName` within the locked V2 modeling framework, every comparison pairs two models that hold **all other experimental conditions strictly constant**: identical training set, identical test records (verified via SHA-256 `id_sha256`), identical checkpoint splits, identical baseline covariates, identical tuning protocol, and identical random seeds.

- **Covariates WITHOUT `EventName` (Feature Family `F2`):** `gender`, `ageband`, `eventyear`, `countryiso`, plus checkpoint splits.
- **Covariates WITH `EventName` (Feature Family `F3`):** `gender`, `ageband`, `eventyear`, `countryiso`, **`EventName`**, plus identical checkpoint splits.
- **Checkpoints (all predicting total `FinishTime` in seconds, scored as MAE in minutes):**
  - **`C0` (Pre-race):** Baseline covariates only (`F2` vs. `F3`).
  - **`C1` (After swimming):** Baseline covariates + `SwimTime`.
  - **`C2` (After cycling):** Baseline covariates + `SwimTime` + `BikeTime`.

**Model Pairs Evaluated:**
1. **Primary Comparison — CatBoost Point (`CB_point` [F3, With `EventName`] vs. `CB_F2` [F2, Without `EventName`]):**
   - Locked V19 RMSE CatBoost hyperparameters held identical between `F3` and `F2` (`C0`: depth 4, lr 0.03, L2 10, 457 trees; `C1`: depth 4, lr 0.08, L2 10, 235 trees; `C2`: depth 4, lr 0.03, L2 10, 764 trees).
   - Native CatBoost categorical encoding for `EventName` (no stripping or aliasing).
   - Trained across 3 locked seeds (`42, 2026, 31415`); per-record absolute error (in minutes) is averaged across the 3 seeds for each `resultid` prior to aggregation.
2. **Secondary Linear Contrasts (Seed 42, Fit-only `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler`):**
   - **Hierarchical REML (`Hier`) vs. `OLS` (F2, Without `EventName`):** `Hier` uses `F2` fixed effects plus a profiled exact REML random intercept on `EventName`, assigning random effect $u = 0$ to unseen `EventName` values.
   - **Hierarchical REML (`Hier`) vs. `LR_name` (F3, With One-Hot `EventName`):** Tests random-intercept partial pooling versus unpenalized one-hot encoding of `EventName` (`LR_name` predictions are identical to RQ1 `LR`).

**Evaluation Metric:**

$$\Delta\text{MAE} = \text{MAE}_{\text{with EventName}} - \text{MAE}_{\text{without EventName}}$$

- $\Delta\text{MAE} < 0$: Including `EventName` reduces prediction error (improvement).
- $\Delta\text{MAE} > 0$: Including `EventName` increases prediction error (degradation).
- $\Delta\text{MAE} \approx 0$ (or 95% CI spanning 0): No statistically supported difference under the cluster-bootstrap uncertainty estimate.

### 2.3 Evaluation Windows and `EventName` History Tiers

Splits follow strict chronological race-grouped partitioning with zero `raceid` overlap across roles (main-scoring-eligible Age-Group 18–74 cohort: 1,152,545 records after excluding 113 Endurance records with `FinishTime <= SwimTime + BikeTime`):

- **Evaluation I (Within Kaggle 2004–2020):** Fit 2004–2016 (495,489 records / 440 races) | Calibration 2017–2018 (201,778 / 203) | **Test 2019–2020 (125,912 records / 127 races / 110 unique `EventName`s)**.
- **Evaluation II (Cross-source Kaggle → Endurance):** Fit 2004–2018 (697,267 / 643, Kaggle) | Calibration 2019–2020 (125,912 / 127, Kaggle) | **Test 2021–2023 (329,366 records / 258 races / 128 unique `EventName`s, Endurance)**.

Note that calibration sets are **never** used to fit point-prediction models; they are used only for RQ3 interval calibration and to classify test competition names into three mutually exclusive history tiers using exact verbatim case-sensitive string matching (`V14 raw_tier` protocol):
1. **`Seen in Training` (`seen_fit`):** Exact `EventName` appeared in that period's training (`fit`) set.
2. **`Calibration-only` (`calibration_only`):** Exact `EventName` did not appear in `fit`, but appeared in that period's `calibration` set (hence still unseen by the fitted point models).
3. **`Unseen` (`new`):** Exact `EventName` appeared in neither `fit` nor `calibration` prior to the test window.

Strata with fewer than 200 test records or 20 test races are marked `count_only` (`N/A`) under the locked V30 reporting rule.

### 2.4 Statistical Uncertainty (Cluster Bootstrap 95% CI)

All per-tier 95% confidence intervals (and Evaluation II overall CIs) come directly from the frozen V30 bootstrap procedure (`pipeline/V24_V40/scripts/score_locked.py`, lines 85–96):
- **Method:** Nonparametric percentile 95% CI (2.5th and 97.5th percentiles).
- **Resampling unit:** Whole `raceid` clusters resampled with replacement within each `eventyear` stratum (`10,000` replicates, RNG seed `42`).
- **Pairing & weighting:** Record-level paired error differences $e_{\text{left}}(i) - e_{\text{right}}(i)$ summed per race, combined via the record-weighted ratio estimator.
- **Note on pooled Evaluation I CIs:** Because per-record prediction Parquet files are restricted external artifacts absent from Git, pooled Evaluation I overall 95% CIs for `CB_point − CB_F2` and `Hier − OLS` cannot be recomputed and are explicitly reported as `N/A` (never fabricated). All per-tier Evaluation I CIs and all Evaluation II CIs are exact locked outputs.

---

## 3. Results

### 3.1 Composition of Test Sets Across `EventName` History Tiers

#### Table 1. Test-Set Composition by Verbatim `EventName` History Tier and Cross-Source Casing Diagnostic
*Units: counts (records, races, unique `EventName` strings) and proportions. Source: `reports/RQ2/tables/rq2_tier_composition.csv` (derived from `reference/results/V06_V15/location_tiers.csv` and `location_map.csv`).*

| Evaluation | `EventName` Tier | Locked `raw_tier` | Test Records | Share of Test | Test Races | Unique `EventName`s | Scored? (`≥200` rec & `≥20` races) | Diagnostic: Case-Folded Match in Prior Fit/Cal (Races / Records) |
|---|---|---|---:|---:|---:|---:|:---:|---|
| **Eval I** (2019–2020) | Seen in Training | `seen_fit` | 77,565 | 61.6% | 72 | 62 | Yes | 72 / 77,565 (100% fit) |
| **Eval I** (2019–2020) | Calibration-only | `calibration_only` | 27,828 | 22.1% | 34 | 30 | Yes | 34 / 27,828 (100% cal-only) |
| **Eval I** (2019–2020) | Unseen | `new` | 20,519 | 16.3% | 21 | 18 | Yes | 0 / 0 (1 race / 1,658 rec matches normalized candidate) |
| **Eval I** (2019–2020) | *Total* | *All* | *125,912* | *100.0%* | *127* | *110* | *—* | *—* |
| **Eval II** (2021–2023) | Seen in Training | `seen_fit` | 0 | 0.0% | 0 | 0 | No (`N/A`) | 0 / 0 |
| **Eval II** (2021–2023) | Calibration-only | `calibration_only` | 0 | 0.0% | 0 | 0 | No (`N/A`) | 0 / 0 |
| **Eval II** (2021–2023) | Unseen | `new` | 329,366 | 100.0% | 258 | 128 | Yes | **154 / 195,085 (59.2%)** [136 fit + 18 cal-only]; 164 / 206,024 (62.6%) normalized |
| **Eval II** (2021–2023) | *Total* | *All* | *329,366* | *100.0%* | *258* | *128* | *—* | *—* |

*Column definitions:* `Test Races` counts distinct `raceid` editions (a recurring event held in both 2019 and 2020 counts as 2 races and 1 unique `EventName`). `Unverified (Empty)` has 0 records in both periods and is omitted for brevity. Diagnostic columns are strictly descriptive and were not used in model training or tier assignment.

A key structural finding emerges immediately from Table 1 (visualized in **Figure 4**): **Evaluation II contains 0 `Seen in Training` and 0 `Calibration-only` records** because Kaggle (2004–2020) labels races with uppercase `"IRONMAN 70.3 ..."` (767/770 races) whereas Endurance (2021–2023) labels all 258 races with title-case `"Ironman 70.3 ..."`. Under verbatim case-sensitive encoding, every Evaluation II test competition name is treated as completely unseen by both the tier rule and the fitted models.

![EventName Tier Composition and Cross-Source Casing Diagnostic](figures/fig4_rq2_eventname_tier_composition.png)

---

### 3.2 Overall (Pooled Full-Test) MAE Comparison: With vs. Without `EventName`

#### Table 2. Pooled Full-Test MAE and $\Delta\text{MAE}$ (With vs. Without `EventName`) Across Evaluation Periods and Checkpoints
*Units: MAE, $\Delta\text{MAE}$, and 95% CI in minutes. $\Delta\text{MAE} = \text{MAE}_{\text{Left}} - \text{MAE}_{\text{Right}}$ (negative favors Left). Source: `reports/RQ2/tables/rq2_mae_overall.csv` (verified against `v28_prediction_checks.csv`, `tables_rq1_final.csv`, `rq2_final.csv`, and `ci_dmae_final.csv`).*

| Eval | Checkpoint | Contrast (Left vs. Right) | Test Records | Races | Unique Names | MAE Left (min) | MAE Right (min) | $\Delta\text{MAE}$ (min) | 95% CI (min) | CI Contains 0? |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **I** | **C0** (Pre-race) | **CatBoost: With vs. Without `EventName`** | 125,912 | 127 | 110 | 36.217 | 36.123 | **+0.094** | N/A* | N/A* |
| **I** | **C1** (After swim) | **CatBoost: With vs. Without `EventName`** | 125,912 | 127 | 110 | 28.413 | 28.575 | **−0.161** | N/A* | N/A* |
| **I** | **C2** (After bike) | **CatBoost: With vs. Without `EventName`** | 125,912 | 127 | 110 | 14.335 | 14.927 | **−0.593** | N/A* | N/A* |
| **II** | **C0** (Pre-race) | **CatBoost: With vs. Without `EventName`** | 329,366 | 258 | 128 | 42.132 | 41.303 | **+0.829** | **[+0.561, +1.088]** | **No** |
| **II** | **C1** (After swim) | **CatBoost: With vs. Without `EventName`** | 329,366 | 258 | 128 | 33.825 | 32.952 | **+0.873** | **[+0.570, +1.179]** | **No** |
| **II** | **C2** (After bike) | **CatBoost: With vs. Without `EventName`** | 329,366 | 258 | 128 | 15.720 | 15.584 | **+0.136** | [−0.077, +0.355] | Yes |
| **I** | **C0** | Linear: `Hier` (RI) vs. `OLS` (No Name) | 125,912 | 127 | 110 | 36.705 | 36.964 | −0.259 | N/A* | N/A* |
| **I** | **C1** | Linear: `Hier` (RI) vs. `OLS` (No Name) | 125,912 | 127 | 110 | 30.619 | 29.895 | +0.723 | N/A* | N/A* |
| **I** | **C2** | Linear: `Hier` (RI) vs. `OLS` (No Name) | 125,912 | 127 | 110 | 14.884 | 15.468 | −0.583 | N/A* | N/A* |
| **II** | **C0** | Linear: `Hier` (RI) vs. `OLS` (No Name) | 329,366 | 258 | 128 | 41.678 | 41.484 | **+0.194** | **[+0.065, +0.337]** | **No** |
| **II** | **C1** | Linear: `Hier` (RI) vs. `OLS` (No Name) | 329,366 | 258 | 128 | 34.405 | 34.100 | **+0.305** | **[+0.095, +0.538]** | **No** |
| **II** | **C2** | Linear: `Hier` (RI) vs. `OLS` (No Name) | 329,366 | 258 | 128 | 16.542 | 16.320 | +0.222 | [−0.182, +0.663] | Yes |
| **I** | **C0** | Linear: `Hier` (RI) vs. `LR_name` (One-Hot) | 125,912 | 127 | 110 | 36.705 | 36.730 | −0.025 | [−0.080, +0.014] | Yes |
| **I** | **C1** | Linear: `Hier` (RI) vs. `LR_name` (One-Hot) | 125,912 | 127 | 110 | 30.619 | 30.768 | **−0.149** | **[−0.401, −0.006]** | **No** |
| **I** | **C2** | Linear: `Hier` (RI) vs. `LR_name` (One-Hot) | 125,912 | 127 | 110 | 14.884 | 14.887 | **−0.003** | **[−0.004, −0.001]** | **No** |
| **II** | **C0** | Linear: `Hier` (RI) vs. `LR_name` (One-Hot) | 329,366 | 258 | 128 | 41.678 | 41.698 | −0.020 | [−0.052, +0.003] | Yes |
| **II** | **C1** | Linear: `Hier` (RI) vs. `LR_name` (One-Hot) | 329,366 | 258 | 128 | 34.405 | 34.428 | **−0.023** | **[−0.043, −0.003]** | **No** |
| **II** | **C2** | Linear: `Hier` (RI) vs. `LR_name` (One-Hot) | 329,366 | 258 | 128 | 16.542 | 16.546 | −0.004 | [−0.007, +0.000] | Yes |

*\*Note:* Pooled Evaluation I CIs for `CB_point − CB_F2` and `Hier − OLS` are `N/A` because per-record prediction Parquets are external to Git; per-tier 95% CIs are reported in Tables 3 and 4. Evaluation I pooled CIs for `Hier − LR_name` are exact from `ci_dmae_final.csv` (`group = P`, `Hier vs LR`).

---

### 3.3 Stratified Results Across the Three `EventName` History Tiers (Primary CatBoost Comparison)

#### Table 3. Primary RQ2 Comparison (`CatBoost With EventName [CB_point]` vs. `CatBoost Without EventName [CB_F2]`) by Evaluation, Checkpoint, and `EventName` Tier
*Units: MAE, $\Delta\text{MAE}$, and 95% CI in minutes. $\Delta\text{MAE} = \text{MAE}_{\text{With}} - \text{MAE}_{\text{Without}}$. Source: `reports/RQ2/tables/rq2_tier_primary_catboost.csv` (matching `reference/results/evaluation/out/final_rq2_numbers.csv` to 0.0 difference).*

| Eval | Checkpoint | `EventName` Tier | Test Records | Races | Unique Names | MAE With `EventName` (min) | MAE Without `EventName` (min) | $\Delta\text{MAE}$ (min) | 95% CI (min) | CI Excludes 0? | Interpretation |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **I** | **C0** | Seen in Training | 77,565 | 72 | 62 | 35.832 | 36.289 | −0.457 | [−1.168, +0.253] | No | Observed gain; CI includes 0 |
| **I** | **C0** | Calibration-only | 27,828 | 34 | 30 | 36.780 | 36.630 | +0.150 | [−0.919, +1.312] | No | Inconclusive |
| **I** | **C0** | Unseen | 20,519 | 21 | 18 | 36.908 | 34.807 | **+2.101** | **[+0.818, +3.565]** | **Yes** | **CI-supported harm** |
| **I** | **C1** | Seen in Training | 77,565 | 72 | 62 | 28.327 | 28.822 | −0.495 | [−1.365, +0.406] | No | Observed gain; CI includes 0 |
| **I** | **C1** | Calibration-only | 27,828 | 34 | 30 | 28.837 | 28.871 | −0.034 | [−0.797, +0.821] | No | Near zero / inconclusive |
| **I** | **C1** | Unseen | 20,519 | 21 | 18 | 28.167 | 27.238 | **+0.929** | **[+0.014, +1.974]** | **Yes** | **CI-supported harm** |
| **I** | **C2** | Seen in Training | 77,565 | 72 | 62 | 14.444 | 15.463 | **−1.019** | **[−1.709, −0.379]** | **Yes** | **CI-supported improvement** |
| **I** | **C2** | Calibration-only | 27,828 | 34 | 30 | 14.830 | 14.462 | +0.368 | [−0.482, +1.367] | No | Inconclusive |
| **I** | **C2** | Unseen | 20,519 | 21 | 18 | 13.248 | 13.532 | −0.284 | [−0.889, +0.368] | No | Inconclusive |
| **II** | **C0** | Seen in Training | 0 | 0 | 0 | N/A | N/A | N/A | N/A | N/A | No verbatim matches in Eval II |
| **II** | **C0** | Calibration-only | 0 | 0 | 0 | N/A | N/A | N/A | N/A | N/A | No verbatim matches in Eval II |
| **II** | **C0** | Unseen | 329,366 | 258 | 128 | 42.132 | 41.303 | **+0.829** | **[+0.561, +1.088]** | **Yes** | **CI-supported harm** |
| **II** | **C1** | Seen in Training | 0 | 0 | 0 | N/A | N/A | N/A | N/A | N/A | No verbatim matches in Eval II |
| **II** | **C1** | Calibration-only | 0 | 0 | 0 | N/A | N/A | N/A | N/A | N/A | No verbatim matches in Eval II |
| **II** | **C1** | Unseen | 329,366 | 258 | 128 | 33.825 | 32.952 | **+0.873** | **[+0.570, +1.179]** | **Yes** | **CI-supported harm** |
| **II** | **C2** | Seen in Training | 0 | 0 | 0 | N/A | N/A | N/A | N/A | N/A | No verbatim matches in Eval II |
| **II** | **C2** | Calibration-only | 0 | 0 | 0 | N/A | N/A | N/A | N/A | N/A | No verbatim matches in Eval II |
| **II** | **C2** | Unseen | 329,366 | 258 | 128 | 15.720 | 15.584 | +0.136 | [−0.077, +0.355] | No | Inconclusive (near zero) |

*Note on `Unverified (Empty)`:* 0 records / 0 races in all checkpoints of both evaluations (`count_only`, `N/A`).

![Primary CatBoost Delta MAE by EventName Tier with 95% CI](figures/fig1_rq2_catboost_delta_by_tier.png)

![CatBoost Test MAE With vs Without EventName](figures/fig2_rq2_mae_with_vs_without.png)

---

### 3.4 Secondary Linear & Hierarchical Contrasts by `EventName` Tier

#### Table 4. Linear Model Contrasts (`Hier REML vs. OLS` and `Hier REML vs. LR_name`) by Evaluation, Checkpoint, and Tier
*Units: MAE, $\Delta\text{MAE}$, and 95% CI in minutes. Source: `reports/RQ2/tables/rq2_tier_all_models.csv` (from `rq2_final.csv`). Empty Eval II tiers (`Seen in Training`, `Calibration-only`) are `N/A` (0 records).*

| Eval | CP | `EventName` Tier | Records / Races / Names | `Hier` MAE | `OLS` MAE | `LR_name` MAE | `Hier − OLS` [95% CI] | `Hier − LR_name` [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **I** | **C0** | Seen in Training | 77,565 / 72 / 62 | 36.432 | 37.122 | 36.467 | −0.690 [−1.716, +0.261] | −0.034 [−0.126, +0.028] |
| **I** | **C0** | Calibration-only | 27,828 / 34 / 30 | 38.007 | 37.497 | 38.016 | **+0.510 [+0.014, +1.169]** | −0.009 [−0.024, +0.003] |
| **I** | **C0** | Unseen | 20,519 / 21 / 18 | 35.970 | 35.642 | 35.981 | **+0.328 [+0.087, +0.594]** | −0.011 [−0.029, +0.004] |
| **I** | **C1** | Seen in Training | 77,565 / 72 / 62 | 31.129 | 30.164 | 31.359 | +0.965 [−1.417, +4.395] | −0.230 [−0.638, +0.002] |
| **I** | **C1** | Calibration-only | 27,828 / 34 / 30 | 30.815 | 30.124 | 30.841 | **+0.691 [+0.188, +1.212]** | **−0.025 [−0.034, −0.017]** |
| **I** | **C1** | Unseen | 20,519 / 21 / 18 | 28.421 | 28.568 | 28.433 | −0.147 [−0.534, +0.407] | **−0.012 [−0.022, −0.002]** |
| **I** | **C2** | Seen in Training | 77,565 / 72 / 62 | 15.088 | 16.035 | 15.089 | **−0.946 [−1.487, −0.430]** | −0.001 [−0.002, +0.000] |
| **I** | **C2** | Calibration-only | 27,828 / 34 / 30 | 15.261 | 15.268 | 15.267 | −0.007 [−1.079, +1.285] | **−0.006 [−0.011, −0.002]** |
| **I** | **C2** | Unseen | 20,519 / 21 / 18 | 13.604 | 13.596 | 13.610 | +0.008 [−0.612, +0.702] | **−0.006 [−0.010, −0.002]** |
| **II** | **C0** | Unseen (All) | 329,366 / 258 / 128 | 41.678 | 41.484 | 41.698 | **+0.194 [+0.065, +0.337]** | −0.020 [−0.052, +0.003] |
| **II** | **C1** | Unseen (All) | 329,366 / 258 / 128 | 34.405 | 34.100 | 34.428 | **+0.305 [+0.095, +0.538]** | **−0.023 [−0.043, −0.003]** |
| **II** | **C2** | Unseen (All) | 329,366 / 258 / 128 | 16.542 | 16.320 | 16.546 | +0.222 [−0.182, +0.663] | −0.004 [−0.007, +0.000] |

*Bold entries* denote 95% cluster-bootstrap CIs that exclude zero.

![Comparison of EventName Contrasts Across Tree and Linear/Hierarchical Models](figures/fig3_rq2_linear_vs_catboost_contrast.png)

---

### 3.5 Sensitivity & Contextual Checks (Development D1/D2 & Evaluation II QC-144)

1. **Development-Stage Context (V21, `rq2_development_ladder.csv`):** On within-Kaggle development folds `D1` (val 2013–2014) and `D2` (val 2015–2016) — where most validation races repeated competition names seen in fit — adding `EventName` (`CB_F3 − CB_F2`) reduced validation MAE consistently across all checkpoints (`D1`: −0.384, −0.743, −0.556 min; `D2`: −0.663, −0.687, −0.390 min). That within-source development gain did **not** transfer to unseen names in prospective test sets.
2. **QC-144 Sensitivity in Evaluation II (`rq2_qc144_sensitivity.csv`):** Removing the 144 flagged Endurance records with negative `FinishTime − (Swim + Bike + Run)` gap (329,366 → 329,222 records) changed RQ2 `ΔMAE` by at most `0.0029` minutes (`CB_point − CB_F2`: C0 `+0.8292` → `+0.8292`; C1 `+0.8727` → `+0.8727`; C2 `+0.1363` → `+0.1349`), with **0 sign changes** and **0 rank-order changes**.

---

## 4. Discussion

Three core scientific findings directly answer RQ2 and explain the mechanism behind the empirical pattern:

### Finding 1: Including `EventName` Systematically Worsens Pre-Race (`C0`) and Post-Swim (`C1`) Predictions for `Unseen` Competition Names Across Both Evaluation Periods
- **What happened:** Whenever a model encounters `EventName` strings unseen during training (`Unseen` tier), including `EventName` significantly degrades accuracy at `C0` and `C1`.
- **Where & when:** Observed in **both** Evaluation I (`Unseen`, 20,519 records / 21 races / 18 names) and Evaluation II (`Unseen`, 329,366 records / 258 races / 128 names).
- **Quantitative evidence:**
  - Evaluation I `Unseen` (CatBoost): `C0` $\Delta\text{MAE} = +2.101$ min (95% CI `[+0.818, +3.565]`); `C1` $\Delta\text{MAE} = +0.929$ min (95% CI `[+0.014, +1.974]`).
  - Evaluation II `Unseen` (CatBoost): `C0` $\Delta\text{MAE} = +0.829$ min (95% CI `[+0.561, +1.088]`); `C1` $\Delta\text{MAE} = +0.873$ min (95% CI `[+0.570, +1.179]`).
  - The same direction appears in the linear contrast (`Hier − OLS`): Evaluation I `Unseen` `C0` `+0.328` min (`[+0.087, +0.594]`), Evaluation I `Calibration-only` (also unseen in fit) `C0` `+0.510` min (`[+0.014, +1.169]`) and `C1` `+0.691` min (`[+0.188, +1.212]`), and Evaluation II `Unseen` `C0` `+0.194` min (`[+0.065, +0.337]`) and `C1` `+0.305` min (`[+0.095, +0.538]`).
- **Predictive meaning:** Why does `EventName` hurt even in `Hier` (where unseen names get $u = 0$)? Because including `EventName` during training absorbs variance that would otherwise be learned by generalizable covariates (`countryiso`, `eventyear`, `ageband`, `gender`, `swimtime`), shifting the fixed-effect slopes and CatBoost tree splits toward event-memorized patterns. When an unseen competition name arrives at test time, `CB_point` falls back on default target-statistics / unseen-category paths while having devoted tree capacity to `EventName`, and `Hier` relies on fixed effects estimated conditionally on event intercepts rather than marginally across events.

### Finding 2: Statistically Supported Benefit of `EventName` Is Strictly Limited to `Seen in Training` Competitions at Checkpoint `C2` (After Cycling)
- **What happened:** Adding `EventName` yields a clear, CI-supported accuracy gain **only** when the exact competition name was already observed during training (`Seen in Training`) and the athlete has already completed both swimming and cycling (`C2`).
- **Where & when:** Evaluation I (`Seen in Training`, 77,565 records / 72 races / 62 names) at `C2`. (Cannot be tested in Evaluation II because 0 test races match verbatim in training.)
- **Quantitative evidence:**
  - CatBoost `Seen in Training` at `C2`: MAE drops from `15.463` to `14.444` min, $\Delta\text{MAE} = -1.019$ min (95% CI `[-1.709, -0.379]`, excludes 0).
  - Linear `Hier − OLS` `Seen in Training` at `C2` confirms the exact same phenomenon: MAE drops from `16.035` to `15.088` min, $\Delta\text{MAE} = -0.946$ min (95% CI `[-1.487, -0.430]`, excludes 0).
  - At `C0` (`-0.457` min, CI `[-1.168, +0.253]`) and `C1` (`-0.495` min, CI `[-1.365, +0.406]`), `Seen in Training` shows negative point estimates (observed improvement), but both 95% CIs span zero and therefore lack statistical support under race-clustered uncertainty.
- **Predictive meaning:** By `C2`, individual athlete fitness and swim/bike pacing are already directly observed; the largest remaining unexplained variance is the **run-course difficulty and transition/heat profile** of that specific recurring race. Knowing the exact recurring `EventName` captures course-specific run-time shifts (~1 minute MAE reduction) without requiring external elevation or weather data. Conversely, on `Unseen` races at `C2`, `SwimTime` and `BikeTime` dominate predictions strongly enough that the `EventName` penalty shrinks toward zero and becomes statistically indistinguishable from zero (Eval I `Unseen` `-0.284` min, CI `[-0.889, +0.368]`; Eval II `Unseen` `+0.136` min, CI `[-0.077, +0.355]`).

### Finding 3: `Calibration-only` Names Behave Like Unseen Names for Point Models, and Regularization (`Hier` vs. `LR_name`) Offers Consistent but Negligible Gains
- **What happened:** In Evaluation I, `Calibration-only` competitions (27,828 records / 34 races / 30 names) show **no** benefit from `EventName` at any checkpoint (`C0`: `+0.150`, `C1`: `-0.034`, `C2`: `+0.368` min; all 95% CIs span zero). This is mechanistically expected because point models are fitted strictly on `fit` and never observe `Calibration-only` names during training.
- **Regularization check:** Across both evaluations and all tiers, replacing unpenalized one-hot encoding (`LR_name`) with REML random-intercept shrinkage (`Hier`) always yields negative point $\Delta\text{MAE}$ (mostly `-0.001` to `-0.034` min; `-0.230` min on Eval I `Seen in Training` C1), with several narrow CIs excluding zero (e.g., Eval II C1 `-0.023` min, CI `[-0.043, -0.003]`). While partial pooling reliably beats unpenalized dummies, its magnitude is practically negligible (~1–2 seconds) and does **not** eliminate the penalty relative to `OLS` without `EventName` on unseen names.

### Cross-Period Stability Synthesis (Answering Section 7, Questions 1–4)
- **Stable across both Evaluation I and II:** On `Unseen` competition names, adding `EventName` **statistically worsens MAE at `C0` and `C1`** (95% CI strictly positive in both periods) and is **statistically inconclusive near zero at `C2`** (95% CI spans zero in both periods).
- **Observed in Evaluation I only (untestable in Evaluation II):** `Seen in Training` improvement at `C2` (`-1.019` min, CI excludes 0) and `Calibration-only` null results can only be observed in Evaluation I because Evaluation II has 0 records in those two verbatim tiers.
- **Insufficient evidence:** `Seen in Training` at `C0` and `C1` (negative point estimates, CIs include 0), all `Calibration-only` CatBoost contrasts, and all `Unseen` contrasts at `C2`.

---

## 5. Limitations

1. **Competition Name (`EventName`) Is Not Equivalent to Physical City or Venue:**
   - **CRITICAL SCOPE BOUNDARY:** An `Unseen` `EventName` in this dataset does **not** mean an unseen host city, geographic region, or physical course.
   - Empirical proof from this audit:
     - In **Evaluation II**, 100% of test races (258 races, 329,366 records) are `Unseen` purely because Endurance uses `"Ironman 70.3 ..."` while Kaggle uses `"IRONMAN 70.3 ..."`. Under simple case-folding, **154 of 258 races (195,085 records; 59.2%)** match a competition string already present in Evaluation II fit or calibration, and **164 of 258 races (206,024 records; 62.6%)** match under normalized `candidate_name`.
     - Even within Kaggle (**Evaluation I**), the 21 `Unseen` races include formatting and naming variants of previously seen events, such as `"IRONMAN 70.3 Zell am See Kaprun"` (missing hyphen vs. `"IRONMAN 70.3 Zell am See-Kaprun"` in fit), `"IRONMAN 70.3 Subic Bay"` (vs. `"IRONMAN 70.3 Subic Bay Philippines"`), and `"IRONMAN 70.3 Luxembourg - RÃ©gion Moselle"` (UTF-8 mojibake vs. `"IRONMAN 70.3 Luxembourg"`).
   - Therefore, **no conclusions may be drawn about geographic generalization to new cities, countries, or courses.** All conclusions apply strictly to verbatim competition-name strings under the locked V2 protocol. Evaluating true geographic generalization requires verified edition-level city/course metadata (`location_id`) and is left for future work.
2. **Simultaneous Temporal and Source Shift in Evaluation II:** Evaluation II test data (Endurance 2021–2023) shifts both calendar period (post-2020) and data provider relative to training/calibration (Kaggle 2004–2020), confounding pure temporal drift with naming-convention changes.
3. **Zero Coverage of `Seen in Training` and `Calibration-only` in Evaluation II:** Cross-period stability can only be confirmed for the `Unseen` tier; cross-period replication of the `Seen in Training` `C2` gain remains untested under verbatim matching.
4. **No Pooled Evaluation I Bootstrap CIs in Packaged Snapshots:** Per-record prediction Parquets are excluded from Git (`data/README.md`), so pooled Evaluation I overall CIs for `CB_point − CB_F2` and `Hier − OLS` are unavailable (`N/A`), though all stratified per-tier CIs are complete and exact.
5. **Upstream `final_numbers.json` Bug:** As documented in `RQ2_AUDIT.md`, the frozen `final_numbers.json` contains a boolean-casting bug (`bool("False") == True`) in 5 RQ2 `ci_contains_zero` flags; all conclusions in this report strictly follow the authoritative `rq2_final.csv` / `final_rq2_numbers.csv` values, and `report_locked.py` has been patched for future runs.

---

## 6. Conclusion

**Direct Answer to RQ2:** **No — including verbatim `EventName` does *not* improve IRONMAN 70.3 finish-time prediction for competition names unseen in training, and in fact measurably degrades accuracy at pre-race (`C0`) and post-swim (`C1`) checkpoints across both evaluation periods.**

Distinguishing clearly by strength of evidence:
- **Effects supported by 95% cluster-bootstrap CIs (excluding zero):**
  1. **Harm on `Unseen` competition names at `C0` and `C1` (replicated across both periods):** CatBoost MAE increases by **+2.101 min** (`[+0.818, +3.565]`) at Eval I `C0`, **+0.929 min** (`[+0.014, +1.974]`) at Eval I `C1`, **+0.829 min** (`[+0.561, +1.088]`) at Eval II `C0`, and **+0.873 min** (`[+0.570, +1.179]`) at Eval II `C1`. Linear `Hier − OLS` confirms statistically supported harm on `Unseen` names at Eval I `C0` (`+0.328` min) and Eval II `C0` (`+0.194` min) & `C1` (`+0.305` min).
  2. **Improvement on `Seen in Training` competition names at `C2` (Evaluation I):** CatBoost MAE decreases by **−1.019 min** (`[-1.709, -0.379]`), corroborated by `Hier − OLS` (`−0.946` min, `[-1.487, -0.430]`).
- **Observed directional differences NOT supported by 95% CIs (CI contains zero):**
  - `Seen in Training` at Eval I `C0` (`−0.457` min) and `C1` (`−0.495` min).
  - Pooled Evaluation I overall CatBoost differences (`C0`: `+0.094`, `C1`: `−0.161`, `C2`: `−0.593` min; overall CI unavailable in Git snapshot).
- **Inconclusive / near-zero cases (CI spans zero):**
  - All `Calibration-only` CatBoost contrasts in Eval I (`C0`: `+0.150`, `C1`: `−0.034`, `C2`: `+0.368` min).
  - All `Unseen` contrasts at `C2` (Eval I: `−0.284` min; Eval II: `+0.136` min).

**Practical Recommendation for Deployment:** When predicting finish times for recurring competitions whose exact `EventName` is established in training history—especially after the cycling leg (`C2`)—retaining `EventName` provides a ~1-minute MAE benefit. However, for new, renamed, or cross-source competitions whose `EventName` has not appeared verbatim in training, **omitting `EventName` (`F2`) is strictly safer at `C0` and `C1`** and prevents ~0.8–2.1 minutes of unnecessary error. Future research should test whether canonicalizing `EventName` casing/aliases or replacing raw event strings with verified physical course attributes (elevation gain, swim water type, historical course weather) recovers cross-source generalization without memorization penalties.

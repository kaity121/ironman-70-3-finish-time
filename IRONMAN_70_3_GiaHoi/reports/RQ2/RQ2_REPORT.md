# Research Question 2 (RQ2): Does Including `EventName`, Verified Physical `location_id`, or Retrospective ERA5 Weather Improve IRONMAN 70.3 Finish-Time Prediction, Particularly for Unseen Events/Locations?

**Project:** IRONMAN 70.3 Finish-Time Prediction V2 (`IRONMAN_70_3_GiaHoi/`)  
**Protocol Locks:** `IRONMAN-70.3-V2-V24-1` (`config/design_lock_reference.json`, `config/rq2_eventname_config.json`, `config/rq2_location_weather_config.json`)  
**RQ2 Lead:** Thảo  
**Status:** Baseline (`EventName`, PR #8) Preserved Intact; Updated with Verified Physical Location (`location_id`) and Retrospective Full-Day ERA5 Weather (PR #12 + Matched 4-Way CatBoost Ablation)

---

## 1. Research Question & Experimental Evolution

> **Original RQ2 (Baseline, Layer A — PR #8):** *Does including `EventName` improve IRONMAN 70.3 finish-time prediction, particularly for competition names unseen in training?*
>
> **Updated RQ2 Extension (Layers B & C — Location + Weather Update):** *When verbatim `EventName` is replaced by externally verified physical location (`location_id`), augmented with retrospective full-day ERA5 race-day weather, or combined (`F2 + location_id + ERA5`) under the locked V2 CatBoost protocol, how does predictive accuracy change across seen and unseen locations?*

Endurance triathlon finish times vary substantially across competitions in relation to factors such as course elevation, swim conditions, road surfaces, weather, and field composition. Including an event or location identifier as a predictor is intuitively appealing, yet prospective deployment routinely introduces new venues, rebranded events, and cross-source naming shifts unseen during training.

To answer both the original competition-name question and the updated Location + Weather question **without conflating different test populations**, this report maintains three explicitly separated analytical layers under the locked IRONMAN 70.3 V2 protocol:

- **Layer A — Original Verbatim `EventName` Baseline (PR #8, preserved intact):** Evaluates verbatim `EventName` (`F3` vs. `F2`) across Evaluation I (`125,912` test records / `127` races) and Evaluation II (`329,366` / `258` races), including CatBoost point models and linear/hierarchical contrasts.
- **Layer B — Updated Verified Physical Location (`location_id`, PR #12 Branch 01):** Replaces verbatim `EventName` with externally verified city/region slugs (`location_id`, `233` unique verified slugs across `1,038` verified races; `2` unverified races excluded), restoring cross-source matching in Evaluation II (`154` `Seen in Training` races vs. `85` truly `Unseen` physical-location races).
- **Layer C — Matched 4-Way Paired CatBoost Ablation on Evaluation II Unseen Locations (New):** Trains and pairs all four feature configurations — **`F2`**, **`F2 + Location`**, **`F2 + ERA5`**, and **`F2 + Location + ERA5`** — on the **exact same cohort** (`640` fit races / `689,346` rows; `85` Evaluation II `new`-location test races / `92,966` rows with 100% verified location and 100% single-day ERA5 coverage; 3 locked seeds × 3 checkpoints = `36` CatBoost 1.2.10 fits).

> **CRITICAL TEMPORAL-LEAKAGE DISCLOSURE (ERA5 Weather):** All ERA5 weather features (`temperature_c`, `humidity_pct`, `wind_kmh`, `wind_sin`, `wind_cos`, `rain_mm`) summarize **hourly observed/reanalyzed values across the full local race day (`00:00–23:00` local time; typically `24` hours, with `23`-hour or `25`-hour local days on `3` daylight-saving-time transition races)**. Because this window includes meteorological conditions during and after the race at **all three checkpoints (`C0`, `C1`, `C2`)**, `F2 + ERA5` and `F2 + Location + ERA5` are strictly **retrospective (post-hoc) upper-bound / diagnostic benchmarks**, **not** prospectively deployable models. Full data-coverage, quality, and leakage details are documented in [`RQ2_LOCATION_WEATHER_AUDIT.md`](RQ2_LOCATION_WEATHER_AUDIT.md).

---

## 2. Methodology

### 2.1 Variable Provenance and Representation Differences (`EventName` vs. `location_id` vs. ERA5)

1. **Verbatim `EventName` (Layer A, PR #8):** Upstream `dbo.Races.EventLocation` (`races_rows.csv`) stores verbatim competition strings (`323` unique strings across `1,028` active races), preserved byte-for-byte with zero case-folding or aliasing. Because Kaggle (2004–2020) uses uppercase `"IRONMAN 70.3 ..."` and Endurance (2021–2023) uses title-case `"Ironman 70.3 ..."`, all `258` Evaluation II test races appear as verbatim `Unseen`.
2. **Verified Physical `location_id` (Layers B & C, PR #12 Branch 01):** `race_location_map_verified.csv` maps `1,040` catalogued races (`1,038` verified, `2` unverified excluded: `raceid 91` Port Macquarie 2011 [`871` fit rows] and `raceid 980` Lahti 2023 [`6,047` Eval II test rows with ambiguous `site_id = 904|869`]; corresponding to `1,026` verified of `1,028` active modeling races, as `12` catalogued races have `0` main-cohort rows) to `233` unique verified physical city/region slugs. Exactly `93` slugs unify multiple spelling/casing variants of the same venue, while `26` competition names split across multiple physical venues (rotating championships and course relocations). `location_id` is **available prospectively** before race day (host city is announced well in advance). Filtering strictly enforces `status == "verified"` (not merely `location_id != ""`).
3. **Retrospective Full-Day ERA5 Weather (Layer C, PR #12 Branch 02):** Sourced from Open-Meteo ERA5 Reanalysis (~`0.25°` spatial grid, all local-day hourly samples covering `00:00–23:00` local time — typically `24` hours, with `3` matched races affected by daylight-saving-time day lengths: `2` fit races with `25`-hour local days and `1` test race with a `23`-hour local day) yielding `6` numeric features (`temperature_c`, `humidity_pct`, `wind_kmh`, `wind_sin`, `wind_cos`, `rain_mm`; `0` NaNs; circular wind components derived from `wind_deg`). In the fit weather table, `545/640` matched fit races carry the `local_day_low_resolution` batch label (`95/640` fit and `85/85` test carry `full_local_day`), all queried from the same Open-Meteo ERA5 hourly archive. Spatial coordinates rely predominantly on `city_proxy` rather than exact `start_area` (`610/640` fit races = `95.3%`; `74/85` test races = `87.1%`). Two multi-day World Championship fit editions (`raceid 541` [`3,642` rows] and `raceid 645` [`3,408` rows]) lack per-athlete competition-day assignments and are excluded from the matched ERA5 fit set (`642 → 640` races; `696,396 → 689,346` rows). Three test dates (`raceid 941, 972, 1032`) were corrected against primary race-date evidence.

### 2.2 Controlled Paired Comparison Design (Non-Causal Predictive Scope)

To isolate the **incremental predictive contribution** of each feature block within the locked V2 modeling framework, every within-layer comparison pairs models holding **all other experimental conditions strictly constant**: identical training set (verified via SHA-256 `fit_sha256`), identical test records (verified via `test_sha256`), identical checkpoint splits, identical baseline covariates, identical CatBoost RMSE hyperparameters, and identical random seeds. This paired ablation evaluates incremental predictive accuracy under fixed modeling conditions and does **not** establish causal identification.

- **Baseline Covariates (`F2`):** `gender`, `ageband`, `eventyear`, `countryiso`, plus checkpoint splits (`C0`: none; `C1`: `swimtime`; `C2`: `swimtime`, `biketime`).
- **Augmented Feature Sets:**
  - Layer A (`F3_EventName`): `F2` + verbatim `EventName`.
  - Layer B (`F3_Location`): `F2` + verified categorical `location_id`.
  - Layer C (Matched 4-Way on Eval II `new`):
    1. `F2` (prospective baseline: no Location, no Weather)
    2. `F2 + Location` (prospective: adds `location_id`)
    3. `F2 + ERA5` (**retrospective**: adds `6` full-day ERA5 weather features)
    4. `F2 + Location + ERA5` (**retrospective**: adds `location_id` + `6` full-day ERA5 weather features)
- **Locked CatBoost Point Specification (all 3 layers):** `CatBoostRegressor(loss_function="RMSE")`, 3 locked seeds (`42, 2026, 31415`), per-record absolute error (minutes) averaged across the 3 seeds per `resultid` prior to aggregation; hyperparameters locked from V19 (`C0`: depth 4, lr 0.03, L2 10, `457` trees; `C1`: depth 4, lr 0.08, L2 10, `235` trees; `C2`: depth 4, lr 0.03, L2 10, `764` trees). Feature column ordering in Layer C matches PR #12 exactly (`base_f2 [+ location_id] + splits[cp] [+ weather]`), reproducing PR #12 Branch 02 (`F2` and `F2 + ERA5`) to `1.42e-14` min.
- **Secondary Linear Contrasts (Layer A, Seed 42):** Hierarchical REML (`Hier`) vs. `OLS` (no `EventName`) and `Hier` vs. `LR_name` (one-hot `EventName`).

**Evaluation Metric:**

$$\Delta\text{MAE} = \text{MAE}_{\text{Left}} - \text{MAE}_{\text{Right}}$$

- $\Delta\text{MAE} < 0$: Left model achieves lower MAE (observed improvement).
- $\Delta\text{MAE} > 0$: Left model achieves higher MAE (observed degradation).
- $\Delta\text{MAE} \approx 0$ (or nominal 95% CI spanning 0): No evidence of a non-zero difference for that individual contrast under the cluster-bootstrap uncertainty estimate.

### 2.3 Evaluation Windows, Appearance Tiers, and Coverage Boundaries

Splits follow strict chronological race-grouped partitioning with zero `raceid` overlap across roles (main-scoring-eligible Age-Group 18–74 cohort: `1,152,545` records after excluding `113` Endurance records with `FinishTime <= SwimTime + BikeTime`; PR #12 verified cohorts exclude `raceid 91` from fit and `raceid 980` from Eval II test scoring):

- **Evaluation I (Within Kaggle 2004–2020):** Fit 2004–2016 (`495,489` / `440` races in Layer A; `494,618` / `439` verified in Layer B) | Calibration 2017–2018 (`201,778` / `203`) | **Test 2019–2020 (`125,912` / `127` races)**.
- **Evaluation II (Cross-source Kaggle → Endurance):** Fit 2004–2018 (`697,267` / `643` in Layer A; `696,396` / `642` verified in Layer B; `689,346` / `640` single-day ERA5 in Layer C) | Calibration 2019–2020 (`125,912` / `127`) | **Test 2021–2023 (`329,366` / `258` races total; `323,319` / `257` verified; `92,966` / `85` Eval II `new` locations in Layer C)**.

Test races are partitioned into three mutually exclusive history tiers (`Seen in Training`, `Calibration-only`, `Unseen`) plus `Unverified` where applicable. Calibration sets are **never** used to fit point-prediction models. Strata with fewer than `200` test records or `20` test races are marked `count_only` (`N/A`) under the locked V30 rule (`Eval I new` under `location_id` has `17` races; `Eval II calibration_only` under `location_id` has `18` races).

**Why Layer C (Weather & Combined Location+Weather) Is Scoped Strictly to Evaluation II `new` (`85` races / `92,966` rows):** Audit of `weather_full_day_summaries.csv` (`rq2_location_weather_coverage_audit.csv`) shows that **only Evaluation II `new`** has 100% verified location and 100% single-day ERA5 coverage (`85/85` races, `92,966/92,966` rows). All other test tiers have incomplete ERA5 coverage (`Eval II seen_fit`: `133/154` races; `Eval II cal-only`: `14/18`; `Eval I`: `106/127` total), so running ERA5 there without full weather collection would introduce non-random selection bias.

### 2.4 Statistical Uncertainty (Nominal Cluster-Bootstrap 95% CI)

All per-tier and 4-way 95% confidence intervals follow the identical locked V30 bootstrap procedure (`10,000` replicates, RNG seed `42`, whole `raceid` clusters resampled with replacement within each `eventyear` stratum, record-weighted ratio estimator on paired error sums, nonparametric 2.5th/97.5th percentiles).

- **Multiple comparisons and interpretation:** All reported 95% confidence intervals across all three layers are **nominal (unadjusted)** intervals; no multiple-comparison adjustment (FWER/FDR) was applied across layers, evaluation periods, checkpoints, tiers, or prespecified contrasts. Accordingly, exclusion of zero by a 95% CI provides statistical evidence for that **individual contrast** under the specified bootstrap procedure, not proof of a globally confirmed hypothesis across any broader comparison family. No post-hoc adjusted p-values or adjusted CIs are fabricated.
- **Bootstrap stratum sizes and seed-variation separation:** Athletes are clustered within races (`raceid`), so uncertainty reflects race-cluster sampling rather than independent athlete rows. While Evaluation II strata are balanced across years (e.g., Layer B/C Eval II `new` has `85` race clusters: `22` in `2021`, `32` in `2022`, `31` in `2023`; Eval II `seen_fit` has `154`: `50/56/48`), **Evaluation I `calibration_only` under verified `location_id` has only `3` race clusters in `2020`** (`28` in `2019`, `3` in `2020`), making year-stratified bootstrap distributions in `2020` relatively discrete and unstable. In addition, CatBoost predictions are aggregated by averaging per-record absolute error across the 3 locked seeds (`mean_s |ŷ_s − y|`) before cluster summation; race-cluster bootstrap CIs capture race-sampling uncertainty conditioned on that 3-seed average, which is distinct from seed-to-seed training variation (e.g., in Layer C, `C1 F2 + Location + ERA5` varies by approximately `0.545` min across the 3 seeds [`36.573–37.118` min] vs. `0.009–0.050` min for `F2`), and the two sources of uncertainty must not be conflated.
- **Note on pooled Layer A Evaluation I CIs:** Because original Layer A per-record prediction Parquets are external to Git, pooled Evaluation I overall CIs for `CB_point − CB_F2` and `Hier − OLS` remain explicitly marked `N/A`. All per-tier Layer A CIs, all Layer B CIs, and all `15` prespecified Layer C 4-way paired CIs are exact locked/recomputed outputs.

---

## 3. Layer A Results — Original Verbatim `EventName` Baseline (PR #8, Preserved Intact)

### 3.1 Composition of Test Sets Across Verbatim `EventName` History Tiers

#### Table 1. Test-Set Composition by Verbatim `EventName` History Tier and Cross-Source Casing Diagnostic
*Units: counts (records, races, unique `EventName` strings) and proportions. Source: `reports/RQ2/tables/rq2_tier_composition.csv`.*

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

![EventName Tier Composition and Cross-Source Casing Diagnostic](figures/fig4_rq2_eventname_tier_composition.png)

### 3.2 Layer A Overall & Stratified `EventName` Results

#### Table 2. Layer A Pooled Full-Test MAE and $\Delta\text{MAE}$ (With vs. Without `EventName`)
*Units: MAE, $\Delta\text{MAE}$, and nominal (unadjusted) 95% CI in minutes. Source: `reports/RQ2/tables/rq2_mae_overall.csv`.*

| Eval | Checkpoint | Contrast (Left vs. Right) | Test Records | Races | Unique Names | MAE Left (min) | MAE Right (min) | $\Delta\text{MAE}$ (min) | Nominal 95% CI (min) | CI Contains 0? |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **I** | **C0** | **CatBoost: With vs. Without `EventName`** | 125,912 | 127 | 110 | 36.217 | 36.123 | **+0.094** | N/A* | N/A* |
| **I** | **C1** | **CatBoost: With vs. Without `EventName`** | 125,912 | 127 | 110 | 28.413 | 28.575 | **−0.161** | N/A* | N/A* |
| **I** | **C2** | **CatBoost: With vs. Without `EventName`** | 125,912 | 127 | 110 | 14.335 | 14.927 | **−0.593** | N/A* | N/A* |
| **II** | **C0** | **CatBoost: With vs. Without `EventName`** | 329,366 | 258 | 128 | 42.132 | 41.303 | **+0.829** | **[+0.561, +1.088]** | **No** |
| **II** | **C1** | **CatBoost: With vs. Without `EventName`** | 329,366 | 258 | 128 | 33.825 | 32.952 | **+0.873** | **[+0.570, +1.179]** | **No** |
| **II** | **C2** | **CatBoost: With vs. Without `EventName`** | 329,366 | 258 | 128 | 15.720 | 15.584 | **+0.136** | [−0.077, +0.355] | Yes |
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

#### Table 3. Layer A Primary Baseline (`CatBoost With EventName [CB_point]` vs. `CatBoost Without EventName [CB_F2]`) by Tier
*Units: MAE, $\Delta\text{MAE}$, and nominal (unadjusted) 95% CI in minutes. Source: `reports/RQ2/tables/rq2_tier_primary_catboost.csv`.*

| Eval | Checkpoint | `EventName` Tier | Test Records | Races | Unique Names | MAE With `EventName` (min) | MAE Without `EventName` (min) | $\Delta\text{MAE}$ (min) | Nominal 95% CI (min) | CI Excludes 0? | Interpretation (Individual Contrast) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **I** | **C0** | Seen in Training | 77,565 | 72 | 62 | 35.832 | 36.289 | −0.457 | [−1.168, +0.253] | No | Observed gain; nominal CI includes 0 |
| **I** | **C0** | Calibration-only | 27,828 | 34 | 30 | 36.780 | 36.630 | +0.150 | [−0.919, +1.312] | No | Inconclusive |
| **I** | **C0** | Unseen | 20,519 | 21 | 18 | 36.908 | 34.807 | **+2.101** | **[+0.818, +3.565]** | **Yes** | **Higher MAE; nominal CI excludes 0** |
| **I** | **C1** | Seen in Training | 77,565 | 72 | 62 | 28.327 | 28.822 | −0.495 | [−1.365, +0.406] | No | Observed gain; nominal CI includes 0 |
| **I** | **C1** | Calibration-only | 27,828 | 34 | 30 | 28.837 | 28.871 | −0.034 | [−0.797, +0.821] | No | Near zero / inconclusive |
| **I** | **C1** | Unseen | 20,519 | 21 | 18 | 28.167 | 27.238 | **+0.929** | **[+0.014, +1.974]** | **Yes** | **Higher MAE; nominal CI excludes 0** |
| **I** | **C2** | Seen in Training | 77,565 | 72 | 62 | 14.444 | 15.463 | **−1.019** | **[−1.709, −0.379]** | **Yes** | **Lower MAE; nominal CI excludes 0** |
| **I** | **C2** | Calibration-only | 27,828 | 34 | 30 | 14.830 | 14.462 | +0.368 | [−0.482, +1.367] | No | Inconclusive |
| **I** | **C2** | Unseen | 20,519 | 21 | 18 | 13.248 | 13.532 | −0.284 | [−0.889, +0.368] | No | Inconclusive |
| **II** | **C0** | Unseen (100%) | 329,366 | 258 | 128 | 42.132 | 41.303 | **+0.829** | **[+0.561, +1.088]** | **Yes** | **Higher MAE; nominal CI excludes 0** |
| **II** | **C1** | Unseen (100%) | 329,366 | 258 | 128 | 33.825 | 32.952 | **+0.873** | **[+0.570, +1.179]** | **Yes** | **Higher MAE; nominal CI excludes 0** |
| **II** | **C2** | Unseen (100%) | 329,366 | 258 | 128 | 15.720 | 15.584 | +0.136 | [−0.077, +0.355] | No | Inconclusive (near zero) |

*(Evaluation II `Seen in Training` and `Calibration-only` have `0` verbatim matches under `EventName` and are `N/A`; `Unverified (Empty)` has `0` records in both evaluations.)*

![Primary CatBoost Delta MAE by EventName Tier with 95% CI](figures/fig1_rq2_catboost_delta_by_tier.png)

![CatBoost Test MAE With vs Without EventName](figures/fig2_rq2_mae_with_vs_without.png)

#### Table 4. Layer A Secondary Linear & Hierarchical Contrasts (`Hier REML vs. OLS` and `Hier REML vs. LR_name`)
*Units: MAE, $\Delta\text{MAE}$, and nominal (unadjusted) 95% CI in minutes. Source: `reports/RQ2/tables/rq2_tier_all_models.csv`.*

| Eval | CP | `EventName` Tier | Records / Races / Names | `Hier` MAE | `OLS` MAE | `LR_name` MAE | `Hier − OLS` [Nominal 95% CI] | `Hier − LR_name` [Nominal 95% CI] |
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

![Comparison of EventName Contrasts Across Tree and Linear/Hierarchical Models](figures/fig3_rq2_linear_vs_catboost_contrast.png)

*(Layer A contextual checks remain unchanged: within-Kaggle development folds `D1`/`D2` showed negative `CB_F3 − CB_F2` ΔMAE across C0–C2 where repeating names dominated; Evaluation II QC-144 removal shifted ΔMAE by ≤`0.0029` min with 0 sign changes.)*

---

## 4. Layer B Results — Updated RQ2 With Verified Physical `location_id` (PR #12 Branch 01)

Replacing verbatim `EventName` with externally verified `location_id` resolves cross-source casing drift in Evaluation II: instead of `0` seen races, **`154` Evaluation II test races (`206,199` records across `71` physical locations) are now classified as `Seen in Training`**, **`18` races (`24,154` records, `8` locations) as `Calibration-only`** (`count_only`, below the 20-race threshold), **`85` races (`92,966` records, `46` locations) as genuinely `Unseen` physical locations**, and **`1` race (`raceid 980`, Lahti 2023, `6,047` records) as `Unverified`** (excluded before scoring). In Evaluation I, `Seen in Training` grows to `79` races (`79,744` records), `Calibration-only` is `31` races (`30,071`), and `Unseen` shrinks to `17` races (`16,097`, `count_only` below the 20-race threshold).

#### Table 5. Layer B Verified Physical Location (`F2 + location_id` vs. `F2`) CatBoost Point Results Across Scored Tiers
*Units: MAE, $\Delta\text{MAE} = \text{MAE}_{\text{F2+location\_id}} - \text{MAE}_{\text{F2}}$, and nominal (unadjusted) 95% CI in minutes. Prospective feature (`prospective_available = True`). Source: `reports/RQ2/tables/rq2_location_verified_tiers.csv` (independently verified against PR #12 Branch 01 via `tai_lap.py all`).*

| Eval | CP | Verified `location_id` Tier | Test Records | Races | Unique Locs | Fit Records / Races | MAE `F2` (min) | MAE `F2+Loc` (min) | $\Delta\text{MAE}$ (min) | Nominal 95% CI (min) | CI Excludes 0? | Status / Interpretation |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **I** | **C0** | Seen in Training | 79,744 | 79 | 66 | 494,618 / 439 | 36.534 | 36.157 | −0.376 | [−0.971, +0.211] | No | Observed gain; nominal CI includes 0 |
| **I** | **C0** | Calibration-only | 30,071 | 31 | 28 | 494,618 / 439 | 35.405 | 35.697 | +0.292 | [−0.583, +1.045] | No | Inconclusive |
| **I** | **C0** | Unseen | 16,097 | 17 | 14 | 494,618 / 439 | N/A | N/A | N/A | N/A | N/A | `count_only` (`<20` races) |
| **I** | **C1** | Seen in Training | 79,744 | 79 | 66 | 494,618 / 439 | 28.972 | 28.422 | −0.550 | [−1.332, +0.243] | No | Observed gain; nominal CI includes 0 |
| **I** | **C1** | Calibration-only | 30,071 | 31 | 28 | 494,618 / 439 | 27.913 | 28.196 | +0.282 | [−0.618, +1.009] | No | Inconclusive |
| **I** | **C1** | Unseen | 16,097 | 17 | 14 | 494,618 / 439 | N/A | N/A | N/A | N/A | N/A | `count_only` (`<20` races) |
| **I** | **C2** | **Seen in Training** | 79,744 | 79 | 66 | 494,618 / 439 | 14.364 | 13.594 | **−0.770** | **[−1.229, −0.316]** | **Yes** | **Lower MAE; nominal CI excludes 0** |
| **I** | **C2** | Calibration-only | 30,071 | 31 | 28 | 494,618 / 439 | 16.974 | 17.869 | +0.895 | [−0.178, +1.829] | No | Inconclusive |
| **I** | **C2** | Unseen | 16,097 | 17 | 14 | 494,618 / 439 | N/A | N/A | N/A | N/A | N/A | `count_only` (`<20` races) |
| **II** | **C0** | Seen in Training | 206,199 | 154 | 71 | 696,396 / 642 | 41.706 | 42.247 | +0.541 | [−0.055, +1.163] | No | Observed degradation; CI includes 0 |
| **II** | **C0** | Calibration-only | 24,154 | 18 | 8 | 696,396 / 642 | N/A | N/A | N/A | N/A | N/A | `count_only` (`<20` races) |
| **II** | **C0** | **Unseen** | 92,966 | 85 | 46 | 696,396 / 642 | 41.233 | 42.591 | **+1.358** | **[+0.733, +1.939]** | **Yes** | **Higher MAE; nominal CI excludes 0** |
| **II** | **C1** | Seen in Training | 206,199 | 154 | 71 | 696,396 / 642 | 32.359 | 32.054 | −0.304 | [−1.029, +0.362] | No | Inconclusive |
| **II** | **C1** | Calibration-only | 24,154 | 18 | 8 | 696,396 / 642 | N/A | N/A | N/A | N/A | N/A | `count_only` (`<20` races) |
| **II** | **C1** | **Unseen** | 92,966 | 85 | 46 | 696,396 / 642 | 35.294 | 36.679 | **+1.384** | **[+0.699, +2.090]** | **Yes** | **Higher MAE; nominal CI excludes 0** |
| **II** | **C2** | **Seen in Training** | 206,199 | 154 | 71 | 696,396 / 642 | 15.730 | 15.265 | **−0.464** | **[−0.766, −0.144]** | **Yes** | **Lower MAE; nominal CI excludes 0** |
| **II** | **C2** | Calibration-only | 24,154 | 18 | 8 | 696,396 / 642 | N/A | N/A | N/A | N/A | N/A | `count_only` (`<20` races) |
| **II** | **C2** | Unseen | 92,966 | 85 | 46 | 696,396 / 642 | 15.848 | 15.583 | −0.265 | [−0.626, +0.121] | No | Inconclusive |

*(Unverified tier: Eval I `0` rows; Eval II `6,047` rows / `1` race [`raceid 980`, Lahti 2023], excluded before scoring.)*

![Updated RQ2 Verified Location Delta MAE Across Scored Tiers](figures/fig5_rq2_verified_location_delta_by_tier.png)

**Key Layer B Finding:** Cleaning `EventName` into verified physical `location_id` **does not eliminate unseen-venue degradation at `C0` and `C1`**, and it **replicates the `Seen in Training` `C2` gain across both evaluation periods**:
- On **Evaluation II `Unseen` physical locations (`85` races / `92,966` rows)**, adding `location_id` increases MAE by **+1.358 min** (`[+0.733, +1.939]`) at `C0` and **+1.384 min** (`[+0.699, +2.090]`) at `C1` (both nominal 95% CIs exclude 0), while `C2` shows a small negative point estimate (`−0.265` min, `[-0.626, +0.121]`, CI includes 0).
- On **`Seen in Training` physical locations**, adding `location_id` yields nominal-CI-supported MAE reductions **exclusively at `C2`** in **both** Evaluation I (**−0.770 min**, `[-1.229, −0.316]`) and Evaluation II (**−0.464 min**, `[-0.766, −0.144]`), whereas `C0` and `C1` nominal CIs span zero in both periods (`Eval II Seen C0` is even positive at `+0.541` min, `[-0.055, +1.163]`).

---

## 5. Layer C Results — Matched 4-Way Paired Ablation (`F2`, `+Location`, `+ERA5`, `+Location+ERA5`) on Evaluation II Unseen Locations

PR #12 evaluated `F2 + location_id` on `642` fit races (`696,396` rows) and `F2 + ERA5` on `640` fit races (`689,346` rows, excluding multi-day World Championships `541` and `645`), and did not evaluate the combined model `F2 + location_id + ERA5`. To enable a strictly paired apples-to-apples comparison across all four configurations, Layer C retrains **all 4 models (`F2`, `F2+Location`, `F2+ERA5`, `F2+Location+ERA5`)** on the exact matched `640`-fit / `85`-test cohort (`fit_sha256 = b1a9b4936cc6...`, `test_sha256 = f8152073cdf4...`, `36` CatBoost 1.2.10 fits). Both `F2` and `F2 + ERA5` reproduce PR #12 Branch 02 to machine precision (`max diff = 1.42e-14` min).

#### Table 6. Layer C Matched 4-Way CatBoost Test MAE on Evaluation II Unseen Locations (`640` Fit Races / `689,346` Rows; `85` Test Races / `92,966` Rows)
*Units: Test MAE (minutes, 3-seed mean across seeds `42, 2026, 31415`). Source: `reports/RQ2/tables/rq2_four_way_by_seed.csv` & `rq2_four_way_ablation_eval2_new.csv`.*

| Checkpoint | `F2` (Prospective Baseline) | `F2 + Location` (Prospective) | `F2 + ERA5`* (**Retrospective**) | `F2 + Location + ERA5`* (**Retrospective**) | Lowest MAE (Prospective Only) | Lowest MAE (Including Retrospective*) |
|---|---:|---:|---:|---:|---|---|
| **C0** (Pre-race) | **41.270** | 42.537 | 41.519 | 42.731 | **`F2`** (`41.270`) | **`F2`** (`41.270`) |
| **C1** (After swimming) | **35.338** | 36.862 | 36.070 | 36.936 | **`F2`** (`35.338`) | **`F2`** (`35.338`) |
| **C2** (After cycling) | 15.903 | **15.574** | 15.715 | **15.508*** | `F2 + Location` (`15.574`; CI vs `F2` spans 0) | `F2 + Location + ERA5`* (`15.508`; retrospective) |

*\*Warning:* `F2 + ERA5` and `F2 + Location + ERA5` incorporate full-local-day (`00:00–23:00`) observed/reanalyzed ERA5 weather and are **not** available prospectively at any checkpoint (`C0`, `C1`, or `C2`). *Fit-cohort note:* Minor `0.038–0.055` min shifts in `F2` MAE compared with Table 5 (`642` fit races) reflect excluding `2` multi-day World Championship fit races (`541`, `645`; `7,050` fit rows) to align fit sets across all 4 models.

#### Table 7. Layer C All 15 Prespecified Matched Pairwise Contrasts on Evaluation II Unseen Locations (`85` Races, `N = 92,966`)
*Units: MAE, $\Delta\text{MAE} = \text{MAE}_{\text{Left}} - \text{MAE}_{\text{Right}}$, and nominal (unadjusted) 95% cluster-bootstrap CI (`10,000` reps, seed `42`, `85` race clusters stratified by `eventyear`: `22/32/31`) in minutes. Source: `reports/RQ2/tables/rq2_four_way_ablation_eval2_new.csv`.*

| CP | Contrast (Left − Right) | Retrospective Weather? | MAE Left (min) | MAE Right (min) | $\Delta\text{MAE}$ (min) | Nominal 95% CI (min) | CI Excludes 0? | Interpretation (Individual Contrast) |
|---|---|---:|---:|---:|---:|---:|:---:|---|
| **C0** | **`F2+Location − F2`** | No | 42.537 | 41.270 | **+1.267** | **[+0.638, +1.831]** | **Yes** | **Higher MAE; nominal CI excludes 0** |
| **C0** | `F2+ERA5 − F2` | **Yes** | 41.519 | 41.270 | +0.249 | [−0.134, +0.632] | No | Inconclusive (observed degradation; CI spans 0) |
| **C0** | **`F2+Location+ERA5 − F2`** | **Yes** | 42.731 | 41.270 | **+1.460** | **[+0.706, +2.142]** | **Yes** | **Higher MAE; nominal CI excludes 0** |
| **C0** | `F2+Location+ERA5 − F2+Location` | **Yes** | 42.731 | 42.537 | +0.194 | [−0.015, +0.386] | No | Marginal ERA5 on Location: inconclusive |
| **C0** | **`F2+Location+ERA5 − F2+ERA5`** | **Yes** | 42.731 | 41.519 | **+1.212** | **[+0.569, +1.858]** | **Yes** | **Adding Location worsens even with ERA5** |
| **C1** | **`F2+Location − F2`** | No | 36.862 | 35.338 | **+1.524** | **[+0.850, +2.193]** | **Yes** | **Higher MAE; nominal CI excludes 0** |
| **C1** | `F2+ERA5 − F2` | **Yes** | 36.070 | 35.338 | +0.731 | [−0.024, +1.540] | No | Inconclusive (observed degradation; CI spans 0) |
| **C1** | **`F2+Location+ERA5 − F2`** | **Yes** | 36.936 | 35.338 | **+1.597** | **[+0.756, +2.433]** | **Yes** | **Higher MAE; nominal CI excludes 0** |
| **C1** | `F2+Location+ERA5 − F2+Location` | **Yes** | 36.936 | 36.862 | +0.074 | [−0.227, +0.395] | No | Marginal ERA5 on Location: near zero |
| **C1** | **`F2+Location+ERA5 − F2+ERA5`** | **Yes** | 36.936 | 36.070 | **+0.866** | **[+0.272, +1.455]** | **Yes** | **Adding Location worsens even with ERA5** |
| **C2** | `F2+Location − F2` | No | 15.574 | 15.903 | −0.328 | [−0.650, +0.009] | No | Observed gain; nominal CI marginally spans 0 |
| **C2** | `F2+ERA5 − F2` | **Yes** | 15.715 | 15.903 | −0.188 | [−0.578, +0.216] | No | Inconclusive |
| **C2** | **`F2+Location+ERA5 − F2`** | **Yes** | 15.508 | 15.903 | **−0.395** | **[−0.737, −0.053]** | **Yes** | **Lower MAE (retrospective only; CI excludes 0)** |
| **C2** | `F2+Location+ERA5 − F2+Location` | **Yes** | 15.508 | 15.574 | −0.067 | [−0.394, +0.266] | No | Marginal ERA5 on Location: tiny / inconclusive |
| **C2** | **`F2+Location+ERA5 − F2+ERA5`** | **Yes** | 15.508 | 15.715 | **−0.207** | **[−0.395, −0.032]** | **Yes** | **Lower MAE vs. ERA5 alone (retrospective)** |

*Comparison-family note (15 prespecified vs. 18 mathematically possible pairs):* Four configurations yield $\binom{4}{2} = 6$ unique pairs per checkpoint (`18` across `C0–C2`). The prespecified family in Table 7 includes `5` contrasts per checkpoint (`3` baseline contrasts vs. `F2` plus `2` nested marginal-addition contrasts = `15` prespecified contrasts). The `3` remaining cross-contrasts (`F2 + Location − F2 + ERA5` at `C0`, `C1`, `C2`) are intentionally excluded from the primary prespecified family because they compare non-nested feature sets and mix prospective Location with retrospective ERA5. (For completeness, the independent audit computed those 3 excluded cross-contrasts separately as `C0: +1.0180 [+0.4566, +1.5787]`, `C1: +0.7924 [+0.1005, +1.4836]`, `C2: −0.1405 [−0.6046, +0.3123]` min; they are not added to the primary 15-contrast family.)

![Matched 4-Way Ablation Delta MAE on Eval II Unseen Locations](figures/fig6_rq2_four_way_ablation_eval2_new.png)

![Matched 4-Way CatBoost Test MAE Bars on Eval II Unseen Locations](figures/fig7_rq2_four_way_mae_bars.png)

---

## 6. Cross-Layer Comparison: Original `EventName` Baseline vs. Updated Location & Weather

> **Population-Comparability Warning:** Raw MAE values cannot be compared directly across Layers A, B, and C as if measured on identical rows, because Layer A's Evaluation II `Unseen` includes **all `258` test races (`329,366` rows)** due to casing mismatch, whereas Layers B and C restrict Evaluation II `Unseen` to the **`85` races (`92,966` rows)** whose verified physical `location_id` never appeared in fit or calibration (and Layer C drops `2` multi-day fit races). Every $\Delta\text{MAE}$ within each row below is strictly paired on identical records within its own layer.

#### Table 8. Side-by-Side Summary of Paired $\Delta\text{MAE}$ (Augmented − `F2`) Across All Three Experimental Layers
*Units: $\Delta\text{MAE}$ and nominal (unadjusted) 95% CI in minutes. Bold denotes nominal 95% CI excluding zero. Source: `reports/RQ2/tables/rq2_baseline_vs_updated_comparison.csv`.*

| Experimental Layer | Added Feature(s) | Prospective? | Eval & Tier (Test Races / Records) | `C0` $\Delta\text{MAE}$ [95% CI] | `C1` $\Delta\text{MAE}$ [95% CI] | `C2` $\Delta\text{MAE}$ [95% CI] |
|---|---|---:|---|---:|---:|---:|
| **A. Baseline (PR #8)** | Verbatim `EventName` | Yes | Eval I `Seen` (72 / 77,565) | −0.457 [−1.168, +0.253] | −0.495 [−1.365, +0.406] | **−1.019 [−1.709, −0.379]** |
| **A. Baseline (PR #8)** | Verbatim `EventName` | Yes | Eval I `Unseen` (21 / 20,519) | **+2.101 [+0.818, +3.565]** | **+0.929 [+0.014, +1.974]** | −0.284 [−0.889, +0.368] |
| **A. Baseline (PR #8)** | Verbatim `EventName` | Yes | Eval II `Unseen` (258 / 329,366) | **+0.829 [+0.561, +1.088]** | **+0.873 [+0.570, +1.179]** | +0.136 [−0.077, +0.355] |
| **B. Updated (PR #12)** | Verified `location_id` | Yes | Eval I `Seen` (79 / 79,744) | −0.376 [−0.971, +0.211] | −0.550 [−1.332, +0.243] | **−0.770 [−1.229, −0.316]** |
| **B. Updated (PR #12)** | Verified `location_id` | Yes | Eval II `Seen` (154 / 206,199) | +0.541 [−0.055, +1.163] | −0.304 [−1.029, +0.362] | **−0.464 [−0.766, −0.144]** |
| **B. Updated (PR #12)** | Verified `location_id` | Yes | Eval II `Unseen` (85 / 92,966) | **+1.358 [+0.733, +1.939]** | **+1.384 [+0.699, +2.090]** | −0.265 [−0.626, +0.121] |
| **C. Matched 4-Way** | Verified `location_id` | Yes | Eval II `Unseen` (85 / 92,966; 640 fit) | **+1.267 [+0.638, +1.831]** | **+1.524 [+0.850, +2.193]** | −0.328 [−0.650, +0.009] |
| **C. Matched 4-Way** | Retrospective `ERA5` | **No** | Eval II `Unseen` (85 / 92,966; 640 fit) | +0.249 [−0.134, +0.632] | +0.731 [−0.024, +1.540] | −0.188 [−0.578, +0.216] |
| **C. Matched 4-Way** | `location_id + ERA5` | **No** | Eval II `Unseen` (85 / 92,966; 640 fit) | **+1.460 [+0.706, +2.142]** | **+1.597 [+0.756, +2.433]** | **−0.395 [−0.737, −0.053]** |

---

## 7. Discussion

Four core empirical findings emerge across Layers A, B, and C. Observed MAE and nominal 95% CI results are kept explicitly separate from plausible mechanistic hypotheses that were not directly tested in this study.

### Finding 1: Unseen-Venue Degradation at `C0` and `C1` Persists Even After Replacing `EventName` With Verified Physical `location_id`
- **Empirical evidence:** In Layer A, verbatim `EventName` degraded MAE on `Unseen` names at `C0` and `C1` across both Evaluation I (`+2.101`, `+0.929` min) and Evaluation II (`+0.829`, `+0.873` min). A natural question was whether this penalty was merely an artifact of cross-source casing drift (`"IRONMAN"` vs. `"Ironman"`). Layer B and Layer C decisively answer **no**: once casing and naming aliases are resolved via externally verified `location_id`, the `85` genuinely unseen Evaluation II physical locations show **even larger** degradation at `C0` (**+1.358 min** `[+0.733, +1.939]` on 642 fit; **+1.267 min** `[+0.638, +1.831]` on 640 fit) and `C1` (**+1.384 min** `[+0.699, +2.090]` on 642 fit; **+1.524 min** `[+0.850, +2.193]` on 640 fit).
- **Scope boundary on geographic generalization:** Crucially, this degradation reflects the limitation of using an **unstructured categorical location identifier (`location_id`)** without structured geographic descriptors in the evaluated CatBoost setup. Generalization of a categorical `location_id` string is distinct from generalization to a previously unseen physical location using structured geographical or course-specific attributes; this finding does **not** establish that geographic information is generally useless, nor that continuous latitude/longitude, elevation, course topology, swim water type, or other structured spatial representations would perform poorly on unseen venues (none of which were evaluated here).
- **Plausible mechanism (hypothesis, not directly tested):** One plausible hypothesis—not directly verified by internal split-decomposition metrics here—is that high-cardinality venue identifiers (`EventName` or `location_id`) absorb substantial training variance otherwise captured by cross-venue covariates (`countryiso`, `eventyear`, `ageband`, `gender`, `swimtime`), reallocating CatBoost tree capacity toward venue-specific splits and shifting conditional feature relationships. When a genuinely unseen location appears at test time, fallback target encodings fail to compensate for the lost cross-venue signal. This remains a working hypothesis rather than an empirically established mechanism.

### Finding 2: Retrospective Full-Day ERA5 Weather Neither Improves `C0`/`C1` Nor Rescues `location_id` Degradation on Unseen Locations
- **Empirical evidence:** On the matched Evaluation II `new` cohort (`85` races, `92,966` rows), adding retrospective full-day ERA5 weather alone (`F2 + ERA5 − F2`) produces **positive** (worse) point estimates at `C0` (`+0.249` min, `[-0.134, +0.632]`) and `C1` (`+0.731` min, `[-0.024, +1.540]`), with both nominal 95% CIs spanning zero. Adding ERA5 on top of `location_id` (`F2 + Location + ERA5 − F2 + Location`) does not offset the unseen-location penalty (`C0`: `+0.194` `[-0.015, +0.386]`; `C1`: `+0.074` `[-0.227, +0.395]`), leaving the combined model substantially worse than `F2` at `C0` (**+1.460 min**, `[+0.706, +2.142]`) and `C1` (**+1.597 min**, `[+0.756, +2.433]`), and worse than `F2 + ERA5` alone (`+1.212` and `+0.866` min, both nominal CIs excluding 0).
- **Plausible mechanism (hypothesis, not directly tested):** Plausible hypotheses for why even retrospective full-day ERA5 weather fails to reduce `C0`/`C1` MAE on unseen venues include: (i) spatial coarseness (`~0.25°` reanalysis grid and `87–95%` `city_proxy` coordinates rather than course-specific microclimates), (ii) temporal aggregation over `24` hours diluting race-window heat/wind peaks, (iii) fixed shallow V19 CatBoost hyperparameters (`depth=4`, fixed tree count) tuned without weather features, and (iv) race-level weather overfitting to training editions (`640` weather clusters) when generalizing to `85` new venues in `2021–2023`. None of these explanations was directly isolated in this ablation.

### Finding 3: Nominal-CI-Supported Prospective Improvement From Venue Identity Occurs Exclusively at `C2` for `Seen in Training` Venues (Now Replicated Across Both Periods)
- **Empirical evidence:** Under verbatim `EventName` (Layer A), `Seen in Training` could only be tested in Evaluation I (`C2`: **−1.019 min**, `[-1.709, −0.379]`). Under verified `location_id` (Layer B), `Seen in Training` is testable in **both** periods and shows the exact same checkpoint pattern: nominal-CI-supported improvement appears **only at `C2`** — **−0.770 min** (`[-1.229, −0.316]`) in Evaluation I (`79` races) and **−0.464 min** (`[-0.766, −0.144]`) in Evaluation II (`154` races). At `C0` and `C1`, `Seen in Training` nominal CIs span zero in both evaluations (with Eval II `C0` actually trending positive at `+0.541` min, `[-0.055, +1.163]`). `Calibration-only` shows no benefit at any checkpoint.
- **Plausible mechanism (hypothesis, not directly tested):** A plausible working hypothesis is that once observed `SwimTime` and `BikeTime` are known at `C2`, residual finish-time predictability concentrates on the run segment, where recurring physical venue traits (e.g., run-course elevation profile, surface, transition layout, or recurring microclimate) may carry stronger relative signal than at `C0`/`C1`. Because direct course-topography covariates are not included in this evaluation, this remains an untested hypothesis.

### Finding 4: Interpreting the `C2` Combined `F2 + Location + ERA5` Result Carefully (Retrospective & Unadjusted Caveat)
- **Empirical evidence:** At `C2` on Evaluation II `new` (`85` races), all three augmented models yield negative point estimates relative to `F2`, with individual additions (`F2 + Location`: `−0.328` `[-0.650, +0.009]`; `F2 + ERA5`: `−0.188` `[-0.578, +0.216]`) having nominal 95% CIs spanning zero, whereas the combined model **`F2 + Location + ERA5`** yields **−0.395 min** (`[-0.737, −0.053]`) vs. `F2` and **−0.207 min** (`[-0.395, −0.032]`) vs. `F2 + ERA5` (nominal CIs excluding 0). However, adding ERA5 on top of `F2 + Location` changes MAE by only **`−0.067` min** (`[-0.394, +0.266]`, CI spanning 0).
- **Critical interpretive guardrails:** This `C2` combined contrast must **NOT** be reported as a prospectively achievable improvement because: (1) full-day ERA5 weather (`00:00–23:00`) leaks post-C2 run-period and post-finish meteorological observations; (2) the incremental contribution of ERA5 beyond `location_id` at `C2` is statistically indistinguishable from zero (`−0.067` min); and (3) across the `15` prespecified Layer C contrasts—and `39` scored CatBoost contrasts across the three experiment layers (`12` from original Layer A `EventName`, `12` from verified Layer B `location_id`, and `15` from Layer C 4-way ablation; or `63` scored per-tier/ablation contrasts if also counting the `24` Layer A linear/hierarchical contrasts in Table 4, noting that these distinct model families and experiment layers do not form one homogeneous statistical comparison family)—all 95% CIs are **nominal (unadjusted)**, so a borderline exclusion of zero (`upper bound = −0.053` min) is exploratory contrast-specific evidence rather than confirmation of a globally adjusted hypothesis.

---

## 8. Limitations

1. **Retrospective / Post-Hoc Temporal Leakage in ERA5 Full-Day Weather & Future Weather Directions:** The `6` ERA5 features aggregate observed/reanalyzed hourly weather across `00:00–23:00` local race day, which includes conditions during and after the race at **all checkpoints (`C0`, `C1`, `C2`)**. Therefore, `F2 + ERA5` and `F2 + Location + ERA5` are strictly retrospective and cannot be used as prospective checkpoint predictors. Future work (not implemented or evaluated here) should separate checkpoint-appropriate causal weather sources:
   - **`C0` (Before the race):** Investigate archived weather forecasts genuinely available before race start (and historical pre-race venue climatology).
   - **`C1` and `C2` (During the race):** Investigate weather observations strictly limited to meteorological information available up to each checkpoint timestamp—never full-day ERA5 aggregates.
2. **Spatial & Temporal Resolution Limitations of ERA5 (DST, `local_day_low_resolution`, and `city_proxy`):**
   - **Daylight-saving-time (DST) day lengths:** `3` matched races fall on DST transition days with non-24-hour local days (`2` fit races with `25`-hour days and `1` test race with a `23`-hour day; remaining races have `24`-hour local days).
   - **Fit resolution label:** `545/640` fit races carry the `local_day_low_resolution` batch tag (`95/640` fit and `85/85` test carry `full_local_day`), all queried from Open-Meteo ERA5 hourly archives.
   - **Spatial proxy coarseness:** `610/640` fit races (`95.3%`) and `74/85` test races (`87.1%`) rely on `city_proxy` coordinates rather than exact `start_area` coordinates on a `~0.25°` reanalysis grid, introducing spatial measurement error relative to course-level conditions.
3. **Partial ERA5 Coverage & Exclusions:** Complete single-day ERA5 coverage exists only for Evaluation II `new` (`85/85` test races) and `640/642` verified fit races (excluding multi-day World Championships `541` and `645`, `7,050` fit rows without per-athlete race date). Evaluation II `seen_fit` (`133/154`), `cal-only` (`14/18`), and Evaluation I (`106/127`) lack 100% ERA5 coverage and were therefore excluded from weather modeling to avoid selection bias. Two unverified races (`raceid 91` [`871` fit rows] and `raceid 980` Lahti 2023 [`6,047` test rows]) were excluded from Layers B and C.
4. **Categorical `location_id` Scope Boundary (Not a Test of All Geographic Representations):** Observed degradation on unseen `location_id` values reflects the limitation of an unstructured categorical venue identifier in the evaluated CatBoost setup. It does **not** establish that geographic information is generally useless, that physical course characteristics lack predictive value, or that structured geographical representations (e.g., latitude, longitude, elevation, course topology, swim water type) would perform poorly on unseen physical locations.
5. **Bootstrap Stratum Sparsity & Seed-to-Seed Model Stability:**
   - Evaluation I `calibration_only` under verified `location_id` contains only **`3` race clusters in `2020`** (`28` in `2019`, `3` in `2020`), making its year-stratified bootstrap distribution relatively discrete and unstable.
   - In Layer C, `C1 F2 + Location + ERA5` shows approximately **`0.545` minutes** of variation across the 3 locked seeds (`36.573–37.118` min), compared with much smaller seed variation for `F2` (`0.009–0.050` min). Race-cluster bootstrap uncertainty and seed-to-seed training variation are distinct sources of uncertainty and must not be conflated.
6. **Locked 20-Race Scoring Threshold:** Under verified `location_id`, Evaluation I `new` (`17` races, `16,097` rows) and Evaluation II `calibration_only` (`18` races, `24,154` rows) fall below the locked `≥20`-race threshold and are reported as `count_only` (`N/A`), preventing a scored Evaluation I `new` physical-location replication.
7. **No Retuning of V19 CatBoost Hyperparameters:** To preserve strict locked-protocol comparability, V19 `depth=4` / fixed-round hyperparameters were held constant when adding `location_id` and `6` ERA5 variables. Retuned tree depth, regularization, or weather-specific feature engineering could behave differently and requires separate locked tuning.
8. **Unadjusted Multiple Comparisons & Non-Causal Scope:** Across Layers A, B, and C (`39` CatBoost contrasts across Layers A–C, plus `24` Layer A linear/hierarchical contrasts = `63` scored per-tier/ablation contrasts across distinct model families and layers), all 95% cluster-bootstrap CIs are **nominal (unadjusted)** without FWER/FDR correction; exclusion of zero supports only that individual contrast under the locked bootstrap procedure. Paired ablations measure incremental predictive contribution, not causal identification, and untested mechanistic explanations remain working hypotheses.
9. **Verbatim `EventName` ≠ Physical Location (Layer A Scope Boundary):** Layer A conclusions apply strictly to verbatim competition strings; Layer B/C conclusions apply to externally verified `location_id` slugs and full-day ERA5 summaries within the evaluated cohorts.
10. **Upstream `final_numbers.json` Bug (Preserved Reference):** Frozen `final_numbers.json` retains the legacy `bool("False") == True` bug in `5` Layer A RQ2 flags (`RQ2_AUDIT.md`); all results here trace to authoritative CSV outputs, and `pipeline/V24_V40/scripts/report_locked.py` is patched for future runs.

---

## 9. Conclusion

**Direct Answer to Updated RQ2:** **No — under the evaluated IRONMAN 70.3 V2 CatBoost protocol, neither verbatim `EventName`, nor externally verified physical `location_id`, nor retrospective full-day ERA5 weather (alone or combined with `location_id`) improves pre-race (`C0`) or post-swim (`C1`) finish-time prediction for unseen competitions/locations.**

Summary by strength of evidence (all 95% CIs are **nominal, unadjusted** cluster-bootstrap intervals for individual contrasts):
- **Individual contrasts whose nominal 95% CI excludes zero (Prospective features):**
  1. **Higher MAE on `Unseen` events/locations at `C0` and `C1`:** Persists across both verbatim `EventName` (Eval I `C0` **+2.101** `[+0.818, +3.565]`, `C1` **+0.929** `[+0.014, +1.974]`; Eval II `C0` **+0.829** `[+0.561, +1.088]`, `C1` **+0.873** `[+0.570, +1.179]`) **and** verified physical `location_id` on Eval II `Unseen` (`85` races: **+1.358** `[+0.733, +1.939]` at `C0` and **+1.384** `[+0.699, +2.090]` at `C1` on 642 fit; **+1.267** `[+0.638, +1.831]` at `C0` and **+1.524** `[+0.850, +2.193]` at `C1` on matched 640 fit).
  2. **Lower MAE on `Seen in Training` events/locations exclusively at `C2`:** Observed for verbatim `EventName` in Eval I (**−1.019** `[-1.709, −0.379]`) and replicated for verified `location_id` in **both** Eval I (**−0.770** `[-1.229, −0.316]`) and Eval II (**−0.464** `[-0.766, −0.144]`).
- **Retrospective ERA5 weather contrasts on matched Eval II `Unseen` (`85` races, NOT prospectively deployable):**
  1. `F2 + ERA5` alone shows inconclusive nominal CIs spanning zero at all three checkpoints (`C0`: `+0.249` `[-0.134, +0.632]`; `C1`: `+0.731` `[-0.024, +1.540]`; `C2`: `−0.188` `[-0.578, +0.216]`).
  2. `F2 + Location + ERA5` remains substantially worse than `F2` at `C0` (**+1.460** `[+0.706, +2.142]`) and `C1` (**+1.597** `[+0.756, +2.433]`), while showing a small retrospective-only reduction at `C2` (**−0.395** `[-0.737, −0.053]`; marginal ERA5 over Location = `−0.067` `[-0.394, +0.266]`, CI spans 0).

**Implications Restricted to the Evaluated Test Conditions:** Within the locked IRONMAN 70.3 V2 test conditions, omitting categorical venue identifiers (`F2`) achieved lower MAE at `C0` and `C1` for unseen events and unseen physical locations than any evaluated variant with `EventName`, categorical `location_id`, or retrospective full-day ERA5 weather. Conversely, verified `location_id` provided consistent nominal-CI-supported MAE gains specifically for **recurring (`Seen in Training`) venues at `C2`** across both evaluation windows (`−0.770` and `−0.464` min). These conclusions apply strictly to the evaluated V2 CatBoost specifications, unstructured categorical `location_id` encoding, and retrospective ERA5 summaries—they do **not** imply that structured geographical or physical course features (e.g., latitude/longitude, elevation, course topology, swim water type) lack predictive utility on unseen locations. Future work (not yet implemented or evaluated) should directly test structured course/geographic descriptors alongside checkpoint-appropriate causal weather sources: genuine pre-race forecasts at `C0`, and weather observations strictly truncated up to each checkpoint at `C1` and `C2`.

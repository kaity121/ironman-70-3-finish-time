# RQ2 Data Quality, Coverage, and Leakage Audit — Verified Location (`location_id`) and Retrospective ERA5 Weather

- **Branch:** `task/rq2-location-weather` (branched from `task/rq2-eventname` @ `88bf981`; `main`, PR #8, and PR #12 untouched)
- **Inspected Teammate Handoff:** PR #12 (`Bàn giao RQ2 CatBoost điểm cho Thảo`), branch `rq2-catboost-handoff-20261204-175918`
- **Inspected Commits in PR #12 (4 commits by `dothigiahoifw-dev`):**
  1. `b62681b` — `Add RQ2 CatBoost point handoff for Thao` (88 files under `Ban_giao_Thao_RQ2_CatBoost_diem/`)
  2. `4426de8` — `Clarify RQ2 weather coverage and location threshold`
  3. `0d6ca57` — `Explain choice of point CatBoost for RQ2`
  4. `36f5b54` — `Explain CatBoost inputs in both RQ2 branches`
- **Previous Baseline Preserved:** PR #8 (`task/rq2-eventname` @ `88bf981`, verbatim `EventName` standardization)

---

## 1. Executive Summary of Audit

PR #12 introduces two distinct feature additions evaluated with the locked V19 point CatBoost RMSE specification (`seeds = [42, 2026, 31415]`, 10,000 race-within-year cluster bootstraps):

1. **Verified Physical Location (`location_id`, Branch 01):** Replaces raw competition-name strings (`EventName` / `eventlocation`) with externally verified city/region identifiers (`location_id`) for **1,038 of 1,040** catalogued races (**1,026 of 1,028** main-cohort races). This resolves the cross-source Kaggle (`"IRONMAN 70.3 ..."`) vs. Endurance (`"Ironman 70.3 ..."`) casing split and separates rotating championship editions by host city.
2. **Retrospective Full-Day ERA5 Weather (6 numerical features, Branch 02):** Adds Open-Meteo ERA5 daily-aggregated meteorological variables (`temperature_c`, `humidity_pct`, `wind_kmh`, `wind_sin`, `wind_cos`, `rain_mm`) matched to verified race dates and coordinates for the Evaluation II new-location cohort (**640 fit races / 689,346 rows** → **85/85 test races / 92,966 rows**).

**Three Critical Methodological Findings from This Audit:**
1. **`location_id` ≠ `EventName`:** Across verified races, **93** `location_id` slugs unify multiple `EventName` variants (aliases/casing shifts), while **26** `EventName` strings map to multiple physical `location_id`s (e.g., rotating World/European Championships or venue relocations). Consequently, PR #8 (`EventName`) and PR #12 (`location_id`) define **different tier memberships and test-subset sizes** and must never be conflated as identical test populations.
2. **ERA5 Full-Day Weather Is Strictly Retrospective (Post-Race Temporal Leakage for Prospective Deployment):** Every ERA5 feature averages or sums hourly reanalyzed weather across the **entire local race day (`00:00–23:00` local time)**, including mid-day and afternoon hours occurring **after race start (`C0`), swim finish (`C1`), and bike finish (`C2`)**. It therefore cannot be treated as a prospective pre-race predictor; it serves solely as a **retrospective / oracle-weather ablation**.
3. **Training-Set Difference Between PR #12 Branch 01 and Branch 02 + Missing Combined Ablation:** PR #12 Branch 01 (`location_id`) trained on **642** Eval II fit races (`696,396` rows), whereas Branch 02 (`ERA5`) excluded 2 multi-day World Championship editions (`raceid 541` and `645`, `7,050` rows) and trained on **640** fit races (`689,346` rows), and PR #12 did **not** test the combined **`F2 + location_id + ERA5`** configuration. Because PR #12 packages the locked `sample_master.csv.gz`, `split_roles.csv.gz`, location map, and weather summaries, a **fully matched 4-way paired ablation (`F2`, `F2 + location_id`, `F2 + ERA5`, `F2 + location_id + ERA5`)** on the identical 640-race fit / 85-race test Eval II `new`-location cohort is both feasible and required for an apples-to-apples comparison.

---

## 2. Answers to the 10 Mandatory Audit Questions (Section 3)

| # | Audit Question | Verified Finding |
|---|---|---|
| **1** | What was added/changed regarding Location? | Verified city/region identifier `location_id` (`race_location_map_verified.csv`, 1,040 rows) replacing verbatim `eventlocation` (`EventName`) in CatBoost `F3 = F2 + location_id`, with updated `location_tiers.csv` across Eval I & II. |
| **2** | What was added/changed regarding Weather? | 6 numerical Open-Meteo ERA5 full-local-day weather variables (`temperature_c`, `humidity_pct`, `wind_kmh`, `wind_sin`, `wind_cos`, `rain_mm`) derived from `weather_summaries_fit_642.csv` (644 rows / 642 races) and `weather_full_day_summaries.csv` (900 rows / 900 races), evaluated on Eval II `new`-location test (85 races / 92,966 rows). |
| **3** | Which columns are available? | **Location:** `location_id`, `city_region`, `host_countryiso`, `source_location`, `date`, `status`, `url`, `basis`. **Weather:** `temperature_c`, `humidity_pct`, `wind_kmh`, `wind_deg` (transformed to `wind_sin`, `wind_cos`), `rain_mm`, `precipitation_mm`, plus metadata (`local_date`, `timezone`, `coordinate_type`, `grid_latitude`, `grid_longitude`, `resolution`, `sample_hours`). *(Note: `race_profiles.csv` also stores course metadata like `bike_gain_m`/`run_gain_m`, which are NOT part of PR #12's CatBoost handoff models.)* |
| **4** | What do these columns represent? | `location_id`: standardized geographic slug (`country-city-region`, e.g., `us-orlando-florida`, `es-calella`). Weather: 24-hour local race-day summaries (mean temperature at 2m, mean RH at 2m, mean 10m wind speed, sin/cos of wind direction, total daily rain in mm) from ERA5 ~0.25° reanalysis grid. |
| **5** | What is their data coverage? | **Location:** 1,038/1,040 races verified (99.8%); in active test sets: **127/127** (100%) in Eval I, **257/258** (99.6% races; 323,319/329,366 = 98.2% records) in Eval II. **Weather (ERA5):** 642/642 verified Eval II fit races (640 single-day races = 99.0% of fit rows usable), **85/85** (100%) of Eval II `new`-location test races (92,966 rows). Incomplete in other test tiers (Eval II `seen_fit`: 133/154 = 86.4%; `cal_only`: 14/18 = 77.8%; Eval I: 106/127 = 83.5%). |
| **6** | Available for all races and checkpoints? | Same race-level feature applies identically to `C0`, `C1`, and `C2` once matched on `(raceid, eventyear)`. **Not** available for all races: Location excludes 2 unverified races (`raceid 91` Port Macquarie 2011 in fit [871 rows]; `raceid 980` Lahti 2023 in Eval II test [6,047 rows]). ERA5 excludes 2 multi-day fit races (`raceid 541` & `645`, 7,050 rows) and has 100% test coverage **only** on Eval II `new` (85/85). |
| **7** | Missing values, inconsistent formats, or duplicates? | **Zero** missing numeric values (`NaN`) across all matched Location (`status == "verified"`, `location_id != ""`) and matched ERA5 rows; **0** duplicate `raceid`s in `race_location_map_verified.csv` or single-day weather joins. Note on unverified filtering: `raceid 980` (`status = "chưa xác minh"`) retains a non-empty `location_id = "fi-lahti"` in `race_location_map_verified.csv`, so filtering MUST always check `status == "verified"` rather than `location_id != ""` (verified in both PR #12 and `run_rq2_location_weather.py`). Format nuances documented: (a) `weather_summaries_fit_642.csv` mixes `resolution = "local_day_low_resolution"` (`545/640` matched fit races; `549/644` raw rows) and `"full_local_day"` (`95/640` matched fit), though all query the same Open-Meteo ERA5 hourly archive and pass exact `00:00–23:00` local-day bounds (typically 24h; 3 matched races fall on DST transitions: two 25h fit days and one 23h test day); (b) `610/640` fit (95.3%) and `74/85` test (87.1%) races use `city_proxy` coordinates rather than exact `start_area`; (c) 2 multi-day fit races (`541`, `645`) have 2 weather rows each and are cleanly excluded; (d) 3 test dates (`941`, `972`, `1032`) were corrected using official race guides. |
| **8** | Available at the intended prediction time? | **`location_id`: YES** — host city/region is known well before race start (`C0`, `C1`, `C2`). **ERA5 full-day weather: NO** — observed/reanalyzed whole-day weather (`00:00–23:00` local) includes future hours during and after the race at **all three checkpoints (`C0`, `C1`, `C2`)**. |
| **9** | Potential data leakage risks? | **(a) Temporal leakage in ERA5:** Severe if interpreted prospectively — full-day observed ERA5 is **retrospective/oracle weather** and MUST NEVER be framed as a pre-race operational predictor. **(b) Location leakage:** None between fit and test (`raceid` disjoint; `location_id` lookup uses only fit/cal history prior to test window; unseen `location_id`s are never exposed during training). **(c) Unverified/multi-day exclusions:** Handled symmetrically across both baseline (`F2`) and augmented models on identical `fit_sha256` and `test_sha256`. |
| **10** | Which files and commits introduced these changes? | PR #12 (`rq2-catboost-handoff-20261204-175918`), commits `b62681b`, `4426de8`, `0d6ca57`, `36f5b54`, under `Ban_giao_Thao_RQ2_CatBoost_diem/{01_CatBoost_diem_ma_dia_diem, 02_CatBoost_diem_ERA5_ca_ngay, tai_lap.py, Nhiem_vu_RQ2_Thao.txt}`. |

---

## 3. Detailed Location & Weather Quality Audit

### 3.1 Verified Location (`location_id`) vs. Verbatim `EventName`
- **Standardization impact:** Merging `EventName` variants into verified `location_id` slugs completely transforms Evaluation II tier composition:
  - Under **PR #8 (`EventName`)**: Evaluation II had `0` `Seen in Training`, `0` `Calibration-only`, and `329,366` (`258` races) `Unseen`.
  - Under **PR #12 (`location_id`)**: Evaluation II recovers **`206,199` records (`154` races, `71` locations) in `Seen in Training`** and **`24,154` records (`18` races, `8` locations) in `Calibration-only`**, isolating **`92,966` records (`85` races, `46` locations) in truly `Unseen` physical locations** plus `6,047` records (`1` race: Lahti 2023) `unverified`.
- **Unverified exclusions (2 of 1,028 active races):**
  - `raceid 91` (`IRONMAN 70.3 Port Macquarie`, 2011, `871` rows in Eval I & II fit): two distinct 2011 editions (May 1 & Nov 6) were merged without a pre-ETL key.
  - `raceid 980` (`Ironman 70.3 Lahti`, 2023, `6,047` rows in Eval II test): two `site_id` values (`904|869`) merged without pre-ETL key. Excluded before scoring; retained in tier counts (`unverified`).
- **Threshold note (`≥20` races and `≥200` rows):** Two verified tiers fall slightly below the locked 20-race scoring rule — **Eval I `new` (`17` races, `16,097` rows)** and **Eval II `calibration_only` (`18` races, `24,154` rows)** — and remain `count_only` (`N/A`) per locked V30 protocol.

### 3.2 Retrospective Full-Day ERA5 Weather Quality & Spatial/Temporal Caveats
- **Source & extraction:** Open-Meteo Archive API (`models=era5`, hourly `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `wind_direction_10m`, `rain`, `precipitation`), aggregated over all hourly timestamps covering `00:00–23:00` local timezone of each race date (typically `24` hours; `3` matched races fall on daylight-saving-time transitions with `25`-hour [2 fit races] or `23`-hour [1 test race] local days; `545/640` matched fit races carry the `local_day_low_resolution` batch label).
- **Temporal availability (CRITICAL):** All 6 ERA5 features are **post-hoc observed/reanalyzed full-day summaries**, NOT pre-race forecasts. Even at `C2` (after cycling), afternoon/evening hours after finish are included in the 24-hour mean/sum. Consequently, all ERA5 experiments measure **retrospective explanatory/predictive value under oracle full-day weather**, which represents an upper-bound diagnostic rather than deployable pre-race accuracy.
- **Spatial granularity:** `95.3%` of fit races (`610/640`) and `87.1%` of test races (`74/85`) are queried at `city_proxy` coordinates rather than exact `start_area` (`30/640` fit, `11/85` test), then snapped to ERA5's ~0.25° (~28 km) grid — introducing spatial attenuation relative to micro-climate course conditions (e.g., coastal wind, water temperature, shaded hills).
- **Date audit:** Fit `raceid 114` (2012 Cozumel) uses verified date `2012-09-23`; three test races (`941`, `972`, `1032`) had dates corrected via official athlete guides (`2022-06-05`, `2023-10-22`, `2023-06-04`). Two 2-day World Championships (`541`, `645`; `7,050` fit rows) are cleanly excluded because `resultid` cannot be mapped to Day 1 vs. Day 2.

---

## 4. Updated RQ2 Experimental Design (Preserving All Baselines)

To satisfy every requirement of Section 4 without conflating different test populations or fit cohorts, the updated RQ2 evaluation is structured in **three clearly separated, non-overlapping layers**:

| Layer | Cohort / Scope | Fit Size | Test Size | Configurations Compared | Purpose |
|---|---|---|---|---|---|
| **Layer A — Historical Baseline (PR #8, preserved untouched)** | Verbatim `EventName` across Eval I & II (all scored `raw_tier` strata) | Eval I: `495,489` (440 races)<br>Eval II: `697,267` (643 races) | Eval I: `125,912` (127)<br>Eval II: `329,366` (258) | `F2` vs. `F2 + EventName` | Reference baseline for verbatim competition-name strings. |
| **Layer B — Verified Location Full-Tier Evaluation (PR #12 Branch 01, independently verified)** | Verified `location_id` across Eval I & II (all tiers meeting `≥20` races & `≥200` rows) | Eval I: `494,618` (439 races)<br>Eval II: `696,396` (642 races) | Eval I: `125,912` (127)<br>Eval II: `323,319` verified (257; `92,966` in `new`) | `F2` vs. `F2 + location_id` | Tests whether canonical physical `location_id` improves generalization on recurring (`seen_fit`) and unseen (`new`) locations across both periods. |
| **Layer C — Matched 4-Way Controlled Ablation (New, rerun end-to-end with CatBoost 1.2.10)** | **Exact matched Eval II `new`-location + 100% ERA5 cohort** (`fit_sha256 = b1a9b493...`, `test_sha256 = f8152073...`) | **640 races / 689,346 rows** (identical across all 4 models) | **85 races / 92,966 rows** (identical across all 4 models) | 1. **`F2`** (Baseline)<br>2. **`F2 + location_id`** (Location only)<br>3. **`F2 + ERA5`** (Weather only, retrospective)<br>4. **`F2 + location_id + ERA5`** (Location + Weather, retrospective) | Isolates incremental predictive contributions of Location alone, retrospective Weather alone, and Location + Weather combined on the **exact same** fit and test observations across `C0`, `C1`, `C2`, 3 seeds (`42, 2026, 31415`), and 10,000 paired race-within-year bootstraps. |

*Note on why Layer C is restricted to Evaluation II `new` (`85` races / `92,966` rows):* Only Evaluation II `new` has **100% ERA5 coverage (85/85 races)** under the locked PR #12 weather tables; running ERA5 on partially covered tiers (e.g., 133/154 Eval II `seen_fit` or 106/127 Eval I) would introduce missing-data selection bias across races.

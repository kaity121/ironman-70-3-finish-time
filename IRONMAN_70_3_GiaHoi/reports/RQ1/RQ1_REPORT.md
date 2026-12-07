# Research Question 1 (RQ1): Predictive Value of Swim and Bike Splits for IRONMAN 70.3 Finish-Time Forecasting

**Project:** IRONMAN 70.3 Finish-Time Prediction V2 (`IRONMAN_70_3_GiaHoi/`)  
**Protocol Lock:** `IRONMAN-70.3-V2-V24-1` (`config/design_lock_reference.json`; standardized `location_id` primary suite)  
**RQ1 Lead:** Khuê  
**Integrated Literature Baselines:** Thuany et al. (2025) RF (`feat/thuany-rf-baseline`, commit `26383b6`) & Nikolaidis et al. (2023) Univariate LR (`giahoi/nikolaidis-rq1-20261203-223725`, commit `cc5455b`)  
**Validation Status:** `PASS` (9 / 9 automated checks passed; see [RQ1_VALIDATION.md](RQ1_VALIDATION.md))

---

## 1. Research Questions & Rationale

> **RQ1 (Core):** *As an individual athlete progresses from the start line (`C0`) through the swim exit (`C1`) and bike exit (`C2`), how much does finish-time prediction accuracy improve with each observed split? And when competing models receive the exact same checkpoint features, how much difference does model selection make?*
>
> **Literature Benchmarking Extension:** *How do the V2 models compare—both across checkpoints and at matched checkpoints—against published triathlon forecasting baselines from Thuany et al. (2025) and Nikolaidis et al. (2023) evaluated on the identical locked cohorts?*

Real-time race-day forecasting in IRONMAN 70.3 triathlons (1.9 km swim, 90 km bike, 21.1 km run) serves pacing decisions, cutoff risk alerts, and finish-line operations. Yet pre-race demographic and course models leave substantial uncertainty (`~36–42` min MAE). Measuring the marginal predictive gain of mid-race split updates requires separating two distinct effects: (i) **elementary split-variance removal**—once swim or bike time is known, that portion of total race variance disappears even for a simple rule—and (ii) **genuine statistical/nonlinear learning** about how early pacing correlates with the remaining legs. Simultaneously, benchmarking against both a prior machine-learning baseline (Thuany et al., 2025) and a split-based linear baseline (Nikolaidis et al., 2023) establishes how much accuracy gain comes from split availability versus feature engineering, encoding, regularization, and model family choice.

---

## 2. Comparison Design & Three Forecast Checkpoints

### 2.1 Forecast Checkpoints (`C0`, `C1`, `C2`) and Target Variable

All three checkpoints predict the same continuous target: **total observed `FinishTime`** ($Y_i$, stored and fitted in seconds; evaluated in minutes via $|\hat{Y}_i - Y_i| / 60$).

| Checkpoint | Stage in Race | Observed Split Sum ($S_{t,i}$) | Predictor Set under Standardized V2 (`F3id`) | Remaining Unobserved Segments |
|---|---|---|---|---|
| **`C0`** | Pre-race (before start) | $S_{0,i} = 0$ | `gender`, `ageband` (bracket lower bound 18–70), `countryiso` (preserving `"NA"` for Namibia), `eventyear`, standardized `location_id` | Swim + $T_1$ + Bike + $T_2$ + Run |
| **`C1`** | Post-swim (swim exit) | $S_{1,i} = \text{SwimTime}_i$ | `C0` covariates + official `SwimTime` (s) | $T_1$ + 90 km Bike + $T_2$ + 21.1 km Run |
| **`C2`** | Post-bike (bike exit) | $S_{2,i} = \text{SwimTime}_i + \text{BikeTime}_i$ | `C0` covariates + `SwimTime` (s) + `BikeTime` (s) | 21.1 km Run (and transitions $T_1, T_2$ in total `FinishTime`) |

**Strict Leakage Guardrail & Standardization on `location_id`:** `RunTime`, transitions (`T1`, `T2`), rankings, split ratios, and post-finish attributes are strictly excluded from all predictors. Following PR #11/#12 review harmonization across RQ1–RQ3, all primary RQ1 V2 models (`LR`, `Hier`, `RF_fixed`, `RF_tuned`, `CB_point`, `q50`), domain baselines (`B0`, `B2`), and literature baselines (`RF_Thuany`, `Nikolaidis_2023`) are standardized on the physical venue key `location_id` and verified cohorts (excluding `raceid = 91` from `fit` and unverified Lahti `raceid = 980` from Phase II `test`). Locked V24–V40 runs using raw verbatim `eventlocation` (`0%` Phase II match) are preserved untouched under `reference/results/evaluation/out/` and reported explicitly as a historical ablation in Section 3.7.

**Why Same-Record Pairing Across Checkpoints Is Essential:** Measuring how much MAE drops when adding `SwimTime` (`C0 -> C1`) or `BikeTime` (`C1 -> C2`) requires evaluating the **exact same athlete entries** (`resultid`) across all three checkpoints. Allowing sample membership to vary by checkpoint (e.g., athletes with missing swim records included at `C0` but dropped at `C1`) would confound the informational value of new split data with cohort-composition shifts (for example, the V34 availability audit showed relaxing positive-swim filtering adds 9,603 Endurance records across 6 extra races at Phase II `C0`). Locking identical `resultid` sets—verified via SHA-256 `id_sha256`—guarantees that cross-checkpoint MAE changes reflect only the newly observed split information.

### 2.2 Chronological Evaluation Windows & Standardized Verified Cohort

All primary models are evaluated on the verified age-group 18–74 cohorts (after excluding unverified `raceid = 91` in fit and `raceid = 980` / Lahti `6,047` rows in Phase II test from the `1,152,545`-entry locked master) across two strictly chronological, race-disjoint phases:

- **Phase I (Within-Source Kaggle 2004–2020):** Fit `2004–2016` ($N = 494{,}618$, `439` races); Calibration `2017–2018` ($N = 201{,}778$, `203` races, unused by point models); **Test `2019–2020`** ($N = 125{,}912$, `127` races, `id_sha256 = 5fa6eecef84a25bcced78e5e99ac528ca45f3b4ea53047b5a28e517a43f8d56b`).
- **Phase II (Cross-Period & Cross-Source Kaggle $\to$ Endurance-Data):** Fit `2004–2018` Kaggle ($N = 696{,}396$, `642` races); Calibration `2019–2020` Kaggle ($N = 125{,}912$, `127` races); **Test `2021–2023` Endurance-Data** ($N = 323{,}319$, `257` races, `id_sha256 = a83567c6c588e7d3e846d6f02d2c7118a5fdb984642e490b520b529120f7d0a3`). Phase II simultaneously shifts calendar years and data provider (with slower average finish times and title-case race names; `63.8%` of Phase II entries match a fit `location_id` vs. `0%` under verbatim `eventlocation`).

### 2.3 Evaluated Models, Roles, and Statistical Inference

- **Domain Baselines (Verified-Fit Medians, Seed `0`):**
  - `B0`: Global `fit`-split median `FinishTime`.
  - `B2` (Checkpoint-Aware Split-Addition Baseline): $\hat{Y}_{B2,i} = S_{t,i} + \mathrm{Median}(Y_{\text{fit}} - S_t \mid \text{Gender}_i, \text{AgeGroup}_i)$, using minimum-30 hierarchical fallback $\text{gender}\times\text{agegroup} \to \text{gender} \to \text{overall fit}$. At `C0`, `B2` predicts historical demographic median `FinishTime` (`gender x agegroup`).
- **Standardized V2 Learned Models (`F3id`: 5 Pre-Race Attributes with `location_id` + Active Splits, Kaggle `Python 3.13.18 / scikit-learn 1.6.1 / catboost 1.2.10`; 100 main + 12 ablation Parquets in [v2_loc_112_manifest.csv](data/v2_loc_112_manifest.csv)):**
  - `LR`: Ordinary least squares. Locked `V24–V40` (`locked_eval.py`) used `LinearRegression(tol=1e-9)` on `sklearn 1.9.x`, whereas Kaggle `scikit-learn 1.6.1` does not accept `tol=` and uses default `scipy.sparse.linalg.lsqr` (`atol=btol=1e-6`) with `LinearRegression()`, fit-only `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler`, seed `42` (`6` files). Re-running `LinearRegression(tol=1e-9)` against the Kaggle `LinearRegression()` outputs on the exact same verified `F3id` cohorts yields a maximum MAE difference of `0.012402` min at `II C1` (`34.1060` vs `34.0936` min) and `0.000435–0.002201` min across the remaining five cells (`I C0`: `0.001347`, `I C1`: `0.001633`, `I C2`: `0.001672`, `II C0`: `0.000435`, `II C2`: `0.002201` min; `max |Δpred| <= 530.33` s on rare sparse levels; ranking impact not re-tested; difference combines solver tolerance and sklearn version (1.9.1 vs 1.6.1)).
  - `Hier`: Profiled exact REML linear mixed-effects model matching `locked_eval.py` (`F2` fixed effects via `M @ beta` excluding location, plus random intercept `u` on `location_id` estimated across `134` Phase I and `173` Phase II `fit`-split locations; unseen test `location_id` values map via `fillna(0.0)` to **$u = 0.0$**, falling back purely to `F2` fixed effects), seed `42` (`6` files).
  - **`RF_fixed` (Role: Cross-Checkpoint Controlled Benchmark):** Random Forest preserving locked `V17` hyperparameters across all checkpoints (`200` trees, `max_depth=12`, `min_samples_leaf=50`, `max_features=1.0`, identical to `V17`), evaluated over 3 locked seeds (`42, 2026, 31415`; `18` `F3id` main files + `6` `F2` and `6` `F3name` `seed=42` ablation files = `12` ablation files) via per-record averaged absolute errors. Holding capacity fixed isolates the pure effect of adding `SwimTime` and `BikeTime` in RQ1a.
  - **`RF_tuned` (Role: Same-Checkpoint Model Comparison):** Random Forest (`300` trees) preserving 100% of locked `V18_selected.csv` hyperparameters selected exclusively on pre-2017 `D1/D2` folds (`C0`: `max_depth=None, min_samples_leaf=20, max_features=0.7`; `C1`: `20, 50, 1.0`; `C2`: `20, 20, 0.7`), averaged over 3 locked seeds (`42, 2026, 31415`; `18` files). Included alongside `LR`, `CB_point`, and `q50` in the primary `T` group (and `Hier` in `P`).
  - `CB_point`: CatBoost RMSE point model preserving 100% of locked `V19_selected.csv` hyperparameters with native categorical handling (`depth=4`, `l2_leaf_reg=10`; `C0` `lr=0.03`, `457` trees; `C1` `lr=0.08`, `235` trees; `C2` `lr=0.03`, `764` trees), 3 seeds (`42, 2026, 31415`; `18` files). Identical to PR #12 Table 5 `F3` (`diff = 0.000000` min across all 6 cells).
  - `q50`: CatBoost quantile median regression ($\alpha=0.50$, L1/pinball loss) preserving 100% of locked `V22_selected.csv` hyperparameters (`depth=4`; `C0` `lr=0.08, l2_leaf_reg=10, 257` trees; `C1` `lr=0.03, l2_leaf_reg=10, 659` trees; `C2` `lr=0.03, l2_leaf_reg=3, 873` trees), 3 seeds (`42, 2026, 31415`; `18` files). Combined with `B0` (`6`), `B2` (`6`), and `Nikolaidis` (`4`), the main `location_id` suite comprises exact `100` files (`+ 12` `RF_fixed` `F2`/`F3name` ablations = `112` total, all verified in `v2_loc_config.json` and generated via `tools/run_v2_location_kaggle.py`).
- **Statistical Uncertainty:** Every paired contrast ($\Delta\text{MAE} = \text{MAE}_{\text{left}} - \text{MAE}_{\text{right}}$) in Tables 1–9—covering `RF_Thuany`, `ALL6`, `T`, `P`, `B2`, and `Nikolaidis`—evaluates **nominal (unadjusted) 95% percentile confidence intervals** computed strictly with **`B = 10,000`** within-year `raceid` multinomial cluster-bootstrap replicates (`seed=42`, **`167` evaluated intervals across Tables 1–9**: `Table 1 = 18` [`6×3`], `Table 2 = 7` [`6` primary #1-vs-#2 + `1` inline `II C0 vs LR`], `Table 3 = 42` [`36` in-table `*`-tested `Δ` cells + `6` `Hier` pairs in the Table 3 note], `Table 4 = 4`, `Table 5 = 12` [`4×3`], `Table 6 = 24` [`8×3`], `Table 7 = 18` [`6×3`], `Table 8 = 18` [`6×3`], `Table 9 = 24` [`6×4`]; i.e., `125` printed `[lo, hi]` bounds + `42` `*`-tested `Thuany` pairs, with `84` in Tables 6–9, drawn from `270` precomputed pairs in `v2_loc_ci_10k.csv`) on identical verified test cohorts (`125,912` Phase I / `323,319` Phase II). Cross-seed MAE SD is reported separately (`<= 0.316` min for `CB_point` `I C1`, `<= 0.164` min for `q50`, and `<= 0.0045` min for all `RF` runs).

---

## 3. Main Results

### 3.1 Cross-Checkpoint Error Reduction (`RF_fixed`, `B2`, and `RF_Thuany`)

#### Table 1. MAE Progression and Sequential Error Reductions Across Checkpoints (`minutes`, Standardized `location_id` Cohort)
*Sources: [rq1_v2_point_metrics.csv](tables/rq1_v2_point_metrics.csv) and [rq1_checkpoint_deltas.csv](tables/rq1_checkpoint_deltas.csv) (derived from `v2_loc_point_metrics.csv`, `v2_loc_ci_10k.csv`, and `thuany_rq2_tiers.csv` `verified_overall`; `125,912` Phase I / `323,319` Phase II). Reduction = prior checkpoint MAE minus new checkpoint MAE; all `95%` CIs use `10,000` paired cluster-bootstrap draws.*

| Phase | Model | `C0` MAE | `C1` MAE | `C2` MAE | Post-Swim Gain (`C0 -> C1`) [95% CI] | Post-Bike Gain (`C1 -> C2`) [95% CI] | Cumulative (`C0 -> C2`) [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| **I** | `RF_fixed` | 37.12 | 28.74 | 15.19 | **8.38** (`22.6%`) `[7.16, 9.47]` | **13.55** (`47.2%`) `[11.44, 15.27]` | **21.94** (`59.1%`) `[20.02, 23.49]` |
| **I** | `B2` | 38.03 | 34.55 | 21.23 | **3.48** (`9.2%`) `[3.13, 3.83]` | **13.32** (`38.5%`) `[12.26, 14.19]` | **16.80** (`44.2%`) `[15.74, 17.70]` |
| **I** | `RF_Thuany` (ext.*) | 40.96 | 32.67 | 15.86 | **8.28** (`20.2%`) `[6.93, 9.59]` | **16.82** (`51.5%`) `[14.88, 18.56]` | **25.10** (`61.3%`) `[23.21, 26.96]` |
| **II** | `RF_fixed` | 42.07 | 33.34 | 15.82 | **8.73** (`20.8%`) `[7.82, 9.57]` | **17.52** (`52.5%`) `[16.52, 18.68]` | **26.25** (`62.4%`) `[25.50, 27.04]` |
| **II** | `B2` | 42.98 | 39.48 | 23.18 | **3.50** (`8.1%`) `[3.24, 3.75]` | **16.31** (`41.3%`) `[15.70, 17.01]` | **19.81** (`46.1%`) `[19.22, 20.45]` |
| **II** | `RF_Thuany` (ext.*) | 45.76 | 36.98 | 16.12 | **8.79** (`19.2%`) `[7.97, 9.60]` | **20.85** (`56.4%`) `[19.84, 22.10]` | **29.64** (`64.8%`) `[28.58, 30.84]` |

*\*Note:* For `RF_Thuany` (PR #10 commit `26383b6`, using `location_id` + `max_rank_plus_1` over 3 seeds `42, 2026, 31415` on verified `fit` `494,618`/`696,396`), only `C0` matches the published Thuany et al. (2025) predictor set; `C1` (`+SwimTime`) and `C2` (`+SwimTime+BikeTime`) are group extensions, now evaluated with paired `10,000`-rep cluster-bootstrap CIs on the exact same verified test cohorts (`125,912` / `323,319`, matching `thuany_rq2_tiers.csv` `verified_overall`). Across the full V2 suite (`LR`, `Hier`, `RF_tuned`, `CB_point`, `q50`), every post-swim reduction (`6.11–9.06` min) and post-bike reduction (`13.40–18.01` min) also excludes zero on 95% cluster-bootstrap CIs ([rq1_checkpoint_deltas.csv](tables/rq1_checkpoint_deltas.csv)).

**How `B2` Calibrates Interpretation of Checkpoint Gains:**
- Why does `B2` also receive `SwimTime` and `BikeTime`? Because `B2` anchors predictions directly on the observed split sum $S_{t,i}$ and replaces only the *remaining* race segments with the historical demographic median (`gender x agegroup`).
- `B2`'s strong monotonic drops—especially **13.32 min** (Phase I) and **16.31 min** (Phase II) after the bike leg—demonstrate that a substantial fraction of absolute error reduction comes purely from **information availability** (replacing unobserved bike variance, roughly half of total race duration, with the exact observed split).
- However, comparing `RF_fixed` (`F3id`, 3 seeds) against same-checkpoint `B2` (which uses only `gender`, `agegroup`, and the additive observed split sum $S_{t,i}$, omitting `eventyear`, `countryiso`, `location_id`, and nonlinear split conditioning) measures the combined gain from full covariate conditioning and nonlinear learning beyond demographic split addition (all 95% CIs exclude zero):
  - At `C0`, where no split is available yet, `RF_fixed` beats `B2` by **0.91 min** in Phase I (`95%` CI `[-1.44, -0.42]`, `+2.38%` skill) and **0.91 min** in Phase II (`[-1.33, -0.48]`, `+2.11%` skill), reflecting `eventyear`, `countryiso`, `location_id`, and `ageband` modeling beyond `gender x agegroup` medians.
  - At `C1`, `RF_fixed`'s margin over `B2` widens dramatically to **5.81 min** (`+16.81%` skill, `[-6.66, -4.89]`) in Phase I and **6.14 min** (`+15.56%` skill, `[-6.95, -5.27]`) in Phase II, because `B2` omits the extra covariates and ignores how fast swimming predicts faster subsequent cycling and running.
  - At `C2`, `RF_fixed` maintains a **6.04 min** advantage (`+28.47%` skill, `[-6.94, -5.01]`) in Phase I and **7.35 min** (`+31.73%` skill, `[-7.85, -6.83]`) in Phase II despite both knowing exact swim and bike times (tuned V2 models expand this `C2` skill gain up to **32.24%** / `6.85` min in Phase I and **33.91%** / `7.86` min in Phase II).

![RQ1 Test MAE Progression Across Checkpoints](figures/fig1_rq1_mae_progression.png)

---

### 3.2 Same-Checkpoint Model Comparison Across Standardized V2 Models

#### Table 2. Complete Standardized `location_id` V2 Metrics and Top-2 Rankings (`minutes`)
*Sources: [rq1_v2_point_metrics.csv](tables/rq1_v2_point_metrics.csv) and [rq1_same_checkpoint_rankings.csv](tables/rq1_same_checkpoint_rankings.csv). All rows evaluate the identical verified cohorts (`125,912 / 127` in Phase I; `323,319 / 257` in Phase II). Bold denotes lowest MAE among all 6 learned V2 models (`LR`, `Hier`, `RF_fixed`, `RF_tuned`, `CB_point`, `q50`).*

| Phase | CP | `B0` | `B2` | `LR` | `Hier` | `RF_fixed` | `RF_tuned` | `CB_point` | `q50` | #1 vs #2 Learned (Margin, 95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **I** | `C0` | 40.03 | 38.03 | 36.77 | 36.74 | 37.12 | **36.02** | 36.23 | 36.06 | `RF_tuned` vs `q50`: `0.03` `[-0.27, 0.35]` *(indistinguishable)* |
| **I** | `C1` | 40.03 | 34.55 | 30.66 | 30.52 | 28.74 | 28.47 | 28.42 | **27.79** | `q50` vs `CB_point`: `0.63` `[0.35, 0.89]` *(`q50` leads)* |
| **I** | `C2` | 40.03 | 21.23 | 15.03 | 15.03 | 15.19 | 15.00 | 14.61 | **14.39** | `q50` vs `CB_point`: `0.23` `[-0.04, 0.54]` *(indistinguishable)* |
| **II** | `C0` | 45.31 | 42.98 | 41.82 | 41.80 | 42.07 | **41.80** | 42.11 | 42.45 | `RF_tuned` vs `Hier`: `0.01` `[-0.42, 0.50]` *(vs `LR`: `0.02` `[-0.41, 0.52]`, indistinguishable)* |
| **II** | `C1` | 45.31 | 39.48 | 34.09 | 34.07 | 33.34 | **33.08** | 33.21 | 33.39 | `RF_tuned` vs `CB_point`: `0.13` `[-0.18, 0.45]` *(indistinguishable)* |
| **II** | `C2` | 45.31 | 23.18 | 16.09 | 16.09 | 15.82 | 15.59 | **15.32** | 15.43 | `CB_point` vs `q50`: `0.12` `[-0.00, 0.24]` *(indistinguishable)* |

*Note on Phase II Rankings & `B2` Contrasts:* Because `v2_loc_ci_10k.csv` includes all pairwise contrasts in both `T` (`LR`, `RF_tuned`, `CB_point`, `q50`) and `ALL6` (all 6 learned models), every Table 2 #1 vs #2 margin now carries a paired `10,000`-rep 95% CI. At Phase II `C0`, `Hier` (`41.8046`) edges `LR` (`41.8227`) for #2 in `ALL6` behind `RF_tuned` (`41.7985`), whereas `LR` is #2 inside `T`—both statistically indistinguishable from `RF_tuned`. Across all `36` `V2 learned − B2` contrasts (`6 models × 6 cells`), **`35 / 36`** 95% CIs lie strictly below zero (with `II C0 q50 − B2 = -0.53 [-1.06, +0.02]` min being the sole borderline case spanning zero). Full RMSE, Bias, $P_{90}$, Equal-Race MAE, and seed SD appear in [rq1_v2_point_metrics.csv](tables/rq1_v2_point_metrics.csv).

**Observed MAE Winner vs. Confidence-Interval Evidence:**
1. **Small point gaps rarely imply statistically reliable superiority.** In **5 of 6** Phase $\times$ Checkpoint cells—Phase I `C0` (`0.03` min, CI `[-0.27, 0.35]`), Phase I `C2` (`0.23` min, `[-0.04, 0.54]`), Phase II `C0` (`0.01` min vs `Hier`, `[-0.42, 0.50]`), Phase II `C1` (`0.13` min, `[-0.18, 0.45]`), and Phase II `C2` (`0.12` min, `[-0.00, 0.24]`)—the nominal 95% cluster-bootstrap CIs span zero. Under race-level sampling variability, the #1 and #2 models are statistically indistinguishable.
2. **Where a learned model shows clear separation:** In Phase I `C1`, `q50` beats #2 `CB_point` by `0.63` min (`[0.35, 0.89]`). Across checkpoints, tree ensembles separate cleanly from linear models once splits arrive: at `C1`, `RF_tuned` beats `LR` by `2.19` min (Phase I, `[-4.66, -0.46]`) and `1.01` min (Phase II, `[-1.63, -0.44]`), and `q50` beats `LR` by `2.87` min in Phase I (`[-5.05, -1.44]`); at `C2`, `CB_point` beats `LR` by `0.41` min (`[-0.71, -0.12]`) in Phase I and `0.77` min (`[-1.79, -0.07]`) in Phase II, while `RF_tuned` is statistically indistinguishable from `LR` on nominal CIs at Phase I `C2` (`-0.03` min, `[-0.48, +0.39]`) and Phase II `C2` (`-0.50` min, `[-1.56, +0.25]`). At Phase II `C0`, `LR` (`41.82`) and `Hier` (`41.80`) are statistically indistinguishable from `RF_tuned` (`41.80`, `RF_tuned - LR = -0.02 [-0.52, +0.41]`).
3. **Why leadership shifts under `location_id` & cross-source distribution shift:** Optimizing L1/pinball loss (`q50`) targets conditional medians on right-skewed finish times and leads in-source Phase I at `C1` (`27.79`) and `C2` (`14.39`). In Phase II (where 2021–2023 Endurance athletes finish slower than 2004–2018 Kaggle fit medians: `B0` bias `−12.75` min, `B2` bias `−11.14` min at `C0`), `q50` amplifies negative bias (`−12.76, −8.47, −4.65` min vs `−8.85, −4.31, −1.13` min for `RF_tuned`), leaving `RF_tuned` #1 at `C0` (`41.80`) and `C1` (`33.08`). Critically, switching from verbatim `eventlocation` (`0%` II match) to standardized `location_id` (`63.8%` seen fit venues) allows CatBoost (`CB_point` `15.32`, `q50` `15.43`) to drop `0.40–0.46` min at `II C2`, moving **`CB_point` (`15.32` min) to #1 at Phase II `C2`** (ahead of `q50` `15.43` and `RF_tuned` `15.59`) and shrinking `II C1` gaps (`RF_tuned` `33.08` vs `CB_point` `33.21`).
4. **Role of `RF_fixed` vs. `RF_tuned`:** Keeping `RF_fixed` at locked legacy depth/leaf settings cleanly separates split-information effects from hyperparameter tuning, while `RF_tuned` (`3` seeds) outperforms `RF_fixed` (`3` seeds) across every cell (`−0.19` to `−1.10` min; 95% CIs exclude zero in `5 / 6` cells, spanning zero only at `II C0` `+0.27 [-0.07, +0.63]`).

![RQ1 Checkpoint Gains and Same-Checkpoint Paired Confidence Intervals](figures/fig2_rq1_checkpoint_gains_and_gaps.png)

---

### 3.3 Comparison with Literature Baseline 1: Thuany et al. (2025) Random Forest

**Table 3. `RF_Thuany` Implementation Summary and Same-Cohort Paired Comparison vs. Standardized V2 (`minutes`).** Bold denotes the lowest MAE in each row across all columns (matching Table 2's #1 standardized V2 model across all 6 learned architectures).  
*Sources: `thuany_rq2_tiers.csv` (`verified_overall`, `location_id` + `max_rank_plus_1`, PR #10 commit `26383b6`), `v2_loc_point_metrics.csv`, `v2_loc_ci_10k.csv`, and [rq1_literature_baselines_comparison.csv](tables/rq1_literature_baselines_comparison.csv). Evaluates identical verified cohorts (`125,912 / 127` Phase I; `323,319 / 257` Phase II). $\Delta\text{MAE} = \text{MAE}_{\text{V2}} - \text{MAE}_{\text{Thuany}}$ (negative favors V2); stars (`*`) mark nominal 95% CIs excluding zero (`B = 10,000` across `36` in-table `Δ` cells + `6` `Hier` pairs reported below = `42` contrasts).*

| Phase | CP | `RF_Thuany` MAE (Bias) | `B2` ($\Delta$) | `LR` ($\Delta$) | `RF_fixed` ($\Delta$) | `RF_tuned` ($\Delta$) | `CB_point` ($\Delta$) | `q50` ($\Delta$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **I** | `C0` | 40.96 (`+6.40`) | 38.03 (`−2.93*`) | 36.77 (`−4.19*`) | 37.12 (`−3.83*`) | **36.02** (`−4.93*`) | 36.23 (`−4.73*`) | 36.06 (`−4.90*`) |
| **I** | `C1` | 32.67 (`+6.58`) | 34.55 (`+1.87*`) | 30.66 (`−2.01`) | 28.74 (`−3.93*`) | 28.47 (`−4.20*`) | 28.42 (`−4.26*`) | **27.79** (`−4.89*`) |
| **I** | `C2` | 15.86 (`+2.03`) | 21.23 (`+5.37*`) | 15.03 (`−0.83*`) | 15.19 (`−0.67*`) | 15.00 (`−0.86*`) | 14.61 (`−1.24*`) | **14.39** (`−1.47*`) |
| **II** | `C0` | 45.76 (`+1.66`) | 42.98 (`−2.78*`) | 41.82 (`−3.94*`) | 42.07 (`−3.69*`) | **41.80** (`−3.96*`) | 42.11 (`−3.65*`) | 42.45 (`−3.31*`) |
| **II** | `C1` | 36.98 (`+3.96`) | 39.48 (`+2.51*`) | 34.09 (`−2.88*`) | 33.34 (`−3.64*`) | **33.08** (`−3.90*`) | 33.21 (`−3.76*`) | 33.39 (`−3.59*`) |
| **II** | `C2` | 16.12 (`−0.93`) | 23.18 (`+7.05*`) | 16.09 (`−0.04`) | 15.82 (`−0.30*`) | 15.59 (`−0.54*`) | **15.32** (`−0.81*`) | 15.43 (`−0.69*`) |

**Configuration Attribution & Paired Benchmark Findings:**
- **Same-Feature / Same-Cohort Harmonization:** Unlike the legacy `eventlocation` comparison where Phase II used different feature definitions and differed by `6,047` unverified Lahti rows, Table 3 now compares `RF_Thuany` (`location_id_rank`, `max_rank_plus_1`, `depth=None, leaf=1`, no `eventyear`, 3 seeds) against standardized `location_id` V2 models on the **exact same `125,912` / `323,319` test records** with paired `10,000`-rep cluster-bootstrap CIs ([v2_loc_ci_10k.csv](data/v2_loc_ci_10k.csv); exact `Hier` gaps are `-4.22*`, `-2.15`, `-0.83*` I and `-3.96*`, `-2.90*`, `-0.03` II).
- **What Changes Once Both Use `location_id` & Identical Cohorts:**
  1. **Every learned V2 model (`36 / 36`) has lower point MAE than `RF_Thuany`**, and **all `24 / 24` tree/quantile contrasts (`RF_fixed`, `RF_tuned`, `CB_point`, `q50`) strictly exclude zero** on paired 95% CIs (`−3.31` to `−4.93` min at `C0`; `−3.59` to `−4.89` min at `C1`; `−0.67` to `−1.47` min at Phase I `C2`; and `−0.30` to `−0.81` min at Phase II `C2`). At Phase II `C2`, V2 linear models (`LR`, `Hier`, both `16.09` min) and `RF_Thuany` (`16.12` min) are **statistically indistinguishable** on `10,000`-rep CIs (`−0.04 [−0.73, +0.93]` and `−0.03 [−0.72, +0.94]` min), and `LR`/`Hier` are likewise statistically indistinguishable from `RF_Thuany` at Phase I `C1` (`−2.01 [−3.79, +0.43]` and `−2.15 [−3.81, +0.08]` min), while beating `RF_Thuany` by `−2.88*` to `−4.22*` min across the remaining `C0`/`C1`/`I C2` cells.
  2. **Diagnostic Attribution (`thuany_c0_diagnostics.csv`, `thuany_c1_unseen_diagnostics.csv`):** Unconstrained depth (`depth=None, leaf=1`) plus `max_rank_plus_1` encoding on unseen venues (`+13.12` to `+26.68` min unseen bias at `C0`–`C1` in `thuany_rq2_tiers.csv`) drives much of `RF_Thuany`'s `C0`–`C1` deficit: imposing V2 `RF_fixed` regularization (`depth=12, leaf=50`) at `C0` immediately lowers seed-42 `RF_Thuany` (`location_id`) MAE from `40.93` to `36.81` min (Phase I) and `45.84` to `42.11` min (Phase II). Meanwhile, `unseen = zero` collides with rank-1 venues in Phase II (`C1` surging to `40.00` vs `36.91` min under `location_id`). At `C2`, knowing exact `SwimTime + BikeTime` compresses all model differences, leaving V2 `0.67–1.47` min ahead in Phase I and `0.30–0.81` min ahead among tree/quantile models in Phase II (`RF_Thuany` beats `B2` by `1.87` / `2.51` min at `C1` and `5.37` / `7.05` min at `C2`, all CIs strictly above zero).

---

### 3.4 Integration of Literature Baseline 2: Nikolaidis et al. (2023)

#### Table 4. Reconciled Nikolaidis et al. (2023) Comparison on Standardized Verified Cohorts (`minutes`)
*Sources: [rq1_nikolaidis_reconciled.csv](tables/rq1_nikolaidis_reconciled.csv) (`v2_loc_point_metrics.csv` + `v2_loc_ci_10k.csv`). Evaluates identical verified cohorts (`125,912 / 127` in Phase I; `323,319 / 257` in Phase II). $\Delta\text{MAE} = \text{MAE}_{\text{V2}} - \text{MAE}_{\text{Nikolaidis}}$.*

| Phase | Checkpoint | Rows / Races | Nikolaidis Inputs | V2 `LR` Inputs (`location_id`) | Nikolaidis MAE | `LR` V2 MAE | `LR − Niko` $\Delta\text{MAE}$ [95% CI] | Best V2 Model (MAE, $\Delta$ vs Niko) |
|---|---|---:|---|---|---:|---:|---:|---|
| **I** | `C1` (`post-swim`) | 125,912 / 127 | `SwimTime` only | 5 base + `SwimTime` | 31.15 | 30.66 | **−0.49** `[−2.39, +2.06]` *(incl. 0)* | `q50` (`27.79`, `−3.36`) |
| **I** | `C2` (`post-bike`) | 125,912 / 127 | `BikeTime` only | 5 base + `SwimTime` + `BikeTime` | 19.60 | 15.03 | **−4.57** `[−5.46, −3.75]` *(excl. 0)* | `q50` (`14.39`, `−5.21`) |
| **II** | `C1` (`post-swim`) | 323,319 / 257 | `SwimTime` only | 5 base + `SwimTime` | 36.20 | 34.09 | **−2.10** `[−2.87, −1.35]` *(excl. 0)* | `RF_tuned` (`33.08`, `−3.12`) |
| **II** | `C2` (`post-bike`) | 323,319 / 257 | `BikeTime` only | 5 base + `SwimTime` + `BikeTime` | 20.17 | 16.09 | **−4.09** `[−4.78, −3.45]` *(excl. 0)* | `CB_point` (`15.32`, `−4.86`) |

**Scope Conditions, Configuration Provenance, and Interpretation:**
1. **Univariate OLS Refit on Verified Fit Splits:** We preserved the univariate OLS form (`FinishTime = intercept + slope * split_seconds`) using `SwimTime` alone at `C1` and `BikeTime` alone at `C2`, refit strictly on verified V2 fit splits (`v2_loc_config.json`: Phase I `SwimTime` intercept `12,207.62` s, slope `3.8496`; Phase I `BikeTime` `839.26` s, slope `1.9027`; Phase II `SwimTime` `12,051.11` s, slope `3.9097`; Phase II `BikeTime` `846.17` s, slope `1.9033`). Because no split exists pre-race, Nikolaidis is inapplicable at `C0`.
2. **Checkpoint Difference Within the Same Method:** Within standardized `LR` V2, adding `SwimTime` (`C0 -> C1`) lowers MAE by `6.11` min (95% CI `[-7.78, -3.85]`) in Phase I and `7.73` min (`[-8.72, -6.64]`) in Phase II, and adding `BikeTime` (`C1 -> C2`) lowers `LR` MAE by a further `15.63` min (`[-18.87, -12.59]`) in Phase I and `18.01` min (`[-19.13, -17.01]`) in Phase II. Moving Nikolaidis from `C1` (`31.15` / `36.20` min) to `C2` (`19.60` / `20.17` min) yields `11.55` and `16.02` min lower MAE, **but reflects substituting `BikeTime` for `SwimTime`**, not additive split conditioning.
3. **Same-Checkpoint Gain Over Nikolaidis (Holding the Linear Family Constant):** Comparing `LR` V2 directly against Nikolaidis isolates V2's additional predictors within the OLS linear family:
   - At `C1`, adding the 5 pre-race covariates (`gender`, `ageband`, `eventyear`, `countryiso`, `location_id`) yields a small, statistically inconclusive point improvement in Phase I (`−0.49` min, 95% CI `[−2.39, +2.06]`) and a clear `2.10` min improvement in Phase II (`[−2.87, −1.35]`).
   - At `C2`, adding the 5 pre-race covariates *and* `SwimTime` cuts MAE sharply by `4.57` min (`[−5.46, −3.75]`) in Phase I and `4.09` min (`[−4.78, −3.45]`) in Phase II.
   - Moving from linear `LR` to nonlinear V2 tree/quantile ensembles (`q50` at Phase I `C1`–`C2`, `RF_tuned` at Phase II `C1`, `CB_point` at Phase II `C2`) widens the advantage over Nikolaidis to `3.36` / `3.12` min at `C1` and `5.21` / `4.86` min at `C2` (all 95% CIs for all 6 learned V2 models vs Nikolaidis appear in `v2_loc_ci_10k.csv`).

---

### 3.5 Checkpoint gains with and without a verified location identifier

The fixed RF in Table 1 remains the primary comparison with RF settings held constant. This supplementary analysis asks whether the larger post-bike gain also appears in CatBoost when the team includes or omits a verified city or region identifier. F2 uses the pre-race covariates and available splits. F3 adds `location_id` to those inputs. The original V2 runs used the recorded event name.

**Table 5. CatBoost MAE and paired checkpoint gains (minutes).** Positive gains indicate lower error at the later checkpoint. The final column directly compares the two gains for the same entries.

<!-- BEGIN generated RQ1 Table 5 -->
| Phase | Features | Entries | C0 MAE | C1 MAE | C2 MAE | Swim gain [95% CI] | Bike gain [95% CI] | Bike gain minus swim gain [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| I | F2 | 125,912 | 36.11 | 28.57 | 14.93 | 7.53 [6.66, 8.30] | 13.64 [11.52, 15.26] | 6.11 [3.57, 8.36] |
| I | F3 | 125,912 | 36.23 | 28.42 | 14.61 | 7.81 [6.95, 8.57] | 13.80 [11.60, 15.48] | 5.99 [3.43, 8.27] |
| II | F2 | 323,319 | 41.23 | 32.94 | 15.69 | 8.29 [7.47, 9.02] | 17.26 [16.29, 18.40] | 8.97 [7.41, 10.79] |
| II | F3 | 323,319 | 42.11 | 33.21 | 15.32 | 8.90 [7.90, 9.81] | 17.90 [16.97, 19.00] | 9.00 [7.33, 10.94] |
<!-- END generated RQ1 Table 5 -->

For each entry and checkpoint, we averaged the absolute finish-time errors from seeds 42, 2026 and 31415, then averaged across entries in minutes. This matches the scoring rule for Table 1 and PR #12. Percentile 95% CIs use 10,000 paired bootstrap samples of race editions within year, with the same draws for both gains and their difference. F2 and F3 share settings within each checkpoint. Learning rate and tree count were 0.03 and 457 at C0, 0.08 and 235 at C1, and 0.03 and 764 at C2. The gains therefore describe the checkpoint-specific CatBoost procedure.

Phase I includes all 125,912 test entries, including the 17 editions at new locations. The minimum of 20 editions and 200 entries applies to separate tier estimates. Phase II includes 323,319 entries after exclusion of 6,047 entries at Lahti with unverified location. Each entry has equal weight. The same 92,966 entries at 85 new-location editions account for 28.8% of Phase II at each checkpoint. Adding location in this group increased MAE by 1.36 minutes at C0 and 1.38 at C1 (both CIs above zero). At C2 the difference was −0.27 minutes and the CI included zero. These are F3 minus F2 comparisons **within** checkpoints.

Across both periods and both feature sets, the post-bike update reduced MAE more than the post-swim update. RQ2 reports separate results for previously seen and new locations. The additional reduction ranged from 5.99 to 9.00 minutes, and all four paired intervals for this difference lay above zero.

**Reproduction.** The script verifies the entry ID, race edition, year and observed finish time against the locked cohort for each of the 36 prediction files. Using the original seed-scoring rule, it checks both feature sets against every scored tier in the handoff's `mae.csv` to a tolerance of 1e-9 minutes. Under that rule, Phase II C0 F3 MAE is 42.246942 minutes for previously seen locations and 42.110701 minutes over all included entries. The main report script renders Table 5 from the committed CSV by default. To rebuild the CSV and its intervals from predictions, provide the local PR #12 handoff from commit `47f1688`. From the repository root, run:

```sh
python IRONMAN_70_3_GiaHoi/tools/run_rq1_report.py --location-handoff /path/to/01_CatBoost_diem_ma_dia_diem
```

[Full-precision results](tables/rq1_location_gains.csv) · [Paired analysis script](../../tools/rq1_location_gains.py) · [Location handoff and tier results](https://github.com/kaity121/ironman-70-3-finish-time/tree/47f1688190367107ae1c79d2da581773110e8a0b/Ban_giao_Thao_RQ2_CatBoost_diem/01_CatBoost_diem_ma_dia_diem)

### 3.6 Standardized Verified-Cohort `RF_fixed` (3-Seed `F3id` & 1-Seed `F2`/`F3name` Ablation) and `B2_verified` Multinomial Supplement

To isolate location-encoding effects under controlled runtime and identical sample membership (`125,912` entries / `127` races in Phase I; `323,319` verified entries / `257` races in Phase II after excluding `6,047` unverified Lahti entries), `RF_fixed` (`F3id` evaluated over **3 locked seeds `42, 2026, 31415`** matching Tables 1–3; `F2` and `F3name` preserved as **1-seed `seed=42` ablations**) and `B2_verified` were generated on Kaggle CPU (`Python 3.13.18`, `scikit-learn 1.6.1`, `catboost 1.2.10`, `pandas 2.3.3`; full `112`-file inventory in [v2_loc_112_manifest.csv](data/v2_loc_112_manifest.csv)) and scored with [`score_v2_location_full.py`](../../tools/score_v2_location_full.py) under unified **`B = 10,000`** race-cluster multinomial bootstrap draws (`seed=42`, `rng.multinomial + np.quantile` stratified within year). Unlike earlier branch revisions, **every table (`Tables 1–9`) and every prose contrast evaluates the exact same verified `location_id` cohorts (`125,912` / `323,319`), the exact same 3-seed `RF_fixed (F3id)` model, and strictly `B = 10,000` bootstrap replicates**. Prior 4-file re-run parity (`seed=42` `F3id` local `sklearn 1.9.1` vs Kaggle `1.6.1` across `I C0–C2` and `II C0`) confirmed numerical equivalence within IEEE-754 rounding (`max |pred diff| = 1.455e-11` s; `parity_local_vs_kaggle_4files.csv`), and a historical `1`-seed sensitivity audit (`ci_diff_multinomial_vs_analyze.csv`, comparing older integer-index vs multinomial `B=2,000` bounds prior to the unified `B = 10,000` rerun) confirmed `0` sign/exclusion flips (`max diff <= 0.0672` min).

**Table 6. Verified-cohort checkpoint MAE and progression gains (`B2_verified`, 3-seed `RF_fixed (F3id)`, and 1-seed `F2`/`F3name` ablations, minutes).** Every swim gain, bike gain, and `bike_minus_swim` difference has a `10,000`-rep paired 95% CI strictly above zero.

<!-- BEGIN generated RQ1 Table 6 -->
| Phase | Model / Variant | Entries (Races) | C0 MAE | C1 MAE | C2 MAE | Swim gain [95% CI] | Bike gain [95% CI] | Bike minus swim [95% CI] | Evidence Tier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| I | B2_verified | 125,912 (127) | 38.029 | 34.548 | 21.231 | 3.481 [3.127, 3.827] | 13.317 [12.257, 14.189] | 9.835 [8.696, 10.845] | Primary |
| I | RF_fixed (F2) | 125,912 (127) | 37.069 | 29.014 | 15.318 | 8.055 [6.960, 9.047] | 13.696 [11.629, 15.369] | 5.641 [3.049, 8.145] | Ablation (1-seed) |
| I | RF_fixed (F3id) | 125,912 (127) | 37.124 | 28.741 | 15.187 | 8.383 [7.165, 9.471] | 13.554 [11.438, 15.268] | 5.171 [2.509, 7.787] | Primary (3-seed) |
| I | RF_fixed (F3name) | 125,912 (127) | 37.064 | 28.640 | 15.190 | 8.423 [7.308, 9.467] | 13.450 [11.302, 15.142] | 5.027 [2.516, 7.475] | Ablation (1-seed) |
| II | B2_verified | 323,319 (257) | 42.981 | 39.482 | 23.175 | 3.498 [3.236, 3.753] | 16.307 [15.699, 17.006] | 12.808 [12.083, 13.636] | Primary |
| II | RF_fixed (F2) | 323,319 (257) | 41.837 | 33.239 | 15.905 | 8.598 [7.753, 9.372] | 17.334 [16.372, 18.477] | 8.736 [7.156, 10.585] | Ablation (1-seed; 0% II fit match) |
| II | RF_fixed (F3id) | 323,319 (257) | 42.072 | 33.340 | 15.823 | 8.732 [7.818, 9.573] | 17.518 [16.522, 18.678] | 8.786 [7.116, 10.724] | Primary (3-seed) |
| II | RF_fixed (F3name) | 323,319 (257) | 41.958 | 33.631 | 15.919 | 8.327 [7.370, 9.201] | 17.712 [16.665, 18.939] | 9.386 [7.596, 11.432] | Ablation (1-seed; 0% II fit match) |
<!-- END generated RQ1 Table 6 -->

**Table 7. Paired `RF_fixed` minus `B2_verified` MAE differences on the verified cohort (`18 / 18` pairs negative, minutes).** Skill % equals $-100 \times (\text{MAE}_{\text{RF}} - \text{MAE}_{\text{B2}}) / \text{MAE}_{\text{B2}}$ and spans **`2.11%–31.73%`** across all 18 rows in [`rf_vs_b2_verified_multinomial.csv`](tables/rf_vs_b2_verified_multinomial.csv) (`II C0 RF_F3id` to `II C2 RF_F3id`).

<!-- BEGIN generated RQ1 Table 7 -->
| Phase | Checkpoint | Entries | RF F2 − B2 [95% CI] (Skill %) | RF F3id − B2 [95% CI] (Skill %) | RF F3name − B2 [95% CI] (Skill %) | Evidence Tier |
|---|---|---:|---:|---:|---:|---|
| I | C0 | 125,912 | -0.960 [-1.568, -0.403] (2.53%) | -0.906 [-1.438, -0.425] (2.38%) | -0.966 [-1.503, -0.457] (2.54%) | F3id: Primary (3-seed); F2/F3name: Ablation (1-seed) |
| I | C1 | 125,912 | -5.534 [-6.367, -4.658] (16.02%) | -5.808 [-6.660, -4.894] (16.81%) | -5.908 [-6.727, -5.039] (17.10%) | F3id: Primary (3-seed); F2/F3name: Ablation (1-seed) |
| I | C2 | 125,912 | -5.913 [-6.809, -4.916] (27.85%) | -6.045 [-6.944, -5.013] (28.47%) | -6.041 [-6.934, -5.018] (28.45%) | F3id: Primary (3-seed); F2/F3name: Ablation (1-seed) |
| II | C0 | 323,319 | -1.143 [-1.491, -0.803] (2.66%) | -0.908 [-1.333, -0.477] (2.11%) | -1.023 [-1.419, -0.625] (2.38%) | F3id: Primary (3-seed); F2/F3name: Ablation (1-seed; 0% II F3name match) |
| II | C1 | 323,319 | -6.243 [-6.985, -5.425] (15.81%) | -6.142 [-6.954, -5.268] (15.56%) | -5.851 [-6.682, -4.947] (14.82%) | F3id: Primary (3-seed); F2/F3name: Ablation (1-seed; 0% II F3name match) |
| II | C2 | 323,319 | -7.270 [-7.790, -6.723] (31.37%) | -7.353 [-7.853, -6.832] (31.73%) | -7.257 [-7.747, -6.747] (31.31%) | F3id: Primary (3-seed); F2/F3name: Ablation (1-seed; 0% II F3name match) |
<!-- END generated RQ1 Table 7 -->

**Table 8. Paired `RF_fixed` location-feature contrasts on the verified cohort (minutes, `B = 10,000`).** Asterisks (`*`) mark nominal 95% CIs excluding zero (unadjusted across **`167`** evaluated nominal 95% intervals in Tables 1–9: `18+7+42+4+12+24+18+18+24 = 167`, comprising `125` printed `[lo, hi]` bounds + `42` `*`-tested Table 3 contrasts, with `84` in Tables 6–9). In Phase II, `F3name` verbatim `eventlocation` strings match **`0%` (`0 / 323,319`)** of fit strings, so all one-hot test indicators are zero while fitted trees partition capacity over `177` training-era names. Because `F3id` and `F3name` share the exact same `323,319` verified test rows, `F3id − F3name` here is the sole direct same-cohort `eventlocation` vs `location_id` ablation for Phase II.

<!-- BEGIN generated RQ1 Table 8 -->
| Phase | Checkpoint | Entries | F3id − F2 [95% CI] | F3id − F3name [95% CI] | F3name − F2 [95% CI] | Evidence / Caveat |
|---|---|---:|---:|---:|---:|---|
| I | C0 | 125,912 | +0.055 [-0.197, +0.318] | +0.060 [-0.146, +0.362] | -0.005 [-0.397, +0.340] | Primary (3-seed vs 1-seed, null) |
| I | C1 | 125,912 | -0.274 [-0.623, +0.049] | +0.100 [-0.028, +0.253] | -0.374 [-0.765, -0.018] * | Primary (`F3id − F2` 3v1 null); Exploratory on `F3name - F2` |
| I | C2 | 125,912 | -0.132 [-0.316, +0.026] | -0.004 [-0.040, +0.029] | -0.128 [-0.306, +0.024] | Primary (3-seed vs 1-seed, null) |
| II | C0 | 323,319 | +0.235 [+0.070, +0.422] * | +0.115 [-0.035, +0.286] | +0.120 [+0.036, +0.209] * | Exploratory (`F3id − F2` unadjusted; 0% II F3name match) |
| II | C1 | 323,319 | +0.101 [-0.249, +0.420] | -0.291 [-0.682, +0.028] | +0.392 [+0.196, +0.607] * | Primary (`F3id − F2` 3v1 null); Exploratory on `F3name - F2` |
| II | C2 | 323,319 | -0.083 [-0.179, +0.012] | -0.096 [-0.184, -0.022] * | +0.013 [-0.090, +0.113] | Primary (`F3id − F2` 3v1 null); Exploratory on `F3id - F3name` |
<!-- END generated RQ1 Table 8 -->

**Table 9. Cross-family benchmark: 3-seed `RF_fixed (F3id)` (`Primary`) and 1-seed `RF_fixed (F2)` (`Exploratory`) vs. 3-seed `Thuany_loc` and CatBoost (`125,912` / `323,319`, `B = 10,000`).** `RF_F3id` pairs are now `Primary (3-seed vs 3-seed)`, whereas `RF_F2` pairs remain `Exploratory (1-seed F2 vs 3-seed)`.

<!-- BEGIN generated RQ1 Table 9 -->
| Phase | Checkpoint | RF_F3id − Thuany_loc [95% CI] | RF_F2 − Thuany_loc [95% CI] | RF_F3id − CB_F3id [95% CI] | RF_F2 − CB_F2 [95% CI] | Evidence Tier |
|---|---|---:|---:|---:|---:|---|
| I | C0 | -3.833 [-5.560, -2.185] * | -3.888 [-5.592, -2.270] * | +0.895 [+0.284, +1.611] * | +0.960 [+0.489, +1.548] * | F3id: Primary (3v3); F2: Exploratory (1v3) |
| I | C1 | -3.934 [-4.993, -2.884] * | -3.661 [-4.736, -2.598] * | +0.325 [-0.303, +1.030] | +0.440 [+0.121, +0.786] * | F3id: Primary (3v3); F2: Exploratory (1v3) |
| I | C2 | -0.673 [-1.213, -0.204] * | -0.541 [-1.174, +0.028] | +0.572 [+0.192, +0.949] * | +0.383 [+0.157, +0.637] * | F3id: Primary (3v3); F2: Exploratory (1v3) |
| II | C0 | -3.689 [-4.755, -2.700] * | -3.924 [-5.011, -2.892] * | -0.038 [-0.454, +0.354] | +0.607 [+0.370, +0.882] * | F3id: Primary (3v3); F2: Exploratory (1v3) |
| II | C1 | -3.636 [-4.375, -2.926] * | -3.737 [-4.518, -2.972] * | +0.127 [-0.206, +0.461] | +0.295 [+0.184, +0.408] * | F3id: Primary (3v3); F2: Exploratory (1v3) |
| II | C2 | -0.301 [-0.500, -0.105] * | -0.218 [-0.433, -0.008] * | +0.507 [+0.237, +0.774] * | +0.217 [+0.089, +0.350] * | F3id: Primary (3v3); F2: Exploratory (1v3) |
<!-- END generated RQ1 Table 9 -->

**Interpretation & Methodological Safeguards (Tables 6–9):**
- **Primary Core Findings (`Chính`):** Adding splits monotonically reduces MAE in every verified `B2_verified` and `RF_fixed` row (`Table 6`), bike gains exceed swim gains by `5.027–12.808` min (`8 / 8` 95% CIs above zero), and `RF_fixed` improves over `B2_verified` in all `18 / 18` `(Phase, Checkpoint, Variant)` cells (`-0.906` to `-7.353` min; `2.11%–31.73%` skill, `Table 7`). In `Table 9`, **3-seed `RF_F3id` vs 3-seed `Thuany_loc`** is now a primary `3-seed vs 3-seed` comparison (`-0.301` to `-3.934` min, `6 / 6` 95% CIs strictly below zero), while 3-seed `CB_F3id` beats 3-seed `RF_F3id` at `I C0` (`+0.895*`), `I C2` (`+0.572*`), and `II C2` (`+0.507*`) and is statistically indistinguishable at `I C1`, `II C0`, and `II C1`.
- **Exploratory Feature Contrasts (`Khám phá`):** In `Table 8`, `F3id (3-seed) − F2 (1-seed)` spans zero in `5 / 6` checkpoints (`I C0`: `+0.055 [-0.197, +0.318]`, `I C1`: `-0.274 [-0.623, +0.049]`, `I C2`: `-0.132 [-0.316, +0.026]`, `II C1`: `+0.101 [-0.249, +0.420]`, `II C2`: `-0.083 [-0.179, +0.012]`). The single nominal non-zero `F3id − F2` contrast—**Phase II `C0` (`+0.235 [+0.070, +0.422]*` min; `42.072` vs `41.837` min)—remains exploratory** (status unchanged under 3-seed `F3id`): it is unadjusted across `167` nominal CIs, compares `3-seed F3id` vs `1-seed F2` (seed-to-seed MAE SD of `F3id` across all `6` cells is `0.001352–0.004455` min), and reflects pre-race generalization shift when new `location_id` venues appear out-of-source. Across the `6` same-cohort `F3id − F3name` contrasts (`I C0`: `+0.060 [-0.146, +0.362]`, `I C1`: `+0.100 [-0.028, +0.253]`, `I C2`: `-0.004 [-0.040, +0.029]`, `II C0`: `+0.115 [-0.035, +0.286]`, `II C1`: `-0.291 [-0.682, +0.028]`, `II C2`: **`-0.096 [-0.184, -0.022]*`**), only Phase II `C2` excludes zero nominally (`323,319` identical rows, `0%` `F3name` fit overlap) and is likewise treated as exploratory, while `RF_F2` rows in `Table 9` remain `1-seed vs 3-seed` exploratory.
- **Cohort Repeat-Athlete Boundary:** `sample_master` omits any persistent `athleteid`, preventing identification or separation of repeat athletes across years; cluster bootstrap accounts only for race-edition dependence within year (`127` and `257` clusters).

[RF verified gains CSV](tables/rf_location_gains_multinomial.csv) · [B2 verified gains CSV](tables/b2_verified_gains_multinomial.csv) · [RF vs B2 verified CSV](tables/rf_vs_b2_verified_multinomial.csv) · [RF variant contrasts CSV](tables/rf_variant_contrasts_verified_multinomial.csv) · [RF vs Thuany/CatBoost CSV](tables/rf_vs_thuany_cb_verified_multinomial.csv) · [4-file environment parity CSV](data/parity_local_vs_kaggle_4files.csv) · [Bootstrap CI comparison CSV](data/ci_diff_multinomial_vs_analyze.csv)

---

### 3.7 Cross-Cohort Reference: Historical Verbatim `eventlocation` (Locked V24–V40) vs. Standardized `location_id`

*Source: [rq1_eventlocation_vs_location_id_ablation.csv](tables/rq1_eventlocation_vs_location_id_ablation.csv) (`48` rows comparing `reference/results/evaluation/out/tables_rq1_final.csv` against `v2_loc_point_metrics.csv`). **Cohort comparability boundary:** Phase I (`same_test_cohort = True`) evaluates the **exact same `125,912` (`127`-race)** verified test cohort (`495,489` vs `494,618` fit rows). **Phase II (`same_test_cohort = False`) is NOT directly comparable:** locked `eventlocation` (`329,366` entries / `258` races, `0%` fit string match) includes `6,047` unverified Lahti rows that are excluded from standardized `location_id` (`323,319` verified entries / `257` races, `63.8%` seen fit match). Because the raw locked `V24–V40` `.parquet` files are excluded from Git, non-`RF_fixed` locked runs cannot be re-scored on the `323,319` subset (`delta_locid_minus_eventloc = NaN` for Phase II in CSV); use **Table 8 (`RF_fixed` `F3id − F3name` on exact `323,319` rows)** as the strictly same-cohort `eventlocation` vs. `location_id` ablation.*

| Phase | CP | Metric Source (Cohort) | `B2` | `LR` | `Hier` | `RF_fixed` | `RF_tuned` | `CB_point` | `q50` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **I** | `C1` | Locked `eventlocation` (`125,912`) | 34.55 | 30.77 | 30.62 | 28.66 | 28.42 | 28.41 | 27.96 |
| **I** | `C1` | Standardized `location_id` (`125,912`, same cohort) | 34.55 | 30.66 (`−0.11`) | 30.52 (`−0.10`) | 28.74 (`+0.08`) | 28.47 (`+0.05`) | 28.42 (`+0.00`) | 27.79 (`−0.18`) |
| **I** | `C2` | Locked `eventlocation` (`125,912`) | 21.23 | 14.89 | 14.88 | 15.19 | 15.00 | 14.33 | 14.15 |
| **I** | `C2` | Standardized `location_id` (`125,912`, same cohort) | 21.23 | 15.03 (`+0.14`) | 15.03 (`+0.14`) | 15.19 (`−0.00`) | 15.00 (`−0.00`) | 14.61 (`+0.28`) | 14.39 (`+0.24`) |
| **II** | `C0` | Locked `eventlocation` (`329,366`, cross-cohort*) | 43.06 | 41.70 | 41.68 | 42.06 | 41.67 | 42.13 | 42.58 |
| **II** | `C0` | Standardized `location_id` (`323,319`, cross-cohort*) | 42.98 | 41.82 | 41.80 | 42.07 | 41.80 | 42.11 | 42.45 |
| **II** | `C1` | Locked `eventlocation` (`329,366`, cross-cohort*) | 39.55 | 34.43 | 34.40 | 33.65 | 33.40 | 33.82 | 33.96 |
| **II** | `C1` | Standardized `location_id` (`323,319`, cross-cohort*) | 39.48 | 34.09 | 34.07 | 33.34 | 33.08 | 33.21 | 33.39 |
| **II** | `C2` | Locked `eventlocation` (`329,366`, cross-cohort*) | 23.15 | 16.55 | 16.54 | 15.81 | 15.69 | 15.72 | 15.89 |
| **II** | `C2` | Standardized `location_id` (`323,319`, cross-cohort*) | 23.18 | 16.09 | 16.09 | 15.82 | 15.59 | 15.32 | 15.43 |

*Takeaway:* In Phase I (exact same `125,912` test cohort), switching from raw `eventlocation` strings to canonical `location_id` shifts MAE by at most `0.28` min and leaves every ranking and qualitative conclusion unchanged. In Phase II, the frozen `329,366`-row numbers above are reported strictly as cross-cohort historical reference (`6,047` unverified Lahti entries removed in the verified `323,319` cohort; `delta_locid_minus_eventloc = NaN`); on the strictly same-cohort `RF_fixed` ablation in **Table 8 (`323,319` identical rows)**, `location_id` (`F3id`) matches or improves post-split `F3name` (`C0: +0.115 [−0.035, +0.286]`, `C1: −0.291 [−0.682, +0.028]`, `C2: −0.096 [−0.184, −0.022]*` min). Full audit values appear in [rq1_eventlocation_vs_location_id_ablation.csv](tables/rq1_eventlocation_vs_location_id_ablation.csv).

---

## 4. Synthesis, Robustness, and Verification Boundaries

### 4.1 Cross-Phase Stability vs. Checkpoint/Phase-Specific Findings

- **Holds Consistently Across Both Phase I and Phase II (Standardized `location_id` Cohorts):**
  1. Every V2 model, `B2`, and `RF_Thuany` reduces MAE monotonically from `C0 -> C1 -> C2` (all 95% CIs exclude zero).
  2. `BikeTime` (`C1 -> C2`) yields far larger error reductions (`13.32–18.01` min across V2/`B2`; `16.82–20.85` min for `RF_Thuany`) than `SwimTime` (`C0 -> C1`, `3.48–9.06` min).
  3. All 6 V2 learned models beat `B2` at every checkpoint on point MAE, with **`35 / 36`** paired 95% CIs strictly below zero (`II C0 q50 - B2 = -0.53 [-1.06, +0.02]` min spanning zero), expanding `C2` skill to `28.47%–33.91%`.
  4. When features are fixed (`F3id`), gaps among the top V2 models at each checkpoint (`0.01–0.63` min) are an order of magnitude smaller than checkpoint information gains (`8.38–18.01` min).
  5. Relative to the 3-seed `location_id` `RF_Thuany` baseline evaluated on identical `125,912` / `323,319` cohorts (`Table 3`), **every learned V2 model (`36 / 36`)** achieves lower point MAE, with all **`24 / 24`** tree/quantile pairs (`RF_fixed`, `RF_tuned`, `CB_point`, `q50`) strictly excluding zero on `10,000`-rep paired 95% CIs (`-0.30` to `-4.93` min; `LR` and `Hier` are statistically indistinguishable from `RF_Thuany` at `II C2` and `I C1` while beating it elsewhere). V2 `LR` beats `Nikolaidis` at three of four cells (statistically indistinguishable at Phase I `C1`).
  6. In `Table 5`, the post-bike CatBoost update reduces MAE more than the post-swim update in both phases, with and without `location_id` (`4 / 4` paired CIs above zero).
  7. In `Tables 6–7` (`125,912` / `323,319`), `B2_verified`, 3-seed `RF_fixed (F3id)`, and 1-seed `F2`/`F3name` retain positive swim gains, larger bike gains (`bike_minus_swim` `5.027–12.808` min), and `18/18` improvements over `B2_verified` (`-0.906` to `-7.353` min).
- **Phase- or Checkpoint-Specific Findings:**
  1. Top-model leadership shifts from `q50` (`27.79` at `I C1`, `14.39` at `I C2`) to `RF_tuned` (`41.80` at `II C0`, `33.08` at `II C1`) and `CB_point` (`15.32` at `II C2`) as Phase II cross-source slowdown amplifies `q50`'s negative median bias (`-12.76, -8.47, -4.65` min) while `location_id` unlocks stronger CatBoost gains at `II C2` (`15.32` min, matching PR #12 Table 5 `F3` and beating `F2` `15.69` and `RF_fixed F3name` `15.92`).
  2. Linear models (`LR`, `Hier`) are statistically indistinguishable from `RF_tuned` at Phase II `C0` (`41.80–41.82` vs `41.80` min), yet trail the leading tree/quantile models at `C1` (`1.01–2.87` min) and lag `CB_point` at `C2` (`0.41–0.77` min, 95% CIs excluding zero).
  3. Across `Table 8`, `F3id − F2` includes zero in `5 / 6` checkpoints; only Phase II `C0` (`+0.235 [+0.070, +0.422]*` min) excludes zero nominally under unadjusted testing (`167` evaluated CIs across Tables 1–9) and **remains exploratory** (status unchanged under 3-seed `F3id` vs 1-seed `F2`), while in `F3id − F3name` (`5 / 6` null) Phase II `F3name` carries `0%` fit-name overlap (`F3id − F3name = -0.096 [-0.184, -0.022]*` min at `II C2` on identical `323,319` rows, likewise exploratory). In `Table 9`, 3-seed `RF_F3id` decisively beats 3-seed `Thuany_loc` across all 6 cells (`-0.301` to `-3.934` min, `Primary 3v3`) while trailing `CB_F3id` at `I C0`, `I C2`, and `II C2` (`+0.507` to `+0.895` min).

### 4.2 QC-144 Sensitivity & Audit Boundaries

- **QC-144 Sensitivity ([rq1_qc144_sensitivity.csv](tables/rq1_qc144_sensitivity.csv), [v2_loc_qc144_pairs.csv](data/v2_loc_qc144_pairs.csv)):** Excluding the `144` flagged Phase II records where $\text{FinishTime} < \text{SwimTime} + \text{BikeTime} + \text{RunTime}$ from the `323,319` verified cohort shifts standardized RQ1 MAE by at most `0.0260` min (`II C2 LR`: `16.0867 -> 16.0607`), with **0 sign changes**, **0 pair order changes** (verified across all `48` Phase II `T`/`P`/`B2` pairs in `v2_loc_qc144_pairs.csv`), and **0 `T_rank_changes` / `P_rank_changes`**.
- **Verification & Reproducibility Boundaries:**
  - *Unified Standardized Suite:* All `100` main `location_id` Parquet files (`B0:6`, `B2:6`, `Nikolaidis:4`, `LR:6`, `Hier:6`, `RF_fixed:18`, `RF_tuned:18`, `CB_point:18`, `q50:18`; `125,912` / `323,319`) and `12` `F2`/`F3name` `RF_fixed` ablation files (`6 + 6`, `seed=42`) were generated using [`tools/run_v2_location_kaggle.py`](../../tools/run_v2_location_kaggle.py) under a unified Kaggle CPU environment (`Python 3.13.18` logged directly by `platform.python_version()` across all `nb1–nb4` and `task4b` Kaggle JSON configs vs `3.12.10` in PR #10 `thuany_config.json` and `3.13.7` on local Windows `requirements.txt`, `scikit-learn 1.6.1`, `pandas 2.3.3`, `numpy 2.1.3`, `pyarrow 23.0.1`, `catboost 1.2.10`), verified for bit-exact `resultid`/`raceid`/`eventyear`/truth hashes against the locked cohort, and verified to `diff = 0.000000` min against PR #12 Table 5 `CB_point` (`F3`).
  - *Snapshot Provenance & Git Boundaries:* Raw per-record `.parquet` prediction files are excluded from Git by `.gitignore`; full point metrics, `B = 10,000` paired CIs (`seed=42`, `rng.multinomial`, `270` rows), QC-144 shifts (`v2_loc_qc144.csv`, `v2_loc_qc144_pairs.csv`), `112`-file SHA-256 manifest (`v2_loc_112_manifest.csv`), config/hyperparameters (`v2_loc_config.json`), scorer ([`score_v2_location_full.py`](../../tools/score_v2_location_full.py)), Thuany (`thuany_*`), Nikolaidis (`nikolaidis_*`), and PR #12 Table 5 CSVs are committed under `reports/RQ1/` and `tools/` and verified automatically by `tools/run_rq1_report.py`. Locked `eventlocation` V24–V40 files under `reference/results/evaluation/out/` remain untouched as cross-cohort historical reference (`rq1_eventlocation_vs_location_id_ablation.csv`, Phase II `same_test_cohort = False`).
  - *Absent `athleteid`:* `sample_master` omits any persistent athlete ID across years; cluster resampling accounts for within-edition correlation (`127` and `257` race clusters).

---

## 5. Conclusions & Presentation Summary

### 5.1 Two Core Conclusions for RQ1

1. **Value of Split Information:** Adding mid-race split times produces dramatic, monotonic error reductions across both phases: for standardized `location_id` `RF_fixed` (3 seeds), MAE falls by **8.38–8.73 min** after swimming (`C0 -> C1`) and a further **13.55–17.52 min** after cycling (`C1 -> C2`), cutting pre-race error by **59.1%–62.4%**. While `B2`'s own drops (`16.80–19.81` min cumulative) show that removing completed-split variance accounts for a large share of raw error reduction, learned models (`F3id`) still beat `B2` across every checkpoint (`2.11%–31.73%` skill across all `18/18` Table 7 `RF_fixed` pairs, spanning `3.89–6.76` min at `C1` [`5.53–6.76` min for tree/quantile models] and `6.04–7.86` min at `C2` [`28.47%–33.91%` `C2` skill across all learned V2 models], with `35/36` paired CIs across `C0–C2` and `18/18` in Table 7 excluding zero), indicating added predictive value from the fuller feature set and learned relationships (B2 uses fewer covariates).
2. **Impact of Model Choice at Fixed Information:** Once standardized features (`F3id`) are held fixed on identical verified cohorts, margins between the #1 and #2 learned V2 models are small (**0.01–0.63 min**) and statistically indistinguishable in **5 of 6** Phase $\times$ Checkpoint cells (`q50` wins cleanly only at `I C1`, `+0.63 [0.35, 0.89]`), whereas model family (`LR`/`Hier` vs leading tree/quantile models at `C1`/`C2`, `0.41–2.87` min) and loss/regularization under cross-source shift (`q50` in Phase I vs `RF_tuned`/`CB_point` in Phase II) carry larger practical differences. Against literature baselines on identical verified `location_id` cohorts, V2 improves over `Nikolaidis (2023)` (`0.49–4.57` min for same-family `LR`, `3.12–5.21` min for best V2), and **all 36/36 V2 learned point MAEs are lower than the updated 3-seed `location_id` `Thuany (2025) RF`** (with `24/24` tree/quantile contrasts strictly `< 0` on paired 95% CIs: `-3.31` to `-4.93` min at `C0`, `-3.59` to `-4.89` min at `C1`, and `-0.30` to `-1.47` min at `C2`, while `LR`/`Hier` are statistically indistinguishable from `RF_Thuany` at `II C2`, `-0.04 [-0.73, +0.93]` / `-0.03 [-0.72, +0.94]` min, and at `I C1`, `-2.01 [-3.79, +0.43]` / `-2.15 [-3.81, +0.08]` min).

### 5.2 Short Spoken Summary (For Instructor / Defense Presentation)

> *"For RQ1, we standardized all V2, domain, and literature models on the physical `location_id` key across identical verified cohorts—125,912 entries in 2019–2020 Kaggle and 323,319 in 2021–2023 Endurance-Data—with legacy `eventlocation` preserved in a single-factor same-cohort `RF_fixed` ablation (Table 8) and cross-cohort historical reference (Section 3.7). Adding mid-race splits cuts 3-seed fixed Random Forest MAE by 8.4 to 8.7 minutes post-swim and another 13.6 to 17.5 minutes post-bike, reaching 15.2 to 15.8 minutes (roughly 59% to 62% cumulative reduction). Even the demographic split-addition baseline B2—which adds historical gender-by-age-group remaining medians to observed splits while omitting event year, country, and `location_id`—improves sharply once splits arrive, yet learned models still beat B2 by 6.0 to 7.9 minutes at post-bike (28% to 34% skill gain), indicating added predictive value from the fuller feature set and learned relationships (B2 uses fewer covariates). With standardized features held fixed, the #1 and #2 V2 architectures differ by only 0.01 to 0.63 minutes and are statistically indistinguishable in 5 of 6 cells under `B = 10,000` cluster-bootstrap draws—q50 leads post-swim in-source, tuned RF leads pre-race and post-swim cross-source, and CatBoost point wins post-bike in Phase II (15.32 min). Finally, on identical verified cohorts, V2 beats Nikolaidis univariate linear regression by up to 4.6 minutes in the same linear family and achieves lower point MAE than the 3-seed `location_id` Thuany Random Forest across all 36 learned comparisons, with all 24 tree and quantile paired 95% confidence intervals strictly excluding zero (3.3 to 4.9 minutes lower pre-race and post-swim, and 0.30 to 1.47 minutes lower post-bike), while `LR`/`Hier` are statistically indistinguishable from Thuany at `II C2` and `I C1`."*

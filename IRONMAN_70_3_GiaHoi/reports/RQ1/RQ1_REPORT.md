# Research Question 1 (RQ1): Predictive Value of Swim and Bike Splits for IRONMAN 70.3 Finish-Time Forecasting

**Project:** IRONMAN 70.3 Finish-Time Prediction V2 (`IRONMAN_70_3_GiaHoi/`)  
**Protocol Lock:** `IRONMAN-70.3-V2-V24-1` (`config/design_lock_reference.json`)  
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

| Checkpoint | Stage in Race | Observed Split Sum ($S_{t,i}$) | Predictor Set under V2 (`F3`) | Remaining Unobserved Segments |
|---|---|---|---|---|
| **`C0`** | Pre-race (before start) | $S_{0,i} = 0$ | `gender`, `ageband` (bracket lower bound 18–70), `countryiso` (preserving `"NA"` for Namibia), `eventyear`, verbatim `eventlocation` | Swim + $T_1$ + Bike + $T_2$ + Run |
| **`C1`** | Post-swim (swim exit) | $S_{1,i} = \text{SwimTime}_i$ | `C0` covariates + official `SwimTime` (s) | $T_1$ + 90 km Bike + $T_2$ + 21.1 km Run |
| **`C2`** | Post-bike (bike exit) | $S_{2,i} = \text{SwimTime}_i + \text{BikeTime}_i$ | `C0` covariates + `SwimTime` (s) + `BikeTime` (s) | 21.1 km Run (and transitions $T_1, T_2$ in total `FinishTime`) |

**Strict Leakage Guardrail:** `RunTime`, transitions (`T1`, `T2`), rankings, split ratios, and post-finish attributes are strictly excluded from all predictors. Under RQ2 standardization, the raw `eventlocation` attribute is analytically referred to as competition name (`EventName`), while frozen V24–V40 tables preserve the upstream `eventlocation` column verbatim without case-folding or whitespace stripping.

**Why Same-Record Pairing Across Checkpoints Is Essential:** Measuring how much MAE drops when adding `SwimTime` (`C0 -> C1`) or `BikeTime` (`C1 -> C2`) requires evaluating the **exact same athlete entries** (`resultid`) across all three checkpoints. Allowing sample membership to vary by checkpoint (e.g., athletes with missing swim records included at `C0` but dropped at `C1`) would confound the informational value of new split data with cohort-composition shifts (for example, the V34 availability audit showed relaxing positive-swim filtering adds 9,603 Endurance records across 6 extra races at Phase II `C0`). Locking identical `resultid` sets—verified via SHA-256 `id_sha256`—guarantees that cross-checkpoint MAE changes reflect only the newly observed split information.

### 2.2 Chronological Evaluation Windows & Cohort Lock

Models are evaluated on the locked age-group 18–74 cohort (`1,152,545` quality-controlled finishes across `1,028` races after excluding `113` 2021–2023 records where $\text{FinishTime} \le \text{SwimTime} + \text{BikeTime}$) across two strictly chronological, race-disjoint phases:

- **Phase I (Within-Source Kaggle 2004–2020):** Fit `2004–2016` ($N = 495{,}489$, `440` races); Calibration `2017–2018` ($N = 201{,}778$, `203` races, unused by point models); **Test `2019–2020`** ($N = 125{,}912$, `127` races, `id_sha256 = 5fa6eecef84a25bcced78e5e99ac528ca45f3b4ea53047b5a28e517a43f8d56b`).
- **Phase II (Cross-Period & Cross-Source Kaggle $\to$ Endurance-Data):** Fit `2004–2018` Kaggle ($N = 697{,}267$, `643` races); Calibration `2019–2020` Kaggle ($N = 125{,}912$, `127` races); **Test `2021–2023` Endurance-Data** ($N = 329{,}366$, `258` races, `id_sha256 = 1768a6cff9155648d155f82e9ba0d67ec494e12c63e533fe8f5989fb97372893`). Phase II simultaneously shifts calendar years and data provider (with slower average finish times and title-case race names).

### 2.3 Evaluated Models, Roles, and Statistical Inference

- **Domain Baselines (Fit-Only Medians, Seed `0`):**
  - `B0`: Global `fit`-split median `FinishTime`.
  - `B1` (`C0` only): Historical median `FinishTime` by `gender x agegroup` (with minimum-30 hierarchical fallback $\text{gender}\times\text{agegroup} \to \text{gender} \to \text{overall fit}$).
  - `B2` (Checkpoint-Aware Split-Addition Baseline): $\hat{Y}_{B2,i} = S_{t,i} + \mathrm{Median}(Y_{\text{fit}} - S_t \mid \text{Gender}_i, \text{AgeGroup}_i)$, using the same minimum-30 fallback. At `C0`, `B1` and `B2` are identical.
- **V2 Learned Models (Using the 5 `F3` Attributes + Active Splits):**
  - `LR`: Ordinary least squares (`LinearRegression(tol=1e-9)`), fit-only `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler`, seed `42`.
  - `Hier`: Profiled exact REML linear mixed-effects model covering the same `5` attributes via `F2` fixed effects (excluding `eventlocation`) plus a random intercept on `eventlocation` (assigning $u=0$ to unseen strings), seed `42`.
  - **`RF_fixed` (Role: Cross-Checkpoint Controlled Benchmark):** Random Forest preserving legacy/TCE pilot hyperparameters across all checkpoints (`200` trees, `max_depth=12`, `min_samples_leaf=50`, `max_features=1.0`), evaluated over 3 locked seeds (`42, 2026, 31415`) via per-record averaged absolute errors. Holding capacity fixed isolates the pure effect of adding `SwimTime` and `BikeTime` in RQ1a.
  - **`RF_tuned` (Role: Same-Checkpoint Model Comparison):** Random Forest (`300` trees) with checkpoint-specific `max_depth`, `min_samples_leaf`, and `max_features` selected exclusively on pre-2017 development folds `D1/D2` (`C0`: `None, 20, 0.7`; `C1`: `20, 50, 1.0`; `C2`: `20, 20, 0.7`), averaged over 3 locked seeds (`42, 2026, 31415`). Included alongside `LR`, `CB_point`, and `q50` in the primary `T` group (and `Hier` in `P`).
  - `CB_point`: CatBoost RMSE point model with native categorical handling (`depth=4`, `l2_leaf_reg=10`; `C0` `lr=0.03`, `457` trees; `C1` `lr=0.08`, `235` trees; `C2` `lr=0.03`, `764` trees), 3 seeds (`42, 2026, 31415`).
  - `q50`: CatBoost quantile median regression ($\alpha=0.50$, L1/pinball loss, `depth=4`; `C0` `lr=0.08, l2=10, 257` trees; `C1` `lr=0.03, l2=10, 659` trees; `C2` `lr=0.03, l2=3, 873` trees), 3 seeds (`42, 2026, 31415`).
- **Statistical Uncertainty:** All V2 paired contrasts ($\Delta\text{MAE} = \text{MAE}_{\text{left}} - \text{MAE}_{\text{right}}$) report **nominal (unadjusted) 95% percentile confidence intervals** from `10,000` within-year `raceid` cluster-bootstrap replicates (`seed=42`). Cross-seed MAE SD is reported separately (`<= 0.18` min across all tree/CatBoost runs).

---

## 3. Main Results

### 3.1 Cross-Checkpoint Error Reduction (`RF_fixed`, `B2`, and `RF_Thuany`)

#### Table 1. MAE Progression and Sequential Error Reductions Across Checkpoints (`minutes`)
*Sources: [rq1_v2_point_metrics.csv](tables/rq1_v2_point_metrics.csv) and [rq1_checkpoint_deltas.csv](tables/rq1_checkpoint_deltas.csv) (derived from `tables_rq1_final.csv`, `ci_dmae_final.csv`, and `thuany_baseline/checkpoint_deltas_thuany.csv`). Reduction = prior checkpoint MAE minus new checkpoint MAE; negative values indicate error increase.*

| Phase | Model | `C0` MAE | `C1` MAE | `C2` MAE | Post-Swim Gain (`C0 -> C1`) [95% CI] | Post-Bike Gain (`C1 -> C2`) [95% CI] | Cumulative (`C0 -> C2`) [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| **I** | `RF_fixed` | 37.06 | 28.66 | 15.19 | **8.41** (`22.7%`) `[7.28, 9.46]` | **13.46** (`47.0%`) `[11.30, 15.17]` | **21.87** (`59.0%`) `[19.70, 23.55]` |
| **I** | `B2` | 38.03 | 34.55 | 21.23 | **3.48** (`9.2%`) `[3.13, 3.83]` | **13.32** (`38.5%`) `[12.26, 14.19]` | **16.80** (`44.2%`) `[15.74, 17.70]` |
| **I** | `RF_Thuany` (ext.*) | 40.96 | 32.67 | 15.86 | **8.28** (`20.2%`) `—` | **16.82** (`51.5%`) `—` | **25.10** (`61.3%`) `—` |
| **II** | `RF_fixed` | 42.06 | 33.65 | 15.81 | **8.42** (`20.0%`) `[7.45, 9.31]` | **17.84** (`53.0%`) `[16.77, 19.04]` | **26.25** (`62.4%`) `[25.45, 27.14]` |
| **II** | `B2` | 43.06 | 39.55 | 23.15 | **3.50** (`8.1%`) `[3.25, 3.76]` | **16.40** (`41.5%`) `[15.78, 17.11]` | **19.91** (`46.2%`) `[19.31, 20.57]` |
| **II** | `RF_Thuany` (ext.*) | 45.79 | 36.89 | 16.04 | **8.90** (`19.4%`) `—` | **20.86** (`56.5%`) `—` | **29.76** (`65.0%`) `—` |

*\*Note:* For `RF_Thuany` (PR #10 commit `26383b6`, using `location_id` + `max_rank_plus_1` over 3 seeds `42, 2026, 31415` on verified `fit` `494,618`/`696,396`), only `C0` matches the published Thuany et al. (2025) predictor set; `C1` (`+SwimTime`) and `C2` (`+SwimTime+BikeTime`) are group extensions (no paired CI in this table; Phase II `metrics_thuany.csv` evaluates all `329,366` V2 test rows across `258` races—combining `323,319` verified rows at `45.76 / 36.98 / 16.12` min plus `6,047` unverified Lahti `raceid=980` rows at `47.57 / 32.46 / 11.36` min in `thuany_rq2_tiers.csv`, yielding weighted pooled MAEs of `45.79 / 36.89 / 16.04` min). Across the full V2 suite (`LR`, `Hier`, `RF_tuned`, `CB_point`, `q50`), every post-swim reduction (`5.96–8.63` min) and post-bike reduction (`13.42–18.11` min) also excludes zero on 95% cluster-bootstrap CIs ([rq1_checkpoint_deltas.csv](tables/rq1_checkpoint_deltas.csv)).

**How `B2` Calibrates Interpretation of Checkpoint Gains:**
- Why does `B2` also receive `SwimTime` and `BikeTime`? Because `B2` anchors predictions directly on the observed split sum $S_{t,i}$ and replaces only the *remaining* race segments with the historical demographic median (`gender x agegroup`).
- `B2`'s strong monotonic drops—especially **13.32 min** (Phase I) and **16.40 min** (Phase II) after the bike leg—demonstrate that a substantial fraction of absolute error reduction comes purely from **information availability** (replacing unobserved bike variance, roughly half of total race duration, with the exact observed split).
- However, comparing `RF_fixed` against same-checkpoint `B2` (which uses only `gender`, `agegroup`, and the additive observed split sum $S_{t,i}$, omitting `eventyear`, `countryiso`, `eventlocation`, and nonlinear split conditioning) measures the combined gain from full covariate conditioning and nonlinear learning beyond demographic split addition (all 95% CIs exclude zero):
  - At `C0`, where no split is available yet, `RF_fixed` beats `B2` by **0.96 min** (Phase I, 95% CI `[-1.50, -0.46]`) and **0.99 min** (Phase II, `[-1.39, -0.59]`), reflecting `eventyear`, `countryiso`, `eventlocation`, and `ageband` modeling beyond `gender x agegroup` medians.
  - At `C1`, `RF_fixed`'s margin over `B2` widens dramatically to **5.89 min** (`+17.05%` skill, `[-6.72, -5.01]`) in Phase I and **5.91 min** (`+14.94%` skill, `[-6.73, -4.99]`) in Phase II, because `B2` omits the extra covariates and ignores how fast swimming predicts faster subsequent cycling and running.
  - At `C2`, `RF_fixed` maintains a **6.04 min** advantage (`+28.45%` skill, `[-6.93, -5.01]`) in Phase I and **7.34 min** (`+31.70%` skill, `[-7.87, -6.82]`) in Phase II despite both knowing exact swim and bike times (tuned V2 models expand this `C2` skill gain up to **33.35%** / `7.08` min in Phase I and **32.21%** / `7.46` min in Phase II).

![RQ1 Test MAE Progression Across Checkpoints](figures/fig1_rq1_mae_progression.png)

---

### 3.2 Same-Checkpoint Model Comparison Across V2 Models

#### Table 2. Complete V2 Point-Prediction Metrics and Top-2 Rankings by Phase and Checkpoint
*Sources: [rq1_v2_point_metrics.csv](tables/rq1_v2_point_metrics.csv) and [rq1_same_checkpoint_rankings.csv](tables/rq1_same_checkpoint_rankings.csv). Bold denotes lowest MAE among all 6 learned V2 models (`LR`, `Hier`, `RF_fixed`, `RF_tuned`, `CB_point`, `q50`) in each Phase $\times$ Checkpoint block. Bias = $\hat{Y} - Y$.*

| Phase | CP | `B0` | `B2` | `LR` | `Hier` | `RF_fixed` | `RF_tuned` | `CB_point` | `q50` | #1 vs #2 Learned (Margin, 95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **I** | `C0` | 40.03 | 38.03 | 36.73 | 36.71 | 37.06 | **36.06** | 36.22 | 36.17 | `RF_tuned` vs `q50`: `0.11` `[-0.23, 0.45]` *(tie)* |
| **I** | `C1` | 40.03 | 34.55 | 30.77 | 30.62 | 28.66 | 28.42 | 28.41 | **27.96** | `q50` vs `CB_point`: `0.45` `[0.15, 0.75]` *(`q50` leads)* |
| **I** | `C2` | 40.03 | 21.23 | 14.89 | 14.88 | 15.19 | 15.00 | 14.33 | **14.15** | `q50` vs `CB_point`: `0.18` `[-0.01, 0.37]` *(tie)* |
| **II** | `C0` | 45.35 | 43.06 | 41.70 | 41.68 | 42.06 | **41.67** | 42.13 | 42.58 | `RF_tuned` vs `Hier`: `0.01` `[-0.34, 0.39]` *(tie)* |
| **II** | `C1` | 45.35 | 39.55 | 34.43 | 34.40 | 33.65 | **33.40** | 33.82 | 33.96 | `RF_tuned` vs `RF_fixed`: `0.25` (`—`); vs `CB_point`: `0.43` `[0.17, 0.66]` |
| **II** | `C2` | 45.35 | 23.15 | 16.55 | 16.54 | 15.81 | **15.69** | 15.72 | 15.89 | `RF_tuned` vs `CB_point`: `0.03` `[-0.07, 0.12]` *(tie)* |

*Note on Phase II `C1` runner-up & Cohort Scope:* Across all 6 V2 learned models, `RF_fixed` (`33.65` min) places second behind `RF_tuned` (`33.40` min; difference `0.25` min, not included in `ci_dmae_final.csv` because `RF_fixed` was reserved for RQ1a). Within the primary `T` comparison group (`LR`, `RF_tuned`, `CB_point`, `q50`), #2 is `CB_point` (`33.82` min), which `RF_tuned` outperforms by `0.43` min (95% CI `[0.17, 0.66]`, excluding zero). **Cohort note:** Table 2 (like Tables 1, 3, and 4) evaluates the locked full V2 test cohorts (`125,912` entries / `127` races in Phase I; `329,366` entries / `258` races in Phase II, including the `6,047` unverified Lahti rows), whereas Tables 5–9 evaluate the `323,319`-entry / `257`-race verified Phase II subset. Full RMSE, Bias, $P_{90}$, Equal-Race MAE, and seed SD appear in [rq1_v2_point_metrics.csv](tables/rq1_v2_point_metrics.csv).

**Observed MAE Winner vs. Confidence-Interval Evidence:**
1. **Small point gaps rarely imply statistically reliable superiority.** In 4 of 6 Phase $\times$ Checkpoint cells—Phase I `C0` (`0.11` min, CI `[-0.23, 0.45]`), Phase I `C2` (`0.18` min, `[-0.01, 0.37]`), Phase II `C0` (`0.01` min, `[-0.34, 0.39]`), and Phase II `C2` (`0.03` min, `[-0.07, 0.12]`)—the nominal 95% cluster-bootstrap CIs span zero. Under race-level sampling variability, the #1 and #2 models are statistically indistinguishable.
2. **Where a learned model shows clear separation:** In Phase I `C1`, `q50` beats `CB_point` by `0.45` min (`[0.15, 0.75]`), and in Phase II `C1`, `RF_tuned` beats `CB_point` (`0.43` min, `[0.17, 0.66]`) and `q50` (`0.56` min, `[0.20, 0.91]`). Across checkpoints, tree ensembles separate cleanly from linear models once splits arrive: at `C1`, `RF_tuned` beats `LR` by `2.34` min (Phase I, `[-4.80, -0.67]`) and `1.03` min (Phase II, `[-1.64, -0.50]`), and `q50` beats `LR` by `2.80` min in Phase I (`[-4.98, -1.34]`); at `C2`, `CB_point` beats `LR` by `0.55` min (`[-1.07, -0.16]`) in Phase I and `0.83` min (`[-1.81, -0.14]`) in Phase II, while `RF_tuned` ties `LR` at Phase I `C2` (`+0.11` min, `[-0.20, +0.44]`) before beating `LR` by `0.85` min (`[-1.85, -0.14]`) in Phase II `C2`. At Phase II `C0`, `LR` (`41.70`) and `Hier` (`41.68`) statistically tie `RF_tuned` (`41.67`, `[-0.43, +0.33]` for `RF_tuned - LR`).
3. **Why leadership flips between Phase I (`q50`) and Phase II (`RF_tuned`):** Because official finish-time distributions are right-skewed, optimizing L1/pinball loss ($\alpha=0.50$, `q50`) targets conditional medians and wins in-source MAE at Phase I `C1` (`27.96`) and `C2` (`14.15`). However, Phase II's 2021–2023 Endurance cohort finishes substantially slower than 2004–2018 Kaggle medians (`B0` bias `−11.97` min, `B2` bias `−10.26` min at `C0`), and tree models cannot extrapolate upward beyond `2018`. `q50`'s lower median predictions amplify negative bias (`−13.23, −10.69, −4.97` min vs. `−7.56, −4.56, −1.48` min for `RF_tuned`), lifting `RF_tuned` to #1 across all three Phase II checkpoints.
4. **Role of `RF_fixed` vs. `RF_tuned`:** Keeping `RF_fixed` at locked legacy depth/leaf settings cleanly separates split-information effects from hyperparameter tuning, while `RF_tuned` shows that development-fold tuning improves RF accuracy in every Phase $\times$ Checkpoint (`−0.19` to `−1.00` min over `RF_fixed`).

![RQ1 Checkpoint Gains and Same-Checkpoint Paired Confidence Intervals](figures/fig2_rq1_checkpoint_gains_and_gaps.png)

---

### 3.3 Comparison with Literature Baseline 1: Thuany et al. (2025) Random Forest

#### Table 3. `RF_Thuany` Implementation Summary and Same-Cohort Comparison vs. V2 (`minutes`)
*Sources: `thuany_baseline/config_thuany.json`, `thuany_baseline/comparison_vs_v2.csv`, `thuany_baseline/c0_diagnostics.csv`, `thuany_baseline/c1_unseen_diagnostics.csv`, `thuany_baseline/rq2_tiers_thuany.csv` (commit `26383b6`), and [rq1_literature_baselines_comparison.csv](tables/rq1_literature_baselines_comparison.csv). $\Delta\text{MAE} = \text{MAE}_{\text{V2}} - \text{MAE}_{\text{Thuany}}$ (negative favors V2). Bold denotes the lowest MAE in each Phase $\times$ Checkpoint row.*

| Phase | CP | `RF_Thuany` MAE (Bias) | `B2` ($\Delta$) | `LR` ($\Delta$) | `RF_fixed` ($\Delta$) | `RF_tuned` ($\Delta$) | `CB_point` ($\Delta$) | `q50` ($\Delta$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **I** | `C0` | 40.96 (`+6.40`) | 38.03 (`−2.93`) | 36.73 (`−4.23`) | 37.06 (`−3.89`) | **36.06** (`−4.89`) | 36.22 (`−4.74`) | 36.17 (`−4.79`) |
| **I** | `C1` | 32.67 (`+6.58`) | 34.55 (`+1.87`) | 30.77 (`−1.91`) | 28.66 (`−4.02`) | 28.42 (`−4.25`) | 28.41 (`−4.26`) | **27.96** (`−4.71`) |
| **I** | `C2` | 15.86 (`+2.03`) | 21.23 (`+5.37`) | 14.89 (`−0.97`) | 15.19 (`−0.67`) | 15.00 (`−0.86`) | 14.33 (`−1.52`) | **14.15** (`−1.71`) |
| **II** | `C0` | 45.79 (`+2.30`) | 43.06 (`−2.74`) | 41.70 (`−4.10`) | 42.06 (`−3.73`) | **41.67** (`−4.13`) | 42.13 (`−3.66`) | 42.58 (`−3.21`) |
| **II** | `C1` | 36.89 (`+4.33`) | 39.55 (`+2.66`) | 34.43 (`−2.47`) | 33.65 (`−3.25`) | **33.40** (`−3.50`) | 33.82 (`−3.07`) | 33.96 (`−2.94`) |
| **II** | `C2` | 16.04 (`−0.82`) | 23.15 (`+7.11`) | 16.55 (`+0.51`) | 15.81 (`−0.22`) | **15.69** (`−0.34`) | 15.72 (`−0.32`) | 15.89 (`−0.15`) |

**Configuration Attribution & Diagnostic Interpretation:**
- **Taken from Thuany et al. (2025):** `RandomForestRegressor` with `n_estimators=400` (`Table 1`, p. 4) and strictly `4` pre-race features (`Sex` `0/1`, `Age group` lower bound `ageband`, `Country`, `Event Location`; `eventyear` excluded per p. 3), using descending frequency-rank encoding.
- **Group Implementation Decisions & Extensions (PR #10 `26383b6`):** Because Thuany et al. fit on the entire 2004–2020 cohort without an out-of-period split or published `max_depth`/`min_samples_leaf`/`random_state`, PR #10 used unconstrained `sklearn` tree defaults (`max_depth=None`, `min_samples_leaf=1`, `max_features=1.0`) averaged across 3 seeds (`42, 2026, 31415`), mapped the standardized physical `location_id` (`codex-v13-20261202.2`, excluding unverified `raceid=91` from `fit` -> `494,618` / `696,396` fit rows), assigned unseen test categories `max_rank + 1` (`135` / `174`) strictly on verified `fit`, and added `SwimTime` (`C1`) and `SwimTime + BikeTime` (`C2`) as group extensions.
- **Checkpoint Gains, Cohort Scope & Diagnostics:** Under PR #10 (`location_id`, `max_rank_plus_1`, 3 seeds), `RF_Thuany` reduces MAE monotonically across checkpoints in both Phase I (`40.96 -> 32.67 -> 15.86` min; `−8.28` and `−16.82` min) and Phase II (`45.79 -> 36.89 -> 16.04` min on `329,366` full test rows; `−8.90` and `−20.86` min). On the `323,319` verified subset (`thuany_rq2_tiers.csv`, `257` races), Phase II MAEs are `45.76 / 36.98 / 16.12` min; including the `6,047` unverified Lahti rows (`raceid=980`, MAE `47.57 / 32.46 / 11.36` min) yields the `329,366`-row pooled MAEs (`45.79 / 36.89 / 16.04` min) in Tables 1 and 3. Across checkpoints, unconstrained `RF_Thuany` trees (`depth=None, leaf=1`, omitting `eventyear`) start higher than `B2` at `C0` (`40.96` and `45.79` min vs. `B2` at `38.03` and `43.06` min) and sit `1.91–4.89` min above V2 `LR`/`Hier`/tree/quantile models (not `B2`) across `C0`–`C1`, while `RF_Thuany` beats `B2` at both `C1` (`+1.87` and `+2.66` min, `V2 − Thuany`) and `C2` (`+5.37` and `+7.11` min), achieves lower Phase II `C2` point MAE than V2 `LR` and `Hier` (`16.04` vs. `16.55` and `16.54` min; `+0.51` / `+0.50` min `V2 − Thuany`, descriptively with no paired CI), and sits within `0.67–1.71` min (Phase I) and `0.15–0.34` min (Phase II, descriptively without paired full-cohort CIs) of V2 tree/quantile models. Diagnostic sensitivity checks at seed `42` across all `4` `(location_feature × unseen_mode)` combinations and both phases (`8` rows in `thuany_c1_unseen_diagnostics.csv`) isolate encoding and regularization effects: at `C1`, `unseen = zero` yields *lower* MAE than `max_rank + 1` in Phase I for both `eventlocation` (`30.35` min, bias `−2.12` min vs. `32.17` min, bias `+4.84` min) and `location_id` (`30.61` min, bias `+1.57` min vs. `32.69` min, bias `+6.61` min), whereas in Phase II `zero` collides with rank-1 venues and degrades sharply—surging to `49.11` vs. `36.97` min (`+29.50` vs. `+5.60` min bias) under verbatim `eventlocation` (`0` seen / `329,366` unseen rows) and `40.00` vs. `36.91` min (`+8.61` vs. `+4.35` min overall bias; `117,120` unseen rows at `50.62` vs. `41.96` min) under `location_id` (with positive bias at unseen `location_id` tiers of `+13.12` to `+26.68` min at `C0–C1`—compared with `+10.49`, `+1.18`, `−2.32`, and `+1.47` min at `C2` in `thuany_rq2_tiers.csv`), while applying `depth=12, min_samples_leaf=50` at `C0` lowers `location_id` (`max_rank + 1`) MAE from `40.93` to `36.81` min in Phase I and `45.84` to `42.11` min in Phase II (`thuany_c0_diagnostics.csv`). Phase II Table 3 comparisons cover `329,366` rows and differ from V2 in location feature (`location_id` vs. verbatim `eventlocation`), fit filtering (`696,396` vs. `697,267`), tree depth, and `eventyear` exclusion.

---

### 3.4 Integration of Literature Baseline 2: Nikolaidis et al. (2023)

#### Table 4. Reconciled Nikolaidis et al. (2023) Comparison at Applicable Checkpoints (`C1`, `C2`)
*Source: [rq1_nikolaidis_reconciled.csv](tables/rq1_nikolaidis_reconciled.csv) (derived from `nikolaidis_rq1_comparison.csv`, commit `cc5455b`, and `tables_rq1_final.csv`). All rows evaluate the exact same test `resultid`, `raceid`, `eventyear`, and V28 `FinishTime` labels (`125,912 / 127` in Phase I; `329,366 / 258` in Phase II). $\Delta\text{MAE} = \text{MAE}_{\text{V2}} - \text{MAE}_{\text{Nikolaidis}}$.*

| Phase | Checkpoint | Rows / Races | Nikolaidis Inputs | V2 `LR` Inputs | Nikolaidis MAE | `LR` V2 MAE | `LR − Niko` $\Delta\text{MAE}$ [95% CI] | Best V2 Model (MAE, $\Delta$ vs Niko) |
|---|---|---:|---|---|---:|---:|---:|---|
| **I** | `C1` (`post-swim`) | 125,912 / 127 | `SwimTime` only | 5 base + `SwimTime` | 31.15 | 30.77 | **−0.38** `[−2.27, +2.14]` *(incl. 0)* | `q50` (`27.96`, `−3.18`) |
| **I** | `C2` (`post-bike`) | 125,912 / 127 | `BikeTime` only | 5 base + `SwimTime` + `BikeTime` | 19.59 | 14.89 | **−4.71** `[−5.65, −3.80]` *(excl. 0)* | `q50` (`14.15`, `−5.44`) |
| **II** | `C1` (`post-swim`) | 329,366 / 258 | `SwimTime` only | 5 base + `SwimTime` | 36.21 | 34.43 | **−1.78** `[−2.28, −1.28]` *(excl. 0)* | `RF_tuned` (`33.40`, `−2.81`) |
| **II** | `C2` (`post-bike`) | 329,366 / 258 | `BikeTime` only | 5 base + `SwimTime` + `BikeTime` | 20.03 | 16.55 | **−3.49** `[−4.00, −3.01]` *(excl. 0)* | `RF_tuned` (`15.69`, `−4.34`) |

**Scope Conditions, Configuration Provenance, and Interpretation:**
1. **What Came from Nikolaidis et al. (2023) vs. V2 Adaptation:** We preserved the univariate OLS linear regression form (`FinishTime = intercept + slope * split_seconds`) using `SwimTime` alone at post-swim (`C1`) and `BikeTime` alone at post-bike (`C2`), and re-estimated the intercept and slope strictly on V2's chronological `fit` splits in seconds (Phase I `SwimTime`: intercept `12,207.13` s, slope `3.8501`; Phase I `BikeTime`: `836.63` s, slope `1.9028`; Phase II `SwimTime`: `12,051.00` s, slope `3.9100`; Phase II `BikeTime`: `844.38` s, slope `1.9034`). Because no split exists pre-race, Nikolaidis is inapplicable at `C0`.
2. **Checkpoint Difference Within the Same Method:** Within V2 `LR`, adding `SwimTime` (`C0 -> C1`) lowers MAE by `5.96` min (95% CI `[-7.61, -3.74]`) in Phase I and `7.27` min (`[-8.28, -6.13]`) in Phase II, and adding `BikeTime` (`C1 -> C2`) lowers `LR` MAE by a further `15.88` min (`[-19.04, -13.01]`) in Phase I and `17.88` min (`[-19.26, -16.67]`) in Phase II. For Nikolaidis, moving from `C1` (`31.15` / `36.21` min) to `C2` (`19.59` / `20.03` min) yields `11.55` and `16.18` min lower MAE, **but this reflects substituting `BikeTime` for `SwimTime`**, not adding `BikeTime` to a model that already knows `SwimTime`.
3. **Same-Checkpoint Gain Over Nikolaidis (Holding the Linear Family Constant):** Comparing `LR` V2 directly against Nikolaidis isolates the value of V2's additional predictors within the same OLS linear regression family:
   - At `C1`, V2 adds the 5 pre-race covariates (`gender`, `ageband`, `eventyear`, `countryiso`, `eventlocation`). This yields a small, statistically inconclusive point improvement in Phase I (`−0.38` min, 95% CI `[−2.27, +2.14]`) and a clear `1.78` min improvement in Phase II (`[−2.28, −1.28]`).
   - At `C2`, V2 adds both the 5 pre-race covariates *and* `SwimTime` (since Nikolaidis drops `SwimTime` at `C2`), reducing MAE substantially by `4.71` min (`[−5.65, −3.80]`) in Phase I and `3.49` min (`[−4.00, −3.01]`) in Phase II.
   - Moving from linear `LR` to nonlinear V2 tree/quantile ensembles (`q50` in Phase I, `RF_tuned` in Phase II) widens the advantage over Nikolaidis to `3.18` / `2.81` min at `C1` and `5.44` / `4.34` min at `C2` (note: paired bootstrap CIs against Nikolaidis were computed only for same-family `LR` V2 in `nikolaidis_rq1_comparison.csv`).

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

### 3.6 Unified Verified-Cohort `RF_fixed` (`seed=42`, Kaggle `sklearn 1.6.1`) and `B2_verified` Multinomial Supplement

To isolate location-encoding effects under controlled runtime and identical sample membership, `RF_fixed` (`F2`, `F3id`, `F3name`, `seed=42`) and `B2_verified` were evaluated on the verified-location cohorts (`125,912` entries across `127` races in Phase I; `323,319` entries across `257` races in Phase II after excluding `6,047` unverified Lahti entries). Importantly, Table 2 (along with Tables 1, 3, and 4) and Tables 6–9 use two different Phase II test cohorts (`329,366` entries across `258` races including Lahti vs. `323,319` verified entries across `257` races), so Phase II MAEs and deltas should not be compared numerically across those table groups (Phase I `125,912 / 127` is identical). All 18 `RF_fixed` Parquet files summarized in Tables 6–9 (`2` periods $\times$ `3` checkpoints $\times$ `3` variants, `seed=42`) were generated on Kaggle CPU (`scikit-learn 1.6.1`, `pandas 2.3.3` logged across all 18 files in `unified_manifest.json`; the 4 Task 4A `F3id` re-run config JSONs additionally log `Python 3.13.18`, `numpy 2.1.3`, `pyarrow 23.0.1`), and re-running the four earlier local `scikit-learn 1.9.1` (`pandas 3.0.3`) `F3id` runs (`I C0/C1/C2`, `II C0`) on Kaggle `scikit-learn 1.6.1` established prediction parity strictly on those 4 re-run files within IEEE-754 rounding (`max |pred diff| = 1.455e-11` s in Phase I and `1.091e-11` s at Phase II `C0`; `|ΔMAE| <= 1.776e-15` min; `parity_local_vs_kaggle_4files.csv`; the other 14 files were run only on Kaggle `sklearn 1.6.1`).

All confidence intervals in Tables 6–9 use `score_locked.py`'s paired race-cluster multinomial bootstrap (`B = 2,000` race draws stratified within period-year via `rng.multinomial` and `np.quantile`) with common random draws across checkpoints and models. Comparing those multinomial bounds against `analyze.py`'s integer-index bootstrap across all 18 gain intervals (`ci_diff_multinomial_vs_analyze.csv`) shows maximum endpoint shifts of `0.0672` min (`lower`) and `0.0594` min (`upper`) with **0** sign or interval-exclusion flips.

**Table 6. Verified-cohort checkpoint MAE and progression gains (`B2_verified` and 1-seed unified Kaggle `RF_fixed`, minutes).** Every swim gain, bike gain, and `bike_minus_swim` difference has a paired 95% CI strictly above zero.

<!-- BEGIN generated RQ1 Table 6 -->
| Phase | Model / Variant | Entries (Races) | C0 MAE | C1 MAE | C2 MAE | Swim gain [95% CI] | Bike gain [95% CI] | Bike minus swim [95% CI] | Evidence Tier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| I | B2_verified | 125,912 (127) | 38.029 | 34.548 | 21.231 | 3.481 [3.127, 3.827] | 13.317 [12.257, 14.189] | 9.835 [8.696, 10.845] | Primary |
| I | RF_fixed (F2) | 125,912 (127) | 37.069 | 29.014 | 15.318 | 8.055 [6.960, 9.047] | 13.696 [11.629, 15.369] | 5.641 [3.049, 8.145] | Primary (1-seed) |
| I | RF_fixed (F3id) | 125,912 (127) | 37.122 | 28.743 | 15.189 | 8.379 [7.159, 9.468] | 13.554 [11.439, 15.268] | 5.175 [2.510, 7.790] | Primary (1-seed) |
| I | RF_fixed (F3name) | 125,912 (127) | 37.064 | 28.640 | 15.190 | 8.423 [7.308, 9.467] | 13.450 [11.302, 15.142] | 5.027 [2.516, 7.475] | Primary (1-seed) |
| II | B2_verified | 323,319 (257) | 42.981 | 39.482 | 23.175 | 3.498 [3.236, 3.753] | 16.307 [15.699, 17.006] | 12.808 [12.083, 13.636] | Primary |
| II | RF_fixed (F2) | 323,319 (257) | 41.837 | 33.239 | 15.905 | 8.598 [7.753, 9.372] | 17.334 [16.372, 18.477] | 8.736 [7.156, 10.585] | Primary (1-seed) |
| II | RF_fixed (F3id) | 323,319 (257) | 42.069 | 33.341 | 15.821 | 8.728 [7.813, 9.570] | 17.520 [16.522, 18.681] | 8.792 [7.120, 10.733] | Primary (1-seed) |
| II | RF_fixed (F3name) | 323,319 (257) | 41.958 | 33.631 | 15.919 | 8.327 [7.370, 9.201] | 17.712 [16.665, 18.939] | 9.386 [7.596, 11.432] | Primary (1-seed; 0% II fit match) |
<!-- END generated RQ1 Table 6 -->

**Table 7. Paired `RF_fixed` minus `B2_verified` MAE differences on the verified cohort (`18 / 18` pairs negative, minutes).** Skill % equals $-100 \times (\text{MAE}_{\text{RF}} - \text{MAE}_{\text{B2}}) / \text{MAE}_{\text{B2}}$.

<!-- BEGIN generated RQ1 Table 7 -->
| Phase | Checkpoint | Entries | RF F2 − B2 [95% CI] (Skill %) | RF F3id − B2 [95% CI] (Skill %) | RF F3name − B2 [95% CI] (Skill %) | Evidence Tier |
|---|---|---:|---:|---:|---:|---|
| I | C0 | 125,912 | -0.960 [-1.568, -0.403] (2.53%) | -0.907 [-1.439, -0.426] (2.39%) | -0.966 [-1.503, -0.457] (2.54%) | Primary (1-seed) |
| I | C1 | 125,912 | -5.534 [-6.367, -4.658] (16.02%) | -5.805 [-6.657, -4.892] (16.80%) | -5.908 [-6.727, -5.039] (17.10%) | Primary (1-seed) |
| I | C2 | 125,912 | -5.913 [-6.809, -4.916] (27.85%) | -6.043 [-6.944, -5.011] (28.46%) | -6.041 [-6.934, -5.018] (28.45%) | Primary (1-seed) |
| II | C0 | 323,319 | -1.143 [-1.491, -0.803] (2.66%) | -0.912 [-1.338, -0.479] (2.12%) | -1.023 [-1.419, -0.625] (2.38%) | Primary (1-seed; 0% II F3name match) |
| II | C1 | 323,319 | -6.243 [-6.985, -5.425] (15.81%) | -6.141 [-6.955, -5.263] (15.55%) | -5.851 [-6.682, -4.947] (14.82%) | Primary (1-seed; 0% II F3name match) |
| II | C2 | 323,319 | -7.270 [-7.790, -6.723] (31.37%) | -7.354 [-7.854, -6.833] (31.73%) | -7.257 [-7.747, -6.747] (31.31%) | Primary (1-seed; 0% II F3name match) |
<!-- END generated RQ1 Table 7 -->

**Table 8. Paired `RF_fixed` location-feature contrasts on the verified cohort (minutes).** Asterisks (`*`) mark nominal 95% CIs excluding zero (unadjusted across `84` reported intervals). In Phase II, `F3name` verbatim `eventlocation` strings match **`0%` (`0 / 323,319`)** of fit strings, so all one-hot test indicators are zero while fitted trees partition capacity over `177` training-era names.

<!-- BEGIN generated RQ1 Table 8 -->
| Phase | Checkpoint | Entries | F3id − F2 [95% CI] | F3id − F3name [95% CI] | F3name − F2 [95% CI] | Evidence / Caveat |
|---|---|---:|---:|---:|---:|---|
| I | C0 | 125,912 | +0.053 [-0.199, +0.317] | +0.059 [-0.149, +0.360] | -0.005 [-0.397, +0.340] | Primary (1-seed, null) |
| I | C1 | 125,912 | -0.272 [-0.620, +0.052] | +0.102 [-0.026, +0.256] | -0.374 [-0.765, -0.018] * | Primary (`F3id − F2` null); Exploratory on `F3name - F2` |
| I | C2 | 125,912 | -0.130 [-0.313, +0.029] | -0.002 [-0.038, +0.031] | -0.128 [-0.306, +0.024] | Primary (1-seed, null) |
| II | C0 | 323,319 | +0.231 [+0.064, +0.421] * | +0.111 [-0.041, +0.285] | +0.120 [+0.036, +0.209] * | Exploratory (`F3id − F2` unadjusted; 0% II F3name match) |
| II | C1 | 323,319 | +0.102 [-0.249, +0.422] | -0.290 [-0.681, +0.030] | +0.392 [+0.196, +0.607] * | Primary (`F3id − F2` null); Exploratory on `F3name - F2` |
| II | C2 | 323,319 | -0.084 [-0.181, +0.011] | -0.097 [-0.185, -0.023] * | +0.013 [-0.090, +0.113] | Primary (`F3id − F2` null); Exploratory on `F3id - F3name` |
<!-- END generated RQ1 Table 8 -->

**Table 9. Exploratory cross-family benchmark: 1-seed `RF_fixed` (`seed=42`) vs. 3-seed averaged-MAE `Thuany_loc` and CatBoost (`125,912` / `323,319`).** Treated strictly as **exploratory** because RF runs `1` seed whereas Thuany and CatBoost average entrywise MAE over `3` seeds (`42, 2026, 31415`).

<!-- BEGIN generated RQ1 Table 9 -->
| Phase | Checkpoint | RF_F3id − Thuany_loc [95% CI] | RF_F2 − Thuany_loc [95% CI] | RF_F3id − CB_F3id [95% CI] | RF_F2 − CB_F2 [95% CI] | Evidence Tier |
|---|---|---:|---:|---:|---:|---|
| I | C0 | -3.834 [-5.559, -2.187] * | -3.888 [-5.592, -2.270] * | +0.894 [+0.283, +1.609] * | +0.960 [+0.489, +1.548] * | Exploratory (1-seed vs 3-seed) |
| I | C1 | -3.932 [-4.991, -2.879] * | -3.661 [-4.736, -2.598] * | +0.327 [-0.302, +1.032] | +0.440 [+0.121, +0.786] * | Exploratory (1-seed vs 3-seed) |
| I | C2 | -0.671 [-1.209, -0.204] * | -0.541 [-1.174, +0.028] | +0.574 [+0.194, +0.949] * | +0.383 [+0.157, +0.637] * | Exploratory (1-seed vs 3-seed) |
| II | C0 | -3.693 [-4.760, -2.704] * | -3.924 [-5.011, -2.892] * | -0.042 [-0.458, +0.352] | +0.607 [+0.370, +0.882] * | Exploratory (1-seed vs 3-seed) |
| II | C1 | -3.635 [-4.375, -2.926] * | -3.737 [-4.518, -2.972] * | +0.128 [-0.205, +0.461] | +0.295 [+0.184, +0.408] * | Exploratory (1-seed vs 3-seed) |
| II | C2 | -0.303 [-0.501, -0.107] * | -0.218 [-0.433, -0.008] * | +0.506 [+0.236, +0.772] * | +0.217 [+0.089, +0.350] * | Exploratory (1-seed vs 3-seed) |
<!-- END generated RQ1 Table 9 -->

**Interpretation & Methodological Safeguards (Tables 6–9):**
- **Primary Core Findings (`Chính`):** Adding splits monotonically reduces MAE in every verified `B2_verified` and `RF_fixed` row (`Table 6`), bike gains exceed swim gains by `5.027–12.808` min (`8 / 8` 95% CIs above zero), and `RF_fixed` improves over `B2_verified` in all `18 / 18` `(Phase, Checkpoint, Variant)` cells (`-0.907` to `-7.354` min; `2.12%–31.73%` skill, `Table 7`). Because these core effects span multiple minutes and persist across cohorts, single-seed RF suffices for RQ1's primary split-value conclusions without requiring a 36-run multi-seed sweep.
- **Exploratory Feature & Cross-Model Contrasts (`Khám phá`):** In `Table 8`, `F3id − F2` intervals include zero in 5 of 6 checkpoints (`I C0–C2`, `II C1–C2`). The single nominal non-zero contrast—**Phase II `C0` `F3id − F2` (`+0.231 [0.064, 0.421]` min; `42.069` vs `41.837` min)—is explicitly classified as exploratory**: it is unadjusted across `84` nominal 95% CIs (no Bonferroni, Holm, or FDR correction), reflects observed predictive difference under a single RF seed (`seed=42`) when unseen `location_id` values generalize pre-race, and must not be interpreted causally or as definitive proof. Likewise, Phase II `F3name` contrasts reflect nuisance splitting over `0%`-matched fit names (`0 / 323,319` matches), and `Table 9` cross-family comparisons (`RF_F3id − Thuany_loc`: `-0.303` to `-3.932` min; `RF_F3id − CB_F3id`: `-0.042` to `+0.894` min) remain exploratory `1-seed vs 3-seed` differences. Specifically, `RF_fixed` on the verified cohort (`F2`, `F3id`, `F3name`) ran only `1` seed (`42`), so seed-to-seed variance was not re-measured for `F2`/`F3id`/`F3name` on the verified cohort; the external reference is `seed_sd_mae_minutes` of locked V2 `RF_fixed` (`3` seeds `42, 2026, 31415`, full cohort, `F3` `eventlocation`) across all 6 `Phase × Checkpoint` cells (`0.002939`, `0.003662`, `0.001331` min in Phase I; `0.001729`, `0.003283`, `0.001734` min in Phase II; max **`0.003662` min ≈ `0.0037` min** at Phase I `C1` in [`rq1_v2_point_metrics.csv`](tables/rq1_v2_point_metrics.csv)). Consequently, all `RF` vs. `Thuany`/`CatBoost` comparisons remain labeled exploratory.
- **Cohort Repeat-Athlete Boundary:** `sample_master` omits any persistent `athleteid`, preventing identification or separation of repeat athletes across years; cluster bootstrap accounts only for race-edition dependence within year (`127` and `257` clusters).

[RF verified gains CSV](tables/rf_location_gains_multinomial.csv) · [B2 verified gains CSV](tables/b2_verified_gains_multinomial.csv) · [RF vs B2 verified CSV](tables/rf_vs_b2_verified_multinomial.csv) · [RF variant contrasts CSV](tables/rf_variant_contrasts_verified_multinomial.csv) · [Exploratory RF vs Thuany/CatBoost CSV](tables/rf_vs_thuany_cb_verified_multinomial.csv) · [4-file environment parity CSV](data/parity_local_vs_kaggle_4files.csv) · [Bootstrap CI comparison CSV](data/ci_diff_multinomial_vs_analyze.csv)

## 4. Synthesis, Robustness, and Verification Boundaries

### 4.1 Cross-Phase Stability vs. Checkpoint/Phase-Specific Findings

- **Holds Consistently Across Both Phase I and Phase II:**
  1. Every V2 model and `B2` reduces MAE monotonically from `C0 -> C1 -> C2` (all 95% CIs exclude zero).
  2. `BikeTime` (`C1 -> C2`) yields far larger error reductions (`13.32–18.11` min across V2/`B2`) than `SwimTime` (`C0 -> C1`, `3.48–8.63` min).
  3. All 6 V2 learned models beat `B2` at every checkpoint (`36/36` paired 95% CIs exclude zero), expanding `C2` skill to `28.45%–33.35%`.
  4. When features are fixed (`F3`), gaps among the top V2 models at each checkpoint (`0.01–0.45` min) are an order of magnitude smaller than checkpoint information gains (`8.4–18.1` min).
  5. Relative to the 3-seed `location_id` Thuany RF baseline (`Table 3`, `329,366` full cohort without full-cohort paired CIs), V2 tree/quantile models show `2.94–4.89` min lower MAE across `C0`–`C1`, `0.67–1.71` min lower MAE at Phase I `C2`, and `0.15–0.34` min lower point MAE at Phase II `C2`, whereas `RF_Thuany` (`16.04`) achieves `0.51` / `0.50` min lower Phase II `C2` MAE than V2 `LR` (`16.55`) and `Hier` (`16.54`). V2 `LR` beats `Nikolaidis` at three of four cells (statistically tying at Phase I `C1`).
  6. In Table 5, the post-bike CatBoost update reduced MAE more than the post-swim update in both phases, with and without the verified location identifier. All four paired 95% intervals for this difference lie above zero.
  7. In Tables 6–7 (unified Kaggle `sklearn 1.6.1`, `125,912` / `323,319`, `seed=42`), `B2_verified` and all three `RF_fixed` variants (`F2`, `F3id`, `F3name`) retain positive swim gains, larger bike gains (`bike_minus_swim` `5.027–12.808` min, 95% CIs excluding zero), and `18/18` improvements over `B2_verified` (`-0.907` to `-7.354` min).
- **Phase- or Checkpoint-Specific Findings:**
  1. Top-model ranking shifts from `q50` (Phase I `C1` and `C2`) to `RF_tuned` (all checkpoints in Phase II) as cross-source slowdown amplifies `q50`'s negative median bias.
  2. Linear models (`LR`, `Hier`) nearly match `RF_tuned` at Phase II `C0` (`41.68–41.70` vs `41.67` min), yet trail the leading tree/quantile models by `0.74–2.80` min once `SwimTime` and `BikeTime` enter at `C1` and `C2` (`q50` at Phase I `C1–C2`, `RF_tuned` at Phase II `C1–C2`).
  3. `RF_Thuany` (`location_id + max_rank + 1`, 3 seeds) lowers MAE monotonically across checkpoints (`40.96 -> 32.67 -> 15.86` in Phase I; `45.79 -> 36.89 -> 16.04` on `329,366` full test and `45.76 -> 36.98 -> 16.12` on `323,319` verified test in Phase II), tracks `1.91–4.89` min above V2 models at `C0`–`C1`, and converges sharply at `C2`—beating `B2` (`5.37` and `7.11` min), beating `LR`/`Hier` in Phase II `C2` (`0.51 / 0.50` min), and sitting within `0.15–0.34` min of V2 tree/quantile models in Phase II `C2` (`0.67–1.71` min in Phase I `C2`).
  4. Across `Table 8`, `F3id − F2` includes zero in 5 of 6 checkpoints; only Phase II `C0` (`+0.231 [0.064, 0.421]` min) excludes zero nominally under unadjusted multiple testing (`84` intervals) and is treated strictly as **exploratory**, while Phase II `F3name` carries `0%` (`0 / 323,319`) test-to-fit name overlap. Exploratory `1-seed vs 3-seed` benchmarks (`Table 9`) show 1-seed `RF_F3id` `0.303–3.932` min below 3-seed `Thuany_loc` across all 6 cells and `-0.042` to `+0.894` min relative to 3-seed `CB_F3id`.

### 4.2 QC-144 Sensitivity & Audit Boundaries

- **QC-144 Sensitivity ([rq1_qc144_sensitivity.csv](tables/rq1_qc144_sensitivity.csv)):** Excluding the `144` flagged Phase II records where $\text{FinishTime} < \text{SwimTime} + \text{BikeTime} + \text{RunTime}$ shifts RQ1 MAE by at most `0.0254` min (`LR` at `C2`: `16.5459 -> 16.5205`), with **0 sign changes** and **0 rank-order changes** in both `T` and `P` families.
- **Verification Boundaries:**
  - *V2 & Nikolaidis:* Record counts, race counts, SHA-256 `id_sha256` hashes, and all published metrics match across `tables_rq1_final.csv`, `final_rq1_numbers.csv`, `ci_dmae_final.csv`, and `final_numbers.json`. Nikolaidis additionally has V28 key/label verification (`nikolaidis_config_and_checks.json`: 0 mismatched IDs, 0.0 s formula delta).
  - *Thuany & Absent Git Parquets:* `run_thuany_baseline.py` enforces identical V2 cohort/QC rules and matches Phase I/II `id_sha256` hashes and `v2_mae` values to `3.55e-15` min (`thuany_comparison_vs_v2.csv`). However, per-record `.parquet` prediction files (`predictions_thuany.parquet`, V2 `cache/V25–V27/*.parquet`) are excluded by `.gitignore`, so paired cluster-bootstrap CIs could not be newly computed for `RF_Thuany` vs V2 or for `RF_fixed` vs `RF_tuned` in this branch; the main V2 and literature comparisons draw their CIs from the frozen repo outputs (`ci_dmae_final.csv` and `nikolaidis_rq1_comparison.csv`). Table 5 uses a separate bootstrap of the PR #12 predictions, while Section 3.6 (Tables 6–9) uses unified Kaggle `sklearn 1.6.1` `RF_fixed` (`seed=42`) and `B2_verified` Parquet predictions scored with `score_locked.py`'s `rng.multinomial` bootstrap (`4-file` parity `<= 1.455e-11` s, `84` unadjusted CIs, `0%` Phase II `F3name` match, and absent `athleteid`).

---

## 5. Conclusions & Presentation Summary

### 5.1 Two Core Conclusions for RQ1

1. **Value of Split Information:** Adding mid-race split times produces dramatic, monotonic error reductions across both phases: for `RF_fixed`, MAE falls by **8.41–8.42 min** after swimming (`C0 -> C1`) and a further **13.46–17.84 min** after cycling (`C1 -> C2`), cutting pre-race error by **59.0%–62.4%**. While `B2`'s own drops (`16.80–19.91` min cumulative) show that removing completed-split variance accounts for a large share of absolute error reduction, V2 learned models beat `B2` by **3.78–6.58 min** at `C1` (`5.60–6.58` min for tuned tree/quantile models) and **6.04–7.46 min** at `C2` (`95%` CIs excluding zero), indicating substantial predictive learning from early-split pacing and covariate interactions (replicated across `18/18` unified Kaggle `RF_fixed` vs `B2_verified` pairs in Table 7).
2. **Impact of Model Choice at Fixed Information:** Once the feature set (`F3`) is held fixed, choosing among top nonlinear V2 architectures yields **small margins (`0.01–0.45` min)**—statistically indistinguishable in 4 of 6 cells—whereas model family (`LR`/`Hier` vs. leading tree/quantile models at `C1`/`C2`, `0.74–2.80` min) and loss/regularization trade-offs under distribution shift (`q50` vs `RF_tuned`) matter more. Literature comparisons show V2 models improve over `Nikolaidis (2023)` (by `0.38–4.71` min for same-family `LR` and `2.81–5.44` min for best V2) and V2 tree/quantile models achieve `2.94–4.89` min lower MAE than the updated 3-seed `location_id` `Thuany (2025) RF` across `C0`–`C1` (`LR`/`Hier` by `1.91–4.25` min), while at `C2` `RF_Thuany` narrows the difference to `0.67–1.71` min in Phase I and `0.15–0.34` min in Phase II (`329,366` full cohort, no paired full-cohort CIs; `RF_Thuany` beats `LR`/`Hier` by `0.51 / 0.50` min at Phase II `C2`).

### 5.2 Short Spoken Summary (For Instructor / Defense Presentation)

> *"For RQ1, we evaluated identical cohorts across two chronological test periods—125,912 entries in 2019–2020 Kaggle and 329,366 in 2021–2023 Endurance-Data—to measure how much swim and bike splits improve finish-time forecasting and how much model choice matters when inputs are held fixed. Progressing from pre-race to post-swim and post-bike cuts fixed Random Forest MAE by about 8.4 minutes after swim and another 13.5 to 17.8 minutes after bike, reaching 15.2 to 15.8 minutes. Even the simple split-addition baseline B2 improves sharply after bike, showing that much of the raw gain comes from locking in completed split times; yet learned models—using eventyear, countryiso, eventlocation, and nonlinear interactions—still beat B2 (gender × agegroup historical remaining medians added to observed splits) by 6.0 to 7.5 minutes post-bike because they exploit both extra covariates and split-conditioned pacing relationships. By contrast, when features are fixed, the top two V2 models at each checkpoint differ by only 0.01 to 0.45 minutes—with 4 of 6 confidence intervals spanning zero—though q50 wins post-swim and post-bike in-source while tuned Random Forest leads across all cross-source Phase II checkpoints. Finally, V2 outperforms Nikolaidis univariate linear models by up to 4.7 minutes in the same linear family, while relative to the updated 3-seed location_id Thuany Random Forest (40.96 -> 32.67 -> 15.86 min in Phase I; 45.79 -> 36.89 -> 16.04 min in Phase II), V2 tree/quantile models achieve 2.9 to 4.9 minutes lower MAE pre-race and post-swim before converging post-bike to 0.7 to 1.7 minutes in Phase I and 0.15 to 0.34 minutes in Phase II (with Thuany beating V2 linear models by 0.5 minutes at Phase II C2 descriptively, no paired CI)."*

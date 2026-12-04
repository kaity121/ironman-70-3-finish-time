"""Independent reimplementation of the Thuany et al. (2025) Random Forest baseline
with C1 (+SwimTime) and C2 (+SwimTime, +BikeTime) group extensions evaluated on
the locked V2 Phase I and Phase II cohorts.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
DAO_DIR = ROOT / "IRONMAN_70_3_GiaHoi" / "data" / "dao"
LOC_DIR = DAO_DIR / "thuany_rq2_location"
RACE_LOC_PATH = LOC_DIR / "race_location_map_verified.csv"
LOC_LOCK_PATH = LOC_DIR / "location_map_lock.json"
LOC_TIERS_PATH = LOC_DIR / "location_tiers.csv"
V2_RQ1_PATH = (
    ROOT
    / "IRONMAN_70_3_GiaHoi"
    / "reference"
    / "results"
    / "evaluation"
    / "out"
    / "tables_rq1_final.csv"
)
V2_CI_PATH = (
    ROOT
    / "IRONMAN_70_3_GiaHoi"
    / "reference"
    / "results"
    / "evaluation"
    / "out"
    / "ci_dmae_final.csv"
)
OUT_DIR = Path(__file__).resolve().parent

AGEGROUPS = [
    "18-24",
    "25-29",
    "30-34",
    "35-39",
    "40-44",
    "45-49",
    "50-54",
    "55-59",
    "60-64",
    "65-69",
    "70-74",
]

PERIODS = {
    "I": {"fit": (2004, 2016), "test": (2019, 2020)},
    "II": {"fit": (2004, 2018), "test": (2021, 2023)},
}

EXPECTED_COUNTS = {
    "I": {
        "fit": (495489, 440),
        "fit_verified": (494618, 439),
        "test": (125912, 127),
        "test_sha256": "5fa6eecef84a25bcced78e5e99ac528ca45f3b4ea53047b5a28e517a43f8d56b",
    },
    "II": {
        "fit": (697267, 643),
        "fit_verified": (696396, 642),
        "test": (329366, 258),
        "test_sha256": "1768a6cff9155648d155f82e9ba0d67ec494e12c63e533fe8f5989fb97372893",
    },
}

CHECKPOINTS = {
    "C0": [],
    "C1": ["swimtime"],
    "C2": ["swimtime", "biketime"],
}

DEFAULT_SEEDS = (42, 2026, 31415)
DEFAULT_N_JOBS = min(8, os.cpu_count() or 4)

RF_BASE_PARAMS = {
    "n_estimators": 400,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 1.0,
}

# Kept for backward compatibility with helper scripts (e.g. run_c0_diagnostics.py).
RF_PARAMS = {
    **RF_BASE_PARAMS,
    "random_state": 42,
    "n_jobs": DEFAULT_N_JOBS,
}


def sha256_ids(series: pd.Series) -> str:
    arr = np.sort(series.to_numpy(dtype="<i8"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def load_locked_cohort() -> pd.DataFrame:
    """Load DAO tables, merge verified physical location_id map, and apply V2 cohort & QC113 rules."""
    res = pd.read_csv(
        DAO_DIR / "results.csv",
        usecols=["resultid", "raceid", "athleteid", "swimtime", "biketime", "finishtime"],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    ath = pd.read_csv(
        DAO_DIR / "athletes_rows.csv",
        usecols=["athleteid", "gender", "agegroup", "ageband", "athletetype", "countryiso"],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    rac = pd.read_csv(
        DAO_DIR / "races_rows.csv",
        usecols=["raceid", "eventyear", "eventlocation"],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    assert res.resultid.is_unique
    assert ath.athleteid.is_unique
    assert rac.raceid.is_unique

    if RACE_LOC_PATH.is_file():
        if LOC_LOCK_PATH.is_file():
            lock = json.loads(LOC_LOCK_PATH.read_text(encoding="utf-8"))
            actual_lock_sha = hashlib.sha256(RACE_LOC_PATH.read_bytes()).hexdigest()
            assert actual_lock_sha == lock["sha256"], (actual_lock_sha, lock["sha256"])
        rlm = pd.read_csv(
            RACE_LOC_PATH,
            usecols=["raceid", "eventyear", "eventlocation", "location_id", "status"],
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
        assert rlm.raceid.is_unique
        rac_joined = rac.merge(rlm, on="raceid", how="inner", validate="one_to_one", suffixes=("", "_map"))
        assert len(rac_joined) == len(rac)
        assert (rac_joined["eventyear"] == rac_joined["eventyear_map"]).all()
        assert (rac_joined["eventlocation"] == rac_joined["eventlocation_map"]).all()
        rac = rac_joined.drop(columns=["eventyear_map", "eventlocation_map"])

    df = res.merge(ath, on="athleteid", how="left", validate="many_to_one", sort=False)
    df = df.merge(rac, on="raceid", how="left", validate="many_to_one", sort=False)
    assert len(df) == len(res)

    for col in ["resultid", "raceid", "athleteid", "ageband", "eventyear"]:
        df[col] = df[col].astype("int64")
    for col in ["swimtime", "biketime", "finishtime"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    ok = (
        df["gender"].isin(["M", "F"])
        & df["athletetype"].eq("Age-Group")
        & df["agegroup"].isin(AGEGROUPS)
        & np.isfinite(df["swimtime"])
        & (df["swimtime"] > 0)
        & np.isfinite(df["biketime"])
        & (df["biketime"] > 0)
        & np.isfinite(df["finishtime"])
        & (df["finishtime"] > 0)
        & (df["finishtime"] > (df["swimtime"] + df["biketime"]))
    )

    m = df.loc[ok].sort_values("resultid").reset_index(drop=True)
    # Match V2 missing country handling while preserving Namibia "NA"
    m["countryiso"] = m["countryiso"].replace("", "__MISSING__")
    assert (m["countryiso"] == "NA").sum() > 0, "Namibia 'NA' must be preserved"
    assert (m["agegroup"].str.split("-").str[0].astype(int) == m["ageband"]).all()
    return m


def fit_freq_rank_map(series: pd.Series) -> tuple[dict[str, int], int]:
    """Assign 1-based descending frequency rank (ties broken alphabetically)."""
    counts = series.value_counts(dropna=False)
    ordered = sorted(counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    mapping = {val: rank for rank, (val, _) in enumerate(ordered, start=1)}
    unseen_rank = len(mapping) + 1
    return mapping, unseen_rank


def build_features(
    fit_df: pd.DataFrame,
    test_df: pd.DataFrame,
    split_cols: list[str],
    location_col: str = "location_id",
    unseen_mode: str = "max_rank_plus_1",
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, int | float]]]:
    """Build Thuany-style encoded features using fit-only frequency ranks."""
    assert unseen_mode in {"max_rank_plus_1", "zero"}, unseen_mode
    country_map, country_max_p1 = fit_freq_rank_map(fit_df["countryiso"])
    loc_map, loc_max_p1 = fit_freq_rank_map(fit_df[location_col])
    country_unseen = country_max_p1 if unseen_mode == "max_rank_plus_1" else 0
    loc_unseen = loc_max_p1 if unseen_mode == "max_rank_plus_1" else 0

    def transform(frame: pd.DataFrame) -> np.ndarray:
        sex = (frame["gender"] == "M").astype(np.float32).to_numpy()
        age = frame["ageband"].astype(np.float32).to_numpy()
        ctry = (
            frame["countryiso"]
            .map(country_map)
            .fillna(country_unseen)
            .astype(np.float32)
            .to_numpy()
        )
        loc = (
            frame[location_col]
            .map(loc_map)
            .fillna(loc_unseen)
            .astype(np.float32)
            .to_numpy()
        )
        cols = [sex, age, ctry, loc]
        for s in split_cols:
            cols.append(frame[s].astype(np.float32).to_numpy())
        return np.column_stack(cols)

    x_fit = transform(fit_df)
    x_test = transform(test_df)

    test_ctry_unseen = int((~test_df["countryiso"].isin(country_map)).sum())
    test_loc_unseen = int((~test_df[location_col].isin(loc_map)).sum())
    test_races_total = int(test_df["raceid"].nunique())
    test_ctry_races_unseen = int(
        test_df.loc[~test_df["countryiso"].isin(country_map), "raceid"].nunique()
    )
    test_loc_races_unseen = int(
        test_df.loc[~test_df[location_col].isin(loc_map), "raceid"].nunique()
    )

    audit = {
        "countryiso": {
            "fit_unique": len(country_map),
            "unseen_rank": country_unseen,
            "test_rows": len(test_df),
            "test_unseen_rows": test_ctry_unseen,
            "test_unseen_pct": round(100.0 * test_ctry_unseen / len(test_df), 4),
            "test_races": test_races_total,
            "test_unseen_races": test_ctry_races_unseen,
        },
        location_col: {
            "fit_unique": len(loc_map),
            "unseen_rank": loc_unseen,
            "test_rows": len(test_df),
            "test_unseen_rows": test_loc_unseen,
            "test_unseen_pct": round(100.0 * test_loc_unseen / len(test_df), 4),
            "test_races": test_races_total,
            "test_unseen_races": test_loc_races_unseen,
        },
    }
    return x_fit, x_test, audit


def compute_error_metrics(race_ids: np.ndarray, err_min: np.ndarray) -> dict[str, float | int]:
    """Compute V2-locked metrics from (n_seeds, n_test) error array in minutes."""
    if err_min.ndim == 1:
        err_min = err_min[None, :]
    abs_err_per_record = np.abs(err_min).mean(axis=0)
    eq_race = float(pd.Series(abs_err_per_record).groupby(race_ids).mean().mean())
    seed_maes = np.abs(err_min).mean(axis=1)
    seed_sd = float(np.std(seed_maes, ddof=1)) if len(err_min) > 1 else 0.0
    return {
        "n_test": int(err_min.shape[1]),
        "races": int(pd.Series(race_ids).nunique()),
        "mae_minutes": float(abs_err_per_record.mean()),
        "rmse_minutes": float(np.sqrt(np.mean(err_min**2))),
        "bias_minutes": float(err_min.mean()),
        "p90_minutes": float(np.quantile(abs_err_per_record, 0.90)),
        "equal_race_mae_minutes": eq_race,
        "seed_sd_mae_minutes": seed_sd,
    }


def score_predictions(df_pred: pd.DataFrame) -> dict[str, float | int]:
    err_min = (
        df_pred["pred_finish_seconds"].to_numpy()
        - df_pred["actual_finish_seconds"].to_numpy()
    ) / 60.0
    return compute_error_metrics(df_pred["raceid"].to_numpy(), err_min)


def load_cached_predictions(
    pred_path: Path,
    location_col: str,
    unseen_mode: str,
) -> tuple[dict[tuple[str, str, int], pd.DataFrame], dict[tuple[str, str, int], float]]:
    """Load existing predictions_thuany.parquet only if config matches location_feature & unseen_mode."""
    cached: dict[tuple[str, str, int], pd.DataFrame] = {}
    timings: dict[tuple[str, str, int], float] = {}
    cfg_path = OUT_DIR / "config_thuany.json"
    if not cfg_path.is_file() or not pred_path.is_file():
        return cached, timings
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    gd = cfg.get("group_decisions", {})
    if gd.get("location_feature") != location_col or gd.get("unseen_mode") != unseen_mode:
        print(
            "Existing config differs from current location_feature/unseen_mode; ignoring cached parquet.",
            flush=True,
        )
        return cached, timings

    df_old = pd.read_parquet(pred_path)
    for (split, cp, seed), grp in df_old.groupby(["split", "checkpoint", "seed"], sort=False):
        cached[(str(split), str(cp), int(seed))] = grp.sort_values("resultid").reset_index(drop=True)

    by_seed_csv = OUT_DIR / "metrics_by_seed_thuany.csv"
    if by_seed_csv.is_file():
        df_s = pd.read_csv(by_seed_csv, keep_default_na=False)
        for _, r in df_s.iterrows():
            timings[(str(r["split"]), str(r["checkpoint"]), int(r["seed"]))] = float(r["fit_seconds"])
    return cached, timings


def prepare_period_splits(
    m: pd.DataFrame,
    period: str,
    location_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build fit and test splits matching V2 SHA-256 and filtering fit to verified location_id."""
    win = PERIODS[period]
    fit_all = m.loc[m["eventyear"].between(*win["fit"])].reset_index(drop=True)
    test_df = m.loc[m["eventyear"].between(*win["test"])].reset_index(drop=True)
    assert not set(fit_all["raceid"]).intersection(test_df["raceid"])
    exp = EXPECTED_COUNTS[period]
    assert (len(fit_all), fit_all["raceid"].nunique()) == exp["fit"], (period, len(fit_all))
    assert (len(test_df), test_df["raceid"].nunique()) == exp["test"], (period, len(test_df))
    assert sha256_ids(test_df["resultid"]) == exp["test_sha256"]

    if location_col == "location_id":
        if "location_id" not in fit_all.columns or "status" not in fit_all.columns:
            raise FileNotFoundError(
                f"Missing {RACE_LOC_PATH}. Run `python scripts/pull_supabase.py --location-only` first."
            )
        fit_df = fit_all.loc[fit_all["status"] == "verified"].reset_index(drop=True)
        assert (len(fit_df), fit_df["raceid"].nunique()) == exp["fit_verified"]
        assert not fit_df["location_id"].eq("").any()
        assert not test_df["location_id"].eq("").any()
    else:
        fit_df = fit_all
    return fit_df, test_df


def score_rq2_tiers(
    period: str,
    cp: str,
    test_df: pd.DataFrame,
    cp_err_min: list[np.ndarray],
    loc_tiers: pd.DataFrame,
    n_fit: int,
    fit_races: int,
    location_col: str,
    unseen_mode: str,
) -> list[dict]:
    """Score 3-seed predictions broken down by verified RQ2 location tiers from location_tiers.csv."""
    tier_ref = loc_tiers.loc[loc_tiers["evaluation"] == period, ["raceid", "tier", "status"]].copy()
    tier_ref["raceid"] = tier_ref["raceid"].astype("int64")
    race_to_tier = dict(zip(tier_ref["raceid"], tier_ref["tier"]))
    row_tiers = test_df["raceid"].map(race_to_tier)
    assert not row_tiers.isna().any(), f"Unmapped raceid in location_tiers.csv for Phase {period}"

    err_stack = np.stack(cp_err_min, axis=0)
    test_races = test_df["raceid"].to_numpy(dtype=np.int64)
    test_ids = test_df["resultid"]

    rows = []
    tier_specs = [("seen_fit", "scored_verified"), ("calibration_only", "scored_verified"), ("new", "scored_verified")]
    if (row_tiers == "unverified").any():
        tier_specs.append(("unverified", "excluded_from_verified_rq2"))
    tier_specs.append(("verified_overall", "scored_verified_overall"))

    for tier_name, rq2_status in tier_specs:
        if tier_name == "verified_overall":
            mask = (row_tiers != "unverified").to_numpy()
        else:
            mask = (row_tiers == tier_name).to_numpy()
        sub_scores = compute_error_metrics(test_races[mask], err_stack[:, mask])
        rows.append(
            {
                "split": period,
                "checkpoint": cp,
                "model": "RF_Thuany",
                "location_feature": location_col,
                "unseen_mode": unseen_mode,
                "tier": tier_name,
                "rq2_status": rq2_status,
                "n_fit": int(n_fit),
                "fit_races": int(fit_races),
                **sub_scores,
                "id_sha256": sha256_ids(test_ids.loc[mask]),
            }
        )
    return rows


def train_and_evaluate(
    seeds: list[int],
    n_jobs: int,
    reuse_existing: bool,
    location_col: str,
    unseen_mode: str,
) -> None:
    t0 = time.time()
    print(f"Loading locked cohort from data/dao/ (location_col={location_col}, unseen={unseen_mode})...", flush=True)
    m = load_locked_cohort()
    print(f"Loaded {len(m):,} post-QC records across {m.raceid.nunique():,} races.", flush=True)

    # Verify exact match with V2 SHA-256 and counts
    ci_ref = pd.read_csv(V2_CI_PATH, keep_default_na=False)
    for period in PERIODS:
        fit_df, test_df = prepare_period_splits(m, period, location_col)
        actual_sha = sha256_ids(test_df["resultid"])
        ref_sha = ci_ref.loc[ci_ref["evaluation"] == period, "id_sha256"].iloc[0]
        assert actual_sha == ref_sha
        print(
            f"Verified Phase {period}: fit={len(fit_df):,} ({fit_df.raceid.nunique()} races), "
            f"test={len(test_df):,} ({test_df.raceid.nunique()} races), SHA={actual_sha[:12]}...",
            flush=True,
        )

    loc_tiers = pd.read_csv(LOC_TIERS_PATH, keep_default_na=False) if LOC_TIERS_PATH.is_file() else pd.DataFrame()
    pred_path = OUT_DIR / "predictions_thuany.parquet"
    cached_preds: dict[tuple[str, str, int], pd.DataFrame] = {}
    cached_timings: dict[tuple[str, str, int], float] = {}
    if reuse_existing:
        cached_preds, cached_timings = load_cached_predictions(pred_path, location_col, unseen_mode)
        if cached_preds:
            print(f"Loaded {len(cached_preds)} cached prediction slices for reuse check.", flush=True)

    seed_label = ",".join(str(s) for s in seeds)
    seed_rows = []
    metrics_rows = []
    rq2_rows = []
    rank_audit_rows = []
    pred_frames = []

    for period in PERIODS:
        fit_df, test_df = prepare_period_splits(m, period, location_col)
        y_fit = fit_df["finishtime"].to_numpy(dtype=np.float64)
        y_test = test_df["finishtime"].to_numpy(dtype=np.float64)
        test_ids = test_df["resultid"].to_numpy(dtype=np.int64)
        test_races = test_df["raceid"].to_numpy(dtype=np.int64)

        for cp, split_cols in CHECKPOINTS.items():
            x_fit, x_test, audit = build_features(
                fit_df, test_df, split_cols, location_col=location_col, unseen_mode=unseen_mode
            )
            if cp == "C0":
                for feat_name, stats in audit.items():
                    rank_audit_rows.append({"split": period, "feature": feat_name, **stats})

            cp_err_min = []
            cp_fit_seconds = []
            for seed in seeds:
                t_seed = time.time()
                cache_key = (period, cp, seed)
                cached_df = cached_preds.get(cache_key)
                reused = False
                if cached_df is not None and len(cached_df) == len(test_df):
                    ids_ok = np.array_equal(cached_df["resultid"].to_numpy(dtype=np.int64), test_ids)
                    races_ok = np.array_equal(cached_df["raceid"].to_numpy(dtype=np.int64), test_races)
                    actual_ok = np.array_equal(cached_df["actual_finish_seconds"].to_numpy(dtype=np.float64), y_test)
                    preds_arr = cached_df["pred_finish_seconds"].to_numpy(dtype=np.float64)
                    if ids_ok and races_ok and actual_ok and np.isfinite(preds_arr).all():
                        preds = preds_arr
                        reused = True

                if reused:
                    elapsed = cached_timings.get(cache_key, 0.0)
                    print(
                        f"Reusing cached RF_Thuany | Phase {period} | {cp} | seed={seed} "
                        f"(recorded fit_seconds={elapsed:.1f}s)",
                        flush=True,
                    )
                else:
                    rf_kw = {**RF_BASE_PARAMS, "random_state": seed, "n_jobs": n_jobs}
                    print(
                        f"Training RF_Thuany | Phase {period} | {cp} | seed={seed} | "
                        f"loc={location_col} | unseen={unseen_mode} | X_fit={x_fit.shape} ...",
                        flush=True,
                    )
                    rf = RandomForestRegressor(**rf_kw)
                    rf.fit(x_fit, y_fit)
                    preds = rf.predict(x_test)
                    del rf
                    gc.collect()
                    elapsed = time.time() - t_seed

                assert len(preds) == len(test_df) and np.isfinite(preds).all()
                out_df = pd.DataFrame(
                    {
                        "resultid": test_ids,
                        "raceid": test_races,
                        "eventyear": test_df["eventyear"].to_numpy(dtype=np.int64),
                        "split": period,
                        "checkpoint": cp,
                        "model": "RF_Thuany",
                        "seed": int(seed),
                        "pred_finish_seconds": preds.astype(np.float64),
                        "actual_finish_seconds": y_test,
                    }
                )
                pred_frames.append(out_df)

                err_seed = (preds.astype(np.float64) - y_test) / 60.0
                cp_err_min.append(err_seed)
                cp_fit_seconds.append(elapsed)
                seed_scores = compute_error_metrics(test_races, err_seed)
                seed_rows.append(
                    {
                        "split": period,
                        "checkpoint": cp,
                        "model": "RF_Thuany",
                        "location_feature": location_col,
                        "unseen_mode": unseen_mode,
                        "seed": int(seed),
                        "n_fit": int(len(fit_df)),
                        "fit_races": int(fit_df["raceid"].nunique()),
                        **{k: v for k, v in seed_scores.items() if k != "seed_sd_mae_minutes"},
                        "id_sha256": EXPECTED_COUNTS[period]["test_sha256"],
                        "fit_seconds": round(elapsed, 2),
                    }
                )
                print(
                    f"  -> Phase {period} {cp} seed={seed}: MAE={seed_scores['mae_minutes']:.4f} min, "
                    f"RMSE={seed_scores['rmse_minutes']:.4f} min, Bias={seed_scores['bias_minutes']:+.4f} min, "
                    f"P90={seed_scores['p90_minutes']:.4f} min ({elapsed:.1f}s)",
                    flush=True,
                )

            del x_fit, x_test
            gc.collect()

            agg_scores = compute_error_metrics(test_races, np.stack(cp_err_min, axis=0))
            metrics_rows.append(
                {
                    "split": period,
                    "checkpoint": cp,
                    "model": "RF_Thuany",
                    "location_feature": location_col,
                    "unseen_mode": unseen_mode,
                    "seeds": seed_label,
                    "n_seeds": len(seeds),
                    "n_fit": int(len(fit_df)),
                    "fit_races": int(fit_df["raceid"].nunique()),
                    **agg_scores,
                    "id_sha256": EXPECTED_COUNTS[period]["test_sha256"],
                    "mean_fit_seconds": round(float(np.mean(cp_fit_seconds)), 2),
                }
            )
            if not loc_tiers.empty:
                rq2_rows.extend(
                    score_rq2_tiers(
                        period=period,
                        cp=cp,
                        test_df=test_df,
                        cp_err_min=cp_err_min,
                        loc_tiers=loc_tiers,
                        n_fit=len(fit_df),
                        fit_races=fit_df["raceid"].nunique(),
                        location_col=location_col,
                        unseen_mode=unseen_mode,
                    )
                )
            print(
                f"  => Phase {period} {cp} ({len(seeds)}-seed): MAE={agg_scores['mae_minutes']:.4f} min, "
                f"seed_sd={agg_scores['seed_sd_mae_minutes']:.4f} min, RMSE={agg_scores['rmse_minutes']:.4f} min, "
                f"Bias={agg_scores['bias_minutes']:+.4f} min, P90={agg_scores['p90_minutes']:.4f} min",
                flush=True,
            )

    # Save parquet predictions
    all_preds = pd.concat(pred_frames, ignore_index=True)
    tmp_pred = pred_path.with_name(pred_path.name + ".tmp")
    table = pa.Table.from_pandas(all_preds, preserve_index=False)
    pq.write_table(
        table,
        tmp_pred,
        compression="zstd",
        use_dictionary=["split", "checkpoint", "model", "seed", "raceid", "eventyear"],
        column_encoding={"resultid": "DELTA_BINARY_PACKED"},
    )
    tmp_pred.replace(pred_path)

    # Save seed-level, aggregated metrics, RQ2 tiers, rank audit & checkpoint deltas
    metrics_df = pd.DataFrame(metrics_rows)
    seed_df = pd.DataFrame(seed_rows)
    delta_rows = []
    for period in ["I", "II"]:
        sub = metrics_df.loc[metrics_df["split"] == period].set_index("checkpoint")
        for a, b in [("C0", "C1"), ("C1", "C2"), ("C0", "C2")]:
            delta_rows.append(
                {
                    "split": period,
                    "transition": f"{a} -> {b}",
                    "mae_from": float(sub.loc[a, "mae_minutes"]),
                    "mae_to": float(sub.loc[b, "mae_minutes"]),
                    "delta_mae_minutes": float(sub.loc[b, "mae_minutes"] - sub.loc[a, "mae_minutes"]),
                    "reduction_minutes": float(sub.loc[a, "mae_minutes"] - sub.loc[b, "mae_minutes"]),
                    "reduction_pct": float(
                        100.0 * (sub.loc[a, "mae_minutes"] - sub.loc[b, "mae_minutes"]) / sub.loc[a, "mae_minutes"]
                    ),
                }
            )
    pd.DataFrame(delta_rows).to_csv(OUT_DIR / "checkpoint_deltas_thuany.csv", index=False, encoding="utf-8-sig")
    seed_df.to_csv(OUT_DIR / "metrics_by_seed_thuany.csv", index=False, encoding="utf-8-sig")
    metrics_df.to_csv(OUT_DIR / "metrics_thuany.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rank_audit_rows).to_csv(OUT_DIR / "rank_audit.csv", index=False, encoding="utf-8-sig")
    if rq2_rows:
        pd.DataFrame(rq2_rows).to_csv(OUT_DIR / "rq2_tiers_thuany.csv", index=False, encoding="utf-8-sig")

    # Compare against V2 tables_rq1_final.csv (noting V2 reference is currently on verbatim eventlocation)
    v2 = pd.read_csv(V2_RQ1_PATH, keep_default_na=False)
    build_comparison_vs_v2(
        metrics_df=metrics_df,
        v2_df=v2,
        location_col=location_col,
        v2_location_feature="eventlocation_verbatim_locked",
    ).to_csv(OUT_DIR / "comparison_vs_v2.csv", index=False, encoding="utf-8-sig")

    lock_meta = json.loads(LOC_LOCK_PATH.read_text(encoding="utf-8")) if LOC_LOCK_PATH.is_file() else {}
    config = {
        "task": "Thuany et al. (2025) Random Forest Baseline + Group C1/C2 Extensions (Verified location_id)",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "aligned_with": "IRONMAN_70_3_GiaHoi/requirements.txt (pandas==3.0.3, scikit-learn==1.9.0)",
        },
        "from_thuany_2025": {
            "algorithm": "RandomForestRegressor",
            "n_estimators": 400,
            "c0_features": [
                "gender (M=1, F=0)",
                "ageband (lower bound)",
                "countryiso (desc freq rank)",
                f"{location_col} (desc freq rank)",
            ],
            "target": "finishtime (seconds; evaluated in minutes)",
            "note": "Verified directly in Thuany et al. (2025) PDF: Table 1 (p. 4) lists Nbr. Estimators=400 and Feature Importance strictly over 4 predictors (Event Location 0.33, Country 0.31, Sex 0.22, Age group 0.14); eventyear is excluded from modeling (p. 3). Original ranks are 0-indexed (Figs. 6-9, pp. 6-8) over 183 physical locations (pp. 4-5), fit on full 2004-2020 cohort without out-of-period split or published max_depth/min_samples_leaf/random_state.",
        },
        "group_decisions": {
            "rf_hyperparameters": {**RF_BASE_PARAMS, "n_jobs": n_jobs},
            "seeds": list(seeds),
            "metric_aggregation": "Exact V2 score_locked.py protocol: per-record mean |err_seed|, pooled RMSE across seeds, ddof=1 SD across seed MAEs",
            "location_feature": location_col,
            "unseen_mode": unseen_mode,
            "unseen_category_rule": (
                "Fit frequency rank (1=most frequent) strictly on verified fit split; assign unseen test categories max_rank+1 (tail rank outside 1..K to avoid rank-0 collision with rank-1 flagship venues)"
                if unseen_mode == "max_rank_plus_1"
                else "Fit frequency rank (1=most frequent) strictly on fit split; assign unseen test categories 0"
            ),
            "location_map_lock": lock_meta,
            "fit_verified_filter": (
                "Filtered fit split to status=='verified' (excludes raceid=91 Port Macquarie 2011, 871 rows, empty location_id); test split preserves exact V2 SHA-256 while RQ2 tier table separates unverified raceid=980 (Lahti 2023, 6,047 rows)."
                if location_col == "location_id"
                else "No verified filter applied (verbatim eventlocation)."
            ),
            "eventyear": "Excluded (following Thuany C0 specification)",
            "c1_c2_extensions": "Group extension adding SwimTime (C1) and SwimTime+BikeTime (C2) with identical RF config and fit-only background rank rules",
            "evaluation_splits": PERIODS,
            "cohort_and_qc": "Identical V2 cohort (Age-Group, M/F, 18-74, finite positive Swim/Bike/Finish, Namibia NA preserved, FinishTime > SwimTime + BikeTime)",
        },
        "total_runtime_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "config_thuany.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"All done in {time.time() - t0:.1f}s!", flush=True)


def build_comparison_vs_v2(
    metrics_df: pd.DataFrame,
    v2_df: pd.DataFrame,
    location_col: str,
    v2_location_feature: str = "eventlocation_verbatim_locked",
) -> pd.DataFrame:
    """Build per-split/checkpoint comparison table against V2 tables_rq1_final.csv."""
    comp_rows = []
    for _, row in metrics_df.iterrows():
        p, cp, t_mae = row["split"], row["checkpoint"], float(row["mae_minutes"])
        sub_v2 = v2_df.loc[(v2_df["evaluation"] == p) & (v2_df["checkpoint"] == cp)]
        for _, vr in sub_v2.iterrows():
            if vr["model"] in {"B0", "B1"}:
                continue
            v2_mae = float(vr["mae_minutes"])
            diff = v2_mae - t_mae  # negative means V2 is better (lower MAE)
            comp_rows.append(
                {
                    "split": p,
                    "checkpoint": cp,
                    "n_test": int(row["n_test"]),
                    "races": int(row["races"]),
                    "rf_thuany_location_feature": location_col,
                    "rf_thuany_mae": t_mae,
                    "v2_model": vr["model"],
                    "v2_location_feature": v2_location_feature,
                    "v2_mae": v2_mae,
                    "v2_minus_thuany_minutes": float(diff),
                    "thuany_minus_v2_minutes": float(-diff),
                    "v2_skill_over_thuany_pct": float(100.0 * (t_mae - v2_mae) / t_mae),
                    "rf_thuany_rmse": float(row["rmse_minutes"]),
                    "v2_rmse": float(vr["rmse_minutes"]),
                    "rf_thuany_bias": float(row["bias_minutes"]),
                    "v2_bias": float(vr["bias_minutes"]),
                    "rf_thuany_seed_sd_mae_minutes": float(row["seed_sd_mae_minutes"]),
                    "v2_seed_sd_mae_minutes": float(vr["seed_sd_mae_minutes"]),
                }
            )
    return pd.DataFrame(comp_rows)


def refresh_comparison(v2_location_feature: str) -> None:
    """Recompute comparison_vs_v2.csv from metrics_thuany.csv and V2 tables_rq1_final.csv without retraining."""
    cfg = json.loads((OUT_DIR / "config_thuany.json").read_text(encoding="utf-8"))
    location_col = cfg["group_decisions"]["location_feature"]
    metrics_df = pd.read_csv(OUT_DIR / "metrics_thuany.csv", keep_default_na=False)
    v2_df = pd.read_csv(V2_RQ1_PATH, keep_default_na=False)
    comp_df = build_comparison_vs_v2(
        metrics_df=metrics_df,
        v2_df=v2_df,
        location_col=location_col,
        v2_location_feature=v2_location_feature,
    )
    comp_df.to_csv(OUT_DIR / "comparison_vs_v2.csv", index=False, encoding="utf-8-sig")
    print(
        f"Refreshed comparison_vs_v2.csv ({len(comp_df)} rows, v2_location_feature={v2_location_feature}).",
        flush=True,
    )
    validate_outputs()


def validate_outputs() -> None:
    """Validate committed Thuany baseline CSVs and config without needing external data/dao/."""
    required = [
        "config_thuany.json",
        "metrics_thuany.csv",
        "metrics_by_seed_thuany.csv",
        "rq2_tiers_thuany.csv",
        "checkpoint_deltas_thuany.csv",
        "comparison_vs_v2.csv",
        "rank_audit.csv",
        "c0_diagnostics.csv",
        "c1_unseen_diagnostics.csv",
    ]
    missing = [name for name in required if not (OUT_DIR / name).is_file()]
    assert not missing, f"Missing required files: {missing}"

    cfg = json.loads((OUT_DIR / "config_thuany.json").read_text(encoding="utf-8"))
    gd = cfg["group_decisions"]
    seeds = [int(s) for s in gd["seeds"]]
    assert seeds == list(DEFAULT_SEEDS), f"Expected 3-seed protocol {list(DEFAULT_SEEDS)}, got {seeds}"
    location_feature = gd.get("location_feature", "eventlocation")
    fit_key = "fit_verified" if location_feature == "location_id" else "fit"

    ci_ref = pd.read_csv(V2_CI_PATH, keep_default_na=False)
    v2 = pd.read_csv(V2_RQ1_PATH, keep_default_na=False)
    metrics_df = pd.read_csv(OUT_DIR / "metrics_thuany.csv", keep_default_na=False)
    seed_df = pd.read_csv(OUT_DIR / "metrics_by_seed_thuany.csv", keep_default_na=False)
    rq2_df = pd.read_csv(OUT_DIR / "rq2_tiers_thuany.csv", keep_default_na=False)
    deltas_df = pd.read_csv(OUT_DIR / "checkpoint_deltas_thuany.csv", keep_default_na=False)
    comp_df = pd.read_csv(OUT_DIR / "comparison_vs_v2.csv", keep_default_na=False)
    audit_df = pd.read_csv(OUT_DIR / "rank_audit.csv", keep_default_na=False)
    c0_df = pd.read_csv(OUT_DIR / "c0_diagnostics.csv", keep_default_na=False)
    c1_df = pd.read_csv(OUT_DIR / "c1_unseen_diagnostics.csv", keep_default_na=False)

    # 1. metrics_thuany.csv checks
    assert len(metrics_df) == 6
    assert (metrics_df["n_seeds"].astype(int) == len(seeds)).all()
    assert (metrics_df["seeds"] == ",".join(str(s) for s in seeds)).all()
    assert (metrics_df["location_feature"] == location_feature).all()
    for _, row in metrics_df.iterrows():
        p = row["split"]
        exp = EXPECTED_COUNTS[p]
        assert (int(row["n_fit"]), int(row["fit_races"])) == exp[fit_key]
        assert (int(row["n_test"]), int(row["races"])) == exp["test"]
        assert row["id_sha256"] == exp["test_sha256"]
        ref_sha = ci_ref.loc[ci_ref["evaluation"] == p, "id_sha256"].iloc[0]
        assert row["id_sha256"] == ref_sha

    # 2. metrics_by_seed_thuany.csv consistency with metrics_thuany.csv
    assert len(seed_df) == 6 * len(seeds)
    for _, row in metrics_df.iterrows():
        sub = seed_df.loc[(seed_df["split"] == row["split"]) & (seed_df["checkpoint"] == row["checkpoint"])]
        assert sorted(sub["seed"].astype(int).tolist()) == sorted(seeds)
        exp_sd = float(np.std(sub["mae_minutes"].to_numpy(dtype=float), ddof=1))
        exp_bias = float(np.mean(sub["bias_minutes"].to_numpy(dtype=float)))
        exp_rmse = float(np.sqrt(np.mean(sub["rmse_minutes"].to_numpy(dtype=float) ** 2)))
        assert np.isclose(float(row["seed_sd_mae_minutes"]), exp_sd, atol=1e-12, rtol=0)
        assert np.isclose(float(row["bias_minutes"]), exp_bias, atol=1e-12, rtol=0)
        assert np.isclose(float(row["rmse_minutes"]), exp_rmse, atol=1e-12, rtol=0)

    # 3. rq2_tiers_thuany.csv consistency
    assert len(rq2_df) == 27
    m_idx = metrics_df.set_index(["split", "checkpoint"])
    for p in ["I", "II"]:
        for cp in CHECKPOINTS:
            sub = rq2_df.loc[(rq2_df["split"] == p) & (rq2_df["checkpoint"] == cp)].set_index("tier")
            ver_sum = int(sub.loc[["seen_fit", "calibration_only", "new"], "n_test"].astype(int).sum())
            ver_races = int(sub.loc[["seen_fit", "calibration_only", "new"], "races"].astype(int).sum())
            assert ver_sum == int(sub.loc["verified_overall", "n_test"])
            assert ver_races == int(sub.loc["verified_overall", "races"])
            unver_rows = int(sub.loc["unverified", "n_test"]) if "unverified" in sub.index else 0
            unver_races = int(sub.loc["unverified", "races"]) if "unverified" in sub.index else 0
            assert (ver_sum + unver_rows, ver_races + unver_races) == EXPECTED_COUNTS[p]["test"]
            if p == "I":
                mr = m_idx.loc[(p, cp)]
                vo = sub.loc["verified_overall"]
                for k in ["mae_minutes", "rmse_minutes", "bias_minutes", "p90_minutes", "equal_race_mae_minutes", "seed_sd_mae_minutes"]:
                    assert np.isclose(float(vo[k]), float(mr[k]), atol=1e-12, rtol=0)
                assert vo["id_sha256"] == mr["id_sha256"]

    # 4. checkpoint_deltas_thuany.csv arithmetic
    assert len(deltas_df) == 6
    for _, dr in deltas_df.iterrows():
        a, b = [x.strip() for x in dr["transition"].split("->")]
        mae_a = float(m_idx.loc[(dr["split"], a), "mae_minutes"])
        mae_b = float(m_idx.loc[(dr["split"], b), "mae_minutes"])
        assert np.isclose(float(dr["mae_from"]), mae_a, atol=1e-12, rtol=0)
        assert np.isclose(float(dr["mae_to"]), mae_b, atol=1e-12, rtol=0)
        assert np.isclose(float(dr["delta_mae_minutes"]), mae_b - mae_a, atol=1e-12, rtol=0)
        assert np.isclose(float(dr["reduction_minutes"]), mae_a - mae_b, atol=1e-12, rtol=0)
        assert np.isclose(float(dr["reduction_pct"]), 100.0 * (mae_a - mae_b) / mae_a, atol=1e-12, rtol=0)

    # 5. comparison_vs_v2.csv internal arithmetic + sync check against V2 tables_rq1_final.csv
    v2_sub = v2.loc[~v2["model"].isin({"B0", "B1"})]
    assert len(comp_df) == len(v2_sub)
    v2_idx = v2_sub.set_index(["evaluation", "checkpoint", "model"])
    v2_stale = False
    for _, cr in comp_df.iterrows():
        mr = m_idx.loc[(cr["split"], cr["checkpoint"])]
        t_mae = float(mr["mae_minutes"])
        c_v2_mae = float(cr["v2_mae"])
        assert int(cr["n_test"]) == int(mr["n_test"])
        assert int(cr["races"]) == int(mr["races"])
        assert np.isclose(float(cr["rf_thuany_mae"]), t_mae, atol=1e-12, rtol=0)
        assert np.isclose(float(cr["v2_minus_thuany_minutes"]), c_v2_mae - t_mae, atol=1e-12, rtol=0)
        assert np.isclose(float(cr["thuany_minus_v2_minutes"]), t_mae - c_v2_mae, atol=1e-12, rtol=0)
        assert np.isclose(float(cr["v2_skill_over_thuany_pct"]), 100.0 * (t_mae - c_v2_mae) / t_mae, atol=1e-12, rtol=0)
        assert np.isclose(float(cr["rf_thuany_rmse"]), float(mr["rmse_minutes"]), atol=1e-12, rtol=0)
        assert np.isclose(float(cr["rf_thuany_bias"]), float(mr["bias_minutes"]), atol=1e-12, rtol=0)
        assert np.isclose(float(cr["rf_thuany_seed_sd_mae_minutes"]), float(mr["seed_sd_mae_minutes"]), atol=1e-12, rtol=0)

        vr = v2_idx.loc[(cr["split"], cr["checkpoint"], cr["v2_model"])]
        if not (
            int(cr["n_test"]) == int(vr["rows"])
            and int(cr["races"]) == int(vr["races"])
            and np.isclose(c_v2_mae, float(vr["mae_minutes"]), atol=1e-12, rtol=0)
            and np.isclose(float(cr["v2_rmse"]), float(vr["rmse_minutes"]), atol=1e-12, rtol=0)
            and np.isclose(float(cr["v2_bias"]), float(vr["bias_minutes"]), atol=1e-12, rtol=0)
            and np.isclose(float(cr["v2_seed_sd_mae_minutes"]), float(vr["seed_sd_mae_minutes"]), atol=1e-12, rtol=0)
        ):
            v2_stale = True
    if v2_stale:
        print(
            "NOTICE: V2 tables_rq1_final.csv differs from comparison_vs_v2.csv; "
            "run `python thuany_baseline/run_thuany_baseline.py --refresh-comparison "
            "--v2-location-feature location_id` to sync.",
            flush=True,
        )

    # 6. rank_audit.csv hygiene (zero blank strings or NaNs)
    assert len(audit_df) == 4
    assert not audit_df.eq("").any().any(), "Blank cell found in rank_audit.csv"
    assert set(audit_df["feature"]) == {"countryiso", location_feature}
    assert audit_df["test_races"].astype(int).gt(0).all()
    assert audit_df["test_unseen_races"].astype(int).ge(0).all()

    # 7. Diagnostics presence
    assert len(c0_df) == 20
    assert set(c0_df["location_feature"]) == {"eventlocation", "location_id"}
    assert len(c1_df) == 8
    assert set(c1_df["unseen_mode"]) == {"zero", "max_rank_plus_1"}
    assert set(c1_df["location_feature"]) == {"eventlocation", "location_id"}

    # 8. Optional local parquet re-score check if predictions_thuany.parquet exists
    pred_path = OUT_DIR / "predictions_thuany.parquet"
    if pred_path.is_file():
        preds = pd.read_parquet(pred_path)
        expected_rows = len(seeds) * (EXPECTED_COUNTS["I"]["test"][0] + EXPECTED_COUNTS["II"]["test"][0]) * 3
        assert len(preds) == expected_rows, f"Expected {expected_rows} rows, got {len(preds)}"
        assert not preds.isna().any().any()
        for (p, cp), mr in m_idx.iterrows():
            sub_p = preds.loc[(preds["split"] == p) & (preds["checkpoint"] == cp)]
            sub_p = sub_p.sort_values(["seed", "resultid"])
            seed_arrays = []
            race_ids = None
            for seed in seeds:
                sg = sub_p.loc[sub_p["seed"] == seed]
                assert len(sg) == int(mr["n_test"])
                if race_ids is None:
                    race_ids = sg["raceid"].to_numpy(dtype=np.int64)
                err_min = (sg["pred_finish_seconds"].to_numpy() - sg["actual_finish_seconds"].to_numpy()) / 60.0
                seed_arrays.append(err_min)
            re_agg = compute_error_metrics(race_ids, np.stack(seed_arrays, axis=0))
            for k in ["mae_minutes", "rmse_minutes", "bias_minutes", "p90_minutes", "equal_race_mae_minutes", "seed_sd_mae_minutes"]:
                assert np.isclose(float(mr[k]), float(re_agg[k]), atol=1e-12, rtol=0), (p, cp, k)
        print("Validated predictions_thuany.parquet exact match against committed CSVs.", flush=True)

    print("PASS: --validate-only verified all committed Thuany baseline CSVs, RQ2 tiers, V2 alignments, and diagnostics.", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run or validate the RF_Thuany baseline evaluation.")
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated random seeds (default: 42,2026,31415 matching V2).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=DEFAULT_N_JOBS,
        help=f"Worker threads for RandomForestRegressor (default: {DEFAULT_N_JOBS}).",
    )
    parser.add_argument(
        "--location-col",
        choices=["location_id", "eventlocation"],
        default="location_id",
        help="Location column to frequency-rank (default: location_id from race_location_map_verified.csv).",
    )
    parser.add_argument(
        "--unseen-mode",
        choices=["max_rank_plus_1", "zero"],
        default="max_rank_plus_1",
        help="Rank sentinel assigned to unseen test categories (default: max_rank_plus_1).",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse matching verified slices from existing predictions_thuany.parquet instead of retraining.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate committed CSVs and config without requiring IRONMAN_70_3_GiaHoi/data/dao/.",
    )
    parser.add_argument(
        "--refresh-comparison",
        action="store_true",
        help="Recompute comparison_vs_v2.csv from metrics_thuany.csv and tables_rq1_final.csv (<1s, no training).",
    )
    parser.add_argument(
        "--v2-location-feature",
        default="eventlocation_verbatim_locked",
        help="Label recorded in comparison_vs_v2.csv for V2 location feature when refreshing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.refresh_comparison:
        refresh_comparison(v2_location_feature=args.v2_location_feature)
        return
    if args.validate_only:
        validate_outputs()
        return
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("At least one seed must be specified via --seeds.")
    train_and_evaluate(
        seeds=seeds,
        n_jobs=args.n_jobs,
        reuse_existing=args.reuse_existing,
        location_col=args.location_col,
        unseen_mode=args.unseen_mode,
    )


if __name__ == "__main__":
    main()

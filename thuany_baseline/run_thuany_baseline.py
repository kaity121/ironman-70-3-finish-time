"""Independent reimplementation of the Thuany et al. (2025) Random Forest baseline
with C1 (+SwimTime) and C2 (+SwimTime, +BikeTime) group extensions evaluated on
the locked V2 Phase I and Phase II cohorts.
"""

from __future__ import annotations

import gc
import hashlib
import json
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
        "test": (125912, 127),
        "test_sha256": "5fa6eecef84a25bcced78e5e99ac528ca45f3b4ea53047b5a28e517a43f8d56b",
    },
    "II": {
        "fit": (697267, 643),
        "test": (329366, 258),
        "test_sha256": "1768a6cff9155648d155f82e9ba0d67ec494e12c63e533fe8f5989fb97372893",
    },
}

CHECKPOINTS = {
    "C0": [],
    "C1": ["swimtime"],
    "C2": ["swimtime", "biketime"],
}

RF_PARAMS = {
    "n_estimators": 400,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 1.0,
    "random_state": 42,
    "n_jobs": 8,
}


def sha256_ids(series: pd.Series) -> str:
    arr = np.sort(series.to_numpy(dtype="<i8"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def load_locked_cohort() -> pd.DataFrame:
    """Load DAO tables and apply the exact V2 cohort selection & QC113 rules."""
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
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, int | float]]]:
    """Build Thuany-style encoded features using fit-only frequency ranks (unseen=0)."""
    country_map, _ = fit_freq_rank_map(fit_df["countryiso"])
    loc_map, _ = fit_freq_rank_map(fit_df["eventlocation"])
    country_unseen = 0
    loc_unseen = 0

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
            frame["eventlocation"]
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
    test_loc_unseen = int((~test_df["eventlocation"].isin(loc_map)).sum())
    test_loc_races_total = int(test_df["raceid"].nunique())
    test_loc_races_unseen = int(
        test_df.loc[~test_df["eventlocation"].isin(loc_map), "raceid"].nunique()
    )

    audit = {
        "countryiso": {
            "fit_unique": len(country_map),
            "unseen_rank": country_unseen,
            "test_rows": len(test_df),
            "test_unseen_rows": test_ctry_unseen,
            "test_unseen_pct": round(100.0 * test_ctry_unseen / len(test_df), 4),
        },
        "eventlocation": {
            "fit_unique": len(loc_map),
            "unseen_rank": loc_unseen,
            "test_rows": len(test_df),
            "test_unseen_rows": test_loc_unseen,
            "test_unseen_pct": round(100.0 * test_loc_unseen / len(test_df), 4),
            "test_races": test_loc_races_total,
            "test_unseen_races": test_loc_races_unseen,
        },
    }
    return x_fit, x_test, audit


def score_predictions(df_pred: pd.DataFrame) -> dict[str, float | int]:
    err_min = (
        df_pred["pred_finish_seconds"].to_numpy()
        - df_pred["actual_finish_seconds"].to_numpy()
    ) / 60.0
    abs_err = np.abs(err_min)
    eq_race = float(
        pd.Series(abs_err).groupby(df_pred["raceid"].to_numpy()).mean().mean()
    )
    return {
        "n_test": int(len(df_pred)),
        "races": int(df_pred["raceid"].nunique()),
        "mae_minutes": float(abs_err.mean()),
        "rmse_minutes": float(np.sqrt(np.mean(err_min**2))),
        "bias_minutes": float(err_min.mean()),
        "p90_minutes": float(np.quantile(abs_err, 0.90)),
        "equal_race_mae_minutes": eq_race,
    }


def main() -> None:
    t0 = time.time()
    print("Loading locked cohort from data/dao/...", flush=True)
    m = load_locked_cohort()
    print(f"Loaded {len(m):,} post-QC records across {m.raceid.nunique():,} races.", flush=True)

    # Verify exact match with V2 SHA-256 and counts
    ci_ref = pd.read_csv(V2_CI_PATH)
    for period, win in PERIODS.items():
        fit_df = m.loc[m["eventyear"].between(*win["fit"])].reset_index(drop=True)
        test_df = m.loc[m["eventyear"].between(*win["test"])].reset_index(drop=True)
        assert not set(fit_df["raceid"]).intersection(test_df["raceid"])
        exp = EXPECTED_COUNTS[period]
        assert (len(fit_df), fit_df["raceid"].nunique()) == exp["fit"], (period, len(fit_df))
        assert (len(test_df), test_df["raceid"].nunique()) == exp["test"], (period, len(test_df))
        actual_sha = sha256_ids(test_df["resultid"])
        assert actual_sha == exp["test_sha256"], (period, actual_sha)
        ref_sha = ci_ref.loc[ci_ref["evaluation"] == period, "id_sha256"].iloc[0]
        assert actual_sha == ref_sha
        print(
            f"Verified Phase {period}: fit={len(fit_df):,} ({fit_df.raceid.nunique()} races), "
            f"test={len(test_df):,} ({test_df.raceid.nunique()} races), SHA={actual_sha[:12]}...",
            flush=True,
        )

    metrics_rows = []
    rank_audit_rows = []
    pred_frames = []

    for period, win in PERIODS.items():
        fit_df = m.loc[m["eventyear"].between(*win["fit"])].reset_index(drop=True)
        test_df = m.loc[m["eventyear"].between(*win["test"])].reset_index(drop=True)
        y_fit = fit_df["finishtime"].to_numpy(dtype=np.float64)

        for cp, split_cols in CHECKPOINTS.items():
            t_cp = time.time()
            x_fit, x_test, audit = build_features(fit_df, test_df, split_cols)

            if cp == "C0":
                for feat_name, stats in audit.items():
                    rank_audit_rows.append({"split": period, "feature": feat_name, **stats})

            print(
                f"Training RF_Thuany | Phase {period} | {cp} | X_fit={x_fit.shape} | "
                f"n_estimators={RF_PARAMS['n_estimators']} ...",
                flush=True,
            )
            rf = RandomForestRegressor(**RF_PARAMS)
            rf.fit(x_fit, y_fit)
            preds = rf.predict(x_test)

            del rf, x_fit, x_test
            gc.collect()

            assert len(preds) == len(test_df) and np.isfinite(preds).all()
            out_df = pd.DataFrame(
                {
                    "resultid": test_df["resultid"].to_numpy(dtype=np.int64),
                    "raceid": test_df["raceid"].to_numpy(dtype=np.int64),
                    "eventyear": test_df["eventyear"].to_numpy(dtype=np.int64),
                    "split": period,
                    "checkpoint": cp,
                    "model": "RF_Thuany",
                    "seed": int(RF_PARAMS["random_state"]),
                    "pred_finish_seconds": preds.astype(np.float64),
                    "actual_finish_seconds": test_df["finishtime"].to_numpy(dtype=np.float64),
                }
            )
            pred_frames.append(out_df)

            scores = score_predictions(out_df)
            elapsed = time.time() - t_cp
            metrics_rows.append(
                {
                    "split": period,
                    "checkpoint": cp,
                    "model": "RF_Thuany",
                    "seed": int(RF_PARAMS["random_state"]),
                    "n_fit": int(len(fit_df)),
                    "fit_races": int(fit_df["raceid"].nunique()),
                    **scores,
                    "id_sha256": EXPECTED_COUNTS[period]["test_sha256"],
                    "fit_seconds": round(elapsed, 2),
                }
            )
            print(
                f"  -> Phase {period} {cp}: MAE={scores['mae_minutes']:.4f} min, "
                f"RMSE={scores['rmse_minutes']:.4f} min, Bias={scores['bias_minutes']:+.4f} min, "
                f"P90={scores['p90_minutes']:.4f} min ({elapsed:.1f}s)",
                flush=True,
            )

    # Save parquet predictions
    all_preds = pd.concat(pred_frames, ignore_index=True)
    pred_path = OUT_DIR / "predictions_thuany.parquet"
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

    # Compute checkpoint deltas within RF_Thuany
    metrics_df = pd.DataFrame(metrics_rows)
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
    metrics_df.to_csv(OUT_DIR / "metrics_thuany.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rank_audit_rows).to_csv(OUT_DIR / "rank_audit.csv", index=False, encoding="utf-8-sig")

    # Compare against V2 tables_rq1_final.csv
    v2 = pd.read_csv(V2_RQ1_PATH)
    comp_rows = []
    for _, row in metrics_df.iterrows():
        p, cp, t_mae = row["split"], row["checkpoint"], row["mae_minutes"]
        sub_v2 = v2.loc[(v2["evaluation"] == p) & (v2["checkpoint"] == cp)]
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
                    "rf_thuany_mae": float(t_mae),
                    "v2_model": vr["model"],
                    "v2_mae": v2_mae,
                    "v2_minus_thuany_minutes": float(diff),
                    "thuany_minus_v2_minutes": float(-diff),
                    "v2_skill_over_thuany_pct": float(100.0 * (t_mae - v2_mae) / t_mae),
                    "rf_thuany_rmse": float(row["rmse_minutes"]),
                    "v2_rmse": float(vr["rmse_minutes"]),
                    "rf_thuany_bias": float(row["bias_minutes"]),
                    "v2_bias": float(vr["bias_minutes"]),
                }
            )
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "comparison_vs_v2.csv", index=False, encoding="utf-8-sig")

    # Save exact config & provenance
    config = {
        "task": "Thuany et al. (2025) Random Forest Baseline + Group C1/C2 Extensions",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "from_thuany_2025": {
            "algorithm": "RandomForestRegressor",
            "n_estimators": 400,
            "c0_features": ["gender (M=1, F=0)", "ageband (lower bound)", "countryiso (desc freq rank)", "eventlocation (desc freq rank)"],
            "target": "finishtime (seconds; evaluated in minutes)",
            "note": "Verified directly in Thuany et al. (2025) PDF: Table 1 (p. 4) lists Nbr. Estimators=400 and Feature Importance strictly over 4 predictors (Event Location 0.33, Country 0.31, Sex 0.22, Age group 0.14); eventyear is excluded from modeling (p. 3). Original ranks are 0-indexed (Figs. 6-9, pp. 6-8) over 183 physical locations (pp. 4-5), fit on full 2004-2020 cohort without out-of-period split or published max_depth/min_samples_leaf/random_state.",
        },
        "group_decisions": {
            "rf_hyperparameters": RF_PARAMS,
            "unseen_category_rule": "Fit frequency rank (1=most frequent) only on fit split; assign unseen test categories 0 (sentinel outside 1..K to avoid tail-rank artifact)",
            "eventlocation_field": "Verbatim eventlocation string from Races (race-title label, not physical city/region code)",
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


if __name__ == "__main__":
    main()

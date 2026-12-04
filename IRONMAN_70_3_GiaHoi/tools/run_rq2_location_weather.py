"""Re-run, verify, and visualize updated RQ2 experiments with Verified Location and ERA5 Weather.

Modes:
1. Standalone verification & figure generation (default, no large binaries required):
       python tools/run_rq2_location_weather.py
       python tools/run_rq2_location_weather.py --validate-only
   Recomputes all 4-way MAE, Delta MAE, and 10,000-replicate cluster-bootstrap nominal 95% CIs
   from the committed per-edition cluster sums (`rq2_four_way_paired_clusters.csv`), verifies
   consistency with PR #12 Branch 01 (location_id), PR #12 Branch 02 (ERA5), and PR #8 (EventName).

2. Full end-to-end CatBoost 1.2.10 retraining from PR #12 handoff package:
       python tools/run_rq2_location_weather.py --retrain --handoff-dir <path/to/Ban_giao_Thao_RQ2_CatBoost_diem>
   Verifies SHA-256 of locked handoff inputs, trains all 4 configurations (F2, F2+Location,
   F2+ERA5, F2+Location+ERA5) x 3 checkpoints x 3 seeds (= 36 CatBoost fits) on the exact
   matched Eval II new-location cohort (640 fit races / 689,346 rows -> 85 test races / 92,966 rows),
   exports all updated RQ2 tables and figures, and runs the full validation suite.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/rq2_location_weather_config.json"
TABLES_DIR = ROOT / "reports/RQ2/tables"
FIGURES_DIR = ROOT / "reports/RQ2/figures"

CHECKPOINTS = ["C0", "C1", "C2"]
CP_LABELS = {
    "C0": "C0 (Pre-race)",
    "C1": "C1 (After swimming)",
    "C2": "C2 (After cycling)",
}
TIER_LABELS = {
    "seen_fit": "Seen in Training",
    "calibration_only": "Calibration-only",
    "new": "Unseen",
    "unverified": "Unverified",
}
MODEL_ORDER = ["F2", "F2+Location", "F2+ERA5", "F2+Location+ERA5"]
EDITION = ["raceid", "eventyear"]
KEY = ["resultid", "raceid", "eventyear"]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_ids(frame: pd.DataFrame) -> str:
    return hashlib.sha256(np.sort(frame["resultid"].to_numpy(dtype="<i8")).tobytes()).hexdigest()


def cluster_bootstrap_ci(
    clusters: pd.DataFrame,
    delta_col: str,
    replicates: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float, bool]:
    """Paired cluster percentile bootstrap (raceid resampled within eventyear)."""
    ordered = clusters.sort_values(["eventyear", "raceid"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    numer = np.zeros(replicates, dtype=float)
    denom = np.zeros(replicates, dtype=float)
    for _, grp in ordered.groupby("eventyear", sort=True):
        k = len(grp)
        draws = rng.multinomial(k, np.full(k, 1.0 / k), size=replicates)
        numer += draws @ grp[delta_col].to_numpy(dtype=float)
        denom += draws @ grp["rows"].to_numpy(dtype=float)
    est = float(ordered[delta_col].sum() / ordered["rows"].sum())
    lo, hi = (float(x) for x in np.quantile(numer / denom, [0.025, 0.975]))
    return est, lo, hi, bool(lo <= 0.0 <= hi)


def gunzip_to(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rb") as fin, dst.open("wb") as fout:
        shutil.copyfileobj(fin, fout)


def prepare_matched_cohort(handoff: Path, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and verify the exact matched Eval II new-location cohort (640 fit / 85 test)."""
    loc_in = handoff / "01_CatBoost_diem_ma_dia_diem/inputs"
    wx_in = handoff / "02_CatBoost_diem_ERA5_ca_ngay/inputs"
    lock = read_json(handoff / "02_CatBoost_diem_ERA5_ca_ngay/locked_inputs.json")

    with tempfile.TemporaryDirectory(prefix="rq2_loc_wx_") as tmpdir:
        tmp = Path(tmpdir)
        sample_csv = tmp / "sample_master.csv"
        roles_csv = tmp / "split_roles.csv"
        gunzip_to(loc_in / "sample_master.csv.gz", sample_csv)
        gunzip_to(loc_in / "split_roles.csv.gz", roles_csv)

        # Verify SHA-256 of decompressed locked inputs
        assert sha256_file(sample_csv) == lock["original_inputs"]["sample"]["sha256"], "sample_master SHA mismatch"
        assert sha256_file(roles_csv) == lock["original_inputs"]["roles"]["sha256"], "split_roles SHA mismatch"
        assert sha256_file(loc_in / "race_location_map_verified.csv") == lock["original_inputs"]["mapping"]["sha256"]
        assert sha256_file(loc_in / "location_tiers.csv") == lock["original_inputs"]["tiers"]["sha256"]
        assert sha256_file(loc_in / "cohort_manifest.parquet") == lock["original_inputs"]["manifest"]["sha256"]

        m = pd.read_csv(
            sample_csv,
            keep_default_na=False,
            usecols=KEY + ["gender", "ageband", "countryiso", "swimtime", "biketime", "finishtime"],
        )
        roles = pd.read_csv(roles_csv, keep_default_na=False, usecols=KEY + ["role_I", "role_II"])
        manifest = pd.read_parquet(loc_in / "cohort_manifest.parquet", columns=KEY + ["split_I", "split_II"]).sort_values("resultid")
        mapping = read_csv_raw(loc_in / "race_location_map_verified.csv")[["raceid", "location_id", "city_region", "status"]]
        mapping["raceid"] = mapping["raceid"].astype(int)
        tiers_tbl = read_csv_raw(loc_in / "location_tiers.csv")
        tiers_tbl["raceid"] = tiers_tbl["raceid"].astype(int)

    m = m.merge(roles, on=KEY, validate="one_to_one").sort_values("resultid").reset_index(drop=True)
    assert len(m) == 1152658 and m["resultid"].is_unique
    assert np.array_equal(m[KEY], manifest[KEY])
    m = m.merge(mapping, on="raceid", validate="many_to_one", how="left", indicator=True)
    assert m["_merge"].eq("both").all()
    m = m.drop(columns="_merge")
    assert set(m.loc[m["status"].ne("verified"), "raceid"]) == {91, 980}

    # Build Eval II verified fit (642 races / 696,396 rows) and Eval II new test (85 races / 92,966 rows)
    fit_ii = m.loc[m["role_II"].eq("fit") & m["status"].eq("verified")].copy()
    cal_ii = m.loc[m["role_II"].eq("cal") & m["status"].eq("verified")].copy()
    test_ii_all = m.loc[m["role_II"].eq("test")].copy()
    test_ii_all["tier"] = np.select(
        [
            test_ii_all["status"].ne("verified"),
            test_ii_all["location_id"].isin(set(fit_ii["location_id"])),
            test_ii_all["location_id"].isin(set(cal_ii["location_id"])),
        ],
        ["unverified", "seen_fit", "calibration_only"],
        default="new",
    )
    t_ref = tiers_tbl.loc[tiers_tbl["evaluation"].eq("II")].set_index("raceid")["tier"]
    assert np.array_equal(test_ii_all["tier"], test_ii_all["raceid"].map(t_ref))
    test_new = test_ii_all.loc[test_ii_all["tier"].eq("new")].copy()
    assert (len(fit_ii), fit_ii["raceid"].nunique()) == (696396, 642)
    assert (len(test_new), test_new["raceid"].nunique()) == (92966, 85)
    assert set(fit_ii["location_id"]).isdisjoint(set(test_new["location_id"])), "Location leakage detected!"

    # Merge verified ERA5 weather using exact PR #12 rules
    def tbl_wx(p: Path) -> pd.DataFrame:
        df = read_csv_raw(p).rename(columns={"race_id": "raceid"})
        if "raceid" in df.columns:
            df["raceid"] = df["raceid"].astype(int)
        if "eventyear" in df.columns:
            df["eventyear"] = df["eventyear"].astype(int)
        return df

    status_df = tbl_wx(wx_in / "weather_status_ii.csv")
    status_df = status_df.query("evaluation == 'II' and (role == 'fit' or (role == 'test' and tier == 'new'))")
    fit_wx_raw = tbl_wx(wx_in / "weather_summaries_fit_642.csv")
    test_wx_raw = tbl_wx(wx_in / "weather_full_day_summaries.csv")
    fit_review = tbl_wx(wx_in / "verified_race_ids.csv").set_index(EDITION)
    test_profiles = tbl_wx(wx_in / "race_profiles.csv").set_index(EDITION)
    date_evidence = tbl_wx(wx_in / "field_sources.csv").query("variable == 'race_date'").set_index(EDITION)

    wx_cols = cfg["features"]["weather_features"]["columns"]
    num_check = ["temperature_c", "humidity_pct", "wind_kmh", "wind_deg", "rain_mm", "precipitation_mm"]

    def join_role(role: str, obs: pd.DataFrame, raw_wx: pd.DataFrame, overrides: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        actual = obs.groupby(EDITION + ["location_id"]).size().rename("locked_rows").reset_index()
        prof = status_df.loc[status_df["role"].eq(role)].merge(actual, on=EDITION + ["location_id"], validate="one_to_one")
        prof = prof.set_index(EDITION)
        for field in ("race_date", "timezone", "coordinate_type"):
            prof[field] = overrides[field].reindex(prof.index).combine_first(prof[field])
        if role == "test":
            prof["race_date_source"] = date_evidence["source"].reindex(prof.index).combine_first(prof["race_date_source"])
        prof = prof[["race_date", "location_id", "eventlocation", "locked_rows", "timezone", "coordinate_type"]].rename(
            columns={"timezone": "profile_timezone", "coordinate_type": "profile_coordinate_type"}
        ).reset_index()

        keys = pd.MultiIndex.from_frame(prof[EDITION])
        matched = raw_wx.set_index(EDITION).loc[lambda r: r.index.isin(keys)].reset_index()
        assert not matched.duplicated(EDITION + ["local_date"]).any()
        matched = matched.merge(prof, on=EDITION, validate="many_to_one")
        assert (matched["timezone"] == matched["profile_timezone"]).all()
        assert (matched["coordinate_type"] == matched["profile_coordinate_type"]).all()
        for c in num_check:
            matched[c] = matched[c].astype(float)
        assert np.isfinite(matched[num_check].to_numpy()).all()

        # Verify exact local-day bounds (typically 24h; 23h/25h on DST transition days)
        for row in matched.itertuples(index=False):
            day = date.fromisoformat(row.local_date)
            zone = ZoneInfo(row.timezone)
            start = datetime.combine(day, dt_time.min, zone).astimezone(timezone.utc)
            end = datetime.combine(day + timedelta(days=1), dt_time.min, zone).astimezone(timezone.utc)
            first = datetime.fromisoformat(row.first_sample_local)
            last = datetime.fromisoformat(row.last_sample_local)
            assert day.year == row.eventyear and first.date() == day == last.date()
            assert start <= first < start + timedelta(hours=1)
            assert end - timedelta(hours=1) <= last < end

        days = matched.groupby(EDITION)["local_date"].agg(lambda s: "/".join(sorted(s))).rename("weather_dates")
        aud = prof.merge(days, on=EDITION, how="left", validate="one_to_one")
        assert aud["race_date"].eq(aud["weather_dates"]).all()
        aud["selection"] = np.where(aud["race_date"].str.contains("/"), "excluded_multiday", "included")
        aud["role"] = role

        single = matched.loc[~matched["race_date"].str.contains("/")].copy()
        single["wind_sin"] = np.sin(np.deg2rad(single["wind_deg"]))
        single["wind_cos"] = np.cos(np.deg2rad(single["wind_deg"]))
        linked = obs.merge(single[EDITION + wx_cols], on=EDITION, validate="many_to_one")
        assert linked["resultid"].is_unique
        return linked.sort_values("resultid").reset_index(drop=True), aud

    train_matched, train_aud = join_role("fit", fit_ii, fit_wx_raw, fit_review)
    test_matched, test_aud = join_role("test", test_new, test_wx_raw, test_profiles)

    scope_cfg = cfg["matched_four_way_ablation"]
    assert (train_matched["raceid"].nunique(), len(train_matched)) == (scope_cfg["fit_editions"], scope_cfg["fit_rows"])
    assert (test_matched["raceid"].nunique(), len(test_matched)) == (scope_cfg["test_editions"], scope_cfg["test_rows"])
    assert sha256_ids(train_matched) == scope_cfg["fit_sha256"]
    assert sha256_ids(test_matched) == scope_cfg["test_sha256"]
    assert set(train_matched["resultid"]).isdisjoint(set(test_matched["resultid"]))
    assert set(train_matched["raceid"]).isdisjoint(set(test_matched["raceid"]))
    assert set(train_matched["location_id"]).isdisjoint(set(test_matched["location_id"]))

    return train_matched, test_matched, pd.concat([train_aud, test_aud], ignore_index=True)


def run_four_way_training(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: dict[str, Any],
    threads: int,
    retrain_only: set[tuple[str, str]] | None = None,
    existing_clusters: pd.DataFrame | None = None,
    existing_seeds: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train all 4 configurations x 3 checkpoints x 3 seeds = 36 CatBoost point models.

    Feature order matches PR #12 exactly:
      - F2:                base_f2 + splits[cp]
      - F2+Location:       base_f2 + ['location_id'] + splits[cp]
      - F2+ERA5:           base_f2 + splits[cp] + weather
      - F2+Location+ERA5:  base_f2 + ['location_id'] + splits[cp] + weather
    """
    from catboost import CatBoostRegressor

    base_f2 = cfg["features"]["F2_base"]
    splits = cfg["features"]["checkpoint_splits"]
    cat_set = set(cfg["features"]["categorical_columns"])
    seeds = cfg["model_spec"]["seeds"]
    cb_cfg = cfg["model_spec"]["catboost_params_by_checkpoint"]
    configs = cfg["matched_four_way_ablation"]["configurations"]
    contrasts = cfg["matched_four_way_ablation"]["contrasts"]
    boot_reps = cfg["bootstrap"]["replicates"]
    boot_seed = cfg["bootstrap"]["seed"]

    y_train = train_df["finishtime"].to_numpy(dtype=float)
    y_test = test_df["finishtime"].to_numpy(dtype=float)
    fit_sha = sha256_ids(train_df)
    test_sha = sha256_ids(test_df)

    seed_rows: list[dict[str, Any]] = []
    cluster_frames: list[pd.DataFrame] = []
    ablation_rows: list[dict[str, Any]] = []

    for cp in CHECKPOINTS:
        cp_spec = cb_cfg[cp]
        model_errors: dict[str, np.ndarray] = {}

        base_c = (
            existing_clusters[existing_clusters["checkpoint"] == cp].sort_values(EDITION).reset_index(drop=True)
            if existing_clusters is not None
            else None
        )

        for mcfg in configs:
            mid = mcfg["id"]
            if retrain_only is not None and (cp, mid) not in retrain_only:
                assert existing_seeds is not None and base_c is not None
                sub_s = existing_seeds[(existing_seeds["checkpoint"] == cp) & (existing_seeds["model"] == mid)]
                assert len(sub_s) == len(seeds), f"Missing cached seed rows for {cp}/{mid}"
                seed_rows.extend(sub_s.to_dict(orient="records"))
                print(f"[reuse] {cp} {mid:17s} (loaded cached exact cluster sums & seeds)", flush=True)
                continue

            loc_part = [c for c in mcfg["added_features"] if c == "location_id"]
            wx_part = [c for c in mcfg["added_features"] if c != "location_id"]
            feats = base_f2 + loc_part + splits[cp] + wx_part
            assert len(feats) == len(set(feats)), f"Duplicate feature in {mid}/{cp}"
            assert "finishtime" not in feats and "runtime" not in feats, "Target leakage!"
            cat_cols = [c for c in feats if c in cat_set]

            X_tr = train_df[feats]
            X_te = test_df[feats]
            per_seed_abs = []
            for seed in seeds:
                t0 = time.perf_counter()
                est = CatBoostRegressor(
                    **cp_spec["params"],
                    iterations=cp_spec["rounds"],
                    thread_count=threads,
                    random_seed=seed,
                    loss_function="RMSE",
                    allow_writing_files=False,
                    verbose=False,
                )
                est.fit(X_tr, y_train, cat_features=cat_cols)
                assert int(est.tree_count_) == int(cp_spec["rounds"])
                assert est.feature_names_ == feats
                pred = est.predict(X_te)
                assert np.isfinite(pred).all()
                abs_min = np.abs(pred - y_test) / 60.0
                per_seed_abs.append(abs_min)
                elapsed = time.perf_counter() - t0
                seed_rows.append(
                    {
                        "evaluation": "II",
                        "tier": "new",
                        "checkpoint": cp,
                        "model": mid,
                        "retrospective": bool(mcfg["retrospective"]),
                        "seed": seed,
                        "rounds": int(est.tree_count_),
                        "mae_minutes": float(abs_min.mean()),
                        "fit_rows": len(train_df),
                        "test_rows": len(test_df),
                        "fit_sha256": fit_sha,
                        "test_sha256": test_sha,
                    }
                )
                print(
                    f"[train] {cp} {mid:17s} seed={seed:5d} MAE={abs_min.mean():.6f} min ({elapsed:.1f}s)",
                    flush=True,
                )
            model_errors[mid] = np.mean(per_seed_abs, axis=0)

        # Persist per-edition cluster sums for exact standalone bootstrap verification
        if base_c is not None:
            c_agg = base_c.copy()
            if model_errors:
                cdf = test_df[EDITION].copy()
                for mid, err_vec in model_errors.items():
                    cdf[f"abs_{mid}"] = err_vec
                new_agg = cdf.groupby(EDITION, as_index=False).sum().sort_values(EDITION).reset_index(drop=True)
                assert np.array_equal(c_agg[EDITION].to_numpy(), new_agg[EDITION].to_numpy())
                for mid in model_errors:
                    c_agg[f"abs_{mid}"] = new_agg[f"abs_{mid}"].to_numpy()
        else:
            cdf = test_df[EDITION].copy()
            cdf["rows"] = 1
            for mid in MODEL_ORDER:
                cdf[f"abs_{mid}"] = model_errors[mid]
            c_agg = cdf.groupby(EDITION, as_index=False).sum().sort_values(EDITION).reset_index(drop=True)
            c_agg.insert(0, "checkpoint", cp)
        cluster_frames.append(c_agg)

        total_rows = float(c_agg["rows"].sum())
        assert int(total_rows) == len(test_df)

        # Compute 15 prespecified matched pairwise contrasts (5 per checkpoint: 3 baseline + 2 marginal; excludes non-nested F2+Location - F2+ERA5)
        for left, right in contrasts:
            delta_col = "_tmp_delta"
            tmp_c = c_agg.copy()
            tmp_c[delta_col] = tmp_c[f"abs_{left}"] - tmp_c[f"abs_{right}"]
            dmae, lo, hi, ci0 = cluster_bootstrap_ci(tmp_c, delta_col, replicates=boot_reps, seed=boot_seed)
            mae_l = float(c_agg[f"abs_{left}"].sum() / total_rows)
            mae_r = float(c_agg[f"abs_{right}"].sum() / total_rows)
            assert math.isclose(mae_l - mae_r, dmae, abs_tol=1e-10)
            retro = ("ERA5" in left) or ("ERA5" in right)
            ablation_rows.append(
                {
                    "evaluation": "II",
                    "tier": "new",
                    "tier_label": "Unseen (Verified Location)",
                    "checkpoint": cp,
                    "checkpoint_label": CP_LABELS[cp],
                    "left_model": left,
                    "right_model": right,
                    "contrast": f"{left} - {right}",
                    "retrospective_weather": retro,
                    "fit_editions": int(train_df["raceid"].nunique()),
                    "fit_rows": len(train_df),
                    "test_editions": int(test_df["raceid"].nunique()),
                    "test_rows": len(test_df),
                    "mae_left_minutes": mae_l,
                    "mae_right_minutes": mae_r,
                    "delta_mae_minutes": dmae,
                    "ci95_low_minutes": lo,
                    "ci95_high_minutes": hi,
                    "ci_contains_zero": ci0,
                    "fit_sha256": fit_sha,
                    "test_sha256": test_sha,
                }
            )
            print(
                f"[contrast] {cp} {left:17s} - {right:12s} | delta={dmae:+.4f} [{lo:+.4f}, {hi:+.4f}] ci0={ci0}",
                flush=True,
            )

    return pd.DataFrame(ablation_rows), pd.DataFrame(seed_rows), pd.concat(cluster_frames, ignore_index=True)


def export_handoff_reference_tables(handoff: Path, four_way_df: pd.DataFrame, aud_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Export standardized reference tables from PR #12 Branch 01 & 02 + coverage audit + cross-layer comparison."""
    # 1. PR #12 Branch 01: Verified Location (24 rows)
    loc_mae = read_csv_raw(handoff / "01_CatBoost_diem_ma_dia_diem/mae.csv")
    loc_rows = []
    for r in loc_mae.itertuples(index=False):
        scored = int(r.scored_rows) > 0
        lo = float(r.lo95) if scored else np.nan
        hi = float(r.hi95) if scored else np.nan
        ci0 = bool(lo <= 0.0 <= hi) if scored else None
        loc_rows.append(
            {
                "evaluation": r.period,
                "checkpoint": r.checkpoint,
                "checkpoint_label": CP_LABELS[r.checkpoint],
                "location_tier": TIER_LABELS[r.tier],
                "tier_code": r.tier,
                "test_records": int(r.rows),
                "test_races": int(r.events),
                "unique_locations": int(r.locations),
                "scored_records": int(r.scored_rows),
                "fit_races": 439 if r.period == "I" else 642,
                "fit_records": 494618 if r.period == "I" else 696396,
                "mae_f2_minutes": float(r.mae_f2) if scored else np.nan,
                "mae_f3_location_minutes": float(r.mae_f3) if scored else np.nan,
                "delta_mae_minutes": float(r.delta) if scored else np.nan,
                "ci95_low_minutes": lo,
                "ci95_high_minutes": hi,
                "ci_contains_zero": ci0,
                "status": "scored" if scored else ("unverified_excluded" if r.tier == "unverified" else "count_only_below_20_races"),
            }
        )
    loc_df = pd.DataFrame(loc_rows)

    # 2. PR #12 Branch 02: ERA5 (3 rows)
    era_mae = pd.read_csv(handoff / "02_CatBoost_diem_ERA5_ca_ngay/mae.csv")
    era_mae["ci_contains_zero"] = (era_mae["lo95"] <= 0.0) & (0.0 <= era_mae["hi95"])
    era_mae = era_mae.rename(
        columns={"lo95": "ci95_low_minutes", "hi95": "ci95_high_minutes", "mae_augmented_minutes": "mae_f2_era5_minutes"}
    )

    # 3. Data coverage & quality audit table
    lt12 = read_csv_raw(handoff / "01_CatBoost_diem_ma_dia_diem/inputs/location_tiers.csv")
    lt12["raceid"] = lt12["raceid"].astype(int)
    lt12["rows"] = lt12["rows"].astype(int)
    wf_all = read_csv_raw(handoff / "02_CatBoost_diem_ERA5_ca_ngay/inputs/weather_full_day_summaries.csv")
    wf_all_rids = set(wf_all["race_id"].astype(int))

    cov_rows = []
    # Fit rows
    fit_aud = aud_df[aud_df["role"] == "fit"]
    cov_rows.append(
        {
            "evaluation": "II",
            "role": "fit",
            "tier": "all_verified",
            "total_races": 643,
            "verified_location_races": 642,
            "era5_matched_single_day_races": int((fit_aud["selection"] == "included").sum()),
            "total_records": 697267,
            "verified_location_records": 696396,
            "era5_matched_records": int(fit_aud.loc[fit_aud["selection"] == "included", "locked_rows"].sum()),
            "city_proxy_races": int(fit_aud.loc[fit_aud["selection"] == "included", "profile_coordinate_type"].eq("city_proxy").sum()),
            "start_area_races": int(fit_aud.loc[fit_aud["selection"] == "included", "profile_coordinate_type"].eq("start_area").sum()),
            "notes": "Excludes 1 unverified race (raceid 91, 871 rows) and 2 multi-day World Championships (541, 645; 7,050 rows).",
        }
    )
    for (ev, tier), g in lt12.groupby(["evaluation", "tier"], sort=True):
        ver_mask = g["status"].eq("verified")
        wx_mask = g["raceid"].isin(wf_all_rids)
        cp_cnt = np.nan
        sa_cnt = np.nan
        note = "Verified location tier; partial ERA5 coverage (not evaluated with ERA5)."
        if ev == "II" and tier == "new":
            t_aud = aud_df[aud_df["role"] == "test"]
            cp_cnt = int(t_aud["profile_coordinate_type"].eq("city_proxy").sum())
            sa_cnt = int(t_aud["profile_coordinate_type"].eq("start_area").sum())
            note = "100% verified location and 100% single-day retrospective ERA5 coverage (matched 4-way ablation cohort)."
        elif tier == "unverified":
            note = "raceid 980 (Ironman 70.3 Lahti 2023, 6,047 rows) excluded before scoring due to ambiguous site_id."
        elif len(g) < 20:
            note = f"Below locked 20-race threshold ({len(g)} races); count_only in locked table."
        cov_rows.append(
            {
                "evaluation": ev,
                "role": "test",
                "tier": tier,
                "total_races": int(g["raceid"].nunique()),
                "verified_location_races": int(g.loc[ver_mask, "raceid"].nunique()),
                "era5_matched_single_day_races": int(g.loc[wx_mask, "raceid"].nunique()),
                "total_records": int(g["rows"].sum()),
                "verified_location_records": int(g.loc[ver_mask, "rows"].sum()),
                "era5_matched_records": int(g.loc[wx_mask, "rows"].sum()),
                "city_proxy_races": cp_cnt,
                "start_area_races": sa_cnt,
                "notes": note,
            }
        )
    cov_df = pd.DataFrame(cov_rows)

    # 4. Master side-by-side comparison across PR #8 EventName, PR #12 Location, PR #12 ERA5, and Matched 4-Way Ablation
    pr8 = pd.read_csv(TABLES_DIR / "rq2_tier_primary_catboost.csv")
    comp_rows = []
    # PR #8 EventName scored rows
    for r in pr8[pr8["status"] == "scored"].itertuples(index=False):
        comp_rows.append(
            {
                "experiment_layer": "A_Baseline_PR8_EventName",
                "feature_added": "EventName (verbatim string)",
                "prospective_available": True,
                "evaluation": r.evaluation,
                "checkpoint": r.checkpoint,
                "tier": r.EventName_tier,
                "fit_records": 495489 if r.evaluation == "I" else 697267,
                "test_records": int(r.test_records),
                "test_races": int(r.test_races),
                "mae_baseline_f2": float(r.mae_without_EventName_minutes),
                "mae_augmented": float(r.mae_with_EventName_minutes),
                "delta_mae_minutes": float(r.delta_mae_minutes),
                "ci95_low_minutes": float(r.ci95_low_minutes),
                "ci95_high_minutes": float(r.ci95_high_minutes),
                "ci_contains_zero": bool(r.ci_contains_zero),
            }
        )
    # PR #12 Verified Location scored rows
    for r in loc_df[loc_df["status"] == "scored"].itertuples(index=False):
        comp_rows.append(
            {
                "experiment_layer": "B_Updated_PR12_VerifiedLocation",
                "feature_added": "location_id (verified city/region)",
                "prospective_available": True,
                "evaluation": r.evaluation,
                "checkpoint": r.checkpoint,
                "tier": r.location_tier,
                "fit_records": int(r.fit_records),
                "test_records": int(r.test_records),
                "test_races": int(r.test_races),
                "mae_baseline_f2": float(r.mae_f2_minutes),
                "mae_augmented": float(r.mae_f3_location_minutes),
                "delta_mae_minutes": float(r.delta_mae_minutes),
                "ci95_low_minutes": float(r.ci95_low_minutes),
                "ci95_high_minutes": float(r.ci95_high_minutes),
                "ci_contains_zero": bool(r.ci_contains_zero),
            }
        )
    # Matched 4-way ablation (vs F2 baseline)
    for r in four_way_df[four_way_df["right_model"] == "F2"].itertuples(index=False):
        comp_rows.append(
            {
                "experiment_layer": "C_Matched_4Way_EvalII_New",
                "feature_added": r.left_model.replace("F2+", ""),
                "prospective_available": not bool(r.retrospective_weather),
                "evaluation": "II",
                "checkpoint": r.checkpoint,
                "tier": "Unseen (Verified Location, 100% ERA5)",
                "fit_records": int(r.fit_rows),
                "test_records": int(r.test_rows),
                "test_races": int(r.test_editions),
                "mae_baseline_f2": float(r.mae_right_minutes),
                "mae_augmented": float(r.mae_left_minutes),
                "delta_mae_minutes": float(r.delta_mae_minutes),
                "ci95_low_minutes": float(r.ci95_low_minutes),
                "ci95_high_minutes": float(r.ci95_high_minutes),
                "ci_contains_zero": bool(r.ci_contains_zero),
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    return {
        "rq2_location_verified_tiers": loc_df,
        "rq2_era5_eval2_new": era_mae,
        "rq2_location_weather_coverage_audit": cov_df,
        "rq2_baseline_vs_updated_comparison": comp_df,
    }


def make_figures(
    loc_df: pd.DataFrame,
    four_way_df: pd.DataFrame,
    fig_dir: Path,
) -> list[str]:
    """Generate publication-quality figures for verified Location and 4-way Location/Weather ablation."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    created: list[str] = []
    x_base = np.arange(len(CHECKPOINTS))

    # ------------------------------------------------------------------
    # Figure 5: Verified Location (location_id) Delta MAE by Tier (Eval I & II)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.8, 6.2), dpi=300)
    strata = [
        ("I", "seen_fit", "Eval I · Seen in Training\n(79,744 rec / 79 races / 66 locs)", "#1B6B93", "o"),
        ("I", "calibration_only", "Eval I · Calibration-only\n(30,071 rec / 31 races / 28 locs)", "#E07A5F", "s"),
        ("II", "seen_fit", "Eval II · Seen in Training\n(206,199 rec / 154 races / 71 locs)", "#2A9D8F", "^"),
        ("II", "new", "Eval II · Unseen Location\n(92,966 rec / 85 races / 46 locs)", "#8C2D19", "D"),
    ]
    offsets = np.linspace(-0.27, 0.27, len(strata))
    for off, (ev, tc, lbl, col, mk) in zip(offsets, strata):
        sub = loc_df[(loc_df["evaluation"] == ev) & (loc_df["tier_code"] == tc)].set_index("checkpoint").loc[CHECKPOINTS]
        y = sub["delta_mae_minutes"].to_numpy()
        ylo = y - sub["ci95_low_minutes"].to_numpy()
        yhi = sub["ci95_high_minutes"].to_numpy() - y
        sig = ~sub["ci_contains_zero"].astype(bool).to_numpy()
        ax.errorbar(
            x_base + off,
            y,
            yerr=[ylo, yhi],
            fmt=mk,
            color=col,
            ecolor=col,
            elinewidth=1.8,
            capsize=4.5,
            markersize=7.5,
            label=lbl,
            zorder=4,
        )
        for xi, yi, lo, hi, is_sig in zip(x_base + off, y, sub["ci95_low_minutes"], sub["ci95_high_minutes"], sig):
            star = "*" if is_sig else ""
            va = "bottom" if yi >= 0 else "top"
            y_txt = hi + 0.09 if yi >= 0 else lo - 0.11
            ax.text(xi, y_txt, f"{yi:+.2f}{star}", ha="center", va=va, fontsize=8.2, fontweight="bold" if is_sig else "normal", color=col)

    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.2, zorder=2)
    ax.axhspan(-1.85, 0.0, color="#EAF4F4", alpha=0.35, zorder=1)
    ax.axhspan(0.0, 2.65, color="#FDF0ED", alpha=0.35, zorder=1)
    ax.text(-0.48, -1.72, "Verified location_id improves MAE (ΔMAE < 0)", ha="left", va="bottom", fontsize=9, color="#145369", style="italic")
    ax.text(2.48, 2.50, "Verified location_id worsens MAE (ΔMAE > 0)", ha="right", va="top", fontsize=9, color="#8B1A1A", style="italic")
    ax.set_xticks(x_base)
    ax.set_xticklabels([CP_LABELS[c] for c in CHECKPOINTS], fontsize=10.5)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-1.85, 2.65)
    ax.set_ylabel("ΔMAE: F2+location_id − F2 [min]")
    ax.set_title("Updated RQ2 (Verified Location): CatBoost ΔMAE Across Scored Location Tiers (Nominal 95% Cluster-Bootstrap CI)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=9.1)
    fig.text(
        0.01,
        0.005,
        "Source: PR #12 verified location_id CatBoost point (3 seeds). Eval I new (17 races) & Eval II cal-only (18 races) are below the 20-race threshold. * nominal 95% CI excludes 0 (unadjusted).",
        fontsize=8.0,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    p5 = fig_dir / "fig5_rq2_verified_location_delta_by_tier.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    created.append(p5.name)

    # ------------------------------------------------------------------
    # Figure 6: Matched 4-Way Ablation on Eval II Unseen Locations (640 fit / 85 test)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.5, 6.0), dpi=300)
    vs_f2 = four_way_df[four_way_df["right_model"] == "F2"].copy()
    models_plot = [
        ("F2+Location", "F2 + Verified Location (prospective)", "#8C2D19", "D"),
        ("F2+ERA5", "F2 + ERA5 Full-Day Weather (retrospective)", "#1B6B93", "o"),
        ("F2+Location+ERA5", "F2 + Verified Location + ERA5 (retrospective)", "#6A3D9A", "^"),
    ]
    m_off = [-0.22, 0.0, 0.22]
    ymins, ymaxs = [], []
    for off, (mid, lbl, col, mk) in zip(m_off, models_plot):
        sub = vs_f2[vs_f2["left_model"] == mid].set_index("checkpoint").loc[CHECKPOINTS]
        y = sub["delta_mae_minutes"].to_numpy()
        ylo = y - sub["ci95_low_minutes"].to_numpy()
        yhi = sub["ci95_high_minutes"].to_numpy() - y
        sig = ~sub["ci_contains_zero"].astype(bool).to_numpy()
        ymins.append(float(sub["ci95_low_minutes"].min()))
        ymaxs.append(float(sub["ci95_high_minutes"].max()))
        ax.errorbar(
            x_base + off,
            y,
            yerr=[ylo, yhi],
            fmt=mk,
            color=col,
            ecolor=col,
            elinewidth=1.9,
            capsize=4.5,
            markersize=8.0,
            label=lbl,
            zorder=4,
        )
        for xi, yi, lo, hi, is_sig in zip(x_base + off, y, sub["ci95_low_minutes"], sub["ci95_high_minutes"], sig):
            star = "*" if is_sig else ""
            va = "bottom" if yi >= 0 else "top"
            y_txt = hi + 0.09 if yi >= 0 else lo - 0.10
            ax.text(xi, y_txt, f"{yi:+.2f}{star}", ha="center", va=va, fontsize=8.4, fontweight="bold" if is_sig else "normal", color=col)

    y_lo = min(-1.1, min(ymins) - 0.45)
    y_hi = max(2.4, max(ymaxs) + 0.55)
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.2, zorder=2)
    ax.axhspan(y_lo, 0.0, color="#EAF4F4", alpha=0.35, zorder=1)
    ax.axhspan(0.0, y_hi, color="#FDF0ED", alpha=0.35, zorder=1)
    ax.text(-0.48, y_lo + 0.12, "Improves over F2 (ΔMAE < 0)", ha="left", va="bottom", fontsize=9, color="#145369", style="italic")
    ax.text(2.48, y_hi - 0.12, "Worsens vs. F2 (ΔMAE > 0)", ha="right", va="top", fontsize=9, color="#8B1A1A", style="italic")
    ax.set_xticks(x_base)
    ax.set_xticklabels([CP_LABELS[c] for c in CHECKPOINTS], fontsize=10.5)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(y_lo, y_hi)
    ax.set_ylabel("ΔMAE vs. Matched F2 Baseline [min]")
    ax.set_title("Matched 4-Way Ablation on Eval II Unseen Locations (640 Fit Races / 85 Test Races, N = 92,966)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=9.2)
    fig.text(
        0.01,
        0.005,
        "Identical fit (689,346 rows) and test (92,966 rows) across all 4 models; CatBoost 1.2.10 (3 seeds). ERA5 full-day weather is retrospective at all checkpoints. * nominal 95% CI excludes 0 (unadjusted).",
        fontsize=8.0,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    p6 = fig_dir / "fig6_rq2_four_way_ablation_eval2_new.png"
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    created.append(p6.name)

    # ------------------------------------------------------------------
    # Figure 7: Absolute Test MAE Across All 4 Configurations on Eval II Unseen
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0), dpi=300, sharey=False)
    bar_colors = {"F2": "#7A8B99", "F2+Location": "#8C2D19", "F2+ERA5": "#1B6B93", "F2+Location+ERA5": "#6A3D9A"}
    bar_labels = ["F2\n(Base)", "F2 +\nLocation", "F2 +\nERA5*", "F2 + Loc\n+ ERA5*"]

    for ax, cp in zip(axes, CHECKPOINTS):
        sub_c = vs_f2[vs_f2["checkpoint"] == cp].set_index("left_model")
        f2_mae = float(sub_c["mae_right_minutes"].iloc[0])
        vals = [
            f2_mae,
            float(sub_c.loc["F2+Location", "mae_left_minutes"]),
            float(sub_c.loc["F2+ERA5", "mae_left_minutes"]),
            float(sub_c.loc["F2+Location+ERA5", "mae_left_minutes"]),
        ]
        xs = np.arange(4)
        bars = ax.bar(xs, vals, width=0.58, color=[bar_colors[m] for m in MODEL_ORDER])
        ymax = max(vals)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(bar_labels, fontsize=8.8)
        ax.set_title(CP_LABELS[cp])
        ax.set_ylim(0, ymax * 1.15)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Test MAE on Eval II Unseen Locations [min]")
    fig.suptitle("Matched 4-Way CatBoost Test MAE on Evaluation II Unseen Locations (85 Races, N = 92,966)", y=0.98, fontsize=12.2, fontweight="bold")
    fig.text(
        0.01,
        0.01,
        "*ERA5 full-local-day weather is retrospective (post-hoc observed) at all checkpoints. All 4 models share identical fit (689,346 rows) and test (92,966 rows) sets.",
        fontsize=8.1,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    p7 = fig_dir / "fig7_rq2_four_way_mae_bars.png"
    fig.savefig(p7, dpi=300)
    plt.close(fig)
    created.append(p7.name)

    return created


def validate_outputs(cfg: dict[str, Any], tables_dir: Path) -> dict[str, Any]:
    """Standalone validation recomputing all MAEs, Delta MAEs, and 10,000-rep bootstrap CIs."""
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            raise AssertionError(f"VALIDATION FAILED [{name}]: {detail}")

    loc_df = pd.read_csv(tables_dir / "rq2_location_verified_tiers.csv")
    era_df = pd.read_csv(tables_dir / "rq2_era5_eval2_new.csv")
    four_df = pd.read_csv(tables_dir / "rq2_four_way_ablation_eval2_new.csv")
    seed_df = pd.read_csv(tables_dir / "rq2_four_way_by_seed.csv")
    clus_df = pd.read_csv(tables_dir / "rq2_four_way_paired_clusters.csv")
    cov_df = pd.read_csv(tables_dir / "rq2_location_weather_coverage_audit.csv")
    pr8_df = pd.read_csv(tables_dir / "rq2_tier_primary_catboost.csv")

    # 1. Verify PR #8 EventName baseline preserved untouched
    record(
        "pr8_eventname_baseline_preserved",
        len(pr8_df) == 24 and int(pr8_df["status"].eq("scored").sum()) == 12,
        "Original PR #8 EventName table intact (24 rows, 12 scored strata).",
    )

    # 2. Verify PR #12 Branch 01 verified location table dimensions & arithmetic
    loc_scored = loc_df[loc_df["status"] == "scored"]
    loc_arith = float((loc_scored["mae_f3_location_minutes"] - loc_scored["mae_f2_minutes"] - loc_scored["delta_mae_minutes"]).abs().max())
    loc_ci0_ok = bool((((loc_scored["ci95_low_minutes"] <= 0.0) & (0.0 <= loc_scored["ci95_high_minutes"])) == loc_scored["ci_contains_zero"].astype(bool)).all())
    record(
        "pr12_location_branch_integrity",
        len(loc_df) == 24 and len(loc_scored) == 12 and loc_arith < 1e-12 and loc_ci0_ok,
        f"24 location rows (12 scored across Eval I & II); max arithmetic diff = {loc_arith:.2e}; exact CI flags.",
    )

    # 3. Verify 4-way cluster table dimensions & zero leakage metadata
    scope = cfg["matched_four_way_ablation"]
    clus_ok = True
    for cp in CHECKPOINTS:
        sub = clus_df[clus_df["checkpoint"] == cp]
        if len(sub) != scope["test_editions"] or int(sub["rows"].sum()) != scope["test_rows"]:
            clus_ok = False
    record(
        "four_way_cluster_cohort_dimensions",
        clus_ok and len(seed_df) == 36 and len(four_df) == 15,
        f"3 checkpoints x 85 test editions = 92,966 rows; 36 seed runs; 15 pairwise contrasts.",
    )

    # 4. Recompute every MAE, Delta MAE, and 10,000-rep bootstrap 95% CI from cluster sums
    max_mae_err = 0.0
    max_delta_err = 0.0
    max_ci_err = 0.0
    for row in four_df.itertuples(index=False):
        sub = clus_df[clus_df["checkpoint"] == row.checkpoint].copy()
        tot_n = float(sub["rows"].sum())
        mae_l = float(sub[f"abs_{row.left_model}"].sum() / tot_n)
        mae_r = float(sub[f"abs_{row.right_model}"].sum() / tot_n)
        sub["_d"] = sub[f"abs_{row.left_model}"] - sub[f"abs_{row.right_model}"]
        dmae, lo, hi, ci0 = cluster_bootstrap_ci(
            sub, "_d", replicates=cfg["bootstrap"]["replicates"], seed=cfg["bootstrap"]["seed"]
        )
        max_mae_err = max(max_mae_err, abs(mae_l - row.mae_left_minutes), abs(mae_r - row.mae_right_minutes))
        max_delta_err = max(max_delta_err, abs(dmae - row.delta_mae_minutes))
        max_ci_err = max(max_ci_err, abs(lo - row.ci95_low_minutes), abs(hi - row.ci95_high_minutes))
        assert bool(ci0) == bool(row.ci_contains_zero), f"ci_contains_zero mismatch at {row.checkpoint}/{row.contrast}"
    record(
        "four_way_bootstrap_exact_recomputation",
        max_mae_err < 1e-10 and max_delta_err < 1e-10 and max_ci_err < 1e-10,
        f"Recomputed all 15 contrasts via 10,000-rep cluster bootstrap: max MAE diff={max_mae_err:.2e}, delta diff={max_delta_err:.2e}, CI diff={max_ci_err:.2e}.",
    )

    # 5. Verify exact match of 4-way F2 & F2+ERA5 against PR #12 Branch 02 mae.csv
    era_match_err = 0.0
    for r in era_df.itertuples(index=False):
        m = four_df[(four_df["checkpoint"] == r.checkpoint) & (four_df["left_model"] == "F2+ERA5") & (four_df["right_model"] == "F2")].iloc[0]
        era_match_err = max(
            era_match_err,
            abs(float(r.mae_f2_minutes) - float(m["mae_right_minutes"])),
            abs(float(r.mae_f2_era5_minutes) - float(m["mae_left_minutes"])),
            abs(float(r.delta_mae_minutes) - float(m["delta_mae_minutes"])),
            abs(float(r.ci95_low_minutes) - float(m["ci95_low_minutes"])),
            abs(float(r.ci95_high_minutes) - float(m["ci95_high_minutes"])),
        )
    record(
        "exact_reproduction_of_pr12_era5_branch",
        era_match_err < 1e-7,
        f"Retrained F2 and F2+ERA5 match PR #12 Branch 02 mae.csv across all 3 checkpoints (max diff = {era_match_err:.2e} min).",
    )

    # 6. Verify seed-mean MAE equals reported model MAE for all 12 model x checkpoint cells
    max_seed_diff = 0.0
    for (cp, mid), g in seed_df.groupby(["checkpoint", "model"]):
        assert sorted(g["seed"].tolist()) == sorted(cfg["model_spec"]["seeds"])
        s_mean = float(g["mae_minutes"].mean())
        sub = clus_df[clus_df["checkpoint"] == cp]
        c_mean = float(sub[f"abs_{mid}"].sum() / sub["rows"].sum())
        max_seed_diff = max(max_seed_diff, abs(s_mean - c_mean))
    record(
        "seed_mean_mae_consistency",
        max_seed_diff < 1e-10,
        f"3-seed mean MAE matches cluster MAE across all 12 model x checkpoint pairs (max diff = {max_seed_diff:.2e}).",
    )

    # 7. Verify identical fit/test SHA-256 across all 36 seed runs & 15 contrasts
    record(
        "identical_fit_test_cohort_sha256",
        bool(seed_df["fit_sha256"].eq(scope["fit_sha256"]).all())
        and bool(seed_df["test_sha256"].eq(scope["test_sha256"]).all())
        and bool(four_df["fit_sha256"].eq(scope["fit_sha256"]).all())
        and bool(four_df["test_sha256"].eq(scope["test_sha256"]).all()),
        f"All 4 models share identical fit_sha256 ({scope['fit_sha256'][:12]}...) and test_sha256 ({scope['test_sha256'][:12]}...).",
    )

    # 8. Verify retrospective flag set on every ERA5 contrast and prospective flag false in config
    era_flagged = bool(four_df.loc[four_df["contrast"].str.contains("ERA5"), "retrospective_weather"].all())
    loc_not_retro = bool((~four_df.loc[~four_df["contrast"].str.contains("ERA5"), "retrospective_weather"]).all())
    record(
        "retrospective_weather_properly_flagged",
        era_flagged and loc_not_retro and (cfg["features"]["weather_features"]["prospective_available"] is False),
        "All ERA5 models/contrasts explicitly flagged retrospective=True; location_id flagged prospective_available=True.",
    )

    # 9. Verify no target leakage in config feature definitions
    all_feats = set(cfg["features"]["F2_base"]) | {cfg["features"]["location_feature"]["column"]} | set(cfg["features"]["weather_features"]["columns"])
    forbidden = {"finishtime", "runtime", "transition1time", "transition2time", "gap_min", "percentilerank"}
    record(
        "no_target_leakage_in_feature_config",
        len(all_feats & forbidden) == 0,
        "Zero target or post-bike split variables in base/location/weather feature lists.",
    )

    # 10. Verify coverage audit table completeness
    ev2_new_cov = cov_df[(cov_df["evaluation"] == "II") & (cov_df["role"] == "test") & (cov_df["tier"] == "new")].iloc[0]
    record(
        "coverage_audit_verified",
        int(ev2_new_cov["verified_location_races"]) == 85 and int(ev2_new_cov["era5_matched_single_day_races"]) == 85,
        "Coverage audit confirms 85/85 Eval II new-location races (92,966 rows) have 100% verified location + single-day ERA5.",
    )

    return {
        "status": "PASS",
        "total_checks": len(checks),
        "passed_checks": sum(c["passed"] for c in checks),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="Retrain all 36 CatBoost models from PR #12 handoff.")
    parser.add_argument(
        "--retrain-only",
        type=str,
        default=None,
        help="Optional comma-separated CP:MODEL list to retrain while reusing cached exact cluster sums & seeds.",
    )
    parser.add_argument("--handoff-dir", type=Path, help="Path to extracted Ban_giao_Thao_RQ2_CatBoost_diem directory.")
    parser.add_argument("--threads", type=int, default=8, help="CatBoost threads (default: 8).")
    parser.add_argument("--validate-only", action="store_true", help="Run standalone validations without regenerating figures.")
    args = parser.parse_args()

    cfg = read_json(CONFIG_PATH)

    if args.retrain:
        if not args.handoff_dir or not args.handoff_dir.is_dir():
            raise SystemExit("--retrain requires --handoff-dir pointing to Ban_giao_Thao_RQ2_CatBoost_diem")
        retrain_subset = None
        existing_clusters = None
        existing_seeds = None
        if args.retrain_only:
            retrain_subset = {tuple(tok.strip().split(":", 1)) for tok in args.retrain_only.split(",") if tok.strip()}
            existing_clusters = pd.read_csv(TABLES_DIR / "rq2_four_way_paired_clusters.csv")
            existing_seeds = pd.read_csv(TABLES_DIR / "rq2_four_way_by_seed.csv")
        train_df, test_df, aud_df = prepare_matched_cohort(args.handoff_dir, cfg)
        four_way_df, seed_df, cluster_df = run_four_way_training(
            train_df,
            test_df,
            cfg,
            args.threads,
            retrain_only=retrain_subset,
            existing_clusters=existing_clusters,
            existing_seeds=existing_seeds,
        )
        ref_tables = export_handoff_reference_tables(args.handoff_dir, four_way_df, aud_df)

        write_csv(four_way_df, TABLES_DIR / "rq2_four_way_ablation_eval2_new.csv")
        write_csv(seed_df, TABLES_DIR / "rq2_four_way_by_seed.csv")
        write_csv(cluster_df, TABLES_DIR / "rq2_four_way_paired_clusters.csv")
        for name, df in ref_tables.items():
            write_csv(df, TABLES_DIR / f"{name}.csv")

    validation = validate_outputs(cfg, TABLES_DIR)

    if not args.validate_only:
        loc_df = pd.read_csv(TABLES_DIR / "rq2_location_verified_tiers.csv")
        four_df = pd.read_csv(TABLES_DIR / "rq2_four_way_ablation_eval2_new.csv")
        figs = make_figures(loc_df, four_df, FIGURES_DIR)
        validation["generated_figures"] = figs
        write_json(validation, TABLES_DIR / "rq2_location_weather_validation.json")
        print(f"PASS: {validation['passed_checks']}/{validation['total_checks']} location+weather validation checks passed.")
        print(f"Generated figures ({len(figs)}): {', '.join(figs)}")
    else:
        print(f"VALIDATE-ONLY PASS: {validation['passed_checks']}/{validation['total_checks']} location+weather validation checks passed.")


if __name__ == "__main__":
    main()

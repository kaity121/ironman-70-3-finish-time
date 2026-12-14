"""Diagnostic C1 (+SwimTime) ablations for RF_Thuany to reproduce and quantify the
unseen=0 vs unseen=max_rank+1 sensitivity across both:
1. verbatim eventlocation (reproducing the 49.11 vs 36.97 min Phase II C1 finding), and
2. verified location_id (from race_location_map_verified.csv).
Writes results to thuany_baseline/c1_unseen_diagnostics.csv without modifying main outputs.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import run_thuany_baseline as rtb

OUT_DIR = Path(__file__).resolve().parent


def run_c1_variant(
    fit_df: pd.DataFrame,
    test_df: pd.DataFrame,
    location_col: str,
    unseen_mode: str,
    rf_kwargs: dict,
) -> dict[str, float | int]:
    country_map, country_max_p1 = rtb.fit_freq_rank_map(fit_df["countryiso"])
    loc_map, loc_max_p1 = rtb.fit_freq_rank_map(fit_df[location_col])

    ctry_unseen = 0 if unseen_mode == "zero" else country_max_p1
    loc_unseen = 0 if unseen_mode == "zero" else loc_max_p1

    def feat(frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack(
            [
                (frame["gender"] == "M").astype(np.float32).to_numpy(),
                frame["ageband"].astype(np.float32).to_numpy(),
                frame["countryiso"].map(country_map).fillna(ctry_unseen).astype(np.float32).to_numpy(),
                frame[location_col].map(loc_map).fillna(loc_unseen).astype(np.float32).to_numpy(),
                frame["swimtime"].astype(np.float32).to_numpy(),
            ]
        )

    x_fit = feat(fit_df)
    x_test = feat(test_df)
    y_fit = fit_df["finishtime"].to_numpy(dtype=np.float64)

    rf = RandomForestRegressor(**rf_kwargs)
    rf.fit(x_fit, y_fit)
    preds = rf.predict(x_test)
    del rf, x_fit, x_test
    gc.collect()

    err_min = (preds - test_df["finishtime"].to_numpy(dtype=np.float64)) / 60.0
    abs_err = np.abs(err_min)
    eq_race = float(pd.Series(abs_err).groupby(test_df["raceid"].to_numpy()).mean().mean())

    seen_mask = test_df[location_col].isin(loc_map).to_numpy()
    unseen_mask = ~seen_mask

    return {
        "n_test": int(len(test_df)),
        "races": int(test_df["raceid"].nunique()),
        "mae_minutes": float(abs_err.mean()),
        "rmse_minutes": float(np.sqrt(np.mean(err_min**2))),
        "bias_minutes": float(err_min.mean()),
        "p90_minutes": float(np.quantile(abs_err, 0.90)),
        "equal_race_mae_minutes": eq_race,
        "seen_loc_rows": int(seen_mask.sum()),
        "seen_loc_mae": float(abs_err[seen_mask].mean()) if seen_mask.any() else 0.0,
        "seen_loc_bias": float(err_min[seen_mask].mean()) if seen_mask.any() else 0.0,
        "unseen_loc_rows": int(unseen_mask.sum()),
        "unseen_loc_mae": float(abs_err[unseen_mask].mean()) if unseen_mask.any() else 0.0,
        "unseen_loc_bias": float(err_min[unseen_mask].mean()) if unseen_mask.any() else 0.0,
    }


def main() -> None:
    t0 = time.time()
    m = rtb.load_locked_cohort()
    specs = [
        ("eventlocation", "zero", "c1_verbatim_unseen_zero"),
        ("eventlocation", "max_rank_plus_1", "c1_verbatim_unseen_maxrank"),
        ("location_id", "zero", "c1_location_id_unseen_zero"),
        ("location_id", "max_rank_plus_1", "c1_location_id_unseen_maxrank"),
    ]

    rows = []
    for location_col, unseen_mode, name in specs:
        for period in rtb.PERIODS:
            fit_df, test_df = rtb.prepare_period_splits(m, period, location_col=location_col)
            t1 = time.time()
            res = run_c1_variant(fit_df, test_df, location_col, unseen_mode, dict(rtb.RF_PARAMS))
            elapsed = time.time() - t1
            rows.append(
                {
                    "split": period,
                    "checkpoint": "C1",
                    "location_feature": location_col,
                    "variant": name,
                    "unseen_mode": unseen_mode,
                    "seed": int(rtb.RF_PARAMS["random_state"]),
                    **res,
                    "fit_seconds": round(elapsed, 2),
                }
            )
            print(
                f"Phase {period} C1 | {name:30s} | MAE={res['mae_minutes']:.4f} | "
                f"unseen_MAE={res['unseen_loc_mae']:.4f} (bias={res['unseen_loc_bias']:+.4f}) | {elapsed:.1f}s",
                flush=True,
            )

    out_path = OUT_DIR / "c1_unseen_diagnostics.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

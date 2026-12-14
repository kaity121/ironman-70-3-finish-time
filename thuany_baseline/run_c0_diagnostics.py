"""Diagnostic C0 ablations for RF_Thuany across both eventlocation (verbatim) and
verified location_id to empirically isolate:
1. unseen encoding: max_rank + 1 vs 0
2. tree regularization: sklearn defaults (depth=None, leaf=1) vs (depth=12, leaf=50)
3. adding eventyear
Writes results to thuany_baseline/c0_diagnostics.csv without modifying main outputs.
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


def run_variant(
    fit_df: pd.DataFrame,
    test_df: pd.DataFrame,
    location_col: str,
    unseen_mode: str,
    add_year: bool,
    rf_kwargs: dict,
) -> dict[str, float]:
    country_map, country_max_p1 = rtb.fit_freq_rank_map(fit_df["countryiso"])
    loc_map, loc_max_p1 = rtb.fit_freq_rank_map(fit_df[location_col])

    ctry_unseen = 0 if unseen_mode == "zero" else country_max_p1
    loc_unseen = 0 if unseen_mode == "zero" else loc_max_p1

    def feat(frame: pd.DataFrame) -> np.ndarray:
        cols = [
            (frame["gender"] == "M").astype(np.float32).to_numpy(),
            frame["ageband"].astype(np.float32).to_numpy(),
            frame["countryiso"].map(country_map).fillna(ctry_unseen).astype(np.float32).to_numpy(),
            frame[location_col].map(loc_map).fillna(loc_unseen).astype(np.float32).to_numpy(),
        ]
        if add_year:
            cols.append(frame["eventyear"].astype(np.float32).to_numpy())
        return np.column_stack(cols)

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
    return {
        "mae_minutes": float(abs_err.mean()),
        "rmse_minutes": float(np.sqrt(np.mean(err_min**2))),
        "bias_minutes": float(err_min.mean()),
        "p90_minutes": float(np.quantile(abs_err, 0.90)),
        "pred_mean_minutes": float(preds.mean() / 60.0),
    }


def main() -> None:
    t0 = time.time()
    m = rtb.load_locked_cohort()

    variants = [
        ("baseline_maxrank_default", "max_rank_plus_1", False, dict(rtb.RF_PARAMS)),
        ("unseen_zero_default", "zero", False, dict(rtb.RF_PARAMS)),
        (
            "maxrank_depth12_leaf50",
            "max_rank_plus_1",
            False,
            {**rtb.RF_PARAMS, "max_depth": 12, "min_samples_leaf": 50},
        ),
        ("maxrank_default_plus_year", "max_rank_plus_1", True, dict(rtb.RF_PARAMS)),
        (
            "unseen_zero_depth12_leaf50",
            "zero",
            False,
            {**rtb.RF_PARAMS, "max_depth": 12, "min_samples_leaf": 50},
        ),
    ]

    rows = []
    for location_col in ("eventlocation", "location_id"):
        for period in rtb.PERIODS:
            fit_df, test_df = rtb.prepare_period_splits(m, period, location_col=location_col)
            for name, unseen_mode, add_year, rf_kw in variants:
                t1 = time.time()
                res = run_variant(fit_df, test_df, location_col, unseen_mode, add_year, rf_kw)
                elapsed = time.time() - t1
                rows.append(
                    {
                        "split": period,
                        "location_feature": location_col,
                        "variant": name,
                        "unseen_mode": unseen_mode,
                        "add_year": add_year,
                        "max_depth": str(rf_kw["max_depth"]),
                        "min_samples_leaf": rf_kw["min_samples_leaf"],
                        **res,
                        "seconds": round(elapsed, 2),
                    }
                )
                print(
                    f"Phase {period} | {location_col:13s} | {name:26s} | "
                    f"MAE={res['mae_minutes']:.4f} | Bias={res['bias_minutes']:+.4f} | ({elapsed:.1f}s)",
                    flush=True,
                )

    out_path = OUT_DIR / "c0_diagnostics.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

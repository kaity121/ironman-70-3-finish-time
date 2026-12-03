"""Standardize EventLocation -> EventName, verify RQ2 comparisons, and generate RQ2 outputs.

This script operates strictly on the frozen, packaged IRONMAN 70.3 V2 experimental
tables referenced by `config/rq2_eventname_config.json`. It never modifies raw
source data, frozen V24-V40 reference outputs, or RQ1/RQ3 tables.

Usage:
    python tools/run_rq2_eventname.py
    python tools/run_rq2_eventname.py --validate-only
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/rq2_eventname_config.json"

TIER_MAP = {
    "seen_fit": "Seen in Training",
    "calibration_only": "Calibration-only",
    "new": "Unseen",
    "unverified": "Unverified (Empty)",
}
TIER_ORDER = ["Seen in Training", "Calibration-only", "Unseen", "Unverified (Empty)"]
RAW_TIER_ORDER = ["seen_fit", "calibration_only", "new", "unverified"]
CHECKPOINTS = ["C0", "C1", "C2"]
EVALUATIONS = ["I", "II"]
CHECKPOINT_LABELS = {
    "C0": "C0 (Pre-race)",
    "C1": "C1 (After swimming)",
    "C2": "C2 (After cycling)",
}


def read_csv_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def parse_bool_strict(val: Any) -> bool | None:
    s = str(val).strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "":
        return None
    raise ValueError(f"Unexpected boolean token: {val!r}")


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


def load_sources(cfg: dict[str, Any]) -> dict[str, Any]:
    src = cfg["source_artifacts"]
    return {
        "lock": read_json(ROOT / cfg["parent_design_lock"]["reference_config"]),
        "location_map": read_csv_raw(ROOT / src["location_map"]),
        "location_tiers": read_csv_raw(ROOT / src["location_tiers"]),
        "location_tier_summary": read_csv_raw(ROOT / src["location_tier_summary"]),
        "split_role_summary": read_csv_raw(ROOT / src["split_role_summary"]),
        "dev_geo_deltas": read_csv_raw(ROOT / src["dev_geo_deltas"]),
        "rq2_final": read_csv_raw(ROOT / src["rq2_final"]),
        "final_rq2_numbers": read_csv_raw(ROOT / src["final_rq2_numbers"]),
        "v28": pd.read_csv(ROOT / src["v28_prediction_checks"]),
        "tables_rq1": pd.read_csv(ROOT / src["tables_rq1_final"]),
        "ci_dmae": read_csv_raw(ROOT / src["ci_dmae_final"]),
        "qc_pairs": pd.read_csv(ROOT / src["qc_sensitivity_pairs"]),
        "qc_final": pd.read_csv(ROOT / src["qc_sensitivity_final"]),
        "name_holdout": read_csv_raw(ROOT / src["name_holdout_groups"]),
        "robustness": pd.read_csv(ROOT / src["robustness"]),
        "final_numbers": read_json(ROOT / src["final_numbers"]),
        "final_numbers_v37": read_json(ROOT / src["final_numbers_v37"]),
    }


def standardize_datasets(data: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Rename source column `eventlocation` -> `EventName` with zero value mutation."""
    lm = data["location_map"].copy()
    lt = data["location_tiers"].copy()
    nh = data["name_holdout"].copy()

    lm_std = lm.rename(columns={"eventlocation": "EventName"})
    lm_std["raceid"] = lm_std["raceid"].astype(int)
    lm_std["eventyear"] = lm_std["eventyear"].astype(int)

    lt_std = lt.rename(columns={"eventlocation": "EventName"})
    lt_std["raceid"] = lt_std["raceid"].astype(int)
    lt_std["rows"] = lt_std["rows"].astype(int)
    lt_std["eventyear"] = lt_std["eventyear"].astype(int)
    lt_std["EventName_tier"] = lt_std["raw_tier"].map(TIER_MAP)
    if lt_std["EventName_tier"].isna().any():
        raise ValueError("Unmapped raw_tier value detected in location_tiers.csv")

    # Reorder key columns cleanly for RQ2 inspection while preserving every original field
    front_lt = [
        "evaluation",
        "raceid",
        "eventyear",
        "EventName",
        "EventName_tier",
        "raw_tier",
        "rows",
        "source",
        "candidate_name",
    ]
    rest_lt = [c for c in lt_std.columns if c not in front_lt]
    lt_std = lt_std[front_lt + rest_lt]

    nh_std = nh.rename(columns={"eventlocation": "EventName"})
    nh_std["group"] = nh_std["group"].astype(int)

    return {
        "eventname_map": lm_std,
        "eventname_tiers": lt_std,
        "eventname_holdout": nh_std,
    }


def build_tier_composition(lm_std: pd.DataFrame, lt_std: pd.DataFrame) -> pd.DataFrame:
    """Summarize exact test records, races, unique EventName strings, and casing diagnostics."""
    rows = []
    windows = {
        "I": {"fit": (2004, 2016), "cal": (2017, 2018)},
        "II": {"fit": (2004, 2018), "cal": (2019, 2020)},
    }
    for ev in EVALUATIONS:
        fit_df = lm_std[lm_std["eventyear"].between(*windows[ev]["fit"])]
        cal_df = lm_std[lm_std["eventyear"].between(*windows[ev]["cal"])]
        fit_exact = set(fit_df["EventName"])
        cal_exact = set(cal_df["EventName"])
        fit_cf = {x.casefold() for x in fit_exact}
        cal_cf = {x.casefold() for x in cal_exact}
        fit_cand = set(fit_df["candidate_name"])
        cal_cand = set(cal_df["candidate_name"])

        sub_ev = lt_std[lt_std["evaluation"] == ev]
        total_rows = int(sub_ev["rows"].sum())

        for raw_tier in RAW_TIER_ORDER:
            g = sub_ev[sub_ev["raw_tier"] == raw_tier]
            n_rows = int(g["rows"].sum())
            n_races = int(g["raceid"].nunique())
            n_unique = int(g["EventName"].nunique())
            cf_in_fit_races = int(g["EventName"].str.casefold().isin(fit_cf).sum())
            cf_in_fit_rows = int(g.loc[g["EventName"].str.casefold().isin(fit_cf), "rows"].sum())
            cf_in_cal_mask = (~g["EventName"].str.casefold().isin(fit_cf)) & (
                g["EventName"].str.casefold().isin(cal_cf)
            )
            cf_in_cal_races = int(cf_in_cal_mask.sum())
            cf_in_cal_rows = int(g.loc[cf_in_cal_mask, "rows"].sum())
            cand_in_prior_mask = g["candidate_name"].isin(fit_cand | cal_cand)
            cand_in_prior_races = int(cand_in_prior_mask.sum())
            cand_in_prior_rows = int(g.loc[cand_in_prior_mask, "rows"].sum())

            rows.append(
                {
                    "evaluation": ev,
                    "EventName_tier": TIER_MAP[raw_tier],
                    "raw_tier": raw_tier,
                    "test_records": n_rows,
                    "share_of_test_records": round(n_rows / total_rows, 6) if total_rows else 0.0,
                    "test_races": n_races,
                    "unique_event_names": n_unique,
                    "meets_scoring_threshold": bool(n_rows >= 200 and n_races >= 20),
                    "diag_casefold_match_fit_races": cf_in_fit_races,
                    "diag_casefold_match_fit_records": cf_in_fit_rows,
                    "diag_casefold_match_cal_only_races": cf_in_cal_races,
                    "diag_casefold_match_cal_only_records": cf_in_cal_rows,
                    "diag_candidate_match_prior_races": cand_in_prior_races,
                    "diag_candidate_match_prior_records": cand_in_prior_rows,
                }
            )
    return pd.DataFrame(rows)


def build_rq2_tables(
    data: dict[str, Any],
    std: dict[str, pd.DataFrame],
    tier_comp: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    rq2_raw = data["rq2_final"].copy()
    v28 = data["v28"].copy()
    ci_dmae = data["ci_dmae"].copy()
    qc_pairs = data["qc_pairs"].copy()
    qc_final = data["qc_final"].copy()
    dev_geo = data["dev_geo_deltas"].copy()

    # Lookup unique EventName count per (evaluation, raw_tier)
    unique_lookup = {
        (r.evaluation, r.raw_tier): int(r.unique_event_names)
        for r in tier_comp.itertuples(index=False)
    }

    contrast_meta = {
        ("CB_point", "CB_F2"): (
            "CatBoost_With_vs_Without_EventName",
            "CatBoost (With EventName, F3)",
            "CatBoost (Without EventName, F2)",
            "Primary",
        ),
        ("Hier", "OLS"): (
            "Hier_REML_vs_OLS_Without_EventName",
            "Hierarchical REML (With EventName RI)",
            "OLS (Without EventName, F2)",
            "Secondary_Linear",
        ),
        ("Hier", "LR_name"): (
            "Hier_REML_vs_LR_OneHot_EventName",
            "Hierarchical REML (With EventName RI)",
            "Linear Regression (With One-Hot EventName, F3)",
            "Secondary_Linear",
        ),
    }

    tier_rows = []
    for r in rq2_raw.itertuples(index=False):
        cid, left_lbl, right_lbl, role = contrast_meta[(r.left, r.right)]
        scored = r.status == "scored"
        ci0 = parse_bool_strict(r.ci_contains_zero) if scored else None
        tier_rows.append(
            {
                "evaluation": r.evaluation,
                "checkpoint": r.checkpoint,
                "checkpoint_label": CHECKPOINT_LABELS[r.checkpoint],
                "EventName_tier": TIER_MAP[r.raw_tier],
                "raw_tier": r.raw_tier,
                "contrast_role": role,
                "contrast_id": cid,
                "model_left": r.left,
                "model_left_label": left_lbl,
                "model_right": r.right,
                "model_right_label": right_lbl,
                "test_records": int(r.rows),
                "test_races": int(r.races),
                "unique_event_names": unique_lookup[(r.evaluation, r.raw_tier)],
                "mae_left_minutes": float(r.mae_left_minutes) if scored else np.nan,
                "mae_right_minutes": float(r.mae_right_minutes) if scored else np.nan,
                "delta_mae_minutes": float(r.delta_mae_minutes) if scored else np.nan,
                "ci95_low_minutes": float(r.lo95) if scored else np.nan,
                "ci95_high_minutes": float(r.hi95) if scored else np.nan,
                "ci_contains_zero": ci0,
                "id_sha256": r.id_sha256 if scored else "",
                "status": r.status,
            }
        )

    tier_all = pd.DataFrame(tier_rows)

    # Primary CatBoost table with explicit With/Without EventName column names
    primary = tier_all[tier_all["contrast_id"] == "CatBoost_With_vs_Without_EventName"].copy()
    primary = primary.rename(
        columns={
            "mae_left_minutes": "mae_with_EventName_minutes",
            "mae_right_minutes": "mae_without_EventName_minutes",
        }
    )[
        [
            "evaluation",
            "checkpoint",
            "checkpoint_label",
            "EventName_tier",
            "raw_tier",
            "test_records",
            "test_races",
            "unique_event_names",
            "mae_with_EventName_minutes",
            "mae_without_EventName_minutes",
            "delta_mae_minutes",
            "ci95_low_minutes",
            "ci95_high_minutes",
            "ci_contains_zero",
            "id_sha256",
            "status",
        ]
    ].reset_index(drop=True)

    # Build Overall (pooled full test set) MAE & Delta MAE table
    overall_rows = []
    lt_std = std["eventname_tiers"]
    unique_total = {
        ev: int(lt_std.loc[lt_std["evaluation"] == ev, "EventName"].nunique())
        for ev in EVALUATIONS
    }

    def v28_mean_mae(ev: str, cp: str, model_code: str) -> tuple[float, int, int, str]:
        if model_code == "CB_point":
            m, f = "CB_point", "F3"
        elif model_code == "CB_F2":
            m, f = "CB_point", "F2"
        elif model_code == "Hier":
            m, f = "Hier", "F2"
        elif model_code == "LR_name":
            m, f = "LR_name", "F3"
        elif model_code == "OLS":
            m, f = "OLS", "F2"
        else:
            raise ValueError(model_code)
        sub = v28[
            (v28["evaluation"] == ev)
            & (v28["checkpoint"] == cp)
            & (v28["role"] == "test")
            & (v28["model"] == m)
            & (v28["family"] == f)
        ]
        if len(sub) == 0:
            raise ValueError(f"Missing V28 entries for {ev}/{cp}/{model_code}")
        return (
            float(sub["mae_minutes"].mean()),
            int(sub["rows"].iloc[0]),
            int(sub["races"].iloc[0]),
            str(sub["id_sha256"].iloc[0]),
        )

    for ev in EVALUATIONS:
        for cp in CHECKPOINTS:
            for (left_m, right_m), (cid, left_lbl, right_lbl, role) in contrast_meta.items():
                sub_scored = tier_all[
                    (tier_all["evaluation"] == ev)
                    & (tier_all["checkpoint"] == cp)
                    & (tier_all["model_left"] == left_m)
                    & (tier_all["model_right"] == right_m)
                    & (tier_all["status"] == "scored")
                ]
                tot_rows = int(sub_scored["test_records"].sum())
                tot_races = int(sub_scored["test_races"].sum())
                w_left = float(
                    (sub_scored["mae_left_minutes"] * sub_scored["test_records"]).sum() / tot_rows
                )
                w_right = float(
                    (sub_scored["mae_right_minutes"] * sub_scored["test_records"]).sum() / tot_rows
                )
                w_delta = w_left - w_right

                # Cross-check against V28 test MAE
                v_left, v_rows_l, v_races_l, sha_l = v28_mean_mae(ev, cp, left_m)
                v_right, v_rows_r, v_races_r, sha_r = v28_mean_mae(ev, cp, right_m)
                assert v_rows_l == v_rows_r == tot_rows, f"Row mismatch {ev}/{cp}/{cid}"
                assert v_races_l == v_races_r == tot_races, f"Race mismatch {ev}/{cp}/{cid}"
                assert sha_l == sha_r, f"Test ID SHA mismatch {ev}/{cp}/{cid}"
                assert math.isclose(w_left, v_left, abs_tol=1e-12), f"Left MAE mismatch {ev}/{cp}/{cid}"
                assert math.isclose(w_right, v_right, abs_tol=1e-12), f"Right MAE mismatch {ev}/{cp}/{cid}"

                # CI availability: exact for Eval II (Unseen == 100% of test) and for Hier vs LR_name (via ci_dmae_final.csv P-group Hier vs LR)
                ci_lo: float | None = None
                ci_hi: float | None = None
                ci0: bool | None = None
                ci_source = "N/A (per-record prediction Parquets excluded from Git; see per-tier CIs)"

                if ev == "II":
                    only_row = sub_scored.iloc[0]
                    ci_lo = float(only_row["ci95_low_minutes"])
                    ci_hi = float(only_row["ci95_high_minutes"])
                    ci0 = bool(only_row["ci_contains_zero"])
                    ci_source = "rq2_final.csv (Unseen tier equals 100% of Evaluation II test set)"
                elif (left_m, right_m) == ("Hier", "LR_name"):
                    ci_match = ci_dmae[
                        (ci_dmae["evaluation"] == ev)
                        & (ci_dmae["checkpoint"] == cp)
                        & (ci_dmae["group"] == "P")
                        & (ci_dmae["left"] == "Hier")
                        & (ci_dmae["right"] == "LR")
                    ]
                    assert len(ci_match) == 1
                    cm = ci_match.iloc[0]
                    assert math.isclose(float(cm["delta_mae_minutes"]), w_delta, abs_tol=1e-12)
                    ci_lo = float(cm["lo95"])
                    ci_hi = float(cm["hi95"])
                    ci0 = parse_bool_strict(cm["ci_contains_zero"])
                    ci_source = "ci_dmae_final.csv (group=P, Hier vs LR; LR predictions identical to LR_name)"

                overall_rows.append(
                    {
                        "evaluation": ev,
                        "checkpoint": cp,
                        "checkpoint_label": CHECKPOINT_LABELS[cp],
                        "contrast_role": role,
                        "contrast_id": cid,
                        "model_left": left_m,
                        "model_left_label": left_lbl,
                        "model_right": right_m,
                        "model_right_label": right_lbl,
                        "test_records": tot_rows,
                        "test_races": tot_races,
                        "unique_event_names": unique_total[ev],
                        "mae_left_minutes": w_left,
                        "mae_right_minutes": w_right,
                        "delta_mae_minutes": w_delta,
                        "ci95_low_minutes": ci_lo if ci_lo is not None else np.nan,
                        "ci95_high_minutes": ci_hi if ci_hi is not None else np.nan,
                        "ci_contains_zero": ci0,
                        "ci_source": ci_source,
                        "id_sha256": sha_l,
                    }
                )

    overall_df = pd.DataFrame(overall_rows)

    # QC-144 sensitivity table for RQ2 in Evaluation II
    qc_rq2 = qc_pairs[qc_pairs["group"] == "RQ2"].copy()
    qc_rq2["contrast_id"] = [
        contrast_meta[(l, r)][0] for l, r in zip(qc_rq2["left"], qc_rq2["right"])
    ]
    qc_rq2["delta_shift_drop144_minus_main"] = qc_rq2["drop144_delta"] - qc_rq2["main_delta"]
    # Attach model MAEs from qc_final
    mae_map_main = {
        (r.checkpoint, r.model): float(r.main_mae_minutes)
        for r in qc_final.itertuples(index=False)
    }
    mae_map_drop = {
        (r.checkpoint, r.model): float(r.drop144_mae_minutes)
        for r in qc_final.itertuples(index=False)
    }
    qc_rq2["main_mae_left"] = [mae_map_main[(c, m)] for c, m in zip(qc_rq2["checkpoint"], qc_rq2["left"])]
    qc_rq2["main_mae_right"] = [mae_map_main[(c, m)] for c, m in zip(qc_rq2["checkpoint"], qc_rq2["right"])]
    qc_rq2["drop144_mae_left"] = [mae_map_drop[(c, m)] for c, m in zip(qc_rq2["checkpoint"], qc_rq2["left"])]
    qc_rq2["drop144_mae_right"] = [mae_map_drop[(c, m)] for c, m in zip(qc_rq2["checkpoint"], qc_rq2["right"])]
    qc_rq2 = qc_rq2[
        [
            "evaluation",
            "checkpoint",
            "contrast_id",
            "left",
            "right",
            "main_mae_left",
            "main_mae_right",
            "main_delta",
            "drop144_mae_left",
            "drop144_mae_right",
            "drop144_delta",
            "delta_shift_drop144_minus_main",
            "sign_changed",
            "delta_order_changed",
        ]
    ].reset_index(drop=True)

    # Development-stage ladder (D1/D2) standardized with EventName labels
    dev_map = {
        "CB_F0": "CatBoost F0 (Base)",
        "CB_F1": "CatBoost F1 (+Continent)",
        "CB_F2": "CatBoost F2 (+CountryISO, No EventName)",
        "CB_F3": "CatBoost F3 (+EventName)",
        "Hier_REML": "Hierarchical REML (With EventName RI)",
        "LR_name": "Linear Regression (With One-Hot EventName)",
        "OLS_no_name": "OLS (Without EventName, F2)",
    }
    dev_std = dev_geo.copy()
    dev_std["delta_mae_minutes"] = dev_std["delta_mae_minutes"].astype(float)
    dev_std["left_label"] = dev_std["left"].map(dev_map)
    dev_std["right_label"] = dev_std["right"].map(dev_map)
    dev_std = dev_std[
        ["fold", "checkpoint", "left", "left_label", "right", "right_label", "delta_mae_minutes"]
    ]

    # Audit discrepancies table: final_numbers.json vs final_rq2_numbers.csv
    f2_raw = data["final_rq2_numbers"]
    fin_rq2 = data["final_numbers"]["rq2"]
    disc_rows = []
    for csv_row, json_row in zip(f2_raw.itertuples(index=False), fin_rq2):
        if csv_row.status == "scored":
            csv_ci0 = parse_bool_strict(csv_row.ci_contains_zero)
            json_ci0 = json_row["ci_contains_zero"]
            if csv_ci0 != json_ci0:
                disc_rows.append(
                    {
                        "source_file": "reference/results/evaluation/out/final_numbers.json (and V37_moi/out/final_numbers.json)",
                        "evaluation": csv_row.evaluation,
                        "checkpoint": csv_row.checkpoint,
                        "EventName_tier": TIER_MAP[csv_row.raw_tier],
                        "raw_tier": csv_row.raw_tier,
                        "delta_mae_minutes": float(csv_row.delta_mae_minutes),
                        "ci95_low_minutes": float(csv_row.lo95),
                        "ci95_high_minutes": float(csv_row.hi95),
                        "authoritative_csv_ci_contains_zero": csv_ci0,
                        "buggy_json_ci_contains_zero": json_ci0,
                        "root_cause": "report_locked.py line 25 cast CSV string 'False' with bool('False') -> True",
                    }
                )
    disc_df = pd.DataFrame(disc_rows)

    return {
        "rq2_tier_all_models": tier_all,
        "rq2_tier_primary_catboost": primary,
        "rq2_mae_overall": overall_df,
        "rq2_qc144_sensitivity": qc_rq2,
        "rq2_development_ladder": dev_std,
        "rq2_audit_discrepancies": disc_df,
    }


def make_figures(
    tables: dict[str, pd.DataFrame],
    tier_comp: pd.DataFrame,
    fig_dir: Path,
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    created: list[str] = []

    primary = tables["rq2_tier_primary_catboost"]
    tier_all = tables["rq2_tier_all_models"]
    overall = tables["rq2_mae_overall"]

    # ------------------------------------------------------------------
    # Figure 1: Primary CatBoost Delta MAE by EventName Tier with 95% CI
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
    strata = [
        ("I", "Seen in Training", "Eval I · Seen in Training\n(77,565 rec / 72 races / 62 names)", "#1B6B93", "o"),
        ("I", "Calibration-only", "Eval I · Calibration-only\n(27,828 rec / 34 races / 30 names)", "#E07A5F", "s"),
        ("I", "Unseen", "Eval I · Unseen\n(20,519 rec / 21 races / 18 names)", "#B22222", "D"),
        ("II", "Unseen", "Eval II · Unseen (100% of Test II)\n(329,366 rec / 258 races / 128 names)", "#6A3D9A", "^"),
    ]
    x_base = np.arange(len(CHECKPOINTS))
    offsets = np.linspace(-0.27, 0.27, len(strata))

    for offset, (ev, tier, label, color, marker) in zip(offsets, strata):
        sub = primary[
            (primary["evaluation"] == ev)
            & (primary["EventName_tier"] == tier)
            & (primary["status"] == "scored")
        ].set_index("checkpoint").loc[CHECKPOINTS]
        y = sub["delta_mae_minutes"].to_numpy()
        yerr_lo = y - sub["ci95_low_minutes"].to_numpy()
        yerr_hi = sub["ci95_high_minutes"].to_numpy() - y
        sig = ~sub["ci_contains_zero"].astype(bool).to_numpy()

        ax.errorbar(
            x_base + offset,
            y,
            yerr=[yerr_lo, yerr_hi],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.8,
            capsize=4.5,
            markersize=7.5,
            label=label,
            zorder=4,
        )
        for xi, yi, lo, hi, is_sig in zip(x_base + offset, y, sub["ci95_low_minutes"], sub["ci95_high_minutes"], sig):
            star = "*" if is_sig else ""
            va = "bottom" if yi >= 0 else "top"
            y_text = hi + 0.12 if yi >= 0 else lo - 0.14
            ax.text(
                xi,
                y_text,
                f"{yi:+.2f}{star}",
                ha="center",
                va=va,
                fontsize=8.2,
                fontweight="bold" if is_sig else "normal",
                color=color,
            )

    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.2, zorder=2)
    ax.axhspan(-2.45, 0.0, color="#EAF4F4", alpha=0.35, zorder=1)
    ax.axhspan(0.0, 4.35, color="#FDF0ED", alpha=0.35, zorder=1)
    ax.text(-0.48, -2.28, "EventName improves MAE (ΔMAE < 0)", ha="left", va="bottom", fontsize=9.2, color="#145369", style="italic")
    ax.text(2.48, 4.15, "EventName worsens MAE (ΔMAE > 0)", ha="right", va="top", fontsize=9.2, color="#8B1A1A", style="italic")

    ax.set_xticks(x_base)
    ax.set_xticklabels([CHECKPOINT_LABELS[c] for c in CHECKPOINTS], fontsize=10.5)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-2.45, 4.35)
    ax.set_ylabel("ΔMAE: With − Without EventName [min]")
    ax.set_title("RQ2 Primary Result: Effect of Adding EventName on CatBoost MAE by Appearance Tier (95% Cluster-Bootstrap CI)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=9.2)
    fig.text(
        0.01,
        0.005,
        "Source: Frozen V24-V40 RQ2 outputs (CB_point [F3] vs CB_F2 [F2], 3 seeds). 95% CI from 10,000 race-within-year bootstrap replicates. * denotes 95% CI excludes 0.",
        fontsize=8.2,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    p1 = fig_dir / "fig1_rq2_catboost_delta_by_tier.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    created.append(p1.name)

    # ------------------------------------------------------------------
    # Figure 2: Side-by-side MAE With vs Without EventName (Eval I & II)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), dpi=300, sharey=False)
    groups_plot = [
        ("I", "Seen in Training", "Eval I · Seen in Training"),
        ("I", "Calibration-only", "Eval I · Cal-only"),
        ("I", "Unseen", "Eval I · Unseen"),
        ("II", "Unseen", "Eval II · Unseen\n(All Test II)"),
    ]
    x_g = np.arange(len(groups_plot))
    width = 0.37

    for ax, cp in zip(axes, CHECKPOINTS):
        mae_with = []
        mae_without = []
        for ev, tier, _ in groups_plot:
            row = primary[
                (primary["evaluation"] == ev)
                & (primary["checkpoint"] == cp)
                & (primary["EventName_tier"] == tier)
            ].iloc[0]
            mae_with.append(row["mae_with_EventName_minutes"])
            mae_without.append(row["mae_without_EventName_minutes"])

        b1 = ax.bar(x_g - width / 2 - 0.015, mae_without, width, label="Without EventName (CB_F2)", color="#7A8B99")
        b2 = ax.bar(x_g + width / 2 + 0.015, mae_with, width, label="With EventName (CB_point)", color="#1B6B93")
        ymax = max(mae_with + mae_without)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + ymax * 0.015,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                )
        ax.set_xticks(x_g)
        ax.set_xticklabels([g[2] for g in groups_plot], fontsize=8.5, rotation=15, ha="right")
        ax.set_title(CHECKPOINT_LABELS[cp])
        ax.set_ylim(0, ymax * 1.16)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Test MAE [minutes]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False, fontsize=10)
    fig.suptitle("CatBoost Test MAE With vs Without EventName Across Checkpoints and EventName Tiers", y=0.99, fontsize=12.5, fontweight="bold")
    fig.text(
        0.01,
        0.01,
        "Source: Frozen V24-V40 RQ2 outputs (3-seed mean per-record MAE). Eval I test N=125,912 (127 races); Eval II test N=329,366 (258 races).",
        fontsize=8.2,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.89])
    p2 = fig_dir / "fig2_rq2_mae_with_vs_without.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    created.append(p2.name)

    # ------------------------------------------------------------------
    # Figure 3: Model-Family Contrast (CatBoost vs Linear REML/OLS/LR_name)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300, sharey=False)
    contrasts_plot = [
        ("CatBoost_With_vs_Without_EventName", "CatBoost: With − Without EventName (F3 − F2)", "#1B6B93", "o"),
        ("Hier_REML_vs_OLS_Without_EventName", "Linear: Hier REML − OLS (Without EventName)", "#D95F02", "s"),
        ("Hier_REML_vs_LR_OneHot_EventName", "Linear: Hier REML − LR (One-Hot EventName)", "#2CA02C", "^"),
    ]

    # Left panel: Evaluation I Seen in Training vs Unseen at C0/C1/C2 (focused on Unseen & Seen)
    panel_specs = [
        (axes[0], "I", "Seen in Training", "Evaluation I · Seen in Training (77,565 rec / 72 races)"),
        (axes[1], "II", "Unseen", "Evaluation II · Unseen / All Test II (329,366 rec / 258 races)"),
    ]
    c_offsets = [-0.20, 0.0, 0.20]
    for ax, ev, tier, title in panel_specs:
        for off, (cid, lbl, col, mk) in zip(c_offsets, contrasts_plot):
            sub = tier_all[
                (tier_all["evaluation"] == ev)
                & (tier_all["EventName_tier"] == tier)
                & (tier_all["contrast_id"] == cid)
            ].set_index("checkpoint").loc[CHECKPOINTS]
            y = sub["delta_mae_minutes"].to_numpy()
            ylo = y - sub["ci95_low_minutes"].to_numpy()
            yhi = sub["ci95_high_minutes"].to_numpy() - y
            ax.errorbar(
                x_base + off,
                y,
                yerr=[ylo, yhi],
                fmt=mk,
                color=col,
                ecolor=col,
                elinewidth=1.7,
                capsize=4,
                markersize=7,
                label=lbl,
            )
        ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.1)
        ax.set_xticks(x_base)
        ax.set_xticklabels([CHECKPOINT_LABELS[c] for c in CHECKPOINTS], fontsize=9.8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("ΔMAE [minutes] (Left − Right; < 0 favors Left)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, frameon=False, fontsize=9.3)
    fig.suptitle("Comparison of EventName Contrasts Across Tree (CatBoost) and Linear/Hierarchical Models", y=0.99, fontsize=12.2, fontweight="bold")
    fig.text(
        0.01,
        0.01,
        "Source: rq2_final.csv (95% cluster-bootstrap CIs, 10,000 replicates). Hier REML applies zero random intercept (u=0) to unseen EventNames.",
        fontsize=8.2,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.86])
    p3 = fig_dir / "fig3_rq2_linear_vs_catboost_contrast.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    created.append(p3.name)

    # ------------------------------------------------------------------
    # Figure 4: EventName Tier Composition & Cross-Source Casing Shift Diagnostic
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)

    # Panel A: Stacked share of test records by verbatim EventName tier
    ax = axes[0]
    ev_labels = ["Evaluation I\n(2019–2020 Kaggle)\nN = 125,912 / 127 races", "Evaluation II\n(2021–2023 Endurance)\nN = 329,366 / 258 races"]
    tier_colors = {
        "Seen in Training": "#1B6B93",
        "Calibration-only": "#E07A5F",
        "Unseen": "#8C2D19",
    }
    bottoms = np.zeros(2)
    for tier in ["Seen in Training", "Calibration-only", "Unseen"]:
        vals = []
        counts = []
        for ev in EVALUATIONS:
            r = tier_comp[(tier_comp["evaluation"] == ev) & (tier_comp["EventName_tier"] == tier)].iloc[0]
            vals.append(r["share_of_test_records"] * 100.0)
            counts.append((int(r["test_records"]), int(r["test_races"]), int(r["unique_event_names"])))
        bars = ax.bar([0, 1], vals, bottom=bottoms, width=0.56, color=tier_colors[tier], label=tier)
        for i, (b, v, (nr, nrc, nun)) in enumerate(zip(bars, vals, counts)):
            if v >= 20:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    bottoms[i] + v / 2,
                    f"{v:.1f}%\n{nr:,} rec\n{nrc} races · {nun} names",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.3,
                    fontweight="bold",
                )
            elif v >= 10:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    bottoms[i] + v / 2,
                    f"{v:.1f}% ({nr:,} rec)\n{nrc} races · {nun} names",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.6,
                    fontweight="bold",
                )
        bottoms += np.array(vals)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(ev_labels, fontsize=9.0)
    ax.set_ylabel("Share of Test Records (%)")
    ax.set_ylim(0, 108)
    ax.set_title("A. Locked Verbatim EventName Tier Composition")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, fontsize=8.8)

    # Panel B: Diagnostic of Evaluation II 100% Unseen under exact vs case-folded matching
    ax2 = axes[1]
    ev2_unseen = tier_comp[(tier_comp["evaluation"] == "II") & (tier_comp["raw_tier"] == "new")].iloc[0]
    total_ii = int(ev2_unseen["test_records"])
    diag_cats = [
        "Locked Verbatim\nMatch (Exact)",
        "Case-Folded Match\nDiagnostic (Not Used)",
        "Normalized Candidate\nDiagnostic (Not Used)",
    ]
    in_prior = [
        0.0,
        (ev2_unseen["diag_casefold_match_fit_records"] + ev2_unseen["diag_casefold_match_cal_only_records"]) / total_ii * 100.0,
        ev2_unseen["diag_candidate_match_prior_records"] / total_ii * 100.0,
    ]
    not_in_prior = [100.0 - v for v in in_prior]
    x_d = np.arange(3)
    ax2.bar(x_d, in_prior, width=0.52, color="#2A9D8F", label="Matched prior fit/cal string")
    ax2.bar(x_d, not_in_prior, bottom=in_prior, width=0.52, color="#8C2D19", label="Unmatched (Unseen)")
    for i, (m_pct, u_pct) in enumerate(zip(in_prior, not_in_prior)):
        if m_pct > 5:
            ax2.text(i, m_pct / 2, f"{m_pct:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
        ax2.text(i, m_pct + u_pct / 2, f"{u_pct:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
    ax2.set_xticks(x_d)
    ax2.set_xticklabels(diag_cats, fontsize=8.8)
    ax2.set_ylabel("Share of Evaluation II Test Records (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("B. Why Eval II Is 100% Unseen: Prefix Casing Shift")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=8.8)

    fig.suptitle("EventName History Coverage & Kaggle ('IRONMAN 70.3') vs Endurance ('Ironman 70.3') Casing Diagnostic", y=0.985, fontsize=11.8, fontweight="bold")
    fig.text(
        0.01,
        0.008,
        "Diagnostic bars in Panel B illustrate naming/casing overlap only; locked V2 models and tiers strictly use verbatim EventName without normalization.",
        fontsize=8.2,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    p4 = fig_dir / "fig4_rq2_eventname_tier_composition.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    created.append(p4.name)

    return created


def validate_all(
    cfg: dict[str, Any],
    data: dict[str, Any],
    std: dict[str, pd.DataFrame],
    tier_comp: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Run all Section 4.2, 5, 6, and 9 integrity checks."""
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            raise AssertionError(f"VALIDATION FAILED [{name}]: {detail}")

    lm_raw = data["location_map"]
    lt_raw = data["location_tiers"]
    nh_raw = data["name_holdout"]
    lm_std = std["eventname_map"]
    lt_std = std["eventname_tiers"]
    nh_std = std["eventname_holdout"]

    # 1. Row counts unchanged
    record(
        "row_counts_preserved",
        len(lm_std) == len(lm_raw) == 1028
        and len(lt_std) == len(lt_raw) == 385
        and len(nh_std) == len(nh_raw) == 323,
        f"location_map={len(lm_std)}, location_tiers={len(lt_std)}, name_holdout={len(nh_std)}",
    )

    # 2. Race IDs identical and ordered
    record(
        "race_ids_preserved",
        np.array_equal(lm_std["raceid"].to_numpy(), lm_raw["raceid"].astype(int).to_numpy())
        and np.array_equal(lt_std["raceid"].to_numpy(), lt_raw["raceid"].astype(int).to_numpy()),
        "All 1,028 race IDs in map and 385 test race IDs in tiers match exactly.",
    )

    # 3. Exact cell-by-cell value identity: EventName == eventlocation (no strip/alias/casing edits)
    record(
        "eventname_exact_value_identity",
        np.array_equal(lm_std["EventName"].to_numpy(), lm_raw["eventlocation"].to_numpy())
        and np.array_equal(lt_std["EventName"].to_numpy(), lt_raw["eventlocation"].to_numpy())
        and np.array_equal(nh_std["EventName"].to_numpy(), nh_raw["eventlocation"].to_numpy()),
        "100% exact string identity between source eventlocation and analytical EventName across all tables.",
    )

    # 4. Zero empty strings and zero whitespace-mutated strings
    record(
        "no_empty_or_whitespace_diff",
        int((lm_std["EventName"] == "").sum()) == 0
        and int((lm_std["EventName"] != lm_std["EventName"].str.strip()).sum()) == 0,
        "0 empty EventName values; 0 leading/trailing whitespace differences.",
    )

    # 5. Recompute raw_tier independently from EventName history -> exact match & mutual exclusivity
    tier_recomp_ok = True
    disjoint_ok = True
    for ev, (fit_y, cal_y) in [("I", ((2004, 2016), (2017, 2018))), ("II", ((2004, 2018), (2019, 2020)))]:
        fit_names = set(lm_std.loc[lm_std["eventyear"].between(*fit_y), "EventName"])
        cal_names = set(lm_std.loc[lm_std["eventyear"].between(*cal_y), "EventName"])
        sub = lt_std[lt_std["evaluation"] == ev]
        recomp = np.select(
            [sub["EventName"].eq(""), sub["EventName"].isin(fit_names), sub["EventName"].isin(cal_names)],
            ["unverified", "seen_fit", "calibration_only"],
            default="new",
        )
        if not np.array_equal(recomp, sub["raw_tier"].to_numpy()):
            tier_recomp_ok = False
        # Mutual exclusivity of both raceids and EventNames across tiers within an evaluation
        seen_names: set[str] = set()
        seen_races: set[int] = set()
        for t in RAW_TIER_ORDER:
            g = sub[sub["raw_tier"] == t]
            ns = set(g["EventName"])
            rs = set(g["raceid"])
            if (seen_names & ns) or (seen_races & rs):
                disjoint_ok = False
            seen_names |= ns
            seen_races |= rs
    record(
        "tier_recomputation_and_disjointness",
        tier_recomp_ok and disjoint_ok,
        "Independent recomputation of V14 tier rule on EventName matches location_tiers.csv 100%; tiers are mutually exclusive with zero temporal leakage.",
    )

    # 6. Locked split totals match design_lock_reference.json
    lock = data["lock"]
    ev1_rows = int(tier_comp.loc[tier_comp["evaluation"] == "I", "test_records"].sum())
    ev1_races = int(tier_comp.loc[tier_comp["evaluation"] == "I", "test_races"].sum())
    ev2_rows = int(tier_comp.loc[tier_comp["evaluation"] == "II", "test_records"].sum())
    ev2_races = int(tier_comp.loc[tier_comp["evaluation"] == "II", "test_races"].sum())
    record(
        "split_totals_match_design_lock",
        (ev1_rows, ev1_races) == (lock["sample_ids"]["I"]["test"]["rows"], lock["sample_ids"]["I"]["test"]["races"])
        and (ev2_rows, ev2_races) == (lock["sample_ids"]["II"]["test"]["rows"], lock["sample_ids"]["II"]["test"]["races"]),
        f"Eval I: {ev1_rows:,} rows / {ev1_races} races; Eval II: {ev2_rows:,} rows / {ev2_races} races.",
    )

    # 7. Exact arithmetic parity of MAE, Delta_MAE, and CI bounds
    tier_all = tables["rq2_tier_all_models"]
    scored = tier_all[tier_all["status"] == "scored"]
    max_delta_err = float((scored["mae_left_minutes"] - scored["mae_right_minutes"] - scored["delta_mae_minutes"]).abs().max())
    ci_bounds_ok = bool(((scored["ci95_low_minutes"] <= scored["delta_mae_minutes"]) & (scored["delta_mae_minutes"] <= scored["ci95_high_minutes"])).all())
    ci_zero_ok = bool((((scored["ci95_low_minutes"] <= 0.0) & (0.0 <= scored["ci95_high_minutes"])) == scored["ci_contains_zero"].astype(bool)).all())
    record(
        "rq2_arithmetic_and_ci_consistency",
        max_delta_err < 1e-12 and ci_bounds_ok and ci_zero_ok,
        f"Max |MAE_left - MAE_right - Delta_MAE| = {max_delta_err:.2e}; all 36 scored rows satisfy lo95 <= delta <= hi95 and exact ci_contains_zero.",
    )

    # 8. Exact parity between standardized primary table and original final_rq2_numbers.csv
    f2_orig = data["final_rq2_numbers"]
    prim = tables["rq2_tier_primary_catboost"]
    orig_scored = f2_orig[f2_orig["status"] == "scored"].reset_index(drop=True)
    prim_scored = prim[prim["status"] == "scored"].reset_index(drop=True)
    max_mae_diff = max(
        float((orig_scored["mae_left_minutes"].astype(float) - prim_scored["mae_with_EventName_minutes"]).abs().max()),
        float((orig_scored["mae_right_minutes"].astype(float) - prim_scored["mae_without_EventName_minutes"]).abs().max()),
        float((orig_scored["delta_mae_minutes"].astype(float) - prim_scored["delta_mae_minutes"]).abs().max()),
    )
    record(
        "mae_exact_parity_before_after_rename",
        len(prim) == len(f2_orig) == 24 and max_mae_diff == 0.0,
        f"Zero MAE drift after EventLocation -> EventName standardization (max diff = {max_mae_diff:.1e}).",
    )

    # 9. Overall weighted MAE matches V28 and tables_rq1_final.csv
    overall = tables["rq2_mae_overall"]
    rq1 = data["tables_rq1"]
    rq1_max_diff = 0.0
    for ev in EVALUATIONS:
        for cp in CHECKPOINTS:
            o_cb = overall[(overall["evaluation"] == ev) & (overall["checkpoint"] == cp) & (overall["model_left"] == "CB_point")].iloc[0]
            r_cb = rq1[(rq1["evaluation"] == ev) & (rq1["checkpoint"] == cp) & (rq1["model"] == "CB_point")].iloc[0]
            rq1_max_diff = max(rq1_max_diff, abs(float(o_cb["mae_left_minutes"]) - float(r_cb["mae_minutes"])))
    record(
        "overall_mae_matches_v28_and_rq1",
        rq1_max_diff < 1e-12,
        f"Pooled overall CB_point MAE matches tables_rq1_final.csv and v28_prediction_checks.csv (max diff = {rq1_max_diff:.2e}).",
    )

    # 10. No stale EventLocation column names in standardized outputs
    stale_cols = []
    for name, df in {**std, **tables, "rq2_tier_composition": tier_comp}.items():
        for c in df.columns:
            if "eventlocation" in c.lower():
                stale_cols.append(f"{name}.{c}")
    record(
        "no_stale_eventlocation_columns_in_rq2_outputs",
        len(stale_cols) == 0,
        "Zero stale 'eventlocation' column headers across all standardized RQ2 datasets and tables.",
    )

    # 11. Audit discrepancy check (documents known upstream final_numbers.json bug)
    disc_n = len(tables["rq2_audit_discrepancies"])
    record(
        "upstream_json_bug_documented",
        disc_n == 5,
        f"Confirmed and catalogued all {disc_n} ci_contains_zero boolean serialization discrepancies in frozen final_numbers.json.",
    )

    return {
        "status": "PASS",
        "total_checks": len(checks),
        "passed_checks": sum(c["passed"] for c in checks),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Run all validations without rewriting figures.")
    args = parser.parse_args()

    cfg = read_json(CONFIG_PATH)
    data = load_sources(cfg)
    std = standardize_datasets(data)
    tier_comp = build_tier_composition(std["eventname_map"], std["eventname_tiers"])
    tables = build_rq2_tables(data, std, tier_comp)
    validation = validate_all(cfg, data, std, tier_comp, tables)

    out_cfg = cfg["outputs"]
    data_dir = ROOT / out_cfg["data_dir"]
    tables_dir = ROOT / out_cfg["tables_dir"]
    figures_dir = ROOT / out_cfg["figures_dir"]

    if not args.validate_only:
        write_csv(std["eventname_map"], data_dir / "rq2_eventname_map.csv")
        write_csv(std["eventname_tiers"], data_dir / "rq2_eventname_tiers.csv")
        write_csv(std["eventname_holdout"], data_dir / "rq2_eventname_holdout_groups.csv")

        write_csv(tier_comp, tables_dir / "rq2_tier_composition.csv")
        for name, df in tables.items():
            write_csv(df, tables_dir / f"{name}.csv")

        figs = make_figures(tables, tier_comp, figures_dir)
        validation["generated_figures"] = figs
        write_json(validation, tables_dir / "rq2_validation_checks.json")
        print(f"PASS: {validation['passed_checks']}/{validation['total_checks']} validation checks passed.")
        print(f"Wrote standardized data -> {data_dir.relative_to(ROOT)}")
        print(f"Wrote RQ2 tables        -> {tables_dir.relative_to(ROOT)}")
        print(f"Wrote RQ2 figures ({len(figs)}) -> {figures_dir.relative_to(ROOT)}")
    else:
        print(f"VALIDATE-ONLY PASS: {validation['passed_checks']}/{validation['total_checks']} validation checks passed.")


if __name__ == "__main__":
    main()

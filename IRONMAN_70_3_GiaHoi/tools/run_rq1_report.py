"""Reconcile RQ1 point-prediction, Thuany (2025), and Nikolaidis (2023) outputs,
verify locked protocol integrity, and generate RQ1 tables and figures.

Usage:
    python tools/run_rq1_report.py
    python tools/run_rq1_report.py --validate-only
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

from rq1_location_gains import build_location_gains

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent

EVAL_OUT = ROOT / "reference" / "results" / "evaluation" / "out"
DEV_OUT = ROOT / "reference" / "results" / "V16_V23"
LOCK_REF_PATH = ROOT / "config" / "design_lock_reference.json"

RQ1_DIR = ROOT / "reports" / "RQ1"
DATA_DIR = RQ1_DIR / "data"
TABLES_DIR = RQ1_DIR / "tables"
FIGURES_DIR = RQ1_DIR / "figures"

UPSTREAM_THUANY_DIR = REPO_ROOT / "thuany_baseline"
UPSTREAM_NIKOLAIDIS_DIR = ROOT / "reference" / "results" / "Nikolaidis_2023"

CHECKPOINTS = ["C0", "C1", "C2"]
EVALUATIONS = ["I", "II"]
T_MODELS = ["LR", "RF_tuned", "CB_point", "q50"]
P_MODELS = ["LR", "RF_tuned", "CB_point", "Hier"]
ALL_V2_LEARNED = ["LR", "Hier", "RF_fixed", "RF_tuned", "CB_point", "q50"]

EXPECTED_DIMS = {
    "I": {
        "rows": 125912,
        "races": 127,
        "fit_rows": 495489,
        "fit_races": 440,
        "id_sha256": "5fa6eecef84a25bcced78e5e99ac528ca45f3b4ea53047b5a28e517a43f8d56b",
    },
    "II": {
        "rows": 329366,
        "races": 258,
        "fit_rows": 697267,
        "fit_races": 643,
        "id_sha256": "1768a6cff9155648d155f82e9ba0d67ec494e12c63e533fe8f5989fb97372893",
    },
}


def read_csv_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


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


EXPECTED_THUANY_LOC_SHA256 = "a85c678efddb84ceedd42e93db85625cdd0d4376e3b9f46ead9967646e280d8a"


def _validate_thuany_config_file(cfg_path: Path) -> None:
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing Thuany config file required to verify baseline source: {cfg_path}")
    cfg = read_json(cfg_path)
    gd = cfg.get("group_decisions", {})
    if (
        gd.get("location_feature") != "location_id"
        or gd.get("unseen_mode") != "max_rank_plus_1"
        or gd.get("seeds") != [42, 2026, 31415]
        or gd.get("location_map_lock", {}).get("sha256") != EXPECTED_THUANY_LOC_SHA256
    ):
        raise ValueError(
            f"Thuany baseline config at {cfg_path} does not match PR #10 commit 26383b6 "
            "(expected location_id + max_rank_plus_1 + 3 seeds + verified map lock)"
        )


def resolve_baseline_file(upstream_path: Path, snapshot_path: Path) -> tuple[Path, str]:
    """Use committed verified RQ1 snapshot when present, falling back to upstream after config check."""
    is_thuany = snapshot_path.name.startswith("thuany_") or upstream_path.parent == UPSTREAM_THUANY_DIR
    if snapshot_path.is_file():
        if is_thuany:
            _validate_thuany_config_file(DATA_DIR / "thuany_config.json")
        return snapshot_path, "rq1_verified_snapshot"
    if upstream_path.is_file():
        if is_thuany:
            _validate_thuany_config_file(UPSTREAM_THUANY_DIR / "config_thuany.json")
        return upstream_path, "upstream_branch_live"
    raise FileNotFoundError(f"Missing both {snapshot_path} and {upstream_path}")


def load_inputs() -> dict[str, Any]:
    sources: dict[str, str] = {}
    t_metrics_p, s1 = resolve_baseline_file(
        UPSTREAM_THUANY_DIR / "metrics_thuany.csv", DATA_DIR / "thuany_metrics.csv"
    )
    t_deltas_p, _ = resolve_baseline_file(
        UPSTREAM_THUANY_DIR / "checkpoint_deltas_thuany.csv",
        DATA_DIR / "thuany_checkpoint_deltas.csv",
    )
    t_comp_p, _ = resolve_baseline_file(
        UPSTREAM_THUANY_DIR / "comparison_vs_v2.csv",
        DATA_DIR / "thuany_comparison_vs_v2.csv",
    )
    t_c0_p, _ = resolve_baseline_file(
        UPSTREAM_THUANY_DIR / "c0_diagnostics.csv", DATA_DIR / "thuany_c0_diagnostics.csv"
    )
    t_c1_p, _ = resolve_baseline_file(
        UPSTREAM_THUANY_DIR / "c1_unseen_diagnostics.csv",
        DATA_DIR / "thuany_c1_unseen_diagnostics.csv",
    )
    t_rank_p, _ = resolve_baseline_file(
        UPSTREAM_THUANY_DIR / "rank_audit.csv", DATA_DIR / "thuany_rank_audit.csv"
    )
    t_tiers_p, _ = resolve_baseline_file(
        UPSTREAM_THUANY_DIR / "rq2_tiers_thuany.csv", DATA_DIR / "thuany_rq2_tiers.csv"
    )
    t_cfg_p, _ = resolve_baseline_file(
        UPSTREAM_THUANY_DIR / "config_thuany.json", DATA_DIR / "thuany_config.json"
    )

    n_comp_p, s2 = resolve_baseline_file(
        UPSTREAM_NIKOLAIDIS_DIR / "nikolaidis_rq1_comparison.csv",
        DATA_DIR / "nikolaidis_rq1_comparison.csv",
    )
    n_coef_p, _ = resolve_baseline_file(
        UPSTREAM_NIKOLAIDIS_DIR / "coefficients.csv",
        DATA_DIR / "nikolaidis_coefficients.csv",
    )
    n_cfg_p, _ = resolve_baseline_file(
        UPSTREAM_NIKOLAIDIS_DIR / "config_and_checks.json",
        DATA_DIR / "nikolaidis_config_and_checks.json",
    )

    sources["thuany"] = s1
    sources["nikolaidis"] = s2

    return {
        "sources": sources,
        "lock_ref": read_json(LOCK_REF_PATH),
        "tables_rq1": read_csv_raw(EVAL_OUT / "tables_rq1_final.csv"),
        "final_rq1": read_csv_raw(EVAL_OUT / "final_rq1_numbers.csv"),
        "ci_dmae": read_csv_raw(EVAL_OUT / "ci_dmae_final.csv"),
        "rq1_old_new": read_csv_raw(EVAL_OUT / "rq1_old_new.csv"),
        "b2_check": read_csv_raw(EVAL_OUT / "b2_check.csv"),
        "legacy_vs_locked": read_csv_raw(EVAL_OUT / "legacy_vs_locked.csv"),
        "qc_final": read_csv_raw(EVAL_OUT / "qc_sensitivity_final.csv"),
        "qc_pairs": read_csv_raw(EVAL_OUT / "qc_sensitivity_pairs.csv"),
        "qc_decision": read_json(EVAL_OUT / "qc_sensitivity_decision.json"),
        "final_numbers": read_json(EVAL_OUT / "final_numbers.json"),
        "thuany_metrics": read_csv_raw(t_metrics_p),
        "thuany_deltas": read_csv_raw(t_deltas_p),
        "thuany_comp": read_csv_raw(t_comp_p),
        "thuany_c0_diag": read_csv_raw(t_c0_p),
        "thuany_c1_diag": read_csv_raw(t_c1_p),
        "thuany_rank_audit": read_csv_raw(t_rank_p),
        "thuany_rq2_tiers": read_csv_raw(t_tiers_p),
        "thuany_cfg": read_json(t_cfg_p),
        "niko_comp": read_csv_raw(n_comp_p),
        "niko_coef": read_csv_raw(n_coef_p),
        "niko_cfg": read_json(n_cfg_p),
        "rf_loc_gains": pd.read_csv(TABLES_DIR / "rf_location_gains_multinomial.csv"),
        "b2_ver_gains": pd.read_csv(TABLES_DIR / "b2_verified_gains_multinomial.csv"),
        "rf_vs_b2_ver": pd.read_csv(TABLES_DIR / "rf_vs_b2_verified_multinomial.csv"),
        "rf_var_contrasts": pd.read_csv(TABLES_DIR / "rf_variant_contrasts_verified_multinomial.csv"),
        "rf_vs_thuany_cb": pd.read_csv(TABLES_DIR / "rf_vs_thuany_cb_verified_multinomial.csv"),
        "ci_diff_multinomial": pd.read_csv(DATA_DIR / "ci_diff_multinomial_vs_analyze.csv"),
        "parity_4files": pd.read_csv(DATA_DIR / "parity_local_vs_kaggle_4files.csv"),
    }


def model_metadata(model: str, checkpoint: str) -> tuple[str, str, str]:
    """Return (model_group, input_features, seeds_str)."""
    base_f3 = "gender, ageband, eventyear, countryiso, eventlocation"
    splits = {
        "C0": "",
        "C1": " + SwimTime",
        "C2": " + SwimTime + BikeTime",
    }[checkpoint]
    if model == "B0":
        return "domain_baseline", "None (global fit median FinishTime)", "0"
    if model == "B1":
        return "domain_baseline", "gender, agegroup (fit median FinishTime; fallback min=30)", "0"
    if model == "B2":
        if checkpoint == "C0":
            return "domain_baseline", "gender, agegroup (fit median FinishTime; fallback min=30)", "0"
        return (
            "domain_baseline",
            f"known split sum ({splits.lstrip(' + ')}) + gender x agegroup fit median remaining time",
            "0",
        )
    if model in ("LR", "Hier"):
        if model == "LR":
            return "v2_learned", f"{base_f3}{splits} (fit-only OneHot + StandardScaler)", "42"
        return (
            "v2_learned",
            f"gender, ageband, eventyear, countryiso{splits} (fixed) + eventlocation (REML RI)",
            "42",
        )
    if model in ("RF_fixed", "RF_tuned", "CB_point", "q50"):
        return "v2_learned", f"{base_f3}{splits}", "42,2026,31415"
    if model == "RF_Thuany":
        thuany_base = "gender (0/1), ageband, countryiso_rank, location_id_rank (unseen=max_rank+1, verified fit-only; no eventyear)"
        if checkpoint == "C0":
            return "literature_baseline", thuany_base, "42,2026,31415"
        return "literature_baseline", f"{thuany_base}{splits} (group extension)", "42,2026,31415"
    if model == "Nikolaidis_2023":
        split_only = "SwimTime only" if checkpoint == "C1" else "BikeTime only"
        return "literature_baseline", f"{split_only} (univariate OLS refit on V2 fit split)", "0"
    raise ValueError(f"Unknown model {model!r}")


def build_v2_point_metrics_table(data: dict[str, Any]) -> pd.DataFrame:
    v2 = data["tables_rq1"].copy()
    num_cols = [
        "rows",
        "races",
        "mae_minutes",
        "rmse_minutes",
        "bias_minutes",
        "p90_minutes",
        "equal_race_mae_minutes",
        "seed_sd_mae_minutes",
    ]
    for col in num_cols:
        v2[col] = pd.to_numeric(v2[col], errors="coerce")

    b2_lookup = v2[v2["model"] == "B2"].set_index(["evaluation", "checkpoint"])["mae_minutes"].to_dict()

    rows: list[dict[str, Any]] = []
    for r in v2.itertuples(index=False):
        b2_mae = b2_lookup[(r.evaluation, r.checkpoint)]
        skill_pct = (1.0 - r.mae_minutes / b2_mae) * 100.0 if r.model not in ("B0", "B1", "B2") else np.nan
        grp, feats, seeds = model_metadata(r.model, r.checkpoint)
        rows.append(
            {
                "evaluation": r.evaluation,
                "checkpoint": r.checkpoint,
                "model": r.model,
                "model_group": grp,
                "input_features": feats,
                "seeds": seeds,
                "rows": int(r.rows),
                "races": int(r.races),
                "mae_minutes": float(r.mae_minutes),
                "rmse_minutes": float(r.rmse_minutes),
                "bias_minutes": float(r.bias_minutes),
                "p90_minutes": float(r.p90_minutes),
                "equal_race_mae_minutes": float(r.equal_race_mae_minutes),
                "seed_sd_mae_minutes": float(r.seed_sd_mae_minutes),
                "skill_vs_b2_pct": float(skill_pct) if not math.isnan(skill_pct) else np.nan,
                "source_artifact": "reference/results/evaluation/out/tables_rq1_final.csv",
            }
        )

    # Append Thuany RF
    tm = data["thuany_metrics"].copy()
    for r in tm.itertuples(index=False):
        b2_mae = b2_lookup[(r.split, r.checkpoint)]
        mae = float(r.mae_minutes)
        skill_pct = (1.0 - mae / b2_mae) * 100.0
        grp, feats, seeds = model_metadata("RF_Thuany", r.checkpoint)
        rows.append(
            {
                "evaluation": r.split,
                "checkpoint": r.checkpoint,
                "model": "RF_Thuany",
                "model_group": grp,
                "input_features": feats,
                "seeds": seeds,
                "rows": int(r.n_test),
                "races": int(r.races),
                "mae_minutes": mae,
                "rmse_minutes": float(r.rmse_minutes),
                "bias_minutes": float(r.bias_minutes),
                "p90_minutes": float(r.p90_minutes),
                "equal_race_mae_minutes": float(r.equal_race_mae_minutes),
                "seed_sd_mae_minutes": float(r.seed_sd_mae_minutes),
                "skill_vs_b2_pct": float(skill_pct),
                "source_artifact": "thuany_baseline/metrics_thuany.csv (commit 26383b6)",
            }
        )

    # Append Nikolaidis (C1 and C2 only)
    nc = data["niko_comp"].copy()
    for r in nc.itertuples(index=False):
        cp = "C1" if r.checkpoint == "post-swim" else "C2"
        b2_mae = b2_lookup[(r.period, cp)]
        mae = float(r.mae_nikolaidis_minutes)
        skill_pct = (1.0 - mae / b2_mae) * 100.0
        grp, feats, seeds = model_metadata("Nikolaidis_2023", cp)
        rows.append(
            {
                "evaluation": r.period,
                "checkpoint": cp,
                "model": "Nikolaidis_2023",
                "model_group": grp,
                "input_features": feats,
                "seeds": seeds,
                "rows": int(r.rows),
                "races": int(r.races),
                "mae_minutes": mae,
                "rmse_minutes": np.nan,
                "bias_minutes": np.nan,
                "p90_minutes": np.nan,
                "equal_race_mae_minutes": np.nan,
                "seed_sd_mae_minutes": 0.0,
                "skill_vs_b2_pct": float(skill_pct),
                "source_artifact": "reference/results/Nikolaidis_2023/nikolaidis_rq1_comparison.csv (commit cc5455b)",
            }
        )

    model_order = ["B0", "B1", "B2", "LR", "Hier", "RF_fixed", "RF_tuned", "CB_point", "q50", "RF_Thuany", "Nikolaidis_2023"]
    df = pd.DataFrame(rows)
    df["_ev"] = pd.Categorical(df["evaluation"], categories=EVALUATIONS, ordered=True)
    df["_cp"] = pd.Categorical(df["checkpoint"], categories=CHECKPOINTS, ordered=True)
    df["_m"] = pd.Categorical(df["model"], categories=model_order, ordered=True)
    df = df.sort_values(["_ev", "_cp", "_m"]).drop(columns=["_ev", "_cp", "_m"]).reset_index(drop=True)
    return df


def build_checkpoint_deltas_table(data: dict[str, Any], metrics_df: pd.DataFrame) -> pd.DataFrame:
    ci = data["ci_dmae"].copy()
    cp_ci = ci[ci["group"] == "checkpoint"].copy()
    mae_lookup = metrics_df.set_index(["evaluation", "checkpoint", "model"])["mae_minutes"].to_dict()

    rows: list[dict[str, Any]] = []
    for r in cp_ci.itertuples(index=False):
        cp_to, cp_from = r.checkpoint.split("-")
        mae_from = mae_lookup[(r.evaluation, cp_from, r.left)]
        mae_to = mae_lookup[(r.evaluation, cp_to, r.left)]
        delta = float(r.delta_mae_minutes)
        reduction = -delta
        reduction_pct = (reduction / mae_from) * 100.0
        rows.append(
            {
                "evaluation": r.evaluation,
                "model": r.left,
                "transition": f"{cp_from} -> {cp_to}",
                "from_checkpoint": cp_from,
                "to_checkpoint": cp_to,
                "rows": int(r.rows),
                "races": int(r.races),
                "mae_from_minutes": float(mae_from),
                "mae_to_minutes": float(mae_to),
                "delta_mae_minutes": delta,
                "reduction_minutes": float(reduction),
                "reduction_pct": float(reduction_pct),
                "ci95_lower_minutes": float(r.lo95),
                "ci95_upper_minutes": float(r.hi95),
                "ci_excludes_zero": str(r.ci_contains_zero).strip().lower() == "false",
                "transition_type": "additive_split_update",
                "source_artifact": "reference/results/evaluation/out/ci_dmae_final.csv",
            }
        )

    # Thuany checkpoint deltas
    td = data["thuany_deltas"].copy()
    for r in td.itertuples(index=False):
        cp_from, cp_to = [x.strip() for x in r.transition.split("->")]
        dim = EXPECTED_DIMS[r.split]
        rows.append(
            {
                "evaluation": r.split,
                "model": "RF_Thuany",
                "transition": r.transition,
                "from_checkpoint": cp_from,
                "to_checkpoint": cp_to,
                "rows": dim["rows"],
                "races": dim["races"],
                "mae_from_minutes": float(r.mae_from),
                "mae_to_minutes": float(r.mae_to),
                "delta_mae_minutes": float(r.delta_mae_minutes),
                "reduction_minutes": float(r.reduction_minutes),
                "reduction_pct": float(r.reduction_pct),
                "ci95_lower_minutes": np.nan,
                "ci95_upper_minutes": np.nan,
                "ci_excludes_zero": np.nan,
                "transition_type": "additive_split_update (group C1/C2 extension; 3 seeds 42,2026,31415, no paired CI in Git; Phase II n_test=329,366 full V2 test)",
                "source_artifact": "thuany_baseline/checkpoint_deltas_thuany.csv (commit 26383b6)",
            }
        )

    # Nikolaidis C1 -> C2 feature replacement note (explicitly flagged non-additive)
    for ev in EVALUATIONS:
        m_c1 = mae_lookup[(ev, "C1", "Nikolaidis_2023")]
        m_c2 = mae_lookup[(ev, "C2", "Nikolaidis_2023")]
        dim = EXPECTED_DIMS[ev]
        delta = m_c2 - m_c1
        rows.append(
            {
                "evaluation": ev,
                "model": "Nikolaidis_2023",
                "transition": "C1 -> C2",
                "from_checkpoint": "C1",
                "to_checkpoint": "C2",
                "rows": dim["rows"],
                "races": dim["races"],
                "mae_from_minutes": float(m_c1),
                "mae_to_minutes": float(m_c2),
                "delta_mae_minutes": float(delta),
                "reduction_minutes": float(-delta),
                "reduction_pct": float((-delta / m_c1) * 100.0),
                "ci95_lower_minutes": np.nan,
                "ci95_upper_minutes": np.nan,
                "ci_excludes_zero": np.nan,
                "transition_type": "feature_replacement (BikeTime_only replaces SwimTime_only; not additive)",
                "source_artifact": "reference/results/Nikolaidis_2023/nikolaidis_rq1_comparison.csv (commit cc5455b)",
            }
        )

    return pd.DataFrame(rows)


def build_same_checkpoint_rankings_table(data: dict[str, Any], metrics_df: pd.DataFrame) -> pd.DataFrame:
    ci = data["ci_dmae"].copy()
    v2_learned = metrics_df[metrics_df["model"].isin(ALL_V2_LEARNED)].copy()

    def lookup_ci(ev: str, cp: str, m1: str, m2: str) -> tuple[float | None, float | None, float | None, bool | None]:
        sub = ci[(ci["evaluation"] == ev) & (ci["checkpoint"] == cp) & (ci["group"].isin(["T", "P"]))]
        direct = sub[(sub["left"] == m1) & (sub["right"] == m2)]
        if not direct.empty:
            r = direct.iloc[0]
            return float(r["delta_mae_minutes"]), float(r["lo95"]), float(r["hi95"]), str(r["ci_contains_zero"]).strip().lower() == "false"
        rev = sub[(sub["left"] == m2) & (sub["right"] == m1)]
        if not rev.empty:
            r = rev.iloc[0]
            return -float(r["delta_mae_minutes"]), -float(r["hi95"]), -float(r["lo95"]), str(r["ci_contains_zero"]).strip().lower() == "false"
        return None, None, None, None

    rows: list[dict[str, Any]] = []
    for ev in EVALUATIONS:
        for cp in CHECKPOINTS:
            # Scope 1: All 6 V2 learned models
            sub_all = v2_learned[(v2_learned["evaluation"] == ev) & (v2_learned["checkpoint"] == cp)].sort_values("mae_minutes")
            r1_all, r2_all = sub_all.iloc[0], sub_all.iloc[1]
            _, lo_all, hi_all, ex0_all = lookup_ci(ev, cp, r2_all["model"], r1_all["model"])
            rows.append(
                {
                    "evaluation": ev,
                    "checkpoint": cp,
                    "ranking_scope": "all_6_v2_learned",
                    "rows": int(r1_all["rows"]),
                    "races": int(r1_all["races"]),
                    "rank1_model": r1_all["model"],
                    "rank1_mae_minutes": float(r1_all["mae_minutes"]),
                    "rank2_model": r2_all["model"],
                    "rank2_mae_minutes": float(r2_all["mae_minutes"]),
                    "margin_rank2_minus_rank1_minutes": float(r2_all["mae_minutes"] - r1_all["mae_minutes"]),
                    "ci95_lower_minutes": lo_all if lo_all is not None else np.nan,
                    "ci95_upper_minutes": hi_all if hi_all is not None else np.nan,
                    "ci_excludes_zero": ex0_all if ex0_all is not None else np.nan,
                    "interpretation": (
                        "Statistical tie (95% CI spans 0)"
                        if ex0_all is False
                        else ("Clear margin (95% CI excludes 0)" if ex0_all is True else "No paired CI in locked output (RF_fixed vs RF_tuned)")
                    ),
                }
            )
            # Scope 2: Primary T-group (LR, RF_tuned, CB_point, q50)
            sub_t = sub_all[sub_all["model"].isin(T_MODELS)].sort_values("mae_minutes")
            r1_t, r2_t = sub_t.iloc[0], sub_t.iloc[1]
            _, lo_t, hi_t, ex0_t = lookup_ci(ev, cp, r2_t["model"], r1_t["model"])
            rows.append(
                {
                    "evaluation": ev,
                    "checkpoint": cp,
                    "ranking_scope": "primary_T_group",
                    "rows": int(r1_t["rows"]),
                    "races": int(r1_t["races"]),
                    "rank1_model": r1_t["model"],
                    "rank1_mae_minutes": float(r1_t["mae_minutes"]),
                    "rank2_model": r2_t["model"],
                    "rank2_mae_minutes": float(r2_t["mae_minutes"]),
                    "margin_rank2_minus_rank1_minutes": float(r2_t["mae_minutes"] - r1_t["mae_minutes"]),
                    "ci95_lower_minutes": float(lo_t),
                    "ci95_upper_minutes": float(hi_t),
                    "ci_excludes_zero": bool(ex0_t),
                    "interpretation": "Clear margin (95% CI excludes 0)" if ex0_t else "Statistical tie (95% CI spans 0)",
                }
            )
    return pd.DataFrame(rows)


def build_literature_comparison_tables(
    data: dict[str, Any], metrics_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mae_lookup = metrics_df.set_index(["evaluation", "checkpoint", "model"])["mae_minutes"].to_dict()

    # 1. Dedicated Nikolaidis reconciled table
    niko_rows: list[dict[str, Any]] = []
    for r in data["niko_comp"].itertuples(index=False):
        ev = r.period
        cp = "C1" if r.checkpoint == "post-swim" else "C2"
        dim = EXPECTED_DIMS[ev]
        sub_v2 = metrics_df[
            (metrics_df["evaluation"] == ev)
            & (metrics_df["checkpoint"] == cp)
            & (metrics_df["model"].isin(ALL_V2_LEARNED))
        ].sort_values("mae_minutes")
        best_v2 = sub_v2.iloc[0]
        niko_in = "SwimTime only" if cp == "C1" else "BikeTime only"
        lr_in = (
            "gender, ageband, eventyear, countryiso, eventlocation + SwimTime"
            if cp == "C1"
            else "gender, ageband, eventyear, countryiso, eventlocation + SwimTime + BikeTime"
        )
        attr = (
            "Same linear family; delta reflects 5 pre-race baseline covariates"
            if cp == "C1"
            else "Same linear family; delta reflects 5 baseline covariates + SwimTime"
        )
        lo, hi = float(r.ci95_lower_minutes), float(r.ci95_upper_minutes)
        niko_rows.append(
            {
                "evaluation": ev,
                "checkpoint": cp,
                "checkpoint_label": r.checkpoint,
                "rows": int(r.rows),
                "races": int(r.races),
                "id_sha256": dim["id_sha256"],
                "nikolaidis_inputs": niko_in,
                "v2_lr_inputs": lr_in,
                "mae_nikolaidis_minutes": float(r.mae_nikolaidis_minutes),
                "mae_lr_v2_minutes": float(r.mae_lr_v2_minutes),
                "delta_mae_lr_minus_nikolaidis": float(r.delta_mae_minutes),
                "ci95_lower_minutes": lo,
                "ci95_upper_minutes": hi,
                "ci_excludes_zero": not (lo <= 0.0 <= hi),
                "best_v2_model": best_v2["model"],
                "best_v2_mae_minutes": float(best_v2["mae_minutes"]),
                "delta_mae_best_v2_minus_nikolaidis": float(best_v2["mae_minutes"] - float(r.mae_nikolaidis_minutes)),
                "attribution_note": attr,
                "source_artifact": "reference/results/Nikolaidis_2023/nikolaidis_rq1_comparison.csv (commit cc5455b)",
            }
        )
    niko_df = pd.DataFrame(niko_rows)

    # 2. Unified literature baseline comparison table (Thuany + Nikolaidis vs V2)
    lit_rows: list[dict[str, Any]] = []
    for r in data["thuany_comp"].itertuples(index=False):
        ev, cp, v2m = r.split, r.checkpoint, r.v2_model
        dim = EXPECTED_DIMS[ev]
        _, base_in, _ = model_metadata("RF_Thuany", cp)
        _, v2_in, _ = model_metadata(v2m, cp)
        lit_rows.append(
            {
                "literature_baseline": "Thuany_2025_RF",
                "evaluation": ev,
                "checkpoint": cp,
                "rows": int(r.n_test),
                "races": int(r.races),
                "id_sha256": dim["id_sha256"],
                "baseline_inputs": base_in,
                "v2_model": v2m,
                "v2_inputs": v2_in,
                "baseline_mae_minutes": float(r.rf_thuany_mae),
                "v2_mae_minutes": float(r.v2_mae),
                "delta_mae_v2_minus_baseline": float(r.v2_minus_thuany_minutes),
                "ci95_lower_minutes": np.nan,
                "ci95_upper_minutes": np.nan,
                "ci_excludes_zero": np.nan,
                "comparison_scope_note": (
                    "Thuany C0 spec with location_id rank (unseen=max_rank+1, 3 seeds 42,2026,31415, no eventyear); differs on location feature (location_id vs eventlocation), verified fit (494,618/696,396 vs 495,489/697,267), and encoding"
                    if cp == "C0"
                    else "Group C1/C2 extension of Thuany RF (location_id rank, unseen=max_rank+1, 3 seeds 42,2026,31415, verified fit); Phase II compares on 329,366 full V2 test (see thuany_rq2_tiers.csv for 323,319 verified_overall); no paired Parquet CI in Git"
                ),
            }
        )

    for r in niko_df.itertuples(index=False):
        ev, cp = r.evaluation, r.checkpoint
        for v2m in ["B2", "LR", "Hier", "RF_fixed", "RF_tuned", "CB_point", "q50"]:
            v2_mae = mae_lookup[(ev, cp, v2m)]
            _, v2_in, _ = model_metadata(v2m, cp)
            is_lr = v2m == "LR"
            lit_rows.append(
                {
                    "literature_baseline": "Nikolaidis_2023_Univariate_LR",
                    "evaluation": ev,
                    "checkpoint": cp,
                    "rows": int(r.rows),
                    "races": int(r.races),
                    "id_sha256": r.id_sha256,
                    "baseline_inputs": r.nikolaidis_inputs,
                    "v2_model": v2m,
                    "v2_inputs": v2_in,
                    "baseline_mae_minutes": float(r.mae_nikolaidis_minutes),
                    "v2_mae_minutes": float(v2_mae),
                    "delta_mae_v2_minus_baseline": float(v2_mae - float(r.mae_nikolaidis_minutes)),
                    "ci95_lower_minutes": float(r.ci95_lower_minutes) if is_lr else np.nan,
                    "ci95_upper_minutes": float(r.ci95_upper_minutes) if is_lr else np.nan,
                    "ci_excludes_zero": bool(r.ci_excludes_zero) if is_lr else np.nan,
                    "comparison_scope_note": (
                        r.attribution_note
                        if is_lr
                        else "Cross-family/feature reference (V2 adds baseline covariates, SwimTime at C2, and non-linear modeling; no paired CI vs Nikolaidis in Git)"
                    ),
                }
            )
    return niko_df, pd.DataFrame(lit_rows)


def build_qc144_table(data: dict[str, Any]) -> pd.DataFrame:
    qc = data["qc_final"].copy()
    rq1_models = ["B0", "B1", "B2", "LR", "Hier", "RF_fixed", "RF_tuned", "CB_point", "q50"]
    qc = qc[qc["model"].isin(rq1_models)].copy()
    for col in ["main_mae_minutes", "drop144_mae_minutes", "mae_change", "main_rmse_minutes", "drop144_rmse_minutes"]:
        qc[col] = pd.to_numeric(qc[col], errors="coerce")
    return qc.reset_index(drop=True)


def make_figures(
    metrics_df: pd.DataFrame,
    deltas_df: pd.DataFrame,
    rankings_df: pd.DataFrame,
    niko_df: pd.DataFrame,
    ci_df: pd.DataFrame,
) -> list[str]:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # ------------------------------------------------------------------
    # Figure 1: MAE Progression Across Checkpoints (Phase I & Phase II)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=300, sharey=True)
    x_pos = np.arange(3)
    cp_labels = ["C0\n(Pre-race)", "C1\n(Post-swim)", "C2\n(Post-bike)"]

    styles = [
        ("B2", "B2 (Median remaining)", "#6E7B8B", "--", "s", 2.0),
        ("LR", "LR (One-hot OLS)", "#4C78A8", "-.", "^", 1.9),
        ("RF_fixed", "RF_fixed (200 trees, d=12)", "#E45756", "-", "o", 2.2),
        ("RF_tuned", "RF_tuned (300 trees, tuned)", "#B279A2", "-", "D", 2.3),
        ("CB_point", "CB_point (CatBoost RMSE)", "#08645F", "-", "o", 2.3),
        ("q50", "q50 (CatBoost median)", "#F58518", "-", "P", 2.3),
        ("RF_Thuany", "RF_Thuany (400 trees, loc_id, 3 seeds)", "#8C564B", ":", "X", 2.1),
    ]

    ev_titles = {
        "I": "A. Phase I: Within-Source Kaggle Test (2019–2020)\nN = 125,912 entries · 127 races",
        "II": "B. Phase II: Cross-Source Endurance Test (2021–2023)\nN = 329,366 entries · 258 races",
    }

    for ax, ev in zip(axes, EVALUATIONS):
        sub = metrics_df[metrics_df["evaluation"] == ev]
        for model, label, color, ls, marker, lw in styles:
            vals = [
                float(sub[(sub["model"] == model) & (sub["checkpoint"] == cp)]["mae_minutes"].iloc[0])
                for cp in CHECKPOINTS
            ]
            ax.plot(
                x_pos,
                vals,
                color=color,
                linestyle=ls,
                marker=marker,
                linewidth=lw,
                markersize=6.2,
                label=label,
                zorder=3,
            )

        # Nikolaidis plotted as disconnected markers (Bike replaces Swim)
        niko_vals = [
            float(sub[(sub["model"] == "Nikolaidis_2023") & (sub["checkpoint"] == cp)]["mae_minutes"].iloc[0])
            for cp in ["C1", "C2"]
        ]
        ax.scatter(
            [1.06, 2.06],
            niko_vals,
            color="#111111",
            marker="*",
            s=115,
            zorder=5,
            label="Nikolaidis (2023) Univariate LR (C1/C2 only)",
        )
        # Annotate Nikolaidis points without overlapping lines
        niko_offsets = {
            ("I", "Swim"): (0.12, 1.9),
            ("I", "Bike"): (0.10, 1.4),
            ("II", "Swim"): (0.12, 1.4),
            ("II", "Bike"): (0.10, 1.4),
        }
        for x_n, y_n, split_nm in zip([1.06, 2.06], niko_vals, ["Swim", "Bike"]):
            dx, dy = niko_offsets[(ev, split_nm)]
            ax.annotate(
                f"Niko ({split_nm}): {y_n:.2f}",
                xy=(x_n, y_n),
                xytext=(x_n + dx, y_n + dy),
                fontsize=7.6,
                color="#111111",
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
                arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.7},
                zorder=6,
            )

        # Annotate B2 and Best V2 cleanly at each checkpoint (filtered by cp!)
        for i, cp in enumerate(CHECKPOINTS):
            sub_cp = sub[sub["checkpoint"] == cp]
            b2_v = float(sub_cp[sub_cp["model"] == "B2"]["mae_minutes"].iloc[0])
            best_row = sub_cp[sub_cp["model"].isin(ALL_V2_LEARNED)].sort_values("mae_minutes").iloc[0]
            best_v = float(best_row["mae_minutes"])
            if cp == "C0":
                ax.text(i - 0.04, b2_v + 1.2, f"B2: {b2_v:.2f}", fontsize=7.6, color="#4A5568", ha="right")
                ax.text(i + 0.02, best_v - 4.8, f"Best V2 ({best_row['model']}): {best_v:.2f}", fontsize=7.6, color="#1A202C", fontweight="bold", ha="center")
            elif cp == "C1":
                ax.text(i - 0.05, b2_v + 1.2, f"B2: {b2_v:.2f}", fontsize=7.6, color="#4A5568", ha="right")
                ax.text(i - 0.05, best_v - 4.0, f"Best V2 ({best_row['model']}): {best_v:.2f}", fontsize=7.6, color="#1A202C", fontweight="bold", ha="right")
            else:
                ax.text(i + 0.05, b2_v + 1.1, f"B2: {b2_v:.2f}", fontsize=7.6, color="#4A5568", ha="left")
                ax.text(i - 0.02, best_v - 3.0, f"Best V2 ({best_row['model']}): {best_v:.2f}", fontsize=7.6, color="#1A202C", fontweight="bold", ha="right")

        if ev == "II":
            thuany_c1 = float(sub[(sub["model"] == "RF_Thuany") & (sub["checkpoint"] == "C1")]["mae_minutes"].iloc[0])
            ax.annotate(
                f"RF_Thuany C1 = {thuany_c1:.2f} min\n(location_id + max_rank+1;\n329,366 full V2 test)",
                xy=(1, thuany_c1),
                xytext=(1.15, thuany_c1 + 3.2),
                fontsize=7.6,
                color="#8C564B",
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.25", "fc": "#FFF8F6", "ec": "#8C564B", "lw": 0.8},
                arrowprops={"arrowstyle": "->", "color": "#8C564B", "lw": 1.0},
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(cp_labels, fontsize=9.5)
        ax.set_xlim(-0.38, 2.68)
        ax.set_ylim(9.0, 51.5)
        ax.set_title(ev_titles[ev])
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Test MAE [minutes]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=4, frameon=False, fontsize=8.8)
    fig.suptitle("RQ1: Test MAE Across Race Checkpoints — V2 Models vs. Literature Baselines", y=0.98, fontsize=12.8, fontweight="bold")
    fig.text(
        0.01,
        0.008,
        "Source: Frozen V24-V40 tables (tables_rq1_final.csv), Thuany RF baseline (commit 26383b6), and Nikolaidis 2023 refit (commit cc5455b). Paired cohorts held identical across checkpoints.",
        fontsize=8.0,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.84])
    p1 = FIGURES_DIR / "fig1_rq1_mae_progression.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    created.append(p1.name)

    # ------------------------------------------------------------------
    # Figure 2: Checkpoint Gains & Same-Checkpoint Paired 95% CIs
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.2), dpi=300)

    # Panel A: Sequential MAE reductions (C0->C1 vs C1->C2)
    ax = axes[0]
    gain_items = [
        ("I", "B2", "Phase I · B2"),
        ("I", "RF_fixed", "Phase I · RF_fixed"),
        ("I", "RF_tuned", "Phase I · RF_tuned"),
        ("I", "CB_point", "Phase I · CB_point"),
        ("I", "q50", "Phase I · q50"),
        ("I", "RF_Thuany", "Phase I · RF_Thuany*"),
        ("II", "B2", "Phase II · B2"),
        ("II", "RF_fixed", "Phase II · RF_fixed"),
        ("II", "RF_tuned", "Phase II · RF_tuned"),
        ("II", "CB_point", "Phase II · CB_point"),
        ("II", "q50", "Phase II · q50"),
        ("II", "RF_Thuany", "Phase II · RF_Thuany*"),
    ]
    y_g = np.arange(len(gain_items))
    bar_h = 0.36
    swim_vals, swim_err_lo, swim_err_hi = [], [], []
    bike_vals, bike_err_lo, bike_err_hi = [], [], []
    for ev, mod, _ in gain_items:
        r_sw = deltas_df[(deltas_df["evaluation"] == ev) & (deltas_df["model"] == mod) & (deltas_df["transition"] == "C0 -> C1")].iloc[0]
        r_bk = deltas_df[(deltas_df["evaluation"] == ev) & (deltas_df["model"] == mod) & (deltas_df["transition"] == "C1 -> C2")].iloc[0]
        sv, bv = float(r_sw["reduction_minutes"]), float(r_bk["reduction_minutes"])
        swim_vals.append(sv)
        bike_vals.append(bv)
        if pd.notna(r_sw["ci95_lower_minutes"]):
            lo_s, hi_s = -float(r_sw["ci95_upper_minutes"]), -float(r_sw["ci95_lower_minutes"])
            lo_b, hi_b = -float(r_bk["ci95_upper_minutes"]), -float(r_bk["ci95_lower_minutes"])
            swim_err_lo.append(sv - lo_s)
            swim_err_hi.append(hi_s - sv)
            bike_err_lo.append(bv - lo_b)
            bike_err_hi.append(hi_b - bv)
        else:
            swim_err_lo.append(0.0)
            swim_err_hi.append(0.0)
            bike_err_lo.append(0.0)
            bike_err_hi.append(0.0)

    ax.barh(
        y_g - bar_h / 2,
        swim_vals,
        height=bar_h,
        xerr=[swim_err_lo, swim_err_hi],
        capsize=2.5,
        color="#2A9D8F",
        label="Post-swim gain (C0 -> C1)",
        error_kw={"lw": 0.9, "ecolor": "#222222"},
    )
    ax.barh(
        y_g + bar_h / 2,
        bike_vals,
        height=bar_h,
        xerr=[bike_err_lo, bike_err_hi],
        capsize=2.5,
        color="#1B6B93",
        label="Post-bike gain (C1 -> C2)",
        error_kw={"lw": 0.9, "ecolor": "#222222"},
    )
    ax.axvline(0, color="#333333", lw=1.0)
    ax.axhline(5.5, color="#BBBBBB", ls="--", lw=0.9)
    for idx, (sv, s_hi, bv, b_hi) in enumerate(zip(swim_vals, swim_err_hi, bike_vals, bike_err_hi)):
        sx = sv + s_hi + 0.55 if sv >= 0 else sv - 0.55
        bx = bv + b_hi + 0.55
        ax.text(sx, idx - bar_h / 2, f"{sv:+.2f}", va="center", ha="left" if sv >= 0 else "right", fontsize=7.4)
        ax.text(bx, idx + bar_h / 2, f"{bv:+.2f}", va="center", ha="left", fontsize=7.4)
    ax.set_yticks(y_g)
    ax.set_yticklabels([x[2] for x in gain_items], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(-10.5, 37.5)
    ax.set_xlabel("MAE Reduction from Previous Checkpoint [minutes]")
    ax.set_title("A. Checkpoint Error Reductions (C0->C1 vs. C1->C2)", fontsize=10.8)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.3)

    # Panel B: Forest plot of key paired contrasts (95% CI)
    ax2 = axes[1]
    forest_specs: list[tuple[str, float, float, float, str]] = []

    # 1. Top-2 primary T-group margins (Rank 1 minus Rank 2; negative favors Rank 1)
    for ev in EVALUATIONS:
        for cp in CHECKPOINTS:
            r = rankings_df[(rankings_df["evaluation"] == ev) & (rankings_df["checkpoint"] == cp) & (rankings_df["ranking_scope"] == "primary_T_group")].iloc[0]
            lbl = f"Phase {ev} {cp}: {r['rank1_model']} vs {r['rank2_model']} (T #1-#2)"
            d_val = -float(r["margin_rank2_minus_rank1_minutes"])
            lo = -float(r["ci95_upper_minutes"])
            hi = -float(r["ci95_lower_minutes"])
            col = "#08645F" if bool(r["ci_excludes_zero"]) else "#7A8B99"
            forest_specs.append((lbl, d_val, lo, hi, col))

    # 2. LR V2 minus Nikolaidis (2023)
    for r in niko_df.itertuples(index=False):
        lbl = f"Phase {r.evaluation} {r.checkpoint}: LR V2 - Nikolaidis"
        col = "#D95F02" if bool(r.ci_excludes_zero) else "#7A8B99"
        forest_specs.append((lbl, float(r.delta_mae_lr_minus_nikolaidis), float(r.ci95_lower_minutes), float(r.ci95_upper_minutes), col))

    # 3. RF_fixed minus B2 at C2
    for ev in EVALUATIONS:
        r = ci_df[(ci_df["evaluation"] == ev) & (ci_df["checkpoint"] == "C2") & (ci_df["group"] == "B2") & (ci_df["left"] == "RF_fixed")].iloc[0]
        lbl = f"Phase {ev} C2: RF_fixed - B2"
        forest_specs.append((lbl, float(r["delta_mae_minutes"]), float(r["lo95"]), float(r["hi95"]), "#1B6B93"))

    y_f = np.arange(len(forest_specs))
    for i, (lbl, d, lo, hi, col) in enumerate(forest_specs):
        ax2.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=5.6)
        ax2.text(2.45, i, f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", ha="left", fontsize=7.6, color="#222222")

    ax2.axvline(0, color="#B22222", ls="--", lw=1.1)
    ax2.axhline(5.5, color="#BBBBBB", ls=":", lw=0.9)
    ax2.axhline(9.5, color="#BBBBBB", ls=":", lw=0.9)
    ax2.set_yticks(y_f)
    ax2.set_yticklabels([x[0] for x in forest_specs], fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(-8.8, 6.8)
    ax2.set_xlabel("Paired ΔMAE [minutes] (negative favors first-named model)")
    ax2.set_title("B. Same-Checkpoint Paired ΔMAE (95% Bootstrap CIs)", fontsize=10.8)
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle("RQ1: Split-Information Gains vs. Model-Selection & Literature Margins", y=0.98, fontsize=12.6, fontweight="bold")
    fig.text(
        0.01,
        0.008,
        "*RF_Thuany reductions are 3-seed means without paired CIs in Git (PR #10 commit 26383b6, location_id + max_rank+1; Phase II evaluated on 329,366 full test). All 95% CIs use 10,000 race-within-year bootstraps.",
        fontsize=7.8,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    p2 = FIGURES_DIR / "fig2_rq1_checkpoint_gains_and_gaps.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    created.append(p2.name)
    return created


# Pooled, entry-weighted mean seed MAEs in the reconciliation columns at 769cbe3.
# The PR #12 handoff separately supplies published MAEs for scored location tiers.
LOCATION_MAES = {
    ("I", "F2"): (36.108912, 28.574820, 14.934924),
    ("I", "F3"): (36.228618, 28.415375, 14.614239),
    ("II", "F2"): (41.230440, 32.944149, 15.688147),
    ("II", "F3"): (42.110701, 33.213364, 15.315597),
}
TABLE_START = "<!-- BEGIN generated RQ1 Table 5 -->"
TABLE_END = "<!-- END generated RQ1 Table 5 -->"
TABLE6_START = "<!-- BEGIN generated RQ1 Table 6 -->"
TABLE6_END = "<!-- END generated RQ1 Table 6 -->"
TABLE7_START = "<!-- BEGIN generated RQ1 Table 7 -->"
TABLE7_END = "<!-- END generated RQ1 Table 7 -->"
TABLE8_START = "<!-- BEGIN generated RQ1 Table 8 -->"
TABLE8_END = "<!-- END generated RQ1 Table 8 -->"
TABLE9_START = "<!-- BEGIN generated RQ1 Table 9 -->"
TABLE9_END = "<!-- END generated RQ1 Table 9 -->"
VERIFIED_COHORT_DIMS = {"I": (125912, 127), "II": (323319, 257)}


def _replace_marker_block(report: str, start: str, end: str, lines: list[str], label: str) -> str:
    if report.count(start) != 1 or report.count(end) != 1:
        raise ValueError(f"Missing or duplicate {label} markers")
    prefix, body = report.split(start)
    _, suffix = body.split(end)
    return prefix + start + "\n" + "\n".join(lines) + "\n" + end + suffix


def _fmt_signed_ci(delta: float, lo: float, hi: float) -> str:
    return f"{delta:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _fmt_plain_ci(val: float, lo: float, hi: float) -> str:
    return f"{val:.3f} [{lo:.3f}, {hi:.3f}]"


def validate_location_gains(frame):
    rows = frame.set_index(["phase", "family"], verify_integrity=True)
    if set(rows.index) != set(LOCATION_MAES):
        raise ValueError("Expected exactly one F2 and F3 row per phase")
    if not np.isfinite(rows.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite Table 5 metric")
    for key, expected in LOCATION_MAES.items():
        row = rows.loc[key]
        if row.entries != {"I": 125912, "II": 323319}[key[0]]:
            raise ValueError(f"Table 5 cohort size mismatch: {key}")
        np.testing.assert_allclose(row[CHECKPOINTS], expected, atol=1e-6, rtol=0)
        names = ["swim", "bike", "bike_minus_swim"]
        np.testing.assert_allclose(row[names], [row.C0-row.C1, row.C1-row.C2, row.bike-row.swim],
                                   atol=1e-10, rtol=0)
        for name in names:
            if not row[name+"_lo95"] <= row[name] <= row[name+"_hi95"]:
                raise ValueError(f"Invalid Table 5 interval: {key}, {name}")
        if row.bike_minus_swim_lo95 <= 0:
            raise ValueError(f"Review the Section 4 conclusion for {key}")


def render_location_table(report, frame):
    lines = [
        "| Phase | Features | Entries | C0 MAE | C1 MAE | C2 MAE | Swim gain [95% CI] | Bike gain [95% CI] | Bike gain minus swim gain [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in frame.sort_values(["phase", "family"]).itertuples():
        cells = [row.phase, row.family, f"{row.entries:,}", f"{row.C0:.2f}", f"{row.C1:.2f}", f"{row.C2:.2f}"]
        for name in ("swim", "bike", "bike_minus_swim"):
            cells.append(f"{getattr(row, name):.2f} [{getattr(row, name+'_lo95'):.2f}, {getattr(row, name+'_hi95'):.2f}]")
        lines.append("| " + " | ".join(cells) + " |")
    return _replace_marker_block(report, TABLE_START, TABLE_END, lines, "Table 5")


def validate_verified_multinomial_supplement(data: dict[str, Any]) -> str:
    """Validate unified 1-seed Kaggle RF_fixed / B2_verified multinomial CSVs, parity, and CI checks."""
    rf_gains = data["rf_loc_gains"]
    b2_gains = data["b2_ver_gains"]
    rf_vs_b2 = data["rf_vs_b2_ver"]
    contrasts = data["rf_var_contrasts"]
    rf_vs_other = data["rf_vs_thuany_cb"]
    ci_diff = data["ci_diff_multinomial"]
    parity = data["parity_4files"]

    if len(rf_gains) != 6 or len(b2_gains) != 2 or len(rf_vs_b2) != 18 or len(contrasts) != 18 or len(rf_vs_other) != 24 or len(ci_diff) != 18 or len(parity) != 4:
        raise ValueError("Unexpected row count in verified multinomial supplement CSVs")

    for df in (rf_gains, b2_gains, rf_vs_b2, contrasts, rf_vs_other):
        for r in df.itertuples(index=False):
            exp_n, exp_r = VERIFIED_COHORT_DIMS[r.period]
            if int(r.entries) != exp_n or int(r.races) != exp_r:
                raise ValueError(f"Verified cohort dimension mismatch: {r}")

    rf_mae: dict[tuple[str, str, str], float] = {}
    ci_count = 0
    for r in rf_gains.itertuples(index=False):
        if "1-seed" not in str(r.evidence_tier):
            raise ValueError(f"RF gains row missing 1-seed evidence_tier: {r}")
        for cp in CHECKPOINTS:
            rf_mae[(r.period, r.variant, cp)] = float(getattr(r, f"MAE_{cp}"))
        np.testing.assert_allclose(
            [r.gain_swim, r.gain_bike, r.bike_minus_swim],
            [r.MAE_C0 - r.MAE_C1, r.MAE_C1 - r.MAE_C2, r.gain_bike - r.gain_swim],
            atol=1e-10, rtol=0,
        )
        for name in ("gain_swim", "gain_bike", "bike_minus_swim"):
            val, lo, hi = float(getattr(r, name)), float(getattr(r, f"{name}_lo95")), float(getattr(r, f"{name}_hi95"))
            if not (math.isfinite(val) and lo <= val <= hi and lo > 0):
                raise ValueError(f"RF gain interval failed strictly positive check: {r.period} {r.variant} {name}")
            ci_count += 1

    b2_mae: dict[tuple[str, str], float] = {}
    for r in b2_gains.itertuples(index=False):
        if r.model != "B2_verified":
            raise ValueError(f"Unexpected model in b2_verified_gains_multinomial.csv: {r.model}")
        for cp in CHECKPOINTS:
            b2_mae[(r.period, cp)] = float(getattr(r, f"MAE_{cp}"))
        np.testing.assert_allclose(
            [r.gain_swim, r.gain_bike, r.bike_minus_swim],
            [r.MAE_C0 - r.MAE_C1, r.MAE_C1 - r.MAE_C2, r.gain_bike - r.gain_swim],
            atol=1e-10, rtol=0,
        )
        for name in ("gain_swim", "gain_bike", "bike_minus_swim"):
            val, lo, hi = float(getattr(r, name)), float(getattr(r, f"{name}_lo95")), float(getattr(r, f"{name}_hi95"))
            if not (math.isfinite(val) and lo <= val <= hi and lo > 0):
                raise ValueError(f"B2_verified gain interval failed strictly positive check: {r.period} {name}")
            ci_count += 1

    for r in rf_vs_b2.itertuples(index=False):
        var = r.variant.replace("RF_", "")
        np.testing.assert_allclose(r.mae_rf, rf_mae[(r.period, var, r.checkpoint)], atol=1e-12, rtol=0)
        np.testing.assert_allclose(r.mae_b2, b2_mae[(r.period, r.checkpoint)], atol=1e-12, rtol=0)
        np.testing.assert_allclose(r.delta_rf_minus_b2, r.mae_rf - r.mae_b2, atol=1e-12, rtol=0)
        np.testing.assert_allclose(r.skill_pct, -100.0 * r.delta_rf_minus_b2 / r.mae_b2, atol=1e-10, rtol=0)
        if not (r.lo95 <= r.delta_rf_minus_b2 <= r.hi95 and r.hi95 < 0 and not bool(r.ci_contains_zero)):
            raise ValueError(f"RF vs B2_verified failed negative separation check: {r}")
        ci_count += 1

    for r in contrasts.itertuples(index=False):
        left, right = [part.strip() for part in r.contrast.split("-")]
        np.testing.assert_allclose(r.mae_left, rf_mae[(r.period, left, r.checkpoint)], atol=1e-12, rtol=0)
        np.testing.assert_allclose(r.mae_right, rf_mae[(r.period, right, r.checkpoint)], atol=1e-12, rtol=0)
        np.testing.assert_allclose(r.delta, r.mae_left - r.mae_right, atol=1e-12, rtol=0)
        if not (r.lo95 <= r.delta <= r.hi95 and bool(r.ci_contains_zero) == (r.lo95 <= 0.0 <= r.hi95)):
            raise ValueError(f"Contrast CI check failed: {r}")
        ci_count += 1

    ii_c0_f3id_f2 = contrasts[(contrasts["period"] == "II") & (contrasts["checkpoint"] == "C0") & (contrasts["contrast"] == "F3id - F2")].iloc[0]
    if not (float(ii_c0_f3id_f2["lo95"]) > 0 and not bool(ii_c0_f3id_f2["ci_contains_zero"])):
        raise ValueError("Expected II C0 F3id - F2 interval to lie above zero")

    tm_df = data["thuany_metrics"]
    tiers_df = data["thuany_rq2_tiers"]
    cp_idx = {"C0": 0, "C1": 1, "C2": 2}
    for r in rf_vs_other.itertuples(index=False):
        var = r.rf_model.replace("RF_", "")
        np.testing.assert_allclose(r.mae_rf, rf_mae[(r.period, var, r.checkpoint)], atol=1e-12, rtol=0)
        np.testing.assert_allclose(r.delta_rf_minus_other, r.mae_rf - r.mae_other, atol=1e-12, rtol=0)
        if not (r.lo95 <= r.delta_rf_minus_other <= r.hi95 and bool(r.ci_contains_zero) == (r.lo95 <= 0.0 <= r.hi95)):
            raise ValueError(f"Cross-family CI check failed: {r}")
        if not str(r.evidence_tier).startswith("Kham pha"):
            raise ValueError(f"Cross-family comparison must carry exploratory tier label: {r}")
        if r.other_model in ("CB_F2_3seed", "CB_F3id_3seed"):
            fam = "F2" if "F2" in r.other_model else "F3"
            np.testing.assert_allclose(r.mae_other, LOCATION_MAES[(r.period, fam)][cp_idx[r.checkpoint]], atol=1e-6, rtol=0)
        elif r.other_model == "Thuany_loc_3seed":
            if r.period == "I":
                tm_row = tm_df[(tm_df["split"] == "I") & (tm_df["checkpoint"] == r.checkpoint)].iloc[0]
                if int(tm_row["n_test"]) != VERIFIED_COHORT_DIMS["I"][0]:
                    raise ValueError(f"Thuany Phase I cohort mismatch: {tm_row}")
                np.testing.assert_allclose(r.mae_other, float(tm_row["mae_minutes"]), atol=1e-6, rtol=0)
            else:
                tier_row = tiers_df[
                    (tiers_df["split"] == "II")
                    & (tiers_df["checkpoint"] == r.checkpoint)
                    & (tiers_df["tier"] == "verified_overall")
                ].iloc[0]
                if int(tier_row["n_test"]) != VERIFIED_COHORT_DIMS["II"][0]:
                    raise ValueError(f"Thuany Phase II verified cohort mismatch: {tier_row}")
                np.testing.assert_allclose(r.mae_other, float(tier_row["mae_minutes"]), atol=1e-6, rtol=0)
        ci_count += 1

    max_pred_diff = float(parity["max_abs_pred_diff_sec"].max())
    max_mae_diff = float(parity["delta_mae_kaggle_minus_local_min"].abs().max())
    if max_pred_diff >= 1e-9 or max_mae_diff >= 1e-12:
        raise ValueError(f"4-file local vs Kaggle parity exceeded tolerance: {max_pred_diff}, {max_mae_diff}")
    for r in parity.itertuples(index=False):
        if int(r.rows) != VERIFIED_COHORT_DIMS[r.period][0]:
            raise ValueError(f"Parity row count mismatch: {r}")
        np.testing.assert_allclose(r.mae_kaggle_min, rf_mae[(r.period, "F3id", r.checkpoint)], atol=1e-12, rtol=0)

    rf_gain_idx = rf_gains.set_index(["period", "variant"])
    if not rf_gain_idx.index.is_unique:
        raise ValueError("Duplicate (period, variant) index in rf_location_gains_multinomial.csv")
    max_ci_diff = 0.0
    for r in ci_diff.itertuples(index=False):
        src = rf_gain_idx.loc[(r.period, r.variant)]
        np.testing.assert_allclose(r.point, float(src[r.metric]), atol=1e-12, rtol=0)
        np.testing.assert_allclose(r.multinomial_lo95, float(src[f"{r.metric}_lo95"]), atol=1e-12, rtol=0)
        np.testing.assert_allclose(r.multinomial_hi95, float(src[f"{r.metric}_hi95"]), atol=1e-12, rtol=0)
        if (float(r.multinomial_lo95) > 0) != (float(r.analyze_int_lo95) > 0):
            raise ValueError(f"CI method flip detected: {r}")
        max_ci_diff = max(max_ci_diff, abs(float(r.diff_lo)), abs(float(r.diff_hi)))

    return (
        f"Verified unified 1-seed Kaggle (sklearn 1.6.1) RF_fixed + B2_verified multinomial suite ({ci_count} unadjusted 95% CIs, "
        f"18/18 RF vs B2_verified negative pairs, Phase I & II Thuany_loc_3seed parity, "
        f"4-file re-run F3id parity (local sklearn 1.9.1 vs Kaggle 1.6.1: max |pred diff| = {max_pred_diff:.2e} s; remaining 14 files run only on Kaggle 1.6.1), "
        f"max multinomial-vs-integers CI diff = {max_ci_diff:.4f} min, 0 flips)."
    )


def render_verified_supplement_tables(report: str, data: dict[str, Any]) -> str:
    rf_gains = data["rf_loc_gains"]
    b2_gains = data["b2_ver_gains"]
    rf_vs_b2 = data["rf_vs_b2_ver"]
    contrasts = data["rf_var_contrasts"]
    rf_vs_other = data["rf_vs_thuany_cb"]

    # Table 6: Checkpoint MAE and progression gains for B2_verified and 1-seed RF_fixed
    t6_rows: list[tuple[str, int, Any, str]] = []
    for r in b2_gains.itertuples(index=False):
        t6_rows.append((r.period, 0, r, "Primary"))
    order_var = {"F2": 1, "F3id": 2, "F3name": 3}
    for r in rf_gains.itertuples(index=False):
        note = "Primary (1-seed)" if r.period == "I" or r.variant != "F3name" else "Primary (1-seed; 0% II fit match)"
        t6_rows.append((r.period, order_var[r.variant], r, note))
    t6_rows.sort(key=lambda item: (item[0], item[1]))
    t6_lines = [
        "| Phase | Model / Variant | Entries (Races) | C0 MAE | C1 MAE | C2 MAE | Swim gain [95% CI] | Bike gain [95% CI] | Bike minus swim [95% CI] | Evidence Tier |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for period, _, r, tier in t6_rows:
        label = r.model if hasattr(r, "model") else f"RF_fixed ({r.variant})"
        t6_lines.append("| " + " | ".join([
            period, label, f"{int(r.entries):,} ({int(r.races)})",
            f"{r.MAE_C0:.3f}", f"{r.MAE_C1:.3f}", f"{r.MAE_C2:.3f}",
            _fmt_plain_ci(r.gain_swim, r.gain_swim_lo95, r.gain_swim_hi95),
            _fmt_plain_ci(r.gain_bike, r.gain_bike_lo95, r.gain_bike_hi95),
            _fmt_plain_ci(r.bike_minus_swim, r.bike_minus_swim_lo95, r.bike_minus_swim_hi95),
            tier,
        ]) + " |")
    report = _replace_marker_block(report, TABLE6_START, TABLE6_END, t6_lines, "Table 6")

    # Table 7: RF_fixed minus B2_verified (18 pairs pivoted into 6 phase x checkpoint rows)
    b2_idx = rf_vs_b2.set_index(["period", "checkpoint", "variant"])
    if not b2_idx.index.is_unique:
        raise ValueError("Duplicate index in rf_vs_b2_verified_multinomial.csv")
    t7_lines = [
        "| Phase | Checkpoint | Entries | RF F2 − B2 [95% CI] (Skill %) | RF F3id − B2 [95% CI] (Skill %) | RF F3name − B2 [95% CI] (Skill %) | Evidence Tier |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for period in EVALUATIONS:
        for cp in CHECKPOINTS:
            cells = [period, cp, f"{VERIFIED_COHORT_DIMS[period][0]:,}"]
            for v in ("RF_F2", "RF_F3id", "RF_F3name"):
                row = b2_idx.loc[(period, cp, v)]
                cells.append(f"{_fmt_signed_ci(row['delta_rf_minus_b2'], row['lo95'], row['hi95'])} ({row['skill_pct']:.2f}%)")
            cells.append("Primary (1-seed)" if period == "I" else "Primary (1-seed; 0% II F3name match)")
            t7_lines.append("| " + " | ".join(cells) + " |")
    report = _replace_marker_block(report, TABLE7_START, TABLE7_END, t7_lines, "Table 7")

    # Table 8: Paired RF_fixed location contrasts (18 contrasts pivoted into 6 phase x checkpoint rows)
    con_idx = contrasts.set_index(["period", "checkpoint", "contrast"])
    if not con_idx.index.is_unique:
        raise ValueError("Duplicate index in rf_variant_contrasts_verified_multinomial.csv")
    t8_lines = [
        "| Phase | Checkpoint | Entries | F3id − F2 [95% CI] | F3id − F3name [95% CI] | F3name − F2 [95% CI] | Evidence / Caveat |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for period in EVALUATIONS:
        for cp in CHECKPOINTS:
            cells = [period, cp, f"{VERIFIED_COHORT_DIMS[period][0]:,}"]
            nonzero_names: list[str] = []
            for cname in ("F3id - F2", "F3id - F3name", "F3name - F2"):
                row = con_idx.loc[(period, cp, cname)]
                s = _fmt_signed_ci(row["delta"], row["lo95"], row["hi95"])
                if not bool(row["ci_contains_zero"]):
                    s += " *"
                    nonzero_names.append(cname)
                cells.append(s)
            if period == "II" and cp == "C0":
                tier = "Exploratory (`F3id − F2` unadjusted; 0% II F3name match)"
            elif nonzero_names:
                tier = "Primary (`F3id − F2` null); Exploratory on `" + ", ".join(nonzero_names) + "`"
            else:
                tier = "Primary (1-seed, null)" if period == "I" else "Primary (`F3id − F2` null); 0% II F3name match"
            cells.append(tier)
            t8_lines.append("| " + " | ".join(cells) + " |")
    report = _replace_marker_block(report, TABLE8_START, TABLE8_END, t8_lines, "Table 8")

    # Table 9: Exploratory 1-seed RF_fixed vs 3-seed Thuany_loc and CatBoost (24 rows -> 6 rows)
    oth_idx = rf_vs_other.set_index(["period", "checkpoint", "rf_model", "other_model"])
    if not oth_idx.index.is_unique:
        raise ValueError("Duplicate index in rf_vs_thuany_cb_verified_multinomial.csv")
    t9_lines = [
        "| Phase | Checkpoint | RF_F3id − Thuany_loc [95% CI] | RF_F2 − Thuany_loc [95% CI] | RF_F3id − CB_F3id [95% CI] | RF_F2 − CB_F2 [95% CI] | Evidence Tier |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    pairings = [
        ("RF_F3id", "Thuany_loc_3seed"),
        ("RF_F2", "Thuany_loc_3seed"),
        ("RF_F3id", "CB_F3id_3seed"),
        ("RF_F2", "CB_F2_3seed"),
    ]
    for period in EVALUATIONS:
        for cp in CHECKPOINTS:
            cells = [period, cp]
            for rf_m, oth_m in pairings:
                row = oth_idx.loc[(period, cp, rf_m, oth_m)]
                s = _fmt_signed_ci(row["delta_rf_minus_other"], row["lo95"], row["hi95"])
                if not bool(row["ci_contains_zero"]):
                    s += " *"
                cells.append(s)
            cells.append("Exploratory (1-seed vs 3-seed)")
            t9_lines.append("| " + " | ".join(cells) + " |")
    return _replace_marker_block(report, TABLE9_START, TABLE9_END, t9_lines, "Table 9")


def validate_all(
    data: dict[str, Any],
    metrics_df: pd.DataFrame,
    deltas_df: pd.DataFrame,
    rankings_df: pd.DataFrame,
    niko_df: pd.DataFrame,
    lit_df: pd.DataFrame,
    qc_df: pd.DataFrame,
    location_df: pd.DataFrame,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def rec(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})
        if not passed:
            raise AssertionError(f"RQ1 validation failed [{name}]: {detail}")

    # 1. Locked cohort sizes, design_lock_reference parity, and ID hashes
    lock_ref = data["lock_ref"]
    lock_ok = (
        lock_ref.get("version") == "IRONMAN-70.3-V2-V24-1"
        and lock_ref.get("pairing", {}).get("T_models") == T_MODELS
        and lock_ref.get("pairing", {}).get("P_models") == P_MODELS
        and lock_ref.get("checkpoints") == {"C0": [], "C1": ["swimtime"], "C2": ["swimtime", "biketime"]}
        and lock_ref.get("seed") == [42, 2026, 31415]
    )
    v2_tab = data["tables_rq1"]
    ci_tab = data["ci_dmae"]
    b2_tab = data["b2_check"]
    dim_ok = True
    for ev, exp in EXPECTED_DIMS.items():
        lock_ev = lock_ref["sample_ids"][ev]
        if (
            lock_ev["test"]["rows"] != exp["rows"]
            or lock_ev["test"]["races"] != exp["races"]
            or lock_ev["test"]["sha256"] != exp["id_sha256"]
            or lock_ev["fit"]["rows"] != exp["fit_rows"]
            or lock_ev["fit"]["races"] != exp["fit_races"]
        ):
            lock_ok = False
        sub_v2 = v2_tab[v2_tab["evaluation"] == ev]
        sub_ci = ci_tab[ci_tab["evaluation"] == ev]
        sub_b2 = b2_tab[b2_tab["evaluation"] == ev]
        sub_tm = data["thuany_metrics"][data["thuany_metrics"]["split"] == ev]
        if not (
            (pd.to_numeric(sub_v2["rows"]) == exp["rows"]).all()
            and (pd.to_numeric(sub_v2["races"]) == exp["races"]).all()
            and (sub_ci["id_sha256"] == exp["id_sha256"]).all()
            and (pd.to_numeric(sub_b2["test_rows"]) == exp["rows"]).all()
            and (pd.to_numeric(sub_tm["n_test"]) == exp["rows"]).all()
            and (sub_tm["id_sha256"] == exp["id_sha256"]).all()
        ):
            dim_ok = False
    niko_pass = all(c["status"] == "passed" and c["test_truth_matches_v28"] and c["test_keys_match_v25"] for c in data["niko_cfg"]["combinations"])
    rec("cohort_and_sha256_alignment", lock_ok and dim_ok and niko_pass, "Locked Phase I (125,912 / 127) and Phase II (329,366 / 258) dimensions, design_lock_reference.json protocol/hashes, SHA-256 IDs, and V28 Nikolaidis key/label checks verified.")

    # 2. Cross-table parity with final_rq1_numbers.csv and final_numbers.json
    fq1 = data["final_rq1"]
    max_fq1_diff = 0.0
    for r in fq1.itertuples(index=False):
        ev, cp = r.evaluation, r.checkpoint
        for mod in ["B2", "CB_point", "Hier", "LR", "RF_fixed", "RF_tuned", "q50"]:
            val_m = float(metrics_df[(metrics_df["evaluation"] == ev) & (metrics_df["checkpoint"] == cp) & (metrics_df["model"] == mod)]["mae_minutes"].iloc[0])
            max_fq1_diff = max(max_fq1_diff, abs(val_m - float(getattr(r, mod))))
    rec("v2_table_parity", max_fq1_diff < 1e-12, f"Max |MAE diff| between tables_rq1_final.csv and final_rq1_numbers.csv = {max_fq1_diff:.3e} min.")

    # 3. Checkpoint delta arithmetic consistency
    max_delta_err = 0.0
    for r in deltas_df.itertuples(index=False):
        calc = r.mae_to_minutes - r.mae_from_minutes
        max_delta_err = max(max_delta_err, abs(calc - r.delta_mae_minutes))
        if pd.notna(r.ci95_lower_minutes):
            assert r.ci95_lower_minutes <= r.delta_mae_minutes <= r.ci95_upper_minutes
    rec("checkpoint_delta_arithmetic", max_delta_err < 1e-12, f"Max checkpoint transition arithmetic diff = {max_delta_err:.3e} min across V2, Thuany, and Nikolaidis.")

    # 4. Ranking & T-group leader parity with final_numbers.json
    fn_leaders = {(x["evaluation"], x["checkpoint"]): (x["model"], float(x["mae_minutes"])) for x in data["final_numbers"]["rq1_leaders"]}
    rank_ok = True
    for r in rankings_df[rankings_df["ranking_scope"] == "primary_T_group"].itertuples(index=False):
        exp_m, exp_v = fn_leaders[(r.evaluation, r.checkpoint)]
        if r.rank1_model != exp_m or abs(r.rank1_mae_minutes - exp_v) > 1e-12:
            rank_ok = False
    rec("leader_parity_final_numbers_json", rank_ok, "Primary T-group leaders match final_numbers.json rq1_leaders exactly.")

    # 5. Thuany comparison & C1 unseen diagnostics parity
    max_th_err = 0.0
    for r in data["thuany_comp"].itertuples(index=False):
        v2_m = float(metrics_df[(metrics_df["evaluation"] == r.split) & (metrics_df["checkpoint"] == r.checkpoint) & (metrics_df["model"] == r.v2_model)]["mae_minutes"].iloc[0])
        max_th_err = max(max_th_err, abs(v2_m - float(r.v2_mae)))
    c1_diag = data["thuany_c1_diag"]
    c1_combos = {(r.split, r.location_feature, r.unseen_mode) for r in c1_diag.itertuples(index=False)}
    expected_c1_combos = {
        (ev, feat, mode)
        for ev in EVALUATIONS
        for feat in ("eventlocation", "location_id")
        for mode in ("zero", "max_rank_plus_1")
    }
    thuany_ok = max_th_err < 1e-12 and len(c1_diag) == 8 and c1_combos == expected_c1_combos
    rec("thuany_v2_parity", thuany_ok, f"Max |V2 MAE diff| between tables_rq1_final.csv and thuany comparison_vs_v2.csv = {max_th_err:.3e} min; 8/8 C1 unseen diagnostic combos verified.")

    # 6. Nikolaidis comparison parity
    max_nk_err = 0.0
    for r in niko_df.itertuples(index=False):
        lr_v2 = float(metrics_df[(metrics_df["evaluation"] == r.evaluation) & (metrics_df["checkpoint"] == r.checkpoint) & (metrics_df["model"] == "LR")]["mae_minutes"].iloc[0])
        max_nk_err = max(max_nk_err, abs(lr_v2 - float(r.mae_lr_v2_minutes)), abs((lr_v2 - r.mae_nikolaidis_minutes) - r.delta_mae_lr_minus_nikolaidis))
        assert r.ci95_lower_minutes <= r.delta_mae_lr_minus_nikolaidis <= r.ci95_upper_minutes
    rec("nikolaidis_lr_parity", max_nk_err < 1e-12, f"Max |LR MAE / delta diff| vs Nikolaidis comparison CSV = {max_nk_err:.3e} min.")

    # 7. QC-144 sensitivity bounds
    max_qc = float(qc_df["mae_change"].abs().max())
    qc_dec = data["qc_decision"]
    qc_pairs = data["qc_pairs"]
    t_rank_flips = int((qc_df["T_rank_changed"].astype(str).str.lower() == "true").sum())
    p_rank_flips = int((qc_df["P_rank_changed"].astype(str).str.lower() == "true").sum())
    pair_sign_flips = int((qc_pairs["sign_changed"].astype(str).str.lower() == "true").sum())
    pair_order_flips = int((qc_pairs["delta_order_changed"].astype(str).str.lower() == "true").sum())
    qc_ok = (
        max_qc < 0.03
        and not qc_dec["report_both"]
        and qc_dec["sign_changes"] == 0
        and qc_dec["pair_order_changes"] == 0
        and qc_dec["T_rank_changes"] == 0
        and qc_dec["P_rank_changes"] == 0
        and t_rank_flips == 0
        and p_rank_flips == 0
        and pair_sign_flips == 0
        and pair_order_flips == 0
    )
    rec(
        "qc144_sensitivity",
        qc_ok,
        (
            f"Max RQ1 QC-144 |MAE shift| = {max_qc:.6f} min (< 0.1 min), "
            "0 sign_changes, 0 pair_order_changes, 0 T_rank_changes, 0 P_rank_changes."
        ),
    )

    validate_location_gains(location_df)
    rec("location_checkpoint_gains", True,
        "Four Table 5 cohorts, twelve locked pooled MAEs (tolerance 0.000001 min), "
        "paired gain arithmetic and confidence intervals agree.")

    verified_msg = validate_verified_multinomial_supplement(data)
    rec("rf_verified_multinomial_parity", True, verified_msg)

    return {
        "overall_status": "PASS",
        "checks_passed": len(checks),
        "checks_total": len(checks),
        "baseline_sources_used": data["sources"],
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate RQ1 tables and figures.")
    parser.add_argument("--validate-only", action="store_true", help="Run checks without rewriting files.")
    parser.add_argument("--location-handoff", type=Path,
                        help="PR #12 location directory for replaying all 36 predictions")
    args = parser.parse_args()

    data = load_inputs()
    metrics_df = build_v2_point_metrics_table(data)
    deltas_df = build_checkpoint_deltas_table(data, metrics_df)
    rankings_df = build_same_checkpoint_rankings_table(data, metrics_df)
    niko_df, lit_df = build_literature_comparison_tables(data, metrics_df)
    qc_df = build_qc144_table(data)

    location_csv = TABLES_DIR / "rq1_location_gains.csv"
    report_path = RQ1_DIR / "RQ1_REPORT.md"
    if args.location_handoff:
        location_df = build_location_gains(args.location_handoff)
        if args.validate_only:
            pd.testing.assert_frame_equal(pd.read_csv(location_csv), location_df, atol=1e-10, rtol=0)
    else:
        location_df = pd.read_csv(location_csv)
    report = validate_all(data, metrics_df, deltas_df, rankings_df, niko_df, lit_df, qc_df, location_df)
    original = report_path.read_text(encoding="utf-8")
    rendered = render_location_table(original, location_df)
    rendered = render_verified_supplement_tables(rendered, data)
    if args.validate_only and original != rendered:
        raise ValueError("Table 5-9 report block is stale. Rebuild with run_rq1_report.py.")


    if not args.validate_only:
        if args.location_handoff:
            write_csv(location_df, location_csv)
        if original != rendered:
            report_path.write_text(rendered, encoding="utf-8")
        write_csv(metrics_df, TABLES_DIR / "rq1_v2_point_metrics.csv")
        write_csv(deltas_df, TABLES_DIR / "rq1_checkpoint_deltas.csv")
        write_csv(rankings_df, TABLES_DIR / "rq1_same_checkpoint_rankings.csv")
        write_csv(niko_df, TABLES_DIR / "rq1_nikolaidis_reconciled.csv")
        write_csv(lit_df, TABLES_DIR / "rq1_literature_baselines_comparison.csv")
        write_csv(qc_df, TABLES_DIR / "rq1_qc144_sensitivity.csv")
        figs = make_figures(metrics_df, deltas_df, rankings_df, niko_df, data["ci_dmae"])
        report["figures_generated"] = figs
        write_json(report, TABLES_DIR / "rq1_validation_checks.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

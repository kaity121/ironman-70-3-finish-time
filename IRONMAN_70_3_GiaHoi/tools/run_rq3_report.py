"""Verify frozen RQ3 evaluation outputs, regenerate RQ3 figures, and audit RQ3_REPORT.md.

This script operates strictly on the frozen, packaged IRONMAN 70.3 V2 experimental
tables in `reference/results/evaluation/out/`. It never modifies raw source data
or frozen V24-V40 reference outputs.

Usage:
    python tools/run_rq3_report.py
    python tools/run_rq3_report.py --validate-only
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL_OUT = ROOT / "reference/results/evaluation/out"
REPORTS_RQ3 = ROOT / "reports/RQ3"

CHECKPOINTS = ["C0", "C1", "C2"]
EVALUATIONS = ["I", "II"]
NOMINALS = [0.8, 0.9]
METHODS = ["Residual", "Quantile", "CQR"]
SEEDS = [42, 2026, 31415]

COLORS = {"Residual": "#4C72B0", "Quantile": "#DD8452", "CQR": "#2CA02C"}
MARKERS = {"Residual": "s", "Quantile": "^", "CQR": "o"}
CP_LABELS = ["C0\n(Trước giải)", "C1\n(Sau bơi)", "C2\n(Sau đạp xe)"]


def fmt_vi(val: float, decimals: int = 1, signed: bool = False) -> str:
    """Format number using Vietnamese comma decimal separator."""
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(val).replace(".", ",").replace("-", "−")


def parse_vi_float(token: str) -> float:
    """Parse a Vietnamese-formatted number (comma decimal, optional unicode minus/plus)."""
    clean = (
        token.strip()
        .replace("*", "")
        .replace("`", "")
        .replace("%", "")
        .replace("pp", "")
        .replace("−", "-")
        .replace(",", ".")
        .strip()
    )
    return float(clean)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_tables() -> dict[str, pd.DataFrame]:
    files = {
        "final_rq3": "final_rq3_numbers.csv",
        "rq3_final": "rq3_final.csv",
        "deltas": "rq3_method_deltas.csv",
        "seed_sens": "rq3_seed_sensitivity.csv",
        "crossing": "rq3_crossing_by_seed.csv",
        "qc_int": "qc_sensitivity_intervals.csv",
    }
    tables = {k: pd.read_csv(EVAL_OUT / fname) for k, fname in files.items()}
    return tables


def generate_coverage_figure(final_rq3: pd.DataFrame, dest: Path) -> None:
    """Generate 2x2 Empirical Coverage figure covering 80% and 90% with comma labels."""
    df = final_rq3.copy()
    df["coverage_pct"] = df["coverage"] * 100.0

    plt.rcParams.update({
        "figure.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.4), sharex=True)
    y_bounds = {
        (0.8, "I"): (73.0, 82.5),
        (0.8, "II"): (67.5, 86.0),
        (0.9, "I"): (84.0, 92.2),
        (0.9, "II"): (80.0, 94.2),
    }

    for row_idx, nom in enumerate(NOMINALS):
        target_pct = int(round(nom * 100))
        for col_idx, ev in enumerate(EVALUATIONS):
            ax = axes[row_idx, col_idx]
            ax.axhline(target_pct, color="#222222", linestyle="--", linewidth=1.2, zorder=1)
            target_x = 1.0 if ev == "I" else -0.28
            target_ha = "center" if ev == "I" else "left"
            ax.text(
                target_x, target_pct + 0.25, f"Mục tiêu {target_pct}%",
                fontsize=8.2, color="#222222", ha=target_ha, va="bottom",
            )

            x = np.arange(len(CHECKPOINTS))
            offsets = {"Residual": -0.08, "Quantile": 0.0, "CQR": 0.08}
            for m in METHODS:
                sub = (
                    df[(df.evaluation == ev) & (df.nominal == nom) & (df.method == m)]
                    .set_index("checkpoint")
                    .loc[CHECKPOINTS]
                )
                y = sub["coverage_pct"].to_numpy()
                ax.plot(
                    x + offsets[m], y,
                    color=COLORS[m], marker=MARKERS[m], linewidth=2.0, markersize=6.2,
                    label=m if (row_idx == 0 and col_idx == 0) else None, zorder=3,
                )

            # Place clean comma-decimal labels on ALL 36 points without collisions
            for idx, cp in enumerate(CHECKPOINTS):
                vals = {
                    m: float(
                        df[
                            (df.evaluation == ev)
                            & (df.nominal == nom)
                            & (df.method == m)
                            & (df.checkpoint == cp)
                        ].iloc[0]["coverage_pct"]
                    )
                    for m in METHODS
                }
                # Sort methods bottom-to-top at this checkpoint to assign distinct vertical offsets
                ordered = sorted(METHODS, key=lambda k: vals[k])
                # Check if top two are close (< 1.05 pp) or bottom two are close (< 0.75 pp)
                close_top = abs(vals[ordered[2]] - vals[ordered[1]]) < 1.05
                close_bot = abs(vals[ordered[1]] - vals[ordered[0]]) < 0.75
                for rank, m in enumerate(ordered):
                    if rank == 0:
                        xyoff = (0, -13)
                    elif rank == 1:
                        if close_top and not close_bot:
                            xyoff = (0, -12)
                        elif close_top and close_bot:
                            xyoff = (11, -3)
                        else:
                            xyoff = (0, -12)
                    else:
                        xyoff = (0, 8)
                    ha = "left" if (rank == 1 and close_top and close_bot) else "center"
                    ax.annotate(
                        f"{fmt_vi(vals[m], 1)}%",
                        (idx + offsets[m], vals[m]),
                        textcoords="offset points",
                        xytext=xyoff,
                        ha=ha,
                        fontsize=7.8,
                        fontweight="bold" if m == "CQR" else "normal",
                        color=COLORS[m],
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
                        zorder=4,
                    )

            ax.set_ylim(*y_bounds[(nom, ev)])
            ax.set_xlim(-0.36, 2.38)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_vi(v, 0) + "%"))
            if row_idx == 0:
                title = (
                    "Evaluation I (2019–2020 · Cùng nguồn Kaggle)"
                    if ev == "I"
                    else "Evaluation II (2021–2023 · Nguồn mới Endurance)"
                )
                ax.set_title(title, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(f"Mức {target_pct}% · Độ phủ thực tế (%)")
            if row_idx == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(CP_LABELS)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(
        "RQ3 · Độ phủ thực tế theo checkpoint so với mức độ phủ danh nghĩa 80% và 90% (Seed 42)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)


def generate_width_is_figure(final_rq3: pd.DataFrame, dest: Path) -> None:
    """Generate 2x4 Median Width & Interval Score figure covering BOTH 80% and 90%."""
    df = final_rq3.copy()

    plt.rcParams.update({
        "figure.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.0,
    })

    cols_spec = [
        ("I", 0.8, "Eval I · Danh nghĩa 80%"),
        ("I", 0.9, "Eval I · Danh nghĩa 90%"),
        ("II", 0.8, "Eval II · Danh nghĩa 80%"),
        ("II", 0.9, "Eval II · Danh nghĩa 90%"),
    ]
    rows_spec = [
        ("median_width_minutes", "Độ rộng trung vị (phút)", 175),
        ("interval_score_minutes", "Interval Score trung bình (phút)", 255),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2), sharex=True)
    x = np.arange(len(CHECKPOINTS))
    bar_w = 0.26

    for row_idx, (col_name, ylabel, ymax) in enumerate(rows_spec):
        for col_idx, (ev, nom, col_title) in enumerate(cols_spec):
            ax = axes[row_idx, col_idx]
            for m_idx, m in enumerate(METHODS):
                sub = (
                    df[(df.evaluation == ev) & (df.nominal == nom) & (df.method == m)]
                    .set_index("checkpoint")
                    .loc[CHECKPOINTS]
                )
                vals = sub[col_name].to_numpy()
                bars = ax.bar(
                    x + (m_idx - 1) * bar_w, vals, width=bar_w,
                    color=COLORS[m], alpha=0.92,
                    label=m if (row_idx == 0 and col_idx == 0) else None,
                )
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2, v + 3.0,
                        fmt_vi(v, 1), ha="center", va="bottom",
                        fontsize=6.8, rotation=90,
                    )
            ax.set_ylim(0, ymax)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_vi(v, 0)))
            if row_idx == 0:
                ax.set_title(col_title, fontweight="bold", pad=8)
            else:
                ax.set_xticks(x)
                ax.set_xticklabels(CP_LABELS, fontsize=8.5)
            if col_idx == 0:
                ax.set_ylabel(ylabel)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False, fontsize=9.8)
    fig.suptitle(
        "RQ3 · Độ rộng trung vị và Interval Score trung bình ở cả hai mức độ phủ danh nghĩa 80% và 90% (Seed 42)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)


def parse_markdown_table(text: str, heading_pattern: str) -> list[list[str]]:
    """Extract data rows of the first Markdown table after `heading_pattern`."""
    m = re.search(heading_pattern, text)
    if not m:
        raise ValueError(f"Heading not found: {heading_pattern}")
    lines = text[m.end():].splitlines()
    rows: list[list[str]] = []
    in_table = False
    for line in lines:
        s = line.strip()
        if s.startswith("|"):
            in_table = True
            cells = [c.strip() for c in s.strip("|").split("|")]
            # Skip header separator (---)
            if all(re.fullmatch(r"[:\- ]+", c) for c in cells):
                continue
            rows.append(cells)
        elif in_table:
            break
    if len(rows) < 2:
        raise ValueError(f"Table after {heading_pattern} has fewer than 2 rows")
    return rows[1:]  # skip header row


def verify_all(tables: dict[str, pd.DataFrame], report_path: Path) -> dict[str, Any]:
    """Run exhaustive programmatic consistency checks on CSVs and RQ3_REPORT.md."""
    final_rq3 = tables["final_rq3"]
    rq3_final = tables["rq3_final"]
    deltas = tables["deltas"]
    seed_sens = tables["seed_sens"]
    crossing = tables["crossing"]
    qc_int = tables["qc_int"]

    # 1. Check final_rq3_numbers.csv vs rq3_final.csv
    assert len(final_rq3) == 36 and len(rq3_final) == 36
    merged = final_rq3.merge(
        rq3_final, on=["evaluation", "checkpoint", "seed", "nominal", "method", "role"],
        suffixes=("_a", "_b"), validate="one_to_one",
    )
    assert len(merged) == 36
    for col in ["rows", "races", "calibration_rows", "calibration_races",
                "correction_minutes", "coverage", "median_width_minutes", "interval_score_minutes"]:
        assert np.allclose(merged[f"{col}_a"], merged[f"{col}_b"], rtol=0, atol=1e-12), f"Mismatch in {col}"

    # 2. Check rq3_method_deltas.csv arithmetic against rq3_final + rq3_seed_sensitivity
    all_runs = pd.concat([rq3_final, seed_sens], ignore_index=True)
    assert len(all_runs) == 108 and len(deltas) == 72
    idx_runs = all_runs.set_index(["evaluation", "checkpoint", "seed", "nominal", "method"])
    for r in deltas.itertuples():
        left = idx_runs.loc[(r.evaluation, r.checkpoint, r.seed, r.nominal, r.left)]
        right = idx_runs.loc[(r.evaluation, r.checkpoint, r.seed, r.nominal, r.right)]
        for col in ["coverage", "median_width_minutes", "interval_score_minutes"]:
            expected = float(left[col] - right[col])
            observed = float(getattr(r, col))
            assert abs(expected - observed) < 1e-10, f"Delta mismatch {r}: {col}"

    # 3. Verify RQ3_REPORT.md numeric tables if present
    text = report_path.read_text(encoding="utf-8")

    # 3a. Verify Table 3.1 (12 rows)
    t31_rows = parse_markdown_table(text, r"### Bảng 3\.1\.")
    assert len(t31_rows) == 12, f"Expected 12 rows in Table 3.1, got {len(t31_rows)}"
    idx_main = rq3_final.set_index(["evaluation", "checkpoint", "nominal", "method"])
    t31_checked = 0
    for cells in t31_rows:
        ev = cells[0].replace("*", "").strip()
        cp = cells[1].replace("*", "").replace("$", "").replace("_", "").strip()
        nom = parse_vi_float(cells[2]) / 100.0
        for col_idx, method in [(3, "Residual"), (4, "Quantile"), (5, "CQR")]:
            ref = idx_main.loc[(ev, cp, nom, method)]
            # Extract numbers from cell text
            cell_txt = cells[col_idx]
            nums = [parse_vi_float(x) for x in re.findall(r"[+\-−]?\d+,\d+", cell_txt)]
            expected_cov = ref["coverage"] * 100.0
            expected_gap = (ref["coverage"] - nom) * 100.0
            expected_w = ref["median_width_minutes"]
            expected_is = ref["interval_score_minutes"]
            assert abs(nums[0] - expected_cov) <= 0.06, f"T3.1 cov {ev}/{cp}/{nom}/{method}: {nums[0]} vs {expected_cov}"
            assert abs(nums[1] - expected_gap) <= 0.06, f"T3.1 gap {ev}/{cp}/{nom}/{method}: {nums[1]} vs {expected_gap}"
            assert abs(nums[2] - expected_w) <= 0.06, f"T3.1 width {ev}/{cp}/{nom}/{method}: {nums[2]} vs {expected_w}"
            assert abs(nums[3] - expected_is) <= 0.06, f"T3.1 IS {ev}/{cp}/{nom}/{method}: {nums[3]} vs {expected_is}"
            t31_checked += 4
            if method in ("Residual", "CQR"):
                assert len(nums) == 5
                assert abs(nums[4] - ref["correction_minutes"]) <= 0.06
                t31_checked += 1
            else:
                assert len(nums) == 4

    # 3b. Verify Appendix Table 1 (all 24 pairwise deltas for seed 42: Quantile - Residual and CQR - Quantile)
    app1_rows = parse_markdown_table(text, r"### Bảng Phụ lục 1\.")
    assert len(app1_rows) == 24, f"Expected 24 rows in Appendix Table 1, got {len(app1_rows)}"
    idx_d42 = deltas[deltas.seed == 42].set_index(["evaluation", "checkpoint", "nominal", "left", "right"])
    app1_checked = 0
    for cells in app1_rows:
        ev = cells[0].replace("*", "").strip()
        cp = cells[1].replace("*", "").replace("$", "").replace("_", "").strip()
        nom = parse_vi_float(cells[2]) / 100.0
        pair_str = cells[3].replace("`", "").strip()
        left_m, right_m = [x.strip() for x in pair_str.split("−")]
        ref = idx_d42.loc[(ev, cp, nom, left_m, right_m)]
        dcov = parse_vi_float(cells[4])
        dw = parse_vi_float(cells[5])
        dis = parse_vi_float(cells[6])
        assert abs(dcov - ref["coverage"] * 100.0) <= 0.006, f"App1 dcov {ev}/{cp}/{nom}/{left_m}-{right_m}"
        assert abs(dw - ref["median_width_minutes"]) <= 0.006, f"App1 dw {ev}/{cp}/{nom}/{left_m}-{right_m}"
        assert abs(dis - ref["interval_score_minutes"]) <= 0.006, f"App1 dis {ev}/{cp}/{nom}/{left_m}-{right_m}"
        app1_checked += 3

    # 3c. Verify Appendix Table 2 (3-seed coverage range for all 36 evaluation x checkpoint x nominal x method? or 12 CQR? check length!)
    app2_rows = parse_markdown_table(text, r"### Bảng Phụ lục 2\.")
    assert len(app2_rows) == 36, f"Expected 36 rows in Appendix Table 2, got {len(app2_rows)}"
    app2_checked = 0
    for cells in app2_rows:
        ev = cells[0].replace("*", "").strip()
        cp = cells[1].replace("*", "").replace("$", "").replace("_", "").strip()
        nom = parse_vi_float(cells[2]) / 100.0
        method = cells[3].replace("*", "").strip()
        sub = all_runs[
            (all_runs.evaluation == ev)
            & (all_runs.checkpoint == cp)
            & (all_runs.nominal == nom)
            & (all_runs.method == method)
        ]
        assert len(sub) == 3
        cov_lo, cov_hi = [parse_vi_float(x) for x in re.findall(r"\d+,\d+", cells[4])]
        w_lo, w_hi = [parse_vi_float(x) for x in re.findall(r"\d+,\d+", cells[5])]
        is_lo, is_hi = [parse_vi_float(x) for x in re.findall(r"\d+,\d+", cells[6])]
        assert abs(cov_lo - sub["coverage"].min() * 100.0) <= 0.006
        assert abs(cov_hi - sub["coverage"].max() * 100.0) <= 0.006
        assert abs(w_lo - sub["median_width_minutes"].min()) <= 0.006
        assert abs(w_hi - sub["median_width_minutes"].max()) <= 0.006
        assert abs(is_lo - sub["interval_score_minutes"].min()) <= 0.006
        assert abs(is_hi - sub["interval_score_minutes"].max()) <= 0.006
        app2_checked += 6

    max_cross = float(crossing["crossing_rate"].max() * 100.0)
    max_qc_cov = float((qc_int["drop144_coverage"] - qc_int["main_coverage"]).abs().max() * 100.0)
    max_qc_w = float((qc_int["drop144_median_width_minutes"] - qc_int["main_median_width_minutes"]).abs().max())
    max_qc_is = float((qc_int["drop144_interval_score_minutes"] - qc_int["main_interval_score_minutes"]).abs().max())

    return {
        "status": "PASS",
        "csv_checks": {
            "final_vs_rq3_final_rows": int(len(merged)),
            "method_deltas_verified_rows": int(len(deltas)),
            "seed_rows_verified": int(len(all_runs)),
            "crossing_rows_verified": int(len(crossing)),
            "max_crossing_rate_pct": round(max_cross, 4),
            "qc144_interval_rows": int(len(qc_int)),
            "qc144_max_abs_dcov_pp": round(max_qc_cov, 4),
            "qc144_max_abs_dwidth_min": round(max_qc_w, 4),
            "qc144_max_abs_dis_min": round(max_qc_is, 4),
        },
        "markdown_checks": {
            "report_file": str(report_path.relative_to(ROOT).as_posix()),
            "table_3_1_values_verified": t31_checked,
            "appendix_table_1_values_verified": app1_checked,
            "appendix_table_2_values_verified": app2_checked,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify and regenerate RQ3 report artifacts.")
    parser.add_argument("--validate-only", action="store_true", help="Verify CSVs and Markdown tables without regenerating PNGs.")
    args = parser.parse_args()

    tables = load_tables()
    fig1 = REPORTS_RQ3 / "fig_rq3_coverage_by_checkpoint.png"
    fig2 = REPORTS_RQ3 / "fig_rq3_width_and_is.png"

    if not args.validate_only:
        generate_coverage_figure(tables["final_rq3"], fig1)
        generate_width_is_figure(tables["final_rq3"], fig2)
        print(f"Generated figures:\n  - {fig1}\n  - {fig2}")

    report_path = REPORTS_RQ3 / "RQ3_REPORT.md"
    if report_path.exists():
        summary = verify_all(tables, report_path)
        write_json(summary, REPORTS_RQ3 / "rq3_validation_checks.json")
        print("VALIDATION PASS:", json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("Report not found yet at", report_path, "- figures generated; run again after writing RQ3_REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

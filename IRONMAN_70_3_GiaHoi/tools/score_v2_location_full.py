"""Score unified location_id Kaggle predictions (100 main + 12 F2/F3name ablation Parquets)
with B=10,000 race-within-year multinomial cluster bootstrap, QC-144 sensitivity, and PR #12 CB parity.

Usage:
    python tools/score_v2_location_full.py <input_dir> <pred_dir> [--out-dir reports/RQ1/data]
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

BOOT = 10000
BOOT_SEED = 42
SEEDS = (42, 2026, 31415)
CHECKPOINTS = ("C0", "C1", "C2")
EVALUATIONS = ("I", "II")
LEARNED = ("LR", "Hier", "RF_fixed", "RF_tuned", "CB_point", "q50")
T_MODELS = ("LR", "RF_tuned", "CB_point", "q50")
P_MODELS = ("LR", "RF_tuned", "CB_point", "Hier")
T_PAIRS = [
    ("q50", "CB_point"), ("q50", "RF_tuned"), ("q50", "LR"),
    ("CB_point", "RF_tuned"), ("CB_point", "LR"), ("RF_tuned", "LR"),
]
P_PAIRS = [
    ("CB_point", "RF_tuned"), ("Hier", "LR"), ("CB_point", "LR"), ("Hier", "RF_tuned"),
]
PR12_CB_F3 = {
    ("I", "C0"): 36.228618, ("I", "C1"): 28.415375, ("I", "C2"): 14.614239,
    ("II", "C0"): 42.110701, ("II", "C1"): 33.213364, ("II", "C2"): 15.315597,
}


def sha_ids(s: pd.Series) -> str:
    return hashlib.sha256(np.sort(s.to_numpy(dtype="<i8")).tobytes()).hexdigest()


def _resolve_input(input_dir: Path, raw_name: str) -> Path:
    for cand in (input_dir / f"{raw_name}.gz", input_dir / raw_name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing {raw_name}(.gz) in {input_dir}")


def load_truth(input_dir: Path) -> dict[str, pd.DataFrame]:
    m = pd.read_csv(_resolve_input(input_dir, "sample_master.csv"), keep_default_na=False)
    roles = pd.read_csv(_resolve_input(input_dir, "split_roles.csv"), keep_default_na=False)
    mp = pd.read_csv(input_dir / "race_location_map_verified.csv", keep_default_na=False)
    key = ["resultid", "raceid", "eventyear"]
    df = (
        m.merge(roles[key + ["role_I", "role_II"]], on=key, validate="one_to_one")
        .merge(mp[["raceid", "location_id", "status"]], on="raceid", validate="many_to_one")
        .sort_values("resultid")
        .reset_index(drop=True)
    )
    ver = df["status"].eq("verified")
    return {
        p: df.loc[df["role_" + p].eq("test") & ver, key + ["finishtime", "flag_inconsistent144", "location_id"]].reset_index(drop=True)
        for p in EVALUATIONS
    }


def load_model_arrays(
    pred_dir: Path,
    truth: pd.DataFrame,
    period: str,
    cp: str,
    model: str,
    fam: str = "F3id",
    seeds_override: tuple[int, ...] | None = None,
) -> dict:
    actual = truth["finishtime"].to_numpy(dtype=np.float64)
    if seeds_override is not None:
        seeds = seeds_override
        label = f"{model}_{fam}"
    elif model in ("B0", "B2", "Nikolaidis"):
        seeds = (0,)
        label = model
    elif model in ("LR", "Hier"):
        seeds = (42,)
        label = f"{model}_{fam}"
    else:
        seeds = SEEDS
        label = f"{model}_{fam}"

    abs_errs_min, sq_errs_min2, signed_errs_min, seed_maes = [], [], [], []
    for s in seeds:
        fn = pred_dir / f"{period}_{cp}_{label}_{s}.parquet"
        pq = pd.read_parquet(fn)
        assert pq[["resultid", "raceid", "eventyear", "finishtime"]].equals(
            truth[["resultid", "raceid", "eventyear", "finishtime"]]
        )
        pr = pq["pred_finish_seconds"].to_numpy(dtype=np.float64)
        diff_min = (pr - actual) / 60.0
        a_min = np.abs(diff_min)
        abs_errs_min.append(a_min)
        sq_errs_min2.append(diff_min**2)
        signed_errs_min.append(diff_min)
        seed_maes.append(float(a_min.mean()))

    abs_mean_rec = np.mean(abs_errs_min, axis=0)
    signed_mean_rec = np.mean(signed_errs_min, axis=0)
    return {
        "abs_err": abs_mean_rec,
        "signed_err": signed_mean_rec,
        "mae": float(abs_mean_rec.mean()),
        "rmse": float(np.sqrt(np.mean(sq_errs_min2))),
        "bias": float(signed_mean_rec.mean()),
        "p90": float(np.quantile(abs_mean_rec, 0.90)),
        "equal_race_mae": float(pd.Series(abs_mean_rec).groupby(truth["raceid"]).mean().mean()),
        "seed_sd": float(np.std(seed_maes, ddof=1)) if len(seeds) > 1 else 0.0,
        "seed_maes": seed_maes,
    }


def make_boot_weights(truth: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(BOOT_SEED)
    meta = truth[["eventyear", "raceid"]].drop_duplicates().sort_values(["eventyear", "raceid"]).reset_index(drop=True)
    race_to_idx = {rid: idx for idx, rid in enumerate(meta["raceid"])}
    n_races = len(meta)
    w = np.zeros((BOOT, n_races), dtype=np.float64)
    for _, grp in meta.groupby("eventyear", sort=True):
        idxs = grp["raceid"].map(race_to_idx).to_numpy()
        k = len(idxs)
        w[:, idxs] = rng.multinomial(k, np.full(k, 1.0 / k), size=BOOT)
    return w, meta


def cluster_boot_ci(truth: pd.DataFrame, boot_w: np.ndarray, meta: pd.DataFrame, vec: np.ndarray) -> tuple[float, float, float, bool]:
    race_sums = (
        pd.DataFrame({"raceid": truth["raceid"], "val": vec, "n": 1.0})
        .groupby("raceid", as_index=False)
        .sum()
        .set_index("raceid")
        .reindex(meta["raceid"])
    )
    boot_vals = (boot_w @ race_sums["val"].to_numpy()) / (boot_w @ race_sums["n"].to_numpy())
    lo, hi = np.quantile(boot_vals, [0.025, 0.975])
    point = float(vec.mean())
    return point, float(lo), float(hi), not (lo <= 0.0 <= hi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("pred_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "RQ1" / "data")
    args = parser.parse_args()

    truth_map = load_truth(args.input_dir)
    store: dict[tuple[str, str, str], dict] = {}
    metrics_rows = []
    for p in EVALUATIONS:
        truth = truth_map[p]
        n_rows, n_races = len(truth), int(truth["raceid"].nunique())
        id_sha = sha_ids(truth["resultid"])
        for cp in CHECKPOINTS:
            models = ("B0", "B2", *LEARNED) if cp == "C0" else ("B0", "B2", *LEARNED, "Nikolaidis")
            for m_name in models:
                res = load_model_arrays(args.pred_dir, truth, p, cp, m_name, "F3id")
                store[(p, cp, m_name)] = res
                if m_name == "CB_point":
                    assert abs(res["mae"] - PR12_CB_F3[(p, cp)]) < 1e-6, (p, cp, res["mae"])
                metrics_rows.append({
                    "evaluation": p, "checkpoint": cp, "model": m_name,
                    "rows": n_rows, "races": n_races, "id_sha256": id_sha,
                    "mae_minutes": res["mae"], "rmse_minutes": res["rmse"],
                    "bias_minutes": res["bias"], "p90_minutes": res["p90"],
                    "equal_race_mae_minutes": res["equal_race_mae"],
                    "seed_sd_mae_minutes": res["seed_sd"],
                })
    metrics_df = pd.DataFrame(metrics_rows)
    b2_lookup = metrics_df[metrics_df["model"] == "B2"].set_index(["evaluation", "checkpoint"])["mae_minutes"].to_dict()
    metrics_df["skill_vs_b2_pct"] = metrics_df.apply(
        lambda r: (1.0 - r["mae_minutes"] / b2_lookup[(r["evaluation"], r["checkpoint"])]) * 100.0
        if r["model"] not in ("B0", "B2") else np.nan,
        axis=1,
    )

    ci_rows = []
    for p in EVALUATIONS:
        truth = truth_map[p]
        boot_w, meta = make_boot_weights(truth)
        id_sha = sha_ids(truth["resultid"])
        n_rows, n_races = len(truth), int(truth["raceid"].nunique())
        for m_name in ("B2", *LEARNED):
            for c_to, c_from in (("C1", "C0"), ("C2", "C1"), ("C2", "C0")):
                pt, lo, hi, ex0 = cluster_boot_ci(truth, boot_w, meta, store[(p, c_to, m_name)]["abs_err"] - store[(p, c_from, m_name)]["abs_err"])
                ci_rows.append({
                    "evaluation": p, "group": "checkpoint", "checkpoint": f"{c_to}-{c_from}",
                    "left": m_name, "right": m_name, "rows": n_rows, "races": n_races, "id_sha256": id_sha,
                    "delta_mae_minutes": pt, "lo95": lo, "hi95": hi, "ci_contains_zero": not ex0,
                })
        for cp in CHECKPOINTS:
            for grp, pairs in (("T", T_PAIRS), ("P", P_PAIRS)):
                for l_m, r_m in pairs:
                    pt, lo, hi, ex0 = cluster_boot_ci(truth, boot_w, meta, store[(p, cp, l_m)]["abs_err"] - store[(p, cp, r_m)]["abs_err"])
                    ci_rows.append({
                        "evaluation": p, "group": grp, "checkpoint": cp,
                        "left": l_m, "right": r_m, "rows": n_rows, "races": n_races, "id_sha256": id_sha,
                        "delta_mae_minutes": pt, "lo95": lo, "hi95": hi, "ci_contains_zero": not ex0,
                    })
            for l_m, r_m in combinations(LEARNED, 2):
                if (l_m, r_m) in T_PAIRS or (r_m, l_m) in T_PAIRS or (l_m, r_m) in P_PAIRS or (r_m, l_m) in P_PAIRS:
                    continue
                pt, lo, hi, ex0 = cluster_boot_ci(truth, boot_w, meta, store[(p, cp, l_m)]["abs_err"] - store[(p, cp, r_m)]["abs_err"])
                ci_rows.append({
                    "evaluation": p, "group": "ALL6", "checkpoint": cp,
                    "left": l_m, "right": r_m, "rows": n_rows, "races": n_races, "id_sha256": id_sha,
                    "delta_mae_minutes": pt, "lo95": lo, "hi95": hi, "ci_contains_zero": not ex0,
                })
            for l_m in LEARNED:
                pt, lo, hi, ex0 = cluster_boot_ci(truth, boot_w, meta, store[(p, cp, l_m)]["abs_err"] - store[(p, cp, "B2")]["abs_err"])
                ci_rows.append({
                    "evaluation": p, "group": "B2", "checkpoint": cp,
                    "left": l_m, "right": "B2", "rows": n_rows, "races": n_races, "id_sha256": id_sha,
                    "delta_mae_minutes": pt, "lo95": lo, "hi95": hi, "ci_contains_zero": not ex0,
                })
            if cp != "C0":
                for l_m in LEARNED:
                    pt, lo, hi, ex0 = cluster_boot_ci(truth, boot_w, meta, store[(p, cp, l_m)]["abs_err"] - store[(p, cp, "Nikolaidis")]["abs_err"])
                    ci_rows.append({
                        "evaluation": p, "group": "Nikolaidis", "checkpoint": cp,
                        "left": l_m, "right": "Nikolaidis_2023", "rows": n_rows, "races": n_races, "id_sha256": id_sha,
                        "delta_mae_minutes": pt, "lo95": lo, "hi95": hi, "ci_contains_zero": not ex0,
                    })

    t2 = truth_map["II"]
    keep_mask = ~t2["flag_inconsistent144"].astype(bool).to_numpy()
    assert int((~keep_mask).sum()) == 144
    qc_rows, qc_pair_rows = [], []
    for cp in CHECKPOINTS:
        ms = ("B0", "B2", *LEARNED) if cp == "C0" else ("B0", "B2", *LEARNED, "Nikolaidis")
        for m_name in ms:
            err_main = store[("II", cp, m_name)]["abs_err"]
            mae_main, mae_drop = float(err_main.mean()), float(err_main[keep_mask].mean())
            qc_rows.append({
                "evaluation": "II", "checkpoint": cp, "model": m_name,
                "main_rows": len(err_main), "drop144_rows": int(keep_mask.sum()),
                "main_mae_minutes": mae_main, "drop144_mae_minutes": mae_drop,
                "mae_change": mae_drop - mae_main,
            })
        for grp, plist in (("T", T_PAIRS), ("P", P_PAIRS), ("B2", [(x, "B2") for x in LEARNED])):
            for l_m, r_m in plist:
                d_main = float((store[("II", cp, l_m)]["abs_err"] - store[("II", cp, r_m)]["abs_err"]).mean())
                d_drop = float((store[("II", cp, l_m)]["abs_err"][keep_mask] - store[("II", cp, r_m)]["abs_err"][keep_mask]).mean())
                qc_pair_rows.append({
                    "evaluation": "II", "checkpoint": cp, "group": grp, "left": l_m, "right": r_m,
                    "main_delta_mae": d_main, "drop144_delta_mae": d_drop,
                    "sign_changed": bool(np.sign(d_main) != np.sign(d_drop)),
                    "delta_order_changed": bool((d_main > 0) != (d_drop > 0)),
                })

    qc_df = pd.DataFrame(qc_rows)
    qc_pairs_df = pd.DataFrame(qc_pair_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(args.out_dir / "v2_loc_point_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ci_rows).to_csv(args.out_dir / "v2_loc_ci_10k.csv", index=False, encoding="utf-8-sig")
    qc_df.to_csv(args.out_dir / "v2_loc_qc144.csv", index=False, encoding="utf-8-sig")
    qc_pairs_df.to_csv(args.out_dir / "v2_loc_qc144_pairs.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()

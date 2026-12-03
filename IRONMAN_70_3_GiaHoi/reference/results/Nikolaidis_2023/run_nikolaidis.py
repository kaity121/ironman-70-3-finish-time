"""Fit the split-only Nikolaidis baselines on the locked V29 LR cohorts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sklearn
from sklearn.linear_model import LinearRegression


KEY = ["resultid", "raceid", "eventyear"]
WINDOWS = {"I": {"fit": [2004, 2016], "test": [2019, 2020]},
           "II": {"fit": [2004, 2018], "test": [2021, 2023]}}
CHECKPOINTS = {"C1": ("post-swim", "swimtime", "SwimTime"),
               "C2": ("post-bike", "biketime", "BikeTime")}
COEFFICIENT_COLUMNS = [
    "period", "checkpoint", "input_variable", "intercept", "slope",
    "input_unit", "output_unit", "intercept_unit", "slope_unit", "fit_rows", "test_rows",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def id_hash(frame):
    return hashlib.sha256(np.sort(frame.resultid.to_numpy(dtype="<i8")).tobytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_locked_sample(base, locked):
    manifest = base / "V06_V15/work_v2/out"
    sample_path = manifest / "sample_master.csv"
    roles_path = manifest / "split_roles.csv"
    for name, path in {"sample": sample_path, "roles": roles_path}.items():
        require(file_hash(path) == locked["inputs"][name]["sha256"], f"Locked input hash differs: {path}")
    sample = pd.read_csv(sample_path, usecols=KEY + [
        "finishtime", "swimtime", "biketime", "main_scoring_eligible", *("valid_" + c for c in CHECKPOINTS)
    ])
    roles = pd.read_csv(roles_path, usecols=KEY + list(WINDOWS))
    require(sample.resultid.is_unique and roles.resultid.is_unique, "Duplicate resultid in sample or manifest")
    rows = roles.merge(sample, on=KEY, how="inner", validate="one_to_one")
    require(len(rows) == len(sample) == len(roles) == locked["sample_total"],
            "Sample and role manifest do not match on resultid, raceid and eventyear")
    sources = {str(path): {"rows": len(rows), "sha256": locked["inputs"][name]["sha256"]}
               for name, path in {"sample": sample_path, "roles": roles_path}.items()}
    return rows, sources


def select_cohorts(rows, locked, period, code, feature):
    cohorts = {}
    for role, years in WINDOWS[period].items():
        require(locked["windows"][period][role] == years, f"Unexpected lock window: {period}/{role}")
        cohort = rows.loc[rows[period].eq(role)].sort_values("resultid").reset_index(drop=True)
        expected = locked["sample_ids"][period][role]
        require(len(cohort) == expected["rows"] and cohort.raceid.nunique() == expected["races"]
                and id_hash(cohort) == expected["sha256"], f"Wrong locked cohort: {period}/{role}")
        require(cohort.eventyear.between(*years).all() and cohort.main_scoring_eligible.eq(True).all()
                and cohort["valid_" + code].eq(True).all(), f"Window or eligibility differs: {period}/{role}")
        values = cohort[["finishtime", feature]].to_numpy(dtype=float)
        require(np.isfinite(values).all() and (values > 0).all(), f"Invalid finish or split: {period}/{role}")
        cohorts[role] = cohort
    fit, test = cohorts["fit"], cohorts["test"]
    require(set(fit.resultid).isdisjoint(test.resultid) and set(fit.raceid).isdisjoint(test.raceid),
            f"Fit/test overlap: {period}/{code}")
    return fit, test


def verify_rq1(run, locked, lock_hash, period, code, fit, test, old_table, v28, labels):
    path = run / "cache/V25" / f"{period}_{code}_LR_F3_42.parquet"
    sidecar = path.with_suffix(".json")
    meta = read_json(sidecar)
    require((meta["period"], meta["checkpoint"], meta["model"], meta["family"], meta["seed"], meta["units"])
            == (period, code, "LR", "F3", 42, "seconds"), f"Wrong LR configuration: {sidecar}")
    require(meta["features"] == locked["features"]["F3"] + locked["checkpoints"][code],
            f"Wrong LR feature list: {sidecar}")
    require(meta["lock_sha256"] == lock_hash and meta["file_sha256"] == file_hash(path),
            f"Wrong file or lock hash: {sidecar}")
    fit_hash = id_hash(fit)
    test_hash = id_hash(test)
    require(meta["fit_id_sha256"] == fit_hash and meta["scores"]["test"]["id_sha256"] == test_hash
            and meta["scores"]["test"]["rows"] == len(test)
            and meta["scores"]["test"]["races"] == test.raceid.nunique(), f"Wrong fit/test IDs: {sidecar}")
    v29_row = old_table.loc[old_table.evaluation.eq(period) & old_table.checkpoint.eq(code)
                            & old_table.model.eq("LR") & old_table.role.eq("test")]
    audit = v28.loc[v28.evaluation.eq(period) & v28.checkpoint.eq(code) & v28.model.eq("LR")
                   & v28.family.eq("F3") & v28.seed.eq(42) & v28.role.eq("test")]
    require(len(v29_row) == len(audit) == 1, f"Missing or duplicate V28/V29 LR row: {period}/{code}")
    require(int(v29_row.iloc[0].rows) == int(audit.iloc[0].rows) == len(test)
            and int(v29_row.iloc[0].races) == int(audit.iloc[0].races) == test.raceid.nunique()
            and audit.iloc[0].id_sha256 == test_hash and audit.iloc[0].pred_sha256 == meta["file_sha256"]
            and Path(audit.iloc[0].prediction_file).name == path.name, f"V28/V29 trace differs: {period}/{code}")
    old_keys = pq.read_table(path, columns=KEY, filters=[("role", "=", "test")]).to_pandas()
    require(old_keys.resultid.is_unique and old_keys.equals(test[KEY]), f"LR test keys differ: {path}")
    truth = labels.loc[labels.evaluation.eq(period) & labels.role.eq("test")].sort_values("resultid")
    require(truth.resultid.is_unique and truth[KEY].reset_index(drop=True).equals(test[KEY])
            and np.array_equal(truth.actual_finish_seconds.to_numpy(), test.finishtime.to_numpy()),
            f"Test keys or finish labels differ from locked RQ1 scoring labels: {period}/{code}")
    return {
        "lr_prediction_file": str(path), "lr_config": str(sidecar),
        "fit_id_sha256": fit_hash, "test_id_sha256": test_hash,
        "fit_races": int(fit.raceid.nunique()), "test_races": int(test.raceid.nunique()),
        "fit_ids_match_v24_v25": True, "test_keys_match_v25": True, "test_truth_matches_v28": True,
    }


def fit_predict(period, checkpoint, feature, input_variable, fit, test, out):
    model = LinearRegression(fit_intercept=True)
    require(fit[feature].nunique() > 1, f"Constant fit split: {period}/{checkpoint}")
    model.fit(fit[[feature]], fit.finishtime)
    require(list(model.feature_names_in_) == [feature], "Model did not fit exactly the requested split")
    intercept, slope = float(model.intercept_), float(model.coef_[0])
    require(np.isfinite([intercept, slope]).all(), "Nonfinite coefficient")
    predicted = model.predict(test[[feature]])
    require(len(predicted) == len(test) and np.isfinite(predicted).all(), "Invalid test predictions")
    table = test[KEY].assign(period=period, checkpoint=checkpoint, input_variable=input_variable,
                              actual_finish_seconds=test.finishtime, split_seconds=test[feature],
                              predicted_finish_seconds=predicted)
    table = table[["period", "checkpoint", *KEY, "actual_finish_seconds", "input_variable",
                   "split_seconds", "predicted_finish_seconds"]]
    path = out / f"predictions_{period}_{checkpoint}.parquet"
    pending = path.with_suffix(".tmp")
    try:
        table.to_parquet(pending, index=False, compression="zstd")
        saved = pd.read_parquet(pending)
        require(saved.resultid.is_unique and saved.equals(table), f"Round-trip prediction mismatch: {path}")
        expected = intercept + slope * saved.split_seconds.to_numpy()
        formula_delta = float(np.max(np.abs(expected - saved.predicted_finish_seconds.to_numpy())))
        require(formula_delta <= 1e-9, f"Prediction formula mismatch ({formula_delta} seconds): {path}")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    coefficient = dict(period=period, checkpoint=checkpoint, input_variable=input_variable,
                       intercept=intercept, slope=slope, input_unit="seconds", output_unit="seconds",
                       intercept_unit="seconds", slope_unit="seconds/second", fit_rows=len(fit), test_rows=len(test))
    checks = {"prediction_file": path.name, "prediction_sha256": file_hash(path),
              "prediction_rows": len(saved), "duplicate_or_missing_test_ids": 0, "missing_predictions": 0,
              "saved_finish_and_split_match": True, "max_formula_delta_seconds": formula_delta}
    return coefficient, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    base = args.project_root.resolve() / "4_Bổ sung"
    run = base / "V24_V40"
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock_path = run / "out/design_lock_v2.json"
    v29_path = run / "V29/tables_rq1_final.csv"
    v28_path = run / "out/v28_prediction_checks.csv"
    labels_path = run / "out/locked_scoring_labels.parquet"
    lock_hash = file_hash(lock_path)
    require(lock_path.with_suffix(".sha256").read_text().strip() == lock_hash, "V24 design lock checksum differs")
    locked = read_json(lock_path)
    require(locked["units"]["label"] == locked["units"]["prediction"] == "seconds", "Unexpected units")
    require(read_json(run / "V29/status.json")["status"] == "complete", "V29 is not marked complete")
    rows, manifest_sources = read_locked_sample(base, locked)
    old_table = pd.read_csv(v29_path, usecols=["evaluation", "checkpoint", "model", "role", "rows", "races"])
    v28 = pd.read_csv(v28_path, usecols=["evaluation", "checkpoint", "model", "family", "role", "seed",
                                       "rows", "races", "id_sha256", "pred_sha256", "prediction_file"])
    labels = pd.read_parquet(labels_path, columns=KEY + ["evaluation", "role", "actual_finish_seconds"])
    config = {
        "reference_doi": "10.1038/s41598-023-38181-y",
        "estimator": "sklearn.linear_model.LinearRegression", "sklearn_version": sklearn.__version__,
        "fit_intercept": True, "windows": WINDOWS, "cohort_selection": "resultid, raceid, eventyear from split_roles.csv",
        "target": "FinishTime", "input_unit": "seconds", "target_unit": "seconds", "prediction_unit": "seconds",
        "prediction": "intercept + slope * split_seconds", "lr_routing_source": str(run / "scripts/score_locked.py"),
        "lr_training_source": str(run / "scripts/locked_eval.py"),
        "design_lock": str(lock_path), "design_lock_sha256": lock_hash, "manifest_sources": manifest_sources,
        "v29_table": str(v29_path), "v28_audit": str(v28_path), "v28_truth": str(labels_path),
        "combinations": [],
    }
    coefficients = []
    for period in WINDOWS:
        for code, (checkpoint, feature, input_variable) in CHECKPOINTS.items():
            status = dict(period=period, checkpoint=checkpoint, input_variable=input_variable)
            try:
                fit, test = select_cohorts(rows, locked, period, code, feature)
                status.update(fit_rows=len(fit), test_rows=len(test))
                status.update(verify_rq1(run, locked, lock_hash, period, code, fit, test, old_table, v28, labels))
                coefficient, checks = fit_predict(period, checkpoint, feature, input_variable, fit, test, out)
                status.update(checks, status="passed")
                coefficients.append(coefficient)
            except (ValueError, OSError, KeyError) as error:
                status.update(status="failed", detail=str(error))
            config["combinations"].append(status)
            print(json.dumps(status, ensure_ascii=False), flush=True)
    pd.DataFrame(coefficients, columns=COEFFICIENT_COLUMNS).to_csv(out / "coefficients.csv", index=False)
    (out / "config_and_checks.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if len(coefficients) == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Check the small published snapshots without touching the restricted data."""
import csv
import itertools
import json
import math

from prepare_data import ROOT, inputs

EVAL = ROOT / "reference/results/evaluation"
V37 = EVAL / "V37_moi/out"
PERIODS = {"I": (125912, 127), "II": (329366, 258)}
CHECKPOINTS = ("C0", "C1", "C2")
SET_T = {"LR", "RF_tuned", "CB_point", "q50"}
SET_P = {"LR", "RF_tuned", "CB_point", "Hier"}


def check(value, message):
    if not value:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def by_key(table, keys):
    lookup = {tuple(row[k] for k in keys): row for row in table}
    check(len(lookup) == len(table), f"Duplicate rows for {keys}")
    return lookup


def equal(x,y):
    return math.isclose(float(x),float(y),rel_tol=0.,abs_tol=1e-9)


def dimensions(row):
    return (int(row["rows"]),int(row["races"]))


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    schema = inputs()
    check(len(schema) == len({x["path"] for x in schema}) == 23, "External input manifest incomplete")
    check(len([x for x in schema if x["usage"] == "required"]) == 17, "Missing required input entries")
    for entry in schema:
        check(len(entry["sha256"]) == 64 and entry["bytes"] > 0, f"Invalid input identity: {entry['path']}")
    for entry in rows(ROOT / "reference/source_provenance.csv"):
        check((ROOT / entry["repo_path"]).is_file(), f"Missing packaged source {entry['repo_path']}")
    lock = json_file(ROOT / "config/design_lock_reference.json")
    wide = by_key(rows(EVAL / "out/final_rq1_numbers.csv"), ("evaluation","checkpoint"))
    published = by_key(rows(EVAL / "out/tables_rq1_final.csv"), ("evaluation","checkpoint","model"))
    checks = rows(EVAL / "out/v28_prediction_checks.csv")
    check(len(checks) == 304 and sum(int(x["rows"]) for x in checks) == 59505568, "V28 dimensions")
    check(len(wide) == 6, "RQ1 missing period/checkpoint")
    model_table = rows(EVAL / "out/rq1_old_new.csv")
    by_key(model_table,("evaluation","checkpoint","model","comparison"))
    pairs = rows(EVAL / "out/ci_dmae_final.csv")
    for p,c in itertools.product(PERIODS,CHECKPOINTS):
        table_t = [r for r in model_table if (r["evaluation"],r["checkpoint"]) == (p,c)
                   and r["comparison"].startswith("T:")]
        check({r["model"] for r in table_t} == SET_T and len(table_t) == 4, f"RQ1 {p}/{c}/T")
        for r in table_t:
            check(equal(r["mae_minutes"],published[p,c,r["model"]]["mae_minutes"]),f"RQ1 table T {p}/{c}")
        for name in SET_T | SET_P:
            r = published[p,c,name]
            check(dimensions(r) == PERIODS[p] and equal(wide[p,c][name],r["mae_minutes"]), f"RQ1 metric {p}/{c}/{name}")
        for scope,models in (("T",SET_T),("P",SET_P)):
            selected = [r for r in pairs if (r["evaluation"],r["checkpoint"],r["group"]) == (p,c,scope)]
            wanted = {tuple(k) for k in lock["pairing"][scope]}
            check({(r["left"],r["right"]) for r in selected} == wanted and len(selected) == len(wanted),
                  f"RQ1 {p}/{c}/{scope} contrasts")
            check({r[k] for r in selected for k in ("left","right")} == models,f"RQ1 {p}/{c}/{scope} models")
            for r in selected:
                delta = float(wide[p,c][r["left"]])-float(wide[p,c][r["right"]])
                check(equal(delta,r["delta_mae_minutes"]),f"RQ1 {p}/{c}/{scope} sign")

    intervals = by_key(rows(EVAL / "out/final_rq3_numbers.csv"), ("evaluation","checkpoint","nominal","method"))
    actual = by_key(rows(EVAL / "out/rq3_final.csv"), ("evaluation","checkpoint","nominal","method"))
    check(len(intervals) == len(actual) == 36, "RQ3 missing interval rows")
    for p,c,l,m in itertools.product(PERIODS,CHECKPOINTS,("0.8","0.9"),("Residual","Quantile","CQR")):
        r = intervals[p,c,l,m]
        check(dimensions(r) == PERIODS[p] and r["seed"] == "42" and r["role"] == "test", f"RQ3 units/sample {p}/{c}")
        for k in ("coverage","median_width_minutes","interval_score_minutes"):
            check(equal(r[k],actual[p,c,l,m][k]),f"RQ3 table disagreement {p}/{c}/{l}/{m}/{k}")
        check(0 <= float(r["coverage"]) <= 1 and float(r["median_width_minutes"]) >= 0
              and equal(float(r["coverage"]) - float(l),r["coverage_minus_nominal"]), f"RQ3 values {p}/{c}/{l}/{m}")

    geo = rows(EVAL / "out/final_rq2_numbers.csv")
    for p,c in itertools.product(PERIODS,CHECKPOINTS):
        group = [r for r in geo if (r["evaluation"],r["checkpoint"]) == (p,c)]
        check(len(group) == 4 and sum(int(r["rows"]) for r in group) == PERIODS[p][0], f"RQ2 {p}/{c}")
        for r in group:
            if r["status"] == "scored":
                check(equal(float(r["mae_left_minutes"])-float(r["mae_right_minutes"]),r["delta_mae_minutes"]),
                      f"RQ2 sign {p}/{c}")
            if p == "II" and r["raw_tier"] != "new":
                check(r["rows"] == "0", f"RQ2 Evaluation II tier {r['raw_tier']}")

    direct = by_key(rows(V37 / "v1_vs_v2_same_ids.csv"), ("evaluation","checkpoint","v2_model"))
    check(len(direct) == 24 and len(rows(V37 / "v1_historical.csv")) == 4 and
          len(rows(V37 / "v37_v2_c1.csv")) == 12, "V37 dimensions")
    for p,c,m in itertools.product(PERIODS,("C0","C2"),SET_T | SET_P | {"RF_fixed"}):
        r = direct[p,c,m]
        change = float(r["mae_v1_minutes"]) - float(r["mae_v2_minutes"])
        check(dimensions(r) == PERIODS[p] and equal(r["mae_v2_minutes"],wide[p,c][m]) and
              equal(change,r["delta_mae_minutes"]) and equal(change/float(r["mae_v1_minutes"])*100,r["reduction_percent"]),
              f"V37 metrics {p}/{c}/{m}")
        check(r["test_id_sha256"] == lock["sample_ids"][p]["test"]["sha256"], f"V37 IDs {p}/{c}")
    conditions = rows(V37 / "v37_run_conditions.csv")
    check(len(conditions) == 64 and all(r["units"] == "seconds" and
          all(r[key] == "0" for key in ("duplicate_ids","missing_test_ids","extra_test_ids","actual_mismatch"))
          for r in conditions), "V37 prediction audit")
    verification = json_file(V37 / "v37_verification.json")
    check(verification["paired_predictions"]["rows"] == 910556
          and verification["v2_mae_matches_locked_v29"], "V37 verification summary")
    check(verification["v24_sha256"] == (ROOT / "reference/original_v24.sha256").read_text().strip(),
          "V37 original design provenance")
    for name in ("Bao_cao_Codex_V24_V40.docx","Bao_cao_V37.docx","poster_V40.pdf"):
        check((ROOT / "reports" / name).is_file(), f"Missing report: {name}")
    print("Verified source manifest, V28 (304 groups), RQ1 T/P, RQ2, RQ3 (36 groups), V37 (24 pairs).")


if __name__ == "__main__":
    main()

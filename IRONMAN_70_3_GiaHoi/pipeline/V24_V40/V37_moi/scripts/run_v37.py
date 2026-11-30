"""Run the reopened V37 on the locked Evaluation cohorts."""
from __future__ import annotations

import argparse
import itertools
import msvcrt
import sys
import time
from contextlib import contextmanager
from pathlib import Path

BRANCH = Path(__file__).resolve().parents[1]
BASE = BRANCH.parent
sys.path.insert(0, str(BASE / "scripts"))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pycountry_convert as countries
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

import locked_eval as v2
import score_locked as scoring


OUT = BRANCH / "out"
CACHE = BRANCH / "cache"
LOG = BRANCH / "logs"
V1 = v2.KHUE / "v1"
V09 = v2.PRE
PROTOCOL = OUT / "v37_protocol.json"
V2_NAMES = ("LR", "RF_fixed", "RF_tuned", "CB_point", "q50", "Hier")
PAIRS = tuple(("LR" if model in ("LR", "Hier") else "RF", model) for model in V2_NAMES)
CHECKPOINTS = ("C0", "C2")
CONTINENT = {"AF": "Africa", "AN": "Antarctica", "AS": "Asia", "EU": "Europe",
             "NA": "North America", "OC": "Oceania", "SA": "South America"}
NAMES = {"LR": "LR F3", "RF_fixed": "RF cố định F3", "RF_tuned": "RF tinh chỉnh F3",
         "CB_point": "CatBoost điểm F3", "q50": "Quantile q50 gốc F3",
         "Hier": "Phân cấp REML (F2 + chặn theo tên)"}


@contextmanager
def ownership():
    for folder in (OUT, CACHE, LOG):
        folder.mkdir(parents=True, exist_ok=True)
    with (LOG / "V37.runlock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def set_status(status, detail):
    entry = dict(step="V37", status=status, detail=detail,
                 updated=time.strftime("%Y-%m-%d %H:%M:%S %z"))
    v2.atomic(LOG / "V37.json", entry)
    snapshot = v2.csv(v2.OUT / "delivery_status.csv")
    original = snapshot.step.eq("V37")
    v2.check(original.sum() == 1, "Bảng bàn giao gốc thiếu trạng thái V37")
    for key, value in entry.items():
        snapshot.loc[original, key] = value
    v2.atomic(OUT / "delivery_status.csv", snapshot)


def establish_protocol(lock, original):
    paths = {"notebook": V1 / "ML_model.ipynb", "params": V1 / "config_reported.json",
             "published_history": V1 / "metrics_reported.csv",
             "v09_mae": V09 / "v1_mae_reproduction.csv",
             "v09_counts": V09 / "v1_count_reproduction.csv",
             "v09_code": V09.parent / "scripts" / "v08_v09.py",
             "v28_checks": v2.OUT / "v28_prediction_checks.csv",
             "v28_labels": v2.OUT / "locked_scoring_labels.parquet",
             "v29_points": v2.OUT / "final_rq1_numbers.csv"}
    protocol = {
        "version": "IRONMAN-70.3-V37-1",
        "v24_sha256": v2.sha(v2.LOCK),
        "references": {key: {"path": path.relative_to(v2.ROOT).as_posix(), "sha256": v2.sha(path)}
                       for key, path in paths.items()},
        "windows": lock["windows"], "sample_ids": lock["sample_ids"],
        "checkpoints": list(CHECKPOINTS),
        "pairs_v1_v2": [list(pair) for pair in PAIRS],
        "v1_spec": {
            "LR": original["lr"], "RF": original["rf"],
            "C0": original["features_C0"], "C2_add": original["features_C2_add"],
            "coding": "V1 binary gender and ordinal continent/athlete type. Fit LabelEncoder on each fit split.",
            "namibia": "V1 reproduces its CSV parser (NA to Other); V2 keeps NA as Namibia.",
            "unseen": "Continent unseen in fit uses fitted Other. Athlete type must be in fit.",
            "sample": "Common V24 IDs. Do not apply V1 historical PRO inclusion or full-sample P1/P99 filtering.",
        },
        "v2_spec": "V24 locked options from D1/D2, including original q50 seed outputs. No test selection.",
        "aggregation": "Mean absolute error over rows and then seeds, V1 default seed42, V2 as in V29.",
        "comparison": "MAE_V1 − MAE_V2 in minutes. Positive is reduction. Percent divides by MAE_V1.",
        "bootstrap": "Exploratory 95% percentile CI, 10000 resamples of races within year. No across-pair correction.",
    }
    if PROTOCOL.exists():
        v2.check(v2.js(PROTOCOL) == protocol, "Phiên bản đầu vào/giao thức V37 đã thay đổi")
    else:
        v2.atomic(PROTOCOL, protocol)
    return protocol


def historic_table(original):
    old = v2.csv(V1 / "metrics_reported.csv")
    reproduction = v2.csv(V09 / "v1_mae_reproduction.csv")
    counts = v2.csv(V09 / "v1_count_reproduction.csv").set_index("stage")
    v2.check(len(old) == len(reproduction) == 4, "Bảng lịch sử V1 phải đủ 4 điểm")
    hist = old.merge(reproduction, on=["checkpoint", "model"], validate="one_to_one")
    v2.check(len(hist) == 4 and set(zip(hist.checkpoint, hist.model)) ==
             set(itertools.product(CHECKPOINTS, ("LR", "RF"))), "Thiếu điểm lịch sử V1")
    v2.check(np.array_equal(hist.mae_minutes, hist.reported_mae) and
             (hist.delta_mae.abs() < .005).all(), "MAE V09 lệch quá độ làm tròn của notebook")
    v2.check(hist.n_fit.eq(counts.loc["train", "actual"]).all() and
             hist.n_test.eq(counts.loc["test", "actual"]).all(), "Cỡ mẫu V09 lệch notebook")
    hist["fit_years"] = "–".join(map(str, original["training"]))
    hist["test_years"] = "–".join(map(str, original["evaluation"]))
    hist["source_v1"] = "reference/khue/v1/metrics_reported.csv"
    hist["source_v09"] = "pipeline/V06_V15/out/v1_mae_reproduction.csv"
    v2.atomic(OUT / "v1_historical.csv", hist)


def to_continent(code):
    # The old CSV reader treats the literal NA as missing.
    if code in ("", "NA"):
        return "Other"
    try:
        return CONTINENT.get(countries.country_alpha2_to_continent_code(code), "Other")
    except (KeyError, TypeError, ValueError):
        return "Other"


def common_frames(master, athlete_types, period, lock):
    fit, calibration, test = v2.pick(master, period)
    fit, test = (frame.merge(athlete_types, on="resultid", validate="one_to_one", sort=False)
                 for frame in (fit, test))
    for role, d in (("fit", fit), ("calibration", calibration), ("test", test)):
        expected = lock["sample_ids"][period][role]
        v2.check(d.resultid.is_unique and v2.ids(d) == expected["sha256"] and
                 (len(d), d.raceid.nunique()) == (expected["rows"], expected["races"]),
                 f"Tập chung {period}/{role} lệch khóa")
        v2.check(d.eventyear.between(*lock["windows"][period][role]).all(),
                 f"Năm {period}/{role} lệch khóa")
    v2.check(not (set(fit.resultid)&set(test.resultid) or set(fit.raceid)&set(test.raceid)),
             f"Trùng lượt hoặc giải giữa fit và test {period}")
    return fit, test


def matrices(fit, test, cp, original):
    codes = {code: to_continent(code) for code in
             set(fit.countryiso.unique()) | set(test.countryiso.unique())}
    fit_cont = fit.countryiso.map(codes)
    test_cont = test.countryiso.map(codes)
    continents = LabelEncoder().fit(fit_cont)
    athlete_types = LabelEncoder().fit(fit.athletetype)
    v2.check("Other" in continents.classes_, "V1 thiếu nhãn dự phòng Other trong fit")
    unseen = ~test_cont.isin(continents.classes_)
    test_cont = test_cont.mask(unseen, "Other")
    v2.check(test.athletetype.isin(athlete_types.classes_).all(),
             "Xuất hiện loại VĐV chỉ có ở tập test")

    def encode(d, cont):
        values = {
            "Gender_enc": d.gender.eq("F").to_numpy(dtype=int),
            "AgeBand": d.ageband.to_numpy(),
            "Continent_enc": continents.transform(cont),
            "AthleteType_enc": athlete_types.transform(d.athletetype),
            "EventYear": d.eventyear.to_numpy(),
            "SwimTime": d.swimtime.to_numpy(),
            "BikeTime": d.biketime.to_numpy(),
        }
        v2.check(d.gender.isin(["F", "M"]).all(), "Sai mã giới tính trong mẫu chung")
        columns = original["features_C0"] + (original["features_C2_add"] if cp == "C2" else [])
        array = np.column_stack([values[key] for key in columns]).astype(float)
        v2.check(np.isfinite(array).all() and np.isfinite(d.finishtime.to_numpy()).all(),
                 f"Thiếu giá trị hoặc nhãn trong {cp}")
        return columns, array

    features, train = encode(fit, fit_cont)
    _, held = encode(test, test_cont)
    evidence = {"features": features, "continents_fit": continents.classes_.tolist(),
                "athlete_types_fit": athlete_types.classes_.tolist(),
                "unseen_continent_rows": int(unseen.sum()),
                "namibia_fit": int(fit.countryiso.eq("NA").sum()),
                "namibia_test": int(test.countryiso.eq("NA").sum())}
    return train, held, evidence



def v1_predict(fit, test, x, x_test, evidence, original, period, cp, model, threads):
    path = CACHE / f"{period}_{cp}_V1_{model}.parquet"
    side = path.with_suffix(".json")
    params = original["rf"] if model == "RF" else {"estimator": original["lr"]}
    stamp = dict(protocol_sha256=v2.sha(PROTOCOL), fit_id_sha256=v2.ids(fit),
                 test_id_sha256=v2.ids(test), evaluation=period, checkpoint=cp,
                 model=model, parameters=params, units="seconds", **evidence)
    if side.is_file() and path.is_file():
        meta = v2.js(side)
        v2.check(meta["stamp"] == stamp and meta["file_sha256"] == v2.sha(path),
                 f"Cache V1 không khớp giao thức: {path}")
        action = "reuse_verified_v37_cache"
    else:
        start = time.perf_counter()
        print(f"FIT V1 {period}/{cp}/{model}: {len(fit):,} rows", flush=True)
        est = (RandomForestRegressor(**{**params, "n_jobs": threads}) if model == "RF"
               else LinearRegression())
        est.fit(x, fit.finishtime.to_numpy())
        prediction = est.predict(x_test)
        v2.check(np.isfinite(prediction).all(), f"V1 {period}/{cp}/{model} nonfinite")
        v2.atomic(path, test[v2.KEY].assign(actual_finish_seconds=test.finishtime,
                                           pred_finish_seconds=prediction))
        meta = dict(stamp=stamp, file_sha256=v2.sha(path), seconds=time.perf_counter()-start,
                    threads=threads)
        v2.atomic(side, meta)
        action = "refit_on_locked_common_fit"
        print(f"PASS V1 {period}/{cp}/{model} {meta['seconds']:.1f}s", flush=True)
    got = pq.read_table(path).to_pandas()
    v2.check(got.resultid.is_unique and got[v2.KEY].equals(test[v2.KEY]) and
             np.array_equal(got.actual_finish_seconds, test.finishtime) and
             np.isfinite(got.pred_finish_seconds).all(), f"Khóa, nhãn hoặc giá trị V1: {path}")
    row = audited("V1", period, cp, model, "V1", 42 if model == "RF" else 0,
                  fit, test, got, path, meta["file_sha256"], action, params, evidence["features"])
    return got.pred_finish_seconds.to_numpy(), row


def v2_parameters(lock, cp, name):
    return {"LR": {"tol": 1e-9}, "RF_fixed": lock["rf_fixed"],
            "RF_tuned": lock["rf_tuned"][cp]["params"], "CB_point": lock["cb_point"][cp],
            "q50": lock["quantile"][cp]["q50"],
            "Hier": {"optimizer": "profile_REML_exact", "group": "eventlocation"}}[name]


def audited(edition, period, cp, model, family, seed, fit, test, got, path, digest, action, params, features):
    return dict(version=edition, evaluation=period, checkpoint=cp, model=model, family=family,
                seed=seed, role="test", units="seconds", fit_rows=len(fit),
                fit_races=fit.raceid.nunique(), prediction_rows_before_join=len(got),
                test_rows_before_join=len(test), matched_rows=len(got), test_races=test.raceid.nunique(),
                duplicate_ids=0, missing_test_ids=0, extra_test_ids=0, actual_mismatch=0,
                fit_id_sha256=v2.ids(fit), test_id_sha256=v2.ids(got), checkpoint_verified=True,
                label_source="V28 locked_scoring_labels / V24 FinishTime",
                prediction_file=str(path), prediction_sha256=digest, action=action,
                parameters=str(params), features=" | ".join(features))


def v2_predict(fit, test, period, cp, name, lock, audit):
    step, family, seeds = scoring.POINT[name]
    raw_name = "CB_quantile" if name == "q50" else name
    quantile = "q50" if name == "q50" else ""
    fingerprints = []
    predictions = {}
    for seed in seeds:
        path = v2.pieces(step, period, cp, raw_name, family, seed, quantile)
        meta = v2.js(path.with_suffix(".json"))
        digest = v2.sha(path)
        identity = (period, cp, raw_name, family, seed, quantile)
        v2.check((meta["period"], meta["checkpoint"], meta["model"], meta["family"],
                  meta["seed"], meta["quantile"]) == identity and meta["units"] == "seconds",
                 f"Khóa dự báo V2 không khớp: {path}")
        params = v2_parameters(lock, cp, name)
        features = v2.cols(family, cp)
        v2.check(meta["lock_sha256"] == v2.sha(v2.LOCK) and meta["file_sha256"] == digest and
                 meta["fit_id_sha256"] == v2.ids(fit) and meta["parameters"] == params and
                 meta["features"] == features, f"V2 cấu hình, fit hoặc hash lệch: {path}")
        checked = audit.loc[audit.evaluation.eq(period) & audit.checkpoint.eq(cp) &
                            audit.model.eq(raw_name) & audit.family.eq(family) &
                            audit.seed.eq(seed) & audit["quantile"].eq(quantile)]
        v2.check(len(checked) == 1, f"V28 thiếu kiểm định {path}")
        prior = checked.iloc[0]
        v2.check(Path(prior.prediction_file) == path and prior.pred_sha256 == digest and
                 prior.id_sha256 == v2.ids(test) and int(prior.rows) == len(test) and
                 int(prior.races) == test.raceid.nunique(), f"Kiểm V28 lệch: {path}")
        got = pq.read_table(path, filters=[("role", "=", "test")]).to_pandas()
        v2.check(got.resultid.is_unique and got[v2.KEY].equals(test[v2.KEY]) and
                 got.eventlocation.equals(test.eventlocation) and
                 got.raw_tier.equals(test["tier_"+period]) and
                 all(got[key].eq(value).all() for key, value in zip(
                     ("evaluation", "checkpoint", "model", "family", "seed", "quantile"), identity)),
                 f"ID, khóa mốc hoặc tên V2 sai: {path}")
        value = got.pred_finish_seconds.to_numpy()
        v2.check(np.isfinite(value).all() and np.isclose(
            np.abs(value-test.finishtime.to_numpy()).mean()/60,
            float(prior.mae_minutes), rtol=0, atol=1e-10), f"MAE V28 lệch: {path}")
        predictions[seed] = value
        measured_features = features + (["eventlocation (chặn ngẫu nhiên)"] if name == "Hier" else [])
        fingerprints.append(audited("V2", period, cp, name, family, seed, fit, test, got,
                                    path, digest, "reuse_verified_V25_V29", params, measured_features))
    return predictions, fingerprints


def compare(test, old, new, seeds, period, cp, old_name, new_name):
    truth = test.finishtime.to_numpy()
    e1, e2 = (old[None, :]-truth)/60, (np.stack([new[s] for s in seeds])-truth)/60
    m1, m2 = scoring.metrics(test, e1), scoring.metrics(test, e2)
    delta = m1["mae_minutes"] - m2["mae_minutes"]
    v2.check(m1["mae_minutes"] > 0, "MAE V1 bằng 0, không chia phần trăm được")
    ci = scoring.bootstrap(test, np.abs(e1[0])-np.abs(e2).mean(axis=0))
    v2.check(np.isclose(delta, ci["delta_mae_minutes"], rtol=0, atol=1e-12), "ΔMAE không khớp")
    return dict(evaluation=period, checkpoint=cp, v1_model=old_name, v2_model=new_name,
                rows=len(test), races=test.raceid.nunique(), mae_v1_minutes=m1["mae_minutes"],
                mae_v2_minutes=m2["mae_minutes"], delta_mae_minutes=delta,
                reduction_percent=100*delta/m1["mae_minutes"],
                lo95_minutes=ci["lo95"], hi95_minutes=ci["hi95"],
                ci_contains_zero=ci["ci_contains_zero"], test_id_sha256=ci["id_sha256"],
                v2_seeds=",".join(map(str, seeds)),
                delta_seed42_minutes=m1["mae_minutes"]-np.abs(e2[seeds.index(42)]).mean(),
                **{f"{key}_{version}": metrics[key] for key in (
                    "rmse_minutes", "bias_minutes", "p90_minutes", "equal_race_mae_minutes",
                    "seed_sd_mae_minutes") for version, metrics in (("v1", m1), ("v2", m2))})



def validate_and_run(threads):
    lock = v2.verify_lock()
    gate = v2.js(v2.OUT / "first_combination_gate.json")
    v2.check(gate["passed"] and gate["lock_sha256"] == v2.sha(v2.LOCK), "Gate V24 thiếu hoặc lệch")
    status = v2.csv(v2.OUT / "delivery_status.csv").set_index("step")
    v2.check(status.loc[["V25", "V26", "V27", "V28", "V29"], "status"].eq("complete").all(),
             "Cần kết quả V25–V29 đã kiểm")
    original = v2.js(V1 / "config_reported.json")
    v2.check(original["rf"] == dict(n_estimators=200, max_depth=12, min_samples_leaf=50,
                                   n_jobs=-1, random_state=42)
             and original["lr"] == "LinearRegression()", "Cấu hình gốc của V1 khác tài liệu")
    protocol = establish_protocol(lock, original)
    historic_table(original)
    master = v2.load_sample()
    athlete_types = v2.csv(v2.LOCK_FILES["sample"], usecols=["resultid", "athletetype"])
    v2.check(athlete_types.resultid.is_unique and len(athlete_types) == len(master),
             "Khóa loại VĐV không duy nhất")
    audit = v2.csv(v2.OUT / "v28_prediction_checks.csv")
    audit = audit.loc[audit.role.eq("test")].reset_index(drop=True)
    final_rq1 = v2.csv(v2.OUT / "final_rq1_numbers.csv").set_index(["evaluation", "checkpoint"])
    scores, verified, combined, manifests, c1 = [], [], [], [], []
    for period in v2.PERIODS:
        fit, test = common_frames(master, athlete_types, period, lock)
        truth = pq.read_table(v2.OUT / "locked_scoring_labels.parquet",
                              filters=[("role", "=", "test"), ("evaluation", "=", period)]).to_pandas()
        v2.check(truth.resultid.is_unique and truth[v2.KEY].equals(test[v2.KEY]) and
                 np.array_equal(truth.actual_finish_seconds, test.finishtime) and
                 (truth.actual_finish_seconds > 0).all(), f"{period} nhãn thật khác V28")
        print(f"PASS {period}: common fit/test IDs and locked truth {len(test):,} rows", flush=True)
        for cp in CHECKPOINTS:
            x, xt, evidence = matrices(fit, test, cp, original)
            paired = test[v2.KEY].assign(evaluation=period, checkpoint=cp, role="test",
                                         actual_finish_seconds=truth.actual_finish_seconds)
            for model in ("LR", "RF"):
                prediction, info = v1_predict(fit, test, x, xt, evidence, original, period, cp, model, threads)
                paired[f"V1_{model}"] = prediction
                verified.append(info)
            for old_name, new_name in PAIRS:
                predictions, info = v2_predict(fit, test, period, cp, new_name, lock, audit)
                verified.extend(info)
                for seed, value in predictions.items():
                    paired[f"V2_{new_name}_seed{seed}"] = value
                scored = compare(test, paired[f"V1_{old_name}"].to_numpy(), predictions,
                                 list(predictions), period, cp, old_name, new_name)
                v2.check(np.isclose(scored["mae_v2_minutes"], final_rq1.loc[(period, cp), new_name],
                                    rtol=0, atol=1e-10), f"V29/V38 MAE không khớp {period}/{cp}/{new_name}")
                scores.append(scored)
            path = CACHE / f"{period}_{cp}_paired.parquet"
            v2.check(paired.resultid.is_unique and len(paired) == len(test) and
                     v2.ids(paired) == v2.ids(test), f"Khóa sau ghép {period}/{cp}")
            v2.atomic(path, paired)
            combined.append(path)
            manifests.append(dict(evaluation=period, checkpoint=cp, rows=len(paired),
                                  races=paired.raceid.nunique(), test_id_sha256=v2.ids(paired),
                                  file=str(path), sha256=v2.sha(path), **evidence))
            v2.atomic(CACHE / "completed_partitions.json", manifests)
            print(f"PASS {period}/{cp}: six paired results and all prediction hashes verified", flush=True)
        for model in V2_NAMES:
            c1.append(dict(evaluation=period, checkpoint="C1", v2_model=model, rows=len(test),
                           races=test.raceid.nunique(), mae_v2_minutes=final_rq1.loc[(period, "C1"), model],
                           source="V38 final_rq1_numbers.csv"))

    result = pd.DataFrame(scores)
    parts = pd.DataFrame(verified)
    v2.check(len(result) == 24 and not result.duplicated(["evaluation", "checkpoint", "v2_model"]).any()
             and len(parts) == 64 and len(combined) == 4, "Phải đủ 24 cặp, 64 nguồn dự báo và 4 tổ hợp")
    v2.check(parts.groupby(["evaluation", "checkpoint"])[["fit_id_sha256", "test_id_sha256"]]
             .nunique().eq(1).all().all(), "Tập fit/test trong một tổ hợp bị lệch")
    v2.atomic(OUT / "v1_vs_v2_same_ids.csv", result)
    v2.atomic(OUT / "v37_run_conditions.csv", parts)
    v2.atomic(OUT / "v37_v2_c1.csv", pd.DataFrame(c1))
    dst = OUT / "v37_paired_predictions.parquet"
    v2.combine(combined, dst)
    graph = pq.ParquetFile(dst)
    total = sum(r["rows"] for r in manifests)
    v2.check(graph.metadata.num_rows == total and graph.metadata.num_columns == 23,
             "Số dòng hoặc số cột bảng ghép cuối sai")
    v2.atomic(OUT / "v37_verification.json", dict(
        result_rows=len(result), inputs=len(parts), label_units="seconds", mae_units="minutes",
        protocol_sha256=v2.sha(PROTOCOL), v24_sha256=protocol["v24_sha256"],
        paired_predictions=dict(rows=total, sha256=v2.sha(dst), partitions=manifests),
        mismatched_ids_or_truth=0, v2_mae_matches_locked_v29=True,
        bootstrap=dict(replicates=v2.BOOT, cluster="raceid within eventyear", seed=42),
        environment=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__,
                         pyarrow=__import__("pyarrow").__version__, sklearn=__import__("sklearn").__version__)))
    set_status("complete", "Completed 24 paired comparisons on common fit/test and V24 hashes")
    print(f"PASS V37: {len(result)} pairs, {total:,} paired rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=range(1, 13), default=6)
    args = parser.parse_args()
    with ownership():
        set_status("running", "Locked common cohort and per-configuration cache")
        try:
            validate_and_run(args.threads)
        except Exception as error:
            code = "blocked" if isinstance(error, (FileNotFoundError, v2.InvalidDesign)) else "failed"
            set_status(code, str(error))
            v2.atomic(LOG / "issue.json", dict(step="V37", file=str(getattr(error, "filename", None) or PROTOCOL),
                      evidence=str(error), impact="Bảng so trực tiếp chưa đạt",
                      handling="Kiểm đầu vào và giao thức rồi tiếp tục từ các cache hợp lệ"))
            raise


if __name__ == "__main__":
    main()


"""Fit and score the RQ2 II point CatBoost comparison on a common ERA5 sample."""

import itertools
import json
import os
import sys
import tempfile
import time
from pathlib import Path, PureWindowsPath

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import catboost
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
PACKAGE = OUT.parent / "Ban_giao_Thao_RQ2_CatBoost_diem"
LATEST = OUT.parent / "RQ2_ERA5_bo_sung_91_ky" / "catboost_full_day_ky_II"
sys.path.insert(0, str(PACKAGE))
import tai_lap

EDITION = ["raceid", "eventyear"]
KEY = ["resultid", *EDITION]
TEST_COLUMNS = [*KEY, "location_id", "location_group", "actual_finish_seconds"]
PREDICTION = "pred_finish_seconds"
MODELS = ("F2", "F2+location_id", "F2+ERA5", "F2+location_id+ERA5")
COMPARISONS = {
    "add_era5_given_location": (MODELS[3], MODELS[1]),
    "add_location_given_era5": (MODELS[3], MODELS[2]),
}


def write_csv(data, name):
    target = OUT / name
    temp = target.with_suffix(".tmp")
    data.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(target)


def write_json(data, target):
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(target)


def prepare():
    lock = tai_lap.read_json(tai_lap.WEATHER / "locked_inputs.json")
    assert tai_lap.read_json(LATEST / "locked_inputs.json") == lock
    with tempfile.TemporaryDirectory(prefix="rq2_inputs_") as directory:
        project = Path(directory)
        restored = tai_lap.restore_project(project, lock["original_inputs"])
        for old_path, checksum in lock["tables"].items():
            packaged = tai_lap.WEATHER / "inputs" / PureWindowsPath(old_path).name
            target = project / Path(old_path).relative_to(OUT.parent)
            tai_lap.copy(packaged, target)
            assert tai_lap.digest(target) == checksum
        source = project / "RQ2_Saucaithien_cach2" / "Do_doc_chang_dap"
        tai_lap.copy(tai_lap.WEATHER / "code/run_rq2_comparison.py", source / "run_rq2_comparison.py")
        run_dir = project / "RQ2_ERA5_bo_sung_91_ky" / "catboost_full_day_ky_II"
        tai_lap.copy(tai_lap.WEATHER / "code/run.py", run_dir / "run.py")
        sys.path.insert(0, str(run_dir))
        import run as era5

        for key, value in restored.items():
            era5.CONFIG["inputs"][key]["path"] = value
        paths, original, bootstrap = era5.load_original(None)
        fit, test, scope, _ = era5.prepare(paths, original)
        assert scope == lock["scope"]
        for name in ("matched_editions.csv", "edition_audit.csv"):
            assert tai_lap.digest(run_dir / name) == tai_lap.digest(tai_lap.WEATHER / name)
        audit = era5.table(run_dir / "edition_audit.csv")
        weather_sources = {"fit": era5.table(era5.FIT_WEATHER), "test": era5.table(era5.TEST_WEATHER)}

    corrections = audit.loc[audit.location_id.ne(audit.verified_location_id),
                            [*EDITION, "role", "location_id", "verified_location_id"]]
    assert list(corrections.itertuples(index=False, name=None)) == [
        (114, 2012, "fit", "mx-cancun", "mx-cozumel")
    ]
    audit.rename(columns={"location_id": "locked_location_id"}, inplace=True)
    audit["location_id"] = audit.verified_location_id
    audit["location_group"] = audit.role.map({"fit": "fit", "test": "new"})
    editions = audit.loc[audit.selection.eq("included")].copy()
    assert not editions.duplicated(EDITION).any() and editions.location_id.ne("").all()
    for frame, group in ((fit, "fit"), (test, "new")):
        locations = editions.loc[editions.location_group.eq(group)].set_index(EDITION)
        keys = pd.MultiIndex.from_frame(frame[EDITION])
        assert np.array_equal(locations.locked_location_id.reindex(keys), frame.location_id)
        frame["location_id"] = locations.location_id.reindex(keys).to_numpy()
        frame["location_group"] = group
    assert set(fit.location_id).isdisjoint(test.location_id)
    assert test.tier.eq("new").all()
    assert original.ids(fit) == scope["fit_sha256"] and original.ids(test) == scope["test_sha256"]

    weather = pd.concat([table.assign(role=role) for role, table in weather_sources.items()])
    weather = editions.merge(
        weather, left_on=[*EDITION, "role", "race_date"],
        right_on=[*EDITION, "role", "local_date"], validate="one_to_one",
    )
    assert len(weather) == len(editions) == 725
    assert weather.profile_timezone.eq(weather.timezone).all()
    assert weather.profile_coordinate_type.eq(weather.coordinate_type).all()
    weather["wind_sin"] = np.sin(np.deg2rad(weather.wind_deg))
    weather["wind_cos"] = np.cos(np.deg2rad(weather.wind_deg))
    for role, frame in (("fit", fit), ("test", test)):
        expected = weather.loc[weather.role.eq(role)].set_index(EDITION)
        matched = expected.reindex(pd.MultiIndex.from_frame(frame[EDITION]))
        assert np.array_equal(frame[era5.WEATHER], matched[era5.WEATHER])
        assert np.array_equal(frame.location_id, matched.location_id)
    write_csv(audit, "edition_audit.csv")
    write_csv(editions, "matched_editions.csv")
    write_csv(weather, "weather_by_edition.csv")
    sample = pd.concat([frame[[*KEY, "location_id", "location_group"]].assign(role=role)
                        for role, frame in (("fit", fit), ("test", test))], ignore_index=True)
    sample.to_parquet(OUT / "sample_ids.parquet", index=False)
    original.FEATURE["F3"] = original.FEATURE["F2"] + ["location_id"] + era5.WEATHER
    original.CAT.add("location_id")
    return fit, test, era5, original, bootstrap, lock, corrections


def predict(fit, test, era5, original, bootstrap, lock, corrections):
    config = era5.CONFIG
    assert config["seeds"] == [42, 2026, 31415]
    features = {}
    for checkpoint, definitions in config["features"].items():
        f2, f3 = definitions["F2"], definitions["F3"]
        assert [name for name in f3 if name != "location_id"] == f2
        features[checkpoint] = dict(zip(MODELS, (f2, f3, f2 + era5.WEATHER, f3 + era5.WEATHER), strict=True))
    parts = OUT / "_prediction_parts"
    parts.mkdir(exist_ok=True)
    manifest = dict(
        baseline_lock=lock, features=features, catboost=config["catboost"], seeds=config["seeds"],
        catboost_version=catboost.__version__, pandas_version=pd.__version__, numpy_version=np.__version__,
        pyarrow_version=pa.__version__, threads=config["threads"], loss=config["loss"],
        categorical_features=sorted(set(original.FEATURE["F3"]) & original.CAT),
        bootstrap=config["bootstrap"], retrospective=True,
        location_corrections=corrections.to_dict("records"),
        run_script_sha256=tai_lap.digest(Path(__file__)),
    )
    frozen = OUT / "run_manifest.json"
    if any(parts.glob("*.parquet")):
        assert tai_lap.read_json(frozen) == manifest
    else:
        write_json(manifest, frozen)

    expected = test.rename(columns={"finishtime": "actual_finish_seconds"})[TEST_COLUMNS]
    for checkpoint, model, seed in itertools.product(features, MODELS, config["seeds"]):
        target = parts / f"{checkpoint}_{MODELS.index(model)}_{seed}.parquet"
        if target.exists():
            check_prediction(pd.read_parquet(target), expected, checkpoint, model, seed)
            print(f"{checkpoint} {model} seed={seed}: resumed this run", flush=True)
            continue
        print(f"{checkpoint} {model} seed={seed}: training", flush=True)
        start = time.perf_counter()
        settings = config["catboost"][checkpoint]
        (prediction,), metadata = original.eval_train(
            fit, [test], features[checkpoint][model], "CatBoost", seed, settings, config["threads"],
        )
        assert metadata["rounds"] == settings["rounds"]
        panel = expected.assign(checkpoint=checkpoint, model=model, seed=seed, **{PREDICTION: prediction})
        check_prediction(panel, expected, checkpoint, model, seed)
        temp = target.with_suffix(".tmp")
        panel.to_parquet(temp, index=False)
        temp.replace(target)
        mae = (panel[PREDICTION] - panel.actual_finish_seconds).abs().mean() / 60
        print(f"{checkpoint} {model} seed={seed}: MAE {mae:.9f}, {time.perf_counter() - start:.1f}s", flush=True)
    publish(test, expected, manifest, parts, bootstrap)


def check_prediction(panel, expected, checkpoint, model, seed):
    pd.testing.assert_frame_equal(panel[TEST_COLUMNS], expected, check_dtype=False)
    assert panel.resultid.is_unique and np.isfinite(panel[PREDICTION]).all()
    assert panel.checkpoint.eq(checkpoint).all() and panel.model.eq(model).all() and panel.seed.eq(seed).all()


def publish(test, expected, manifest, parts, bootstrap):
    target = OUT / "predictions.parquet"
    temp = target.with_suffix(".tmp")
    first = pd.read_parquet(next(parts.glob("*.parquet")))
    columns = [*KEY, "location_id", "location_group", "checkpoint", "model", "seed",
               PREDICTION, "actual_finish_seconds"]
    schema = pa.Table.from_pandas(first[columns], preserve_index=False).schema
    with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
        for checkpoint, model, seed in itertools.product(manifest["features"], MODELS, manifest["seeds"]):
            part = parts / f"{checkpoint}_{MODELS.index(model)}_{seed}.parquet"
            panel = pd.read_parquet(part)
            check_prediction(panel, expected, checkpoint, model, seed)
            writer.write_table(pa.Table.from_pandas(panel[columns], schema=schema, preserve_index=False))
    temp.replace(target)

    # Score and check the actual handoff file, including its keys in all 36 row groups.
    predictions = pq.ParquetFile(target)
    assert predictions.num_row_groups == 36
    assert predictions.metadata.num_rows == 36 * len(expected)
    scores, per_seed, differences, checks = [], [], [], []
    groups = iter(range(predictions.num_row_groups))
    scope = manifest["baseline_lock"]["scope"]
    for checkpoint in manifest["features"]:
        errors = {}
        for model in MODELS:
            seed_errors = []
            for seed in manifest["seeds"]:
                panel = predictions.read_row_group(next(groups)).to_pandas()
                check_prediction(panel, expected, checkpoint, model, seed)
                error = np.abs(panel[PREDICTION].to_numpy() - panel.actual_finish_seconds.to_numpy()) / 60
                seed_errors.append(error)
                per_seed.append(dict(checkpoint=checkpoint, model=model, seed=seed, mae_minutes=error.mean()))
                checks.append(dict(checkpoint=checkpoint, model=model, seed=seed, rows=len(panel),
                                   editions=panel.raceid.nunique(), test_sha256=scope["test_sha256"], status="pass"))
            errors[model] = np.mean(seed_errors, axis=0)
            scores.append(dict(checkpoint=checkpoint, model=model, mae_minutes=errors[model].mean(),
                               test_rows=len(test), test_editions=scope["test_editions"], retrospective=True))
        for comparison, (augmented, baseline) in COMPARISONS.items():
            interval = bootstrap(test, errors[augmented] - errors[baseline], n=manifest["bootstrap"]["replicates"])
            assert interval["id_sha256"] == scope["test_sha256"] and interval["races"] == scope["test_editions"]
            assert np.isclose(interval["delta_mae_minutes"], errors[augmented].mean() - errors[baseline].mean())
            assert np.isfinite([interval["lo95"], interval["hi95"]]).all()
            differences.append(dict(checkpoint=checkpoint, comparison=comparison, augmented=augmented,
                                    baseline=baseline, retrospective=True, **interval))
    predictions.close()
    write_csv(pd.DataFrame(scores), "mae.csv")
    write_csv(pd.DataFrame(per_seed), "mae_by_seed.csv")
    write_csv(pd.DataFrame(differences), "paired_ci.csv")
    write_csv(pd.DataFrame(checks), "prediction_validation.csv")
    print(f"PASS: {len(scores)} MAEs, {len(differences)} paired intervals, {len(checks)} test panels.", flush=True)


if __name__ == "__main__":
    predict(*prepare())

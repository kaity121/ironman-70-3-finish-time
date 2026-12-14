"""Paired point CatBoost comparison on the locked RQ2 II weather cohort."""
import argparse
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

OUT = Path(__file__).resolve().parent
SUPPLEMENT = OUT.parent
SOURCE = SUPPLEMENT.parent / "RQ2_Saucaithien_cach2" / "Do_doc_chang_dap"
FOLLOWUP = SOURCE / "run_ascent_followup"
FIT_WEATHER = SUPPLEMENT / "bo_sung_4_ky" / "weather_summaries_fit_642.csv"
TEST_WEATHER = FOLLOWUP / "weather_full_day_summaries.csv"
FIT_REVIEW = SUPPLEMENT / "verified_race_ids.csv"
TEST_PROFILES = FOLLOWUP / "race_profiles.csv"
DATE_EVIDENCE = FOLLOWUP / "field_sources.csv"
STATUS = SOURCE / "weather_status_ii.csv"
DESIGN = SOURCE / "inputs" / "coverage_by_edition.csv"
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOURCE))
from run_rq2_comparison import CONFIG, EDITION, KEY, PLAN, cohorts, digest, load_original
import numpy as np
import pandas as pd

WEATHER = PLAN["weather"]["features"]
FORMATS = {"temperature_c", "humidity_pct", "wind_kmh", "wind_deg", "rain_mm", "precipitation_mm"}


def table(path):
    return pd.read_csv(path, keep_default_na=False).rename(columns={"race_id": "raceid"})


def save(frame, file):
    path = OUT / file
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def match_weather(raw, profiles, observations, role):
    keys = pd.MultiIndex.from_frame(profiles[EDITION])
    matched = raw.set_index(EDITION).loc[lambda rows: rows.index.isin(keys)].reset_index()
    assert not matched.duplicated(EDITION + ["local_date"]).any()
    assert set(matched.resolution) <= ({"full_local_day", "local_day_low_resolution"} if role == "fit"
                                      else {"full_local_day"})
    matched = matched.merge(profiles, on=EDITION, validate="many_to_one")
    assert (matched.timezone == matched.profile_timezone).all()
    assert (matched.coordinate_type == matched.profile_coordinate_type).all()
    assert np.isfinite(matched[sorted(FORMATS)].to_numpy(dtype=float)).all()
    for row in matched.itertuples(index=False):
        day = date.fromisoformat(row.local_date)
        zone = ZoneInfo(row.timezone)
        start = datetime.combine(day, time.min, zone).astimezone(timezone.utc)
        end = datetime.combine(day + timedelta(days=1), time.min, zone).astimezone(timezone.utc)
        first = datetime.fromisoformat(row.first_sample_local)
        last = datetime.fromisoformat(row.last_sample_local)
        assert day.year == row.eventyear and first.date() == day == last.date()
        assert first.astimezone(zone).isoformat() == row.first_sample_local
        assert last.astimezone(zone).isoformat() == row.last_sample_local
        assert start <= first < start + timedelta(hours=1)
        assert end - timedelta(hours=1) <= last < end
        assert (last - first).total_seconds() == (row.sample_hours - 1) * 3600
    days = matched.groupby(EDITION).local_date.agg(lambda values: "/".join(sorted(values))).rename("weather_dates")
    audited = profiles.merge(days, on=EDITION, how="left", validate="one_to_one")
    assert audited.race_date.eq(audited.weather_dates).all()
    audited["selection"] = np.where(audited.race_date.str.contains("/"), "excluded_multiday", "included")
    audited["reason"] = np.where(audited.selection.eq("excluded_multiday"),
                                 "Locked results have no resultid-to-competition-date assignment", "")
    features = matched.loc[~matched.race_date.str.contains("/")].copy()
    features["wind_sin"] = np.sin(np.deg2rad(features.wind_deg))
    features["wind_cos"] = np.cos(np.deg2rad(features.wind_deg))
    linked = observations.merge(features[EDITION + WEATHER], on=EDITION, validate="many_to_one")
    assert linked.resultid.is_unique
    counts = linked.groupby(EDITION).size().rename("matched_rows")
    audited = audited.merge(counts, on=EDITION, how="left", validate="one_to_one")
    audited["matched_rows"] = audited.matched_rows.fillna(0).astype(int)
    assert audited.loc[audited.selection.eq("included"), "matched_rows"].eq(
        audited.loc[audited.selection.eq("included"), "locked_rows"]).all()
    audited["role"] = role
    return linked.sort_values("resultid").reset_index(drop=True), audited


def prepare(paths, original):
    (period, fit, test), = cohorts(paths, original)
    assert period == "II"
    test = test.loc[test.tier.eq("new")]
    status = table(STATUS).query("evaluation == 'II' and (role == 'fit' or (role == 'test' and tier == 'new'))")
    design = table(DESIGN).query("evaluation == 'II' and location_eligible == 1 and "
                                 "(role == 'fit' or (role == 'test' and tier == 'new'))")
    joint = status.merge(design, on=EDITION + ["role"], suffixes=("", "_design"), validate="one_to_one")
    assert len(joint) == len(status) == len(design)
    assert joint.rows.eq(joint.rows_design).all() and joint.location_id.eq(joint.location_id_design).all()
    review = table(FIT_REVIEW).set_index(EDITION)
    followup = table(TEST_PROFILES).set_index(EDITION)
    date_sources = table(DATE_EVIDENCE).query("variable == 'race_date'").set_index(EDITION)
    results = []
    for role, observations, raw, overrides in (
        ("fit", fit, table(FIT_WEATHER), review),
        ("test", test, table(TEST_WEATHER), followup),
    ):
        actual = observations.groupby(EDITION + ["location_id"]).size().rename("locked_rows").reset_index()
        profiles = status.loc[status.role.eq(role)].merge(actual, on=EDITION + ["location_id"], validate="one_to_one")
        expected = (642, 696396) if role == "fit" else (85, 92966)
        assert (len(profiles), profiles.locked_rows.sum()) == expected
        assert profiles.rows.eq(profiles.locked_rows).all()
        profiles["baseline_race_date"] = profiles.race_date
        profiles["verified_location_id"] = profiles.location_id
        profiles = profiles.set_index(EDITION)
        for field in ("race_date", "timezone", "coordinate_type"):
            profiles[field] = overrides[field].reindex(profiles.index).combine_first(profiles[field])
        if role == "fit":
            for field in ("race_date_source", "verified_location_id"):
                profiles[field] = review[field].reindex(profiles.index).combine_first(profiles[field])
            assert set(raw.raceid.unique()) == set(actual.raceid)
        else:
            profiles["race_date_source"] = date_sources.source.reindex(profiles.index).combine_first(
                profiles["race_date_source"])
            changed = profiles.loc[profiles.baseline_race_date.ne(profiles.race_date)]
            assert not changed.empty
            for edition, row in changed.iterrows():
                assert date_sources.loc[edition, "value"] == row.race_date
                print(f"Test date correction {edition}: {row.baseline_race_date} -> {row.race_date}", flush=True)
        profile_columns = ["race_date", "baseline_race_date", "location_id", "verified_location_id",
                           "race_date_source", "eventlocation", "locked_rows", "timezone", "coordinate_type"]
        profiles = profiles[profile_columns].rename(columns={"timezone": "profile_timezone",
                                                              "coordinate_type": "profile_coordinate_type"}).reset_index()
        results.append(match_weather(raw, profiles, observations, role))
    (train, train_audit), (held, held_audit) = results
    assert set(train_audit.loc[train_audit.selection.eq("excluded_multiday"), "raceid"]) == {541, 645}
    assert not held_audit.selection.eq("excluded_multiday").any()
    assert (train.raceid.nunique(), len(train), held.raceid.nunique(), len(held)) == (640, 689346, 85, 92966)
    assert set(train.resultid).isdisjoint(held.resultid)
    audit = pd.concat([train_audit, held_audit], ignore_index=True)
    save(audit, "edition_audit.csv")
    save(audit.loc[audit.selection.eq("included")], "matched_editions.csv")
    scope = dict(evaluation="II", tier="new", fit_editions=train.raceid.nunique(), fit_rows=len(train),
                 test_editions=held.raceid.nunique(), test_rows=len(held),
                 fit_sha256=original.ids(train), test_sha256=original.ids(held))
    hashes = [FIT_WEATHER, TEST_WEATHER, FIT_REVIEW, TEST_PROFILES, DATE_EVIDENCE, STATUS, DESIGN,
              SOURCE / "comparison_protocol.json", SOURCE / "inputs" / "rq2_config_run.json"]
    lock = dict(scope=scope, tables={str(p): digest(p) for p in hashes}, original_inputs=CONFIG["inputs"],
                fit_weather=str(FIT_WEATHER), test_weather=str(TEST_WEATHER))
    print(json.dumps(scope, ensure_ascii=False), flush=True)
    return train, held, scope, lock


def train_models(train, held, scope, original, bootstrap):
    original.FEATURE["F3"] = original.FEATURE["F2"] + WEATHER
    y = held.finishtime.to_numpy()
    scores, seed_scores = [], []
    for checkpoint, config in CONFIG["catboost"].items():
        baseline = CONFIG["features"][checkpoint]["F2"]
        paired = []
        for model, features in (("F2", baseline), ("F2+ERA5", baseline + WEATHER)):
            errors = []
            for seed in CONFIG["seeds"]:
                print(f"{checkpoint} {model} seed={seed} start", flush=True)
                (prediction,), metadata = original.eval_train(
                    train, [held], features, "CatBoost", seed, config, CONFIG["threads"])
                assert np.isfinite(prediction).all() and metadata["rounds"] == config["rounds"]
                absolute = np.abs(prediction - y) / 60
                errors.append(absolute)
                seed_scores.append(dict(checkpoint=checkpoint, model=model, seed=seed, mae_minutes=absolute.mean(),
                                        rounds=metadata["rounds"], fit_sha256=scope["fit_sha256"],
                                        test_sha256=scope["test_sha256"]))
                save(pd.DataFrame(seed_scores), "mae_by_seed.csv")
                print(f"{checkpoint} {model} seed={seed} MAE={absolute.mean():.9f} minutes", flush=True)
            paired.append(np.mean(errors, axis=0))
        a, b = paired
        interval = bootstrap(held, b - a, n=CONFIG["bootstrap"]["replicates"])
        assert interval["id_sha256"] == scope["test_sha256"] and interval["races"] == scope["test_editions"]
        assert np.isclose(interval["delta_mae_minutes"], b.mean() - a.mean())
        assert np.isfinite([a.mean(), b.mean(), interval["lo95"], interval["hi95"]]).all()
        scores.append(dict(**scope, checkpoint=checkpoint, retrospective=True, mae_f2_minutes=a.mean(),
                           mae_augmented_minutes=b.mean(), delta_mae_minutes=interval["delta_mae_minutes"],
                           lo95=interval["lo95"], hi95=interval["hi95"]))
        cluster = held[EDITION].assign(f2_abs_minutes=a, era5_abs_minutes=b, paired_delta_minutes=b-a, rows=1)
        save(cluster.groupby(EDITION, as_index=False).sum(), f"paired_clusters_{checkpoint}.csv")
        save(pd.DataFrame(scores), "mae.csv")
        print(json.dumps(scores[-1]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    paths, original, bootstrap = load_original(None)
    assert CONFIG["seeds"] == [42, 2026, 31415]
    assert CONFIG["bootstrap"]["replicates"] == 10000 and CONFIG["bootstrap"]["seed"] == 42
    fit, test, scope, lock = prepare(paths, original)
    if args.check_only:
        (OUT / "locked_inputs.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        assert json.loads((OUT / "locked_inputs.json").read_text(encoding="utf-8")) == lock
        train_models(fit, test, scope, original, bootstrap)


if __name__ == "__main__":
    main()

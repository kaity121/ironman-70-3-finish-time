"""Run preregistered paired comparisons against the locked RQ2 cohorts."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "inputs/rq2_config_run.json").read_text(encoding="utf8"))
PLAN = json.loads((ROOT / "comparison_protocol.json").read_text(encoding="utf8"))
KEY = ["resultid", "raceid", "eventyear"]
EDITION = ["raceid", "eventyear"]
OUT = ROOT / "evaluation"
FULL_DAY_BRANCH = "combined_full_local_day"
FULL_DAY_SUMMARIES = "weather_full_day_summaries.csv"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_original(relocate_root):
    original_base = Path(CONFIG["inputs"]["manifest"]["path"]).parents[1]
    paths = {}
    for name, info in CONFIG["inputs"].items():
        path = Path(info["path"])
        if relocate_root:
            path = relocate_root / path.relative_to(original_base)
        if digest(path) != info["sha256"]:
            raise ValueError(f"Lock mismatch: {name}, {path}")
        paths[name] = path
    sys.path[:0] = [str(paths["trainer"].parent), str(paths["trainer"].parents[2] / "V16_V23/.deps")]
    import catboost
    import locked_eval as original
    from score_locked import bootstrap
    if catboost.__version__ != CONFIG["catboost_version"]:
        raise ValueError("Different CatBoost version from locked RQ2")
    return paths, original, bootstrap


def cohorts(paths, original):
    use = list(dict.fromkeys(KEY + CONFIG["features"]["C2"]["F2"] + ["finishtime"]))
    d = pd.read_csv(paths["sample"], usecols=use, keep_default_na=False).sort_values("resultid")
    roles = pd.read_csv(paths["roles"], usecols=KEY + ["role_I", "role_II"]).sort_values("resultid")
    manifest = pd.read_parquet(paths["manifest"], columns=KEY + ["split_I", "split_II"]).sort_values("resultid")
    assert d.resultid.is_unique and np.array_equal(d[KEY], roles[KEY]) and np.array_equal(d[KEY], manifest[KEY])
    mapping = pd.read_csv(paths["mapping"], usecols=EDITION + ["status", "location_id"], keep_default_na=False)
    tiers = pd.read_csv(paths["tiers"], usecols=["evaluation"] + EDITION + ["tier"])
    joined = d.merge(roles, on=KEY, validate="one_to_one").merge(mapping, on=EDITION, validate="many_to_one")
    assert len(joined) == len(d)
    verified = joined.loc[joined.status.eq("verified")]
    for period in PLAN["periods"]:
        assert np.array_equal(roles[f"role_{period}"].replace({"cal": "unused"}), manifest[f"split_{period}"])
        fit, test = [verified.loc[verified[f"role_{period}"].eq(role)] for role in ("fit", "test")]
        for role, subset in (("fit", fit), ("test", test)):
            expected = CONFIG["blocks"][period][role]
            assert len(subset) == expected["rows"] and original.ids(subset) == expected["id_sha256"]
        test = test.merge(tiers.loc[tiers.evaluation.eq(period)].drop(columns="evaluation"), on=EDITION, validate="many_to_one")
        assert len(test) == CONFIG["blocks"][period]["test"]["rows"]
        yield period, fit, test


def weather_features(path, profiles):
    summaries = pd.read_csv(path).rename(columns={"race_id": "raceid"})
    single = summaries.drop_duplicates(EDITION, keep=False)
    single = single.merge(profiles.loc[~profiles.race_date.fillna("").str.contains("/"), EDITION + ["race_date"]],
                          on=EDITION, validate="one_to_one")
    if not single.local_date.eq(single.race_date).all():
        raise ValueError(f"Weather date does not match the edition profile: {path}")
    single["wind_sin"] = np.sin(np.deg2rad(single.wind_deg))
    single["wind_cos"] = np.cos(np.deg2rad(single.wind_deg))
    return single.dropna(subset=PLAN["weather"]["features"])


def feature_sets(data_dir=ROOT, selected=()):
    course = PLAN["course"]["features"]
    weather = PLAN["weather"]["features"]
    profiles = pd.read_csv(data_dir / "race_profiles.csv").rename(columns={"race_id": "raceid"})
    allowed = profiles.dropna(subset=course)[EDITION + course].copy()
    if FULL_DAY_BRANCH in selected:
        full_day_plan = json.loads((data_dir / "full_day_protocol.json").read_text(encoding="utf8"))
        if (full_day_plan["branch"] != FULL_DAY_BRANCH or full_day_plan["course_features"] != course
                or full_day_plan["weather_features"] != weather or full_day_plan["gate"] != PLAN["threshold"]
                or [full_day_plan["evaluation"]] != PLAN["periods"] or full_day_plan["primary_tier"] != "new"):
            raise ValueError("The full-day experiment must use the locked RQ2 comparison rule and features")
        full = weather_features(data_dir / FULL_DAY_SUMMARIES, profiles)
        if not full.resolution.eq("full_local_day").all():
            raise ValueError("Expected complete local-day ERA5 aggregates for all matched editions")
        use = full[EDITION + ["coordinate_type"] + weather]
        yield FULL_DAY_BRANCH, weather + course, use.merge(allowed, on=EDITION, validate="one_to_one")
    if selected and set(selected) == {FULL_DAY_BRANCH}:
        return
    yield "course", course, allowed
    single = weather_features(data_dir / "weather_summaries.csv", profiles)
    for resolution in PLAN["weather"]["resolutions"]:
        use = single.loc[single.resolution.eq(resolution), EDITION + ["coordinate_type"] + weather]
        yield "weather_" + resolution, weather, use
        yield "combined_" + resolution, weather + course, use.merge(allowed, on=EDITION, validate="one_to_one")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run(relocate_root, data_dir=ROOT, output=OUT, selected=()):
    paths, original, bootstrap = load_original(relocate_root)
    branches = [branch for branch in feature_sets(data_dir, selected) if not selected or branch[0] in selected]
    original.FEATURE["F3"] = original.FEATURE["F2"] + list(dict.fromkeys(f for _, names, _ in branches for f in names))
    original.CAT.add("swim_water_type")
    output.mkdir(parents=True, exist_ok=True)
    metrics, scopes, edition_log = [], [], []
    protocol_hash = digest(ROOT / "comparison_protocol.json")
    feature_hash = {n: digest(data_dir / n) for n in ("race_profiles.csv", "weather_summaries.csv")}
    jobs = []
    for period, all_fit, all_test in cohorts(paths, original):
        for branch, features, data in branches:
            fit = all_fit.merge(data, on=EDITION, validate="many_to_one")
            test = all_test.merge(data, on=EDITION, validate="many_to_one")
            scope = dict(evaluation=period, branch=branch, fit_rows=len(fit),
                         fit_editions=fit.raceid.nunique(), fit_locations=fit.location_id.nunique(),
                         fit_sha256=original.ids(fit), test_sha256=original.ids(test))
            groups = []
            for tier in ("seen_fit", "calibration_only", "new"):
                coords = ("all", "start_area", "city_proxy") if "coordinate_type" in data else ("all",)
                for coordinate in coords:
                    mask = test.tier.eq(tier)
                    if coordinate != "all":
                        mask &= test.coordinate_type.eq(coordinate)
                    held = test.loc[mask]
                    enough = (len(fit) > 0 and held.raceid.nunique() >= PLAN["threshold"]["test_editions"]
                              and len(held) >= PLAN["threshold"]["test_rows"])
                    row = dict(**scope, tier=tier, coordinate_type=coordinate,
                               test_rows=len(held), test_editions=held.raceid.nunique(),
                               test_locations=held.location_id.nunique(), group_test_sha256=original.ids(held),
                               status="eligible" if enough else "count_only")
                    groups.append((row, mask.to_numpy(), enough))
                    scopes.append(row)
            for role, subset in (("fit", fit), ("test", test)):
                group_cols = EDITION + ["location_id"] + (["tier"] if role == "test" else [])
                for key, count in subset.groupby(group_cols, sort=True).size().items():
                    edition_log.append(dict(evaluation=period, branch=branch, role=role,
                                            **dict(zip(group_cols, key)), rows=count))
            jobs.append((period, branch, features, fit, test, groups))
    write_csv(output / "eligibility.csv", scopes)
    write_csv(output / "matched_editions.csv", edition_log)
    locks = dict(protocol_sha256=protocol_hash,
                 rq2_config_sha256=digest(ROOT / "inputs/rq2_config_run.json"), tables=feature_hash)
    if FULL_DAY_BRANCH in (branch[0] for branch in branches):
        feature_hash[FULL_DAY_SUMMARIES] = digest(data_dir / FULL_DAY_SUMMARIES)
        locks["full_day_protocol_sha256"] = digest(data_dir / "full_day_protocol.json")
    (output / "locked_inputs.json").write_text(json.dumps(locks, indent=2), encoding="utf8")

    for period, branch, features, fit, test, groups in jobs:
        should_fit = any(enough for _, _, enough in groups)
        if branch == FULL_DAY_BRANCH:
            should_fit = any(enough and row["tier"] == "new" and row["coordinate_type"] == "all"
                             for row, _, enough in groups)
        for checkpoint, config in CONFIG["catboost"].items():
            errors = []
            if should_fit:
                baseline = CONFIG["features"][checkpoint]["F2"]
                for columns in (baseline, baseline + features):
                    seed_errors = []
                    for seed in CONFIG["seeds"]:
                        print(f"{period} {branch} {checkpoint} seed={seed} features={len(columns)}", flush=True)
                        (pred,), _ = original.eval_train(fit, [test], columns, "CatBoost", seed, config, CONFIG["threads"])
                        assert np.isfinite(pred).all()
                        seed_errors.append(np.abs(pred - test.finishtime.to_numpy()) / 60)
                    errors.append(np.mean(seed_errors, axis=0))
            for row, mask, enough in groups:
                metric = dict(**row, checkpoint=checkpoint,
                              retrospective=("course" != branch),
                              mae_f2_minutes=None, mae_augmented_minutes=None,
                              delta_mae_minutes=None, lo95=None, hi95=None)
                if should_fit and mask.any():
                    a, b = (err[mask] for err in errors)
                    metric.update(mae_f2_minutes=a.mean(), mae_augmented_minutes=b.mean(),
                                  delta_mae_minutes=(b - a).mean(),
                                  status="scored" if enough else "descriptive_only")
                    if enough:
                        ci = bootstrap(test.loc[mask], b - a)
                        metric.update(lo95=ci["lo95"], hi95=ci["hi95"])
                        assert np.isclose(metric["delta_mae_minutes"], b.mean() - a.mean())
                metrics.append(metric)
            write_csv(output / "mae.csv", metrics)
            print(f"{period} {branch} {checkpoint}: fit={len(fit)} test={len(test)} trained={should_fit}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-root", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--branches", nargs="+", choices=["course", FULL_DAY_BRANCH] + [
        prefix + resolution for prefix in ("weather_", "combined_")
        for resolution in PLAN["weather"]["resolutions"]
    ])
    args = parser.parse_args()
    run(args.original_root, args.data_dir, args.output, args.branches)

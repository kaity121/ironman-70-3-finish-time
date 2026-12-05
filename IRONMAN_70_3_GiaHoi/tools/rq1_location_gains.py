"""Reproduce the RQ1 checkpoint supplement from PR #12's location handoff."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["resultid", "raceid", "eventyear", "finishtime"]
SEEDS = (42, 2026, 31415)


def checkpoint_errors(folder, truth, phase, family, checkpoint, reference):
    actual = truth.finishtime.to_numpy()
    predictions = []
    for seed in SEEDS:
        path = folder / "predictions" / f"{phase}_{checkpoint}_{family}_{seed}.parquet"
        pred = pd.read_parquet(path, filters=[("role", "==", "test")]).sort_values("resultid")
        if not np.array_equal(pred[KEYS].values, truth[KEYS].values):
            raise ValueError(f"Test entries or observed finish times differ in {path}")
        if not (pred.seed.eq(seed).all() and pred.model.eq(family).all()):
            raise ValueError(f"Unexpected seed or model in {path}")
        predictions.append(pred.pred_finish_seconds.to_numpy(dtype=np.float64))
    predictions = np.stack(predictions)
    reference_errors = np.abs(predictions - actual).mean(axis=0) / 60
    error = np.abs(predictions.mean(axis=0) - actual) / 60
    if not np.isfinite(error).all():
        raise ValueError(f"Nonfinite error in {phase}/{family}/{checkpoint}")
    scored = reference.query("period == @phase and checkpoint == @checkpoint and scored_rows > 0")
    if scored.empty:
        raise ValueError("Missing reference MAEs")
    for row in scored.itertuples():
        mask = truth.tier.eq(row.tier)
        if mask.sum() != row.scored_rows:
            raise ValueError(f"Reference tier size mismatch: {row.tier}")
        np.testing.assert_allclose(reference_errors[mask].mean(), getattr(row, "mae_" + family.lower()),
                                   atol=1e-9, rtol=0)
    return error, reference_errors.mean()


def gains(truth, errors):
    swim = errors[0] - errors[1]
    bike = errors[1] - errors[2]
    values = pd.DataFrame({"swim": swim, "bike": bike, "bike_minus_swim": bike - swim})
    grouped = values.assign(n=1, year=truth.eventyear, race=truth.raceid).groupby(["year", "race"]).sum()
    rng = np.random.default_rng(42)
    totals = np.zeros((10000, 4))
    for _, races in grouped.groupby(level=0):
        n = len(races)
        totals += rng.multinomial(n, np.full(n, 1/n), size=len(totals)) @ races.to_numpy()
    intervals = np.quantile(totals[:, :3] / totals[:, 3:], [0.025, 0.975], axis=0)
    result = {}
    for i, name in enumerate(values):
        result.update({name: values[name].mean(), name + "_lo95": intervals[0, i],
                       name + "_hi95": intervals[1, i]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handoff", type=Path, help="PR #12 directory 01_CatBoost_diem_ma_dia_diem")
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    folder = args.handoff
    master = pd.read_csv(folder / "inputs/sample_master.csv.gz", usecols=KEYS + ["split_I", "split_II"])
    tiers = pd.read_csv(folder / "inputs/location_tiers.csv")
    reference = pd.read_csv(folder / "mae.csv")
    rows = []
    for phase, expected in [("I", 125912), ("II", 323319)]:
        verified = tiers.query("evaluation == @phase and tier != 'unverified'")
        test = master[master["split_" + phase].eq("test")]
        truth = test.merge(verified[["raceid", "eventyear", "tier"]], on=["raceid", "eventyear"],
                           validate="m:1").sort_values("resultid").reset_index(drop=True)
        if len(truth) != expected or not truth.resultid.is_unique:
            raise ValueError(f"Unexpected cohort in Phase {phase}")
        for family in ("F2", "F3"):
            checks = [checkpoint_errors(folder, truth, phase, family, cp, reference)
                      for cp in ("C0", "C1", "C2")]
            errors, reference_maes = zip(*checks)
            rows.append({"phase": phase, "family": family, "entries": len(truth),
                         **{f"C{i}": error.mean() for i, error in enumerate(errors)},
                         **gains(truth, errors),
                         **{f"pr12_mean_seed_mae_C{i}": value for i, value in enumerate(reference_maes)}})
    pd.DataFrame(rows).to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()

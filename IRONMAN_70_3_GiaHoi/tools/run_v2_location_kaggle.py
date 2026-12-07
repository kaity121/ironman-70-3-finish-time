"""Unified Kaggle runner for V2 RQ1 models standardized on verified location_id.

Supports running subsets of models/seeds/periods/checkpoints cleanly across parallel
Kaggle notebooks, with strict SHA-256 input verification, atomic Parquet persistence,
RAM cleanup, and exact fidelity to design_lock_reference.json (IRONMAN-70.3-V2-V24-1).

Supported models (--models):
  - B0          : Fit median FinishTime (seed=0, verified cohort)
  - B2          : Observed split sum + gender x agegroup fit median remaining (min 30)
  - Nikolaidis  : Univariate OLS refit on SwimTime (C1) or BikeTime (C2)
  - LR          : LinearRegression() on F3id + splits (OneHot + StandardScaler; sklearn 1.6.1 default lsqr tol vs locked tol=1e-9)
  - Hier        : Exact REML linear mixed-effects (F2 fixed + location_id random intercept)
  - RF_fixed    : RandomForestRegressor(200, max_depth=12, min_samples_leaf=50, max_features=1.0) on F3id
  - RF_tuned    : RandomForestRegressor(300, locked D1/D2 params per checkpoint) on F3id
  - CB_point    : CatBoostRegressor RMSE (locked depth=4, lr, rounds) on F3id
  - q50         : CatBoostRegressor Quantile:alpha=0.50 (locked depth=4, lr, l2, rounds) on F3id
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import sklearn
from scipy import sparse
from scipy.linalg import qr
from scipy.optimize import minimize_scalar
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CP = {"C0": [], "C1": ["swimtime"], "C2": ["swimtime", "biketime"]}
BASE_F2 = ["gender", "ageband", "eventyear", "countryiso"]
BASE_F3ID = BASE_F2 + ["location_id"]
CAT = {"gender", "countryiso", "location_id", "eventlocation"}

EXPECT = {"I": (494618, 201778, 125912), "II": (696396, 125912, 323319)}
EXPECTED_RAW_SHA256 = {
    "sample_master.csv": "683ff7a6b3b2c7a32b02f4c4ff07c84fe34f99b7fd155687fc40c1e4d9f0235d",
    "split_roles.csv": "8273adca8d2b3e1cb927b5e9258ab119eb0100073c7f5c6057da727141a64702",
    "race_location_map_verified.csv": "a85c678efddb84ceedd42e93db85625cdd0d4376e3b9f46ead9967646e280d8a",
}

RF_FIXED_PARAMS = {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 50, "max_features": 1.0}
RF_TUNED_PARAMS = {
    "C0": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 20, "max_features": 0.7},
    "C1": {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 50, "max_features": 1.0},
    "C2": {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 20, "max_features": 0.7},
}
CB_POINT_PARAMS = {
    "C0": {"params": {"depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 10}, "rounds": 457},
    "C1": {"params": {"depth": 4, "learning_rate": 0.08, "l2_leaf_reg": 10}, "rounds": 235},
    "C2": {"params": {"depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 10}, "rounds": 764},
}
Q50_PARAMS = {
    "C0": {"params": {"depth": 4, "learning_rate": 0.08, "l2_leaf_reg": 10}, "rounds": 257},
    "C1": {"params": {"depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 10}, "rounds": 659},
    "C2": {"params": {"depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 3}, "rounds": 873},
}

ALL_MODELS = ["B0", "B2", "Nikolaidis", "LR", "Hier", "RF_fixed", "RF_tuned", "CB_point", "q50"]
DETERMINISTIC_SEED = {"B0": 0, "B2": 0, "Nikolaidis": 0, "LR": 42, "Hier": 42}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_raw_csv(path: Path) -> str:
    h = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_input(input_dir: Path, raw_name: str) -> Path:
    for cand in (input_dir / f"{raw_name}.gz", input_dir / raw_name):
        if cand.exists():
            return cand
    for cand in input_dir.rglob(f"{raw_name}*"):
        if cand.is_file() and cand.name in (raw_name, f"{raw_name}.gz"):
            return cand
    raise FileNotFoundError(f"Missing {raw_name}(.gz) under {input_dir}")


def sha256_ids(series: pd.Series) -> str:
    return hashlib.sha256(np.sort(series.to_numpy(dtype="<i8")).tobytes()).hexdigest()


def encoder(features: list[str]) -> ColumnTransformer:
    cat = [f for f in features if f in CAT]
    num = [f for f in features if f not in CAT]
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat), ("num", StandardScaler(), num)],
        sparse_threshold=1,
    )


def fit_predict_b0(fit: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return np.full(len(test), float(fit["finishtime"].median()), dtype=np.float64)


def fit_predict_b2(fit: pd.DataFrame, test: pd.DataFrame, cp: str) -> np.ndarray:
    split_cols = CP[cp]
    known_fit = fit[split_cols].sum(axis=1).to_numpy() if split_cols else np.zeros(len(fit))
    known_test = test[split_cols].sum(axis=1).to_numpy() if split_cols else np.zeros(len(test))
    fit_rem = fit.assign(rem=fit["finishtime"].to_numpy() - known_fit)
    base = np.full(len(test), float(fit_rem["rem"].median()), dtype=np.float64)
    for group in (["gender"], ["gender", "agegroup"]):
        agg = fit_rem.groupby(group)["rem"].agg(["median", "size"]).query("size >= 30").reset_index()
        v = test[group].merge(agg, on=group, how="left", validate="many_to_one")["median"].to_numpy()
        base = np.where(np.isfinite(v), v, base)
    return known_test + base


def fit_predict_nikolaidis(fit: pd.DataFrame, test: pd.DataFrame, cp: str) -> np.ndarray:
    if cp == "C0":
        raise ValueError("Nikolaidis baseline is undefined at C0 (requires SwimTime or BikeTime)")
    col = "swimtime" if cp == "C1" else "biketime"
    est = LinearRegression()
    est.fit(fit[[col]].to_numpy(dtype=np.float64), fit["finishtime"].to_numpy(dtype=np.float64))
    return est.predict(test[[col]].to_numpy(dtype=np.float64))


def fit_predict_hier(fit: pd.DataFrame, test: pd.DataFrame, cp: str) -> tuple[np.ndarray, dict]:
    fixed_features = BASE_F2 + CP[cp]
    enc = encoder(fixed_features)
    f = enc.fit_transform(fit[fixed_features]).tocsr()
    nobs = f.shape[0]
    X = sparse.hstack([np.ones((nobs, 1)), f], format="csr")
    gram = (X.T @ X).toarray()
    _, R, piv = qr(gram, mode="economic", pivoting=True)
    rank = int(np.count_nonzero(np.abs(np.diag(R)) > abs(R[0, 0]) * 1e-11))
    assert rank > 0, "REML design matrix rank zero"
    X = X[:, piv[:rank]]

    codes, names = pd.factorize(fit["location_id"], sort=True)
    assert (codes >= 0).all() and not (names == "").any(), "Unexpected empty location_id in verified fit"
    g = sparse.csr_matrix((np.ones(nobs), (codes, np.arange(nobs))), shape=(len(names), nobs))
    n = np.bincount(codes)
    y = fit["finishtime"].to_numpy(dtype=np.float64)
    sx = (g @ X).toarray()
    sy = g @ y
    xx = (X.T @ X).toarray()
    yy = float(y @ y)
    xy = X.T @ y
    df = nobs - rank

    def profile(ratio: float, return_fit: bool = False):
        w = ratio / (1.0 + ratio * n)
        info = xx - sx.T @ (w[:, None] * sx)
        rhs = xy - sx.T @ (w * sy)
        beta = np.linalg.solve(info, rhs)
        var = (yy - float(w @ (sy**2)) - float(rhs @ beta)) / df
        value = df * np.log(var) + np.log1p(ratio * n).sum() + np.linalg.slogdet(info)[1]
        return (beta, var, w) if return_fit else float(value)

    res = minimize_scalar(lambda x: profile(float(np.exp(x))), bounds=(-24, 10), method="bounded", options={"xatol": 1e-8})
    assert res.success, f"REML failed to converge: {res}"
    ratio = float(np.exp(res.x)) if res.fun < profile(0.0) else 0.0
    beta, var, w = profile(ratio, True)
    effects = pd.Series(w * (sy - sx @ beta), index=names)

    M = sparse.hstack([np.ones((len(test), 1)), enc.transform(test[fixed_features])], format="csr")[:, piv[:rank]]
    pred = (M @ beta) + test["location_id"].map(effects).fillna(0.0).to_numpy()
    extra = {
        "converged": True,
        "group_feature": "location_id",
        "group_variance_seconds2": float(var * ratio),
        "residual_variance_seconds2": float(var),
        "rank": rank,
        "fit_locations": len(names),
    }
    return pred, extra


def validate_existing(path: Path, test: pd.DataFrame, model_label: str, seed: int, period: str, cp: str) -> bool:
    if not path.exists():
        return False
    df = pd.read_parquet(path)
    ok = (
        len(df) == len(test)
        and np.array_equal(df["resultid"].to_numpy(), test["resultid"].to_numpy())
        and np.array_equal(df["raceid"].to_numpy(), test["raceid"].to_numpy())
        and np.array_equal(df["eventyear"].to_numpy(), test["eventyear"].to_numpy())
        and np.array_equal(df["finishtime"].to_numpy(), test["finishtime"].to_numpy())
        and np.isfinite(df["pred_finish_seconds"].to_numpy()).all()
        and df["seed"].eq(seed).all()
        and df["model"].eq(model_label).all()
        and df["period"].eq(period).all()
        and df["checkpoint"].eq(cp).all()
    )
    if not ok:
        raise RuntimeError(f"Existing prediction file failed integrity validation: {path}")
    return True


def run_single(
    model: str,
    period: str,
    cp: str,
    seed: int,
    fit: pd.DataFrame,
    test: pd.DataFrame,
    n_jobs: int,
) -> tuple[np.ndarray, dict]:
    y_fit = fit["finishtime"].to_numpy(dtype=np.float64)
    if model == "B0":
        return fit_predict_b0(fit, test), {}
    if model == "B2":
        return fit_predict_b2(fit, test, cp), {}
    if model == "Nikolaidis":
        return fit_predict_nikolaidis(fit, test, cp), {}
    if model == "Hier":
        return fit_predict_hier(fit, test, cp)

    features = BASE_F3ID + CP[cp]
    if model in ("CB_point", "q50"):
        from catboost import CatBoostRegressor

        cfg = CB_POINT_PARAMS[cp] if model == "CB_point" else Q50_PARAMS[cp]
        loss = "RMSE" if model == "CB_point" else "Quantile:alpha=0.5"
        threads = n_jobs if n_jobs > 0 else (os.cpu_count() or 4)
        est = CatBoostRegressor(
            **cfg["params"],
            iterations=cfg["rounds"],
            thread_count=threads,
            random_seed=seed,
            loss_function=loss,
            allow_writing_files=False,
            verbose=False,
        )
        cat_cols = [f for f in features if f in CAT]
        est.fit(fit[features], y_fit, cat_features=cat_cols)
        assert int(est.tree_count_) == int(cfg["rounds"]), (est.tree_count_, cfg["rounds"])
        assert list(est.feature_names_) == features
        pred = est.predict(test[features])
        return np.asarray(pred, dtype=np.float64), {"rounds": int(est.tree_count_), "features": len(features)}

    enc = encoder(features)
    xf = enc.fit_transform(fit[features]).tocsc()
    xt = enc.transform(test[features]).tocsr()
    if model == "LR":
        est = LinearRegression()
    elif model == "RF_fixed":
        est = RandomForestRegressor(**RF_FIXED_PARAMS, random_state=seed, n_jobs=n_jobs)
    elif model == "RF_tuned":
        est = RandomForestRegressor(**RF_TUNED_PARAMS[cp], random_state=seed, n_jobs=n_jobs)
    else:
        raise ValueError(f"Unsupported model: {model}")

    est.fit(xf, y_fit)
    pred = est.predict(xt)
    n_feats = int(xf.shape[1])
    del est, xf, xt, enc
    gc.collect()
    return np.asarray(pred, dtype=np.float64), {"features": n_feats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--models", required=True, help="Comma-separated models from ALL_MODELS")
    parser.add_argument("--seeds", default="42,2026,31415", help="Comma-separated seeds for stochastic models")
    parser.add_argument("--periods", default="I,II")
    parser.add_argument("--checkpoints", default="C0,C1,C2")
    parser.add_argument("--n-jobs", type=int, default=int(os.environ.get("N_JOBS", "-1")))
    parser.add_argument("--zip-out", action="store_true", help="Create out_dir/results_bundle.zip on completion")
    parser.add_argument("--dry-check", action="store_true")
    args = parser.parse_args()

    models = [x.strip() for x in args.models.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    periods = [x.strip() for x in args.periods.split(",") if x.strip()]
    checkpoints = [x.strip() for x in args.checkpoints.split(",") if x.strip()]

    for m_name in models:
        assert m_name in ALL_MODELS, f"Unknown model {m_name}"
    for s in seeds:
        assert s in (42, 2026, 31415), f"Unexpected seed {s}"
    for p in periods:
        assert p in EXPECT, f"Unknown period {p}"
    for c in checkpoints:
        assert c in CP, f"Unknown checkpoint {c}"

    input_sha = {}
    resolved = {}
    for raw_name, exp_sha in EXPECTED_RAW_SHA256.items():
        fpath = resolve_input(args.input_dir, raw_name)
        actual_sha = sha256_raw_csv(fpath)
        assert actual_sha == exp_sha, f"Raw CSV SHA-256 mismatch for {fpath.name}: {actual_sha} != {exp_sha}"
        input_sha[fpath.name] = {"raw_csv_sha256": actual_sha, "file_sha256": sha256_file(fpath)}
        resolved[raw_name] = fpath

    key = ["resultid", "raceid", "eventyear"]
    m = pd.read_csv(
        resolved["sample_master.csv"],
        keep_default_na=False,
        usecols=key + ["gender", "agegroup", "ageband", "countryiso", "eventlocation", "swimtime", "biketime", "finishtime"],
    )
    roles = pd.read_csv(resolved["split_roles.csv"], keep_default_na=False, usecols=key + ["role_I", "role_II"])
    mp = pd.read_csv(
        resolved["race_location_map_verified.csv"],
        keep_default_na=False,
        usecols=["raceid", "location_id", "status"],
    )
    assert len(m) == len(roles) == 1152658 and m.resultid.is_unique
    m = m.merge(roles, on=key, validate="one_to_one").merge(mp, on="raceid", validate="many_to_one")
    m = m.sort_values("resultid").reset_index(drop=True)
    assert m[["finishtime", "swimtime", "biketime"]].gt(0).all().all()
    verified = m.status.eq("verified")
    assert set(m.loc[~verified, "raceid"]) == {91, 980}

    blocks = {}
    block_hashes = {}
    for p in ("I", "II"):
        r = m["role_" + p]
        fit, cal, test = (m[r.eq(x) & verified].reset_index(drop=True) for x in ("fit", "cal", "test"))
        assert (len(fit), len(cal), len(test)) == EXPECT[p], (p, len(fit), len(cal), len(test))
        blocks[p] = (fit, test)
        block_hashes[p] = {"fit_id_sha256": sha256_ids(fit.resultid), "test_id_sha256": sha256_ids(test.resultid)}

    env_info = {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "platform": platform.platform(),
    }
    try:
        import catboost
        env_info["catboost"] = catboost.__version__
    except ImportError:
        env_info["catboost"] = None

    print("ENV:", env_info, flush=True)
    print("INPUT SHA256 VERIFIED:", input_sha, flush=True)
    if args.dry_check:
        print("DRY CHECK PASSED", block_hashes, flush=True)
        return

    pred_dir = args.out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    summary_rows = []

    for p in periods:
        fit, test = blocks[p]
        actual = test["finishtime"].to_numpy(dtype=np.float64)
        for c in checkpoints:
            for m_name in models:
                if m_name == "Nikolaidis" and c == "C0":
                    continue
                model_seeds = [DETERMINISTIC_SEED[m_name]] if m_name in DETERMINISTIC_SEED else seeds
                fam_tag = "verified" if m_name in ("B0", "B2", "Nikolaidis") else "F3id"
                model_label = m_name if fam_tag == "verified" else f"{m_name}_F3id"
                for seed in model_seeds:
                    path = pred_dir / f"{p}_{c}_{model_label}_{seed}.parquet"
                    if validate_existing(path, test, model_label, seed, p, c):
                        df_ok = pd.read_parquet(path)
                        pred = df_ok["pred_finish_seconds"].to_numpy(dtype=np.float64)
                        err_min = (pred - actual) / 60.0
                        mae = float(np.abs(err_min).mean())
                        outputs[path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size, "mae_min": mae, "reused": True}
                        summary_rows.append(
                            {
                                "period": p, "checkpoint": c, "model": m_name, "family": fam_tag, "seed": seed,
                                "rows": len(test), "races": int(test["raceid"].nunique()),
                                "mae_minutes": mae,
                                "rmse_minutes": float(np.sqrt(np.mean(err_min**2))),
                                "bias_minutes": float(err_min.mean()),
                                "p90_minutes": float(np.quantile(np.abs(err_min), 0.90)),
                                "seconds": 0.0,
                            }
                        )
                        print(f"VERIFIED_EXISTING {p} {c} {model_label} seed={seed} MAE={mae:.4f} min", flush=True)
                        continue

                    t0 = time.perf_counter()
                    pred, extra = run_single(m_name, p, c, seed, fit, test, args.n_jobs)
                    elapsed = time.perf_counter() - t0
                    assert len(pred) == len(test) and np.isfinite(pred).all()
                    df = test[key + ["finishtime"]].assign(
                        pred_finish_seconds=pred,
                        model=model_label,
                        seed=seed,
                        period=p,
                        checkpoint=c,
                    )
                    tmp = path.with_suffix(".tmp")
                    df.to_parquet(tmp, index=False)
                    tmp.replace(path)

                    err_min = (pred - actual) / 60.0
                    mae = float(np.abs(err_min).mean())
                    outputs[path.name] = {
                        "sha256": sha256_file(path),
                        "bytes": path.stat().st_size,
                        "mae_min": mae,
                        "seconds": round(elapsed, 2),
                        "reused": False,
                        **extra,
                    }
                    summary_rows.append(
                        {
                            "period": p, "checkpoint": c, "model": m_name, "family": fam_tag, "seed": seed,
                            "rows": len(test), "races": int(test["raceid"].nunique()),
                            "mae_minutes": mae,
                            "rmse_minutes": float(np.sqrt(np.mean(err_min**2))),
                            "bias_minutes": float(err_min.mean()),
                            "p90_minutes": float(np.quantile(np.abs(err_min), 0.90)),
                            "seconds": round(elapsed, 2),
                        }
                    )
                    print(f"DONE {p} {c} {model_label} seed={seed} MAE={mae:.4f} min ({elapsed:.1f}s)", flush=True)

    summary_df = pd.DataFrame(summary_rows)
    tag = f"{'_'.join(models)}_{'_'.join(periods)}_{'_'.join(checkpoints)}_{'_'.join(map(str, seeds))}"
    if len(tag) > 80:
        tag = hashlib.sha256(tag.encode()).hexdigest()[:12]
    summary_path = args.out_dir / f"summary_v2_loc_{tag}.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    cfg_path = args.out_dir / f"config_v2_loc_{tag}.json"
    cfg_path.write_text(
        json.dumps(
            {
                "protocol": "IRONMAN-70.3-V2-V24-1 (verified location_id standardization)",
                "models": models,
                "seeds": seeds,
                "periods": periods,
                "checkpoints": checkpoints,
                "expect": EXPECT,
                "block_hashes": block_hashes,
                "input_sha256": input_sha,
                "environment": env_info,
                "outputs": outputs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"SUMMARY {summary_path}", flush=True)
    print(f"COMPLETE {cfg_path}", flush=True)

    if args.zip_out:
        zip_path = args.out_dir / "results_bundle.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(args.out_dir.rglob("*")):
                if item.is_file() and item != zip_path:
                    zf.write(item, item.relative_to(args.out_dir))
        print(f"ZIPPED {zip_path} ({zip_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()

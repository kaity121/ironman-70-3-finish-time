from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument("--allow-partial",action="store_true")
args=p.parse_args()
base=Path(__file__).resolve().parents[1]
out=base/"out"
old=base.parents[1]/"pipeline/V06_V15/out"
spec={
    "V16":("dev_baselines_rules","dev_pred_rules",14,0),
    "V17":("dev_lr_rf_fixed","dev_pred_lr_rf",12,12),
    "V18":("dev_rf_tuned","dev_pred_rf_tuned",6,72),
    "V19":("dev_catboost","dev_pred_catboost",6,72),
    "V20":("dev_hierarchical","dev_pred_hier",6,6),
    "V21":("dev_geo_ladder","dev_pred_geo",36,36),
    "V22":("dev_quantile","dev_pred_quantile",30,360),
}
checks=[]; metrics=[]; trials=[]
for step,(table,pred,n_groups,n_trials) in spec.items():
    folder=base/"logs"/step
    fit_logs=sorted(q for q in folder.glob("*.json") if not q.name.endswith(".error.json"))
    for q in fit_logs:
        trials.append({"step":step,**json.loads(q.read_text())})
    valid_groups=0
    n_rows=0
    ppath=out/(pred+".parquet")
    spath=out/(table+".csv")
    if ppath.exists() and spath.exists():
        pred=pd.read_parquet(ppath)
        key=["fold","checkpoint","model"]
        assert not pred.duplicated(key+["resultid"]).any()
        assert np.isfinite(pred.pred_finish_seconds).all()
        pred["err_min"]=(pred.pred_finish_seconds-pred.actual_finish_seconds).abs()/60
        s=pred.groupby(key).agg(n_val=("resultid","size"),races=("raceid","nunique"),mae_minutes=("err_min","mean")).reset_index()
        published=pd.read_csv(spath)
        joined=s.merge(published,on=key,validate="one_to_one",suffixes=("_check","_out"))
        assert len(joined)==len(published)==len(s)
        for field in ["n_val","races","mae_minutes"]:
            np.testing.assert_allclose(joined[field+"_check"],joined[field+"_out"],rtol=0,atol=1e-9)
        for f,n,r in [("D1",138606,113),("D2",184548,173)]:
            assert s.loc[s.fold.eq(f),"n_val"].eq(n).all()
            assert s.loc[s.fold.eq(f),"races"].eq(r).all()
        if step=="V16":
            data=pd.read_csv(old/"sample_master.csv",usecols=["resultid","gender","ageband","eventyear","swimtime","biketime","finishtime"])
            dt=data.set_index("resultid")
            for f,end in [("D1",2012),("D2",2014)]:
                train=data.loc[data.eventyear.between(2004,end)].copy()
                for c,cols in {"C0":[],"C1":["swimtime"],"C2":["swimtime","biketime"]}.items():
                    rows=pred.loc[pred.fold.eq(f)&pred.checkpoint.eq(c)&pred.model.eq("B2")]
                    val=dt.loc[rows.resultid]
                    train["rem"]=train.finishtime-train[cols].sum(axis=1)
                    all_med=train.rem.median()
                    sex=train.groupby("gender").rem.agg(["median","size"])
                    pair=train.groupby(["gender","ageband"]).rem.agg(["median","size"])
                    expect=val.gender.map(sex["median"].where(sex["size"]>=30)).fillna(all_med).to_numpy()
                    by_pair=pair["median"].where(pair["size"]>=30).reindex(pd.MultiIndex.from_frame(val[["gender","ageband"]])).to_numpy()
                    expect=np.where(np.isfinite(by_pair),by_pair,expect)
                    np.testing.assert_allclose(rows.pred_finish_seconds.to_numpy()-val[cols].sum(axis=1),expect,rtol=0,atol=1e-9)
        valid_groups=len(s)
        n_rows=len(pred)
        metrics.append(s.assign(step=step))
    checks.append(dict(step=step,completed_fits=len(fit_logs),expected_fits=n_trials,verified_groups=valid_groups,
                       expected_groups=n_groups,prediction_rows=n_rows,
                       status="complete" if valid_groups==n_groups and len(fit_logs)==n_trials else "pending"))
v23path=out/"interval_diagnostics_development.csv"
d=pd.read_csv(v23path) if v23path.exists() else pd.DataFrame()
checks.append(dict(step="V23",verified_groups=len(d),expected_groups=24,status="complete" if len(d)==24 else "pending"))
status=pd.DataFrame(checks)
status.to_csv(out/"delivery_status.csv",index=False,encoding="utf-8-sig")
if metrics:pd.concat(metrics).to_csv(out/"development_verified_mae.csv",index=False,encoding="utf-8-sig")
if trials:pd.DataFrame(trials).to_csv(out/"development_trial_progress.csv",index=False,encoding="utf-8-sig")
print(status.to_string(index=False))
if not args.allow_partial: assert status.status.eq("complete").all()


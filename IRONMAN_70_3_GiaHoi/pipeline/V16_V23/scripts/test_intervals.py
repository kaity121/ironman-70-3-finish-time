"""V23 code checks. The held-out Development partition is a synthetic calibration exercise."""
from pathlib import Path
import math
import argparse
import numpy as np
import pandas as pd

home=Path(__file__).resolve().parents[1]
out=home/"out"
root=home.parents[1]
prior=root/"pipeline/V06_V15/out"
p=argparse.ArgumentParser()
p.add_argument("--allow-partial",action="store_true")
args=p.parse_args()
records=[]
def check(case,level,expected,observed):
    ok=bool(np.allclose(expected,observed))
    records.append(dict(case=case,level=level,expected=str(expected),observed=str(observed),passed=ok))
    assert ok,(case,expected,observed)

def critical(scores,coverage):
    values=np.asarray(scores,dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Finite, nonempty calibration scores required")
    k=math.ceil((len(values)+1)*coverage)
    if k>len(values):
        return np.inf
    return np.partition(values,k-1)[k-1]

def residual(cal_actual,cal_predict,test_predict,coverage):
    radius=critical(np.abs(cal_actual-cal_predict),coverage)
    return test_predict-radius,test_predict+radius,radius

def cqr(lo,hi,y,ltest,htest,coverage):
    radius=max(0.,critical(np.maximum(lo-y,y-hi),coverage))
    return ltest-radius,htest+radius,radius

def metrics(lo,hi,y,coverage):
    assert np.all(lo<=hi)
    alpha=1-coverage
    width=hi-lo
    penalty=2/alpha*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
    return dict(coverage=((lo<=y)&(y<=hi)).mean(),median_width=np.median(width),
                interval_score=np.mean(width+penalty))

def ordered_bounds(matrix):
    assert matrix.ndim==2 and matrix.shape[1]==4
    return np.sort(matrix,axis=1)

for level,expected in [(0.8,8),(0.9,9)]:
    check("finite sample rank",level,expected,critical(np.arange(1,10),level))
    lo,hi,r=residual(np.arange(1,10),np.zeros(9),np.array([20.]),level)
    check("residual interval",level,[20-expected,20+expected,expected],[lo.item(),hi.item(),r])
    lo,hi,r=cqr(np.zeros(9),np.zeros(9),np.arange(1,10),np.array([10.]),np.array([15.]),level)
    check("CQR positive correction",level,[10-expected,15+expected,expected],[lo.item(),hi.item(),r])
    lo,hi,r=cqr(np.zeros(9),np.full(9,10),np.full(9,5),np.array([10.]),np.array([15.]),level)
    check("CQR clamp at zero",level,[10,15,0],[lo.item(),hi.item(),r])
    check("coverage and interval score",level,[2/3,5,5+2/(1-level)/3],
          list(metrics(np.full(3,10),np.full(3,15),np.array([10.,15.,16.]),level).values()))
    check("small calibration rank exceeds n",level,np.inf,critical([1.,2.],level))
check("sort four bounds per row and seed",0,[1,2,3,4,10,20,30,40],
      ordered_bounds(np.array([[4,2,3,1],[20,10,40,30]])).ravel())

summary=[]
def observe(method,c,coverage,lo,hi,y,r,n_cal,group):
    values=metrics(lo,hi,y,coverage)
    assert np.isfinite(list(values.values())).all()
    summary.append(dict(case=group,method=method,checkpoint=c,nominal=coverage,n_cal=n_cal,n_check=len(y),radius_minutes=r,**values))

# The released models are used only on their historic calibration years.
from catboost import CatBoostRegressor
cols=["resultid","raceid","gender","ageband","countryiso","eventlocation","eventyear","finishtime","swimtime","biketime"]
source=pd.read_csv(prior/"sample_master.csv",usecols=cols,keep_default_na=False)
for period,years in {"I":(2017,2018),"II":(2019,2020)}.items():
    block=source.loc[source.eventyear.between(*years)].copy()
    for col in ["gender","countryiso","eventlocation"]:
        block[col]=block[col].str.strip().replace("","__MISSING__")
    held=block.eventyear.eq(years[1]).to_numpy()
    for cp in ["C0","C1","C2"]:
        model=CatBoostRegressor()
        model.load_model(str(root/"reference/khue/models"/f"{period}_{cp}.cbm"))
        values=model.predict(block[model.feature_names_],thread_count=2)/60
        y=block.finishtime.to_numpy()/60
        for level in [.8,.9]:
            lo,hi,r=residual(y[~held],values[~held],values[held],level)
            observe("Residual",cp,level,lo,hi,y[held],r,(~held).sum(),f"Legacy calibration {period}")
            check(f"residual order and width {period}/{cp}",level,2*r,float(np.median(hi-lo)))
    print("Legacy residual checked",period,flush=True)

path=out/"dev_pred_quantile.parquet"
if path.exists():
    pred=pd.read_parquet(path,filters=[("fold","=","D2")])
    for cp,g in pred.groupby("checkpoint"):
        wide=g.pivot(index=["resultid","raceid","eventyear","actual_finish_seconds"],columns="model",values="pred_finish_seconds").reset_index()
        y=wide.actual_finish_seconds.to_numpy()/60
        held=wide.eventyear.eq(2016).to_numpy()
        assert set(wide.loc[held,"raceid"]).isdisjoint(wide.loc[~held,"raceid"])
        vs=ordered_bounds(wide[["q05","q10","q90","q95"]].to_numpy()/60)
        check(f"sort monotonic D2/{cp}",0,0,int((np.diff(vs,axis=1)<0).sum()))
        for j,level in [(1,.8),(0,.9)]:
            lo,hi=vs[:,j],vs[:,3-j]
            observe("Quantile",cp,level,lo[held],hi[held],y[held],0,(~held).sum(),"D2 pseudo-calibration")
            l2,h2,r=cqr(lo[~held],hi[~held],y[~held],lo[held],hi[held],level)
            observe("CQR",cp,level,l2,h2,y[held],r,(~held).sum(),"D2 pseudo-calibration")
            check(f"CQR width increases by twice radius {cp}",level,2*r,float(np.median((h2-l2)-(hi[held]-lo[held]))))
pd.DataFrame(records).to_csv(out/"interval_code_test.csv",index=False,encoding="utf-8-sig")
pd.DataFrame(summary).to_csv(out/"interval_diagnostics_development.csv",index=False,encoding="utf-8-sig")
print("V23 diagnostics only",len(records),"assertions",len(summary),"method checks")
if not args.allow_partial:
    assert len(summary)==24,"V22 is incomplete; retry after all five quantiles at every checkpoint"


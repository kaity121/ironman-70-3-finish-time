import argparse
from pathlib import Path
import hashlib
import itertools as it
import json
import platform
import time
import traceback
from importlib.metadata import version
import numpy as np
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument("steps",nargs="+",choices=[f"V{i}" for i in range(16,24)])
p.add_argument("--threads",type=int,default=4)
a=p.parse_args()
home=Path(__file__).resolve().parents[1]
root=home.parents[1]
out=home/"out"
logs=home/"logs"
prior=root/"pipeline/V06_V15/out"
khue=root/"reference/khue"
folds={"D1":(2012,2014),"D2":(2014,2016)}
splits={"C0":[],"C1":["swimtime"],"C2":["swimtime","biketime"]}
base=["gender","ageband","eventyear"]
families={"F0":base,"F1":base+["continent"],"F2":base+["countryiso"],"F3":base+["countryiso","eventlocation"]}
quantiles=[.05,.10,.50,.90,.95]
reports={"V16":("dev_baselines_rules","dev_pred_rules"),"V17":("dev_lr_rf_fixed","dev_pred_lr_rf"),
         "V18":("dev_rf_tuned","dev_pred_rf_tuned"),"V19":("dev_catboost","dev_pred_catboost"),
         "V20":("dev_hierarchical","dev_pred_hier"),"V21":("dev_geo_ladder","dev_pred_geo"),
         "V22":("dev_quantile","dev_pred_quantile")}
meta=["resultid","raceid","eventyear"]
def write(df,path):
    tmp=path.with_suffix(path.suffix+".tmp")
    if path.suffix==".csv": df.to_csv(tmp,index=False,encoding="utf-8-sig")
    else: df.to_parquet(tmp,index=False)
    tmp.replace(path)
def textfile(obj,path):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)
def csv(path,**kw): return pd.read_csv(path,keep_default_na=False,**kw)
def hashids(s): return hashlib.sha256(np.sort(s.to_numpy(dtype="<i8")).tobytes()).hexdigest()

def load():
    names=["sample_master.csv","sample_by_checkpoint.csv","split_roles.csv","split_role_summary.csv","country_continent.csv","feature_allowlist.csv","test_seen_log.md"]
    paths=[prior/n for n in names]+[root/"docs/De_cuong_thuc_nghiem_IRONMAN_70_3.docx",root/"docs/Ke_hoach_thuc_nghiem_01-17_V2.txt",root/"docs/Checklist_V01-V40_V2.txt",khue/"config/run.json",khue/"v1/config_reported.json"]
    inv=[(str(q),q.stat().st_size) for q in paths]
    write(pd.DataFrame(inv,columns=["path","bytes"]),logs/f"inputs_{a.steps[0]}.csv")
    old=csv(prior/"feature_allowlist.csv")
    old.allowed_features=old.allowed_features.str.replace("location_id","eventlocation",regex=False)
    assert all(row.allowed_features.split()==families[row.family]+splits[row.checkpoint] for row in old.itertuples())
    write(old,logs/f"feature_allowlist_{a.steps[0]}.csv")
    m=csv(prior/"sample_master.csv",usecols=meta+["gender","ageband","countryiso","eventlocation","finishtime","swimtime","biketime","main_scoring_eligible"])
    r=csv(prior/"split_roles.csv",usecols=meta+list(folds))
    assert m.resultid.is_unique and r.resultid.is_unique
    assert m[meta].equals(r[meta])
    selected=r.D1.ne("unused")|r.D2.ne("unused")
    m=m.loc[selected].merge(r.loc[selected],on=meta,validate="one_to_one")
    assert m.main_scoring_eligible.all()
    countries=csv(prior/"country_continent.csv").set_index("countryiso").continent
    m["continent"]=m.countryiso.map(countries)
    assert m.continent.notna().all()
    assert np.isfinite(m[["swimtime","biketime","finishtime"]]).all().all()
    role_sum=csv(prior/"split_role_summary.csv")
    result={}
    for f,(end,test) in folds.items():
        fit=m.loc[m[f].eq("fit")].reset_index(drop=True)
        val=m.loc[m[f].eq("validation")].reset_index(drop=True)
        assert fit.eventyear.between(2004,end).all() and val.eventyear.between(end+1,test).all()
        assert not set(fit.raceid)&set(val.raceid)
        for part,role in [(fit,"fit"),(val,"validation")]:
            ref=role_sum.loc[role_sum.evaluation.eq(f)&role_sum.role.eq(role)].iloc[0]
            assert (len(part),part.raceid.nunique())==(ref.rows,ref.races)
        result[f]=(fit,val)
    if "V16" in a.steps:
        checks=csv(prior/"sample_by_checkpoint.csv",usecols=["resultid","checkpoint","valid"])
        selected=checks.loc[checks.resultid.isin(m.resultid)]
        assert selected.valid.all() and not selected.duplicated(["resultid","checkpoint"]).any()
        assert selected.groupby("checkpoint").size().to_dict()=={c:len(m) for c in splits}
    return result

def finish(step,frames):
    pred=pd.concat(frames,ignore_index=True)
    path=out/(reports[step][1]+".parquet")
    write(pred,path)
    raw=pd.read_parquet(path)
    keys=["fold","checkpoint","model"]
    assert not raw.duplicated(keys+["resultid"]).any()
    raw["abs_minutes"]=(raw.pred_finish_seconds-raw.actual_finish_seconds).abs()/60
    accum=[]
    for (f,c,model),g in raw.groupby(keys,sort=False):
        fit,val=data[f]
        assert hashids(g.resultid)==hashids(val.resultid)
        assert np.isfinite(g.pred_finish_seconds).all()
        assert np.array_equal(g.actual_finish_seconds,val.set_index("resultid").loc[g.resultid,"finishtime"])
        accum.append(dict(fold=f,checkpoint=c,model=model,n_fit=len(fit),n_val=len(g),races=g.raceid.nunique(),
                          id_sha256=hashids(g.resultid),missing=0,mae_minutes=g.abs_minutes.mean()))
    summary=pd.DataFrame(accum)
    write(summary,out/(reports[step][0]+".csv"))
    print(step,len(raw),"verified predictions",flush=True)
    return summary

def frame(val,f,c,model,values):
    assert len(values)==len(val) and np.isfinite(values).all()
    return val[meta].assign(fold=f,checkpoint=c,model=model,actual_finish_seconds=val.finishtime,
                            pred_finish_seconds=values)
def median_rule(train,val,c):
    known=lambda d: d[splits[c]].sum(axis=1).to_numpy()
    work=train.assign(rem=train.finishtime-known(train))
    guess=np.full(len(val),work.rem.median())
    levels=np.full(len(val),"all",dtype=object)
    for cols,label in [(["gender"],"gender"),(["gender","agegroup"],"gender_age")]:
        table=work.groupby(cols).rem.agg(["median","size"]).query("size >= 30").reset_index()
        v=val[cols].merge(table,on=cols,how="left",validate="many_to_one")["median"]
        guess=np.where(v.notna(),v,guess)
        levels=np.where(v.notna(),label,levels)
    return known(val)+guess,levels

def baselines():
    rows=[]
    for f,(fit,val) in data.items():
        for c in splits:
            out2,levels=median_rule(fit.assign(agegroup=fit.ageband),val.assign(agegroup=val.ageband),c)
            rows.append(frame(val,f,c,"B0",np.full(len(val),fit.finishtime.median())))
            rows.append(frame(val,f,c,"B2",out2).assign(fallback=levels))
            if c=="C0": rows.append(frame(val,f,c,"B1",out2.copy()).assign(fallback=levels))
    finish("V16",rows)

def xy(f,c,family):
    train,val=data[f]
    cols=families[family]+splits[c]
    X,Xv=train[cols],val[cols]
    assert list(X)==cols==list(Xv)
    y=train.finishtime.to_numpy()
    return X,Xv,y

def encoded(f,c,family):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    X,Xv,y=xy(f,c,family)
    cats=[n for n in X if n in {"gender","continent","countryiso","eventlocation"}]
    nums=[n for n in X if n not in cats]
    enc=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),cats),("num",StandardScaler(),nums)],sparse_threshold=1)
    return enc.fit_transform(X).tocsc(),enc.transform(Xv).tocsr(),y

def attempt(step,c,f,i,params,fitfn):
    folder=logs/step
    folder.mkdir(exist_ok=True)
    key=folder/f"{c}_{f}_{i}.json"
    cache=key.with_suffix(".npz")
    if key.exists() and cache.exists():
        hit=json.loads(key.read_text(encoding="utf-8"))
        if hit["params"]==params and hit["ids"]==hashids(data[f][1].resultid):
            return hit,np.load(cache)["p"]
    start=time.perf_counter()
    try:
        values,extra=fitfn()
        val=data[f][1]
        assert len(values)==len(val) and np.isfinite(values).all()
        rec=dict(fold=f,checkpoint=c,trial=str(i),params=params,ids=hashids(val.resultid),
                 n_fit=len(data[f][0]),n_val=len(val),races=val.raceid.nunique(),
                 seconds=time.perf_counter()-start,mae_minutes=float(np.abs(values-val.finishtime).mean()/60),**extra)
        temp=cache.with_suffix(".tmp.npz")
        np.savez_compressed(temp,p=values)
        temp.replace(cache)
        textfile(rec,key)
        print(step,c,f,i,round(rec["seconds"],1),flush=True)
        return rec,values
    except Exception:
        error=key.with_suffix(".error.json")
        textfile(dict(params=params,error=traceback.format_exc(),fold=f,checkpoint=c,n_affected=len(data[f][1])),error)
        print(step,c,f,i,"FAILED",error,flush=True)
        return None,None

def rf_fit(X,Xv,y,params):
    from sklearn.ensemble import RandomForestRegressor
    model=RandomForestRegressor(**params,n_jobs=a.threads,random_state=42)
    model.fit(X,y)
    return model.predict(Xv),{}
def lr_fit(X,Xv,y):
    from sklearn.linear_model import LinearRegression
    return LinearRegression(tol=1e-9).fit(X,y).predict(Xv),{}
def chosen(trials,criterion,simplicity):
    minimum=min(x[0] for x in trials)
    return min((t for t in trials if t[0]-minimum<.1),key=lambda x:(simplicity(x[1]),x[0]))

def rf_step(step):
    fixed=json.loads((khue/"v1/config_reported.json").read_text())["rf"]
    assert (fixed["n_estimators"],fixed["max_depth"],fixed["min_samples_leaf"],fixed["random_state"])==(200,12,50,42)
    grid=[dict(n_estimators=300,max_depth=d,min_samples_leaf=l,max_features=m) for d,l,m in it.product([8,12,20,None],[20,50,100],[.7,1.])]
    if step=="V18":
        grid=[grid[i] for i in np.random.default_rng(42).choice(len(grid),12,replace=False)]
    else:
        grid=[{**{k:fixed[k] for k in ["n_estimators","max_depth","min_samples_leaf"]},"max_features":1.}]
    allrec=[]; frames=[]; winners=[]
    for c in splits:
        enc={f:encoded(f,c,"F3") for f in folds}
        scores=[]
        if step=="V17":
            for f,mat in enc.items():
                rec,vals=attempt(step,c,f,"LR",{"tol":1e-9},lambda:lr_fit(*mat))
                if rec:frames.append(frame(data[f][1],f,c,"LR_fixed",vals))
        for i,params in enumerate(grid):
            res={f:attempt(step,c,f,i,params,lambda:rf_fit(*enc[f],params)) for f in folds}
            allrec.extend(r for r,v in res.values() if r)
            if all(r is not None for r,v in res.values()):
                scores.append((np.mean([r["mae_minutes"] for r,v in res.values()]),params,i,res))
            write(pd.DataFrame(allrec),out/("tuning_rf.csv" if step=="V18" else "rf_fixed_trials.csv"))
        if len(scores)!=len(grid):
            print(step,c,"incomplete grid",flush=True)
            continue
        score,params,i,res=chosen(scores,None,lambda k:(k["max_depth"] or 999,-k["min_samples_leaf"],k["max_features"]))
        minimum=min(x[0] for x in scores)
        winners.append(dict(checkpoint=c,trial=i,mean_mae_minutes=score,best_mae_minutes=minimum,params=json.dumps(params),
                            reason="Within 0.1 minute of best. Prefer shallower depth, larger leaf, then smaller max_features."))
        for f,(r,v) in res.items(): frames.append(frame(data[f][1],f,c,"RF_tuned" if step=="V18" else "RF_fixed",v))
    if frames:finish(step,frames)
    write(pd.DataFrame(winners),out/(step+"_selected.csv"))

def cb_fit(f,c,family,h,alpha=None,rounds=None):
    from catboost import CatBoostRegressor
    X,V,y=xy(f,c,family)
    yv=data[f][1].finishtime.to_numpy()
    q=alpha is not None
    loss=f"Quantile:alpha={alpha}" if q else "RMSE"
    model=CatBoostRegressor(**h,iterations=rounds or 2000,loss_function=loss,eval_metric=loss if q else "MAE",
                           thread_count=a.threads,random_seed=42,verbose=False,allow_writing_files=False)
    cats=[x for x in X if x in {"gender","countryiso","eventlocation","continent"}]
    kwargs={} if rounds else {"eval_set":(V,yv),"early_stopping_rounds":100,"use_best_model":True}
    model.fit(X,y,cat_features=cats,**kwargs)
    v=model.predict(V)
    extra={"rounds":int(model.tree_count_)}
    if q:
        e=(yv-v)/60
        extra["pinball_minutes"]=float(np.maximum(alpha*e,(alpha-1)*e).mean())
    return v,extra

def cat_tune(step):
    q=step=="V22"
    grid=[dict(depth=d,learning_rate=l,l2_leaf_reg=r) for d,l,r in it.product([4,6,8],[.03,.08],[3,10])]
    qs=quantiles if q else [None]
    trialpath=out/("tuning_quantile.csv" if q else "tuning_catboost.csv")
    frames=[]; allrec=[]; winners=[]
    for c in splits:
        scores=[]
        for i,h in enumerate(grid):
            res={}
            for f,alpha in it.product(folds,qs):
                params={"hyperparameters":h,"alpha":alpha}
                rec,v=attempt(step,c,f,f"{i}_{alpha}",params,lambda:cb_fit(f,c,"F3",h,alpha))
                if rec:
                    allrec.append({**rec,"alpha":alpha})
                    res[f,alpha]=rec,v
                write(pd.DataFrame(allrec),trialpath)
            if len(res)==len(folds)*len(qs):
                metric="pinball_minutes" if q else "mae_minutes"
                scores.append((float(np.mean([t[0][metric] for t in res.values()])),h,i,res))
        if len(scores)!=len(grid):
            print(step,c,"incomplete grid",flush=True)
            continue
        if q:
            score,h,i,res=min(scores,key=lambda t:(t[0],t[2]))
        else:
            score,h,i,res=chosen(scores,None,lambda h:(h["depth"],-h["l2_leaf_reg"],h["learning_rate"]))
        for alpha in qs:
            rounds=int(np.floor(np.median([res[f,alpha][0]["rounds"] for f in folds])+.5))
            winners.append(dict(checkpoint=c,alpha=alpha,trial=i,metric_minutes=score,minimum_minutes=min(t[0] for t in scores),
                                params=json.dumps(h),refit_rounds=rounds,reason="Minimum mean pinball" if q else "Within 0.1 minute of best. Prefer lower depth, higher L2, then lower learning rate."))
            for f in folds:
                rec,v=res[f,alpha]
                pred=frame(data[f][1],f,c,f"q{round(alpha*100):02d}" if q else "CatBoost_point",v)
                frames.append(pred)
        write(pd.DataFrame(winners),out/(step+"_selected.csv"))
        finish(step,frames)
    if q and len(winners)==15:
        pred=pd.read_parquet(out/"dev_pred_quantile.parquet")
        pred["q"]=pred.model.str.slice(1).astype(int)
        error=(pred.actual_finish_seconds-pred.pred_finish_seconds)/60
        pred["pinball_minutes"]=np.maximum(pred.q/100*error,(pred.q/100-1)*error)
        write(pred.groupby(["fold","checkpoint","q"],as_index=False).pinball_minutes.mean(),out/"dev_quantile_pinball.csv")
        wide=pred.pivot(index=["fold","checkpoint","resultid"],columns="q",values="pred_finish_seconds")
        crossings=wide.assign(cross_any=(np.diff(wide[[5,10,90,95]],axis=1)<0).any(axis=1),
                              cross80=wide[10]>wide[90],cross90=wide[5]>wide[95])
        write(crossings.groupby(level=["fold","checkpoint"])[["cross_any","cross80","cross90"]].mean().reset_index(),out/"dev_quantile_crossing.csv")

def hierarchical(f,c):
    from scipy.optimize import minimize_scalar
    X,Xv,y=encoded(f,c,"F2")
    train,val=data[f]
    X=np.column_stack((np.ones(X.shape[0]),X.toarray()))
    Xv=np.column_stack((np.ones(Xv.shape[0]),Xv.toarray()))
    keep=np.r_[True,np.ptp(X[:,1:],axis=0)>0]
    X,Xv=X[:,keep],Xv[:,keep]
    # QR removes exactly redundant fitted columns (e.g. full dummy coding with intercept).
    from scipy.linalg import qr
    _,R,order=qr(X,mode="economic",pivoting=True)
    rank=np.count_nonzero(np.abs(np.diag(R))>abs(R[0,0])*1e-9)
    X,Xv=X[:,order[:rank]],Xv[:,order[:rank]]
    codes,names=pd.factorize(train.eventlocation,sort=True)
    n=np.bincount(codes)
    sx=np.stack([np.bincount(codes,weights=col) for col in X.T],axis=1)
    sy=np.bincount(codes,weights=y)
    xx=X.T@X; yy=y@y; x_y=X.T@y
    df=len(y)-rank
    def profile(ratio,details=False):
        weight=ratio/(1+ratio*n)
        info=xx-sx.T@(weight[:,None]*sx)
        rhs=x_y-sx.T@(weight*sy)
        beta=np.linalg.solve(info,rhs)
        rss=yy-np.dot(weight,sy**2)-np.dot(rhs,beta)
        variance=rss/df
        objective=df*np.log(variance)+np.log1p(ratio*n).sum()+np.linalg.slogdet(info)[1]
        return (objective,beta,variance,weight) if details else objective
    opt=minimize_scalar(lambda x:profile(np.exp(x)),bounds=(-24,10),method="bounded",options={"xatol":1e-8})
    if not opt.success:raise RuntimeError(opt.message)
    ratio=float(np.exp(opt.x)) if opt.fun<profile(0) else 0.
    _,beta,var,w=profile(ratio,True)
    blup=pd.Series(w*(sy-sx@beta),index=names)
    seen=val.eventlocation.isin(names)
    vals=Xv@beta+val.eventlocation.map(blup).fillna(0).to_numpy()
    if ratio==0:
        np.testing.assert_allclose(Xv@beta,Xv@np.linalg.lstsq(X,y,rcond=None)[0],atol=1e-5)
    return vals,dict(converged=True,optimizer="bounded scalar profiled exact REML + zero boundary",group_variance_seconds2=float(ratio*var),
                     residual_variance_seconds2=float(var),groups=len(names),unseen_rows=int((~seen).sum()),fixed_rank=int(rank))

def hier_step():
    frames=[]; rows=[]
    for c,f in it.product(splits,folds):
        rec,v=attempt("V20",c,f,"REML",{"group":"eventlocation","fixed":"F2"},lambda:hierarchical(f,c))
        if rec:
            frames.append(frame(data[f][1],f,c,"Hier_REML",v))
            rows.append(rec)
        else:
            rows.append(dict(fold=f,checkpoint=c,converged=False,n_affected=len(data[f][1])))
        write(pd.DataFrame(rows),out/"hierarchical_convergence.csv")
    if frames:finish("V20",frames)

def geo():
    winners=csv(out/"V19_selected.csv").set_index("checkpoint")
    rows=[]; details=[]
    for c,f in it.product(splits,folds):
        h=json.loads(winners.loc[c,"params"])
        rounds=int(winners.loc[c,"refit_rounds"])
        for fam in families:
            rec,v=attempt("V21",c,f,f"CB_{fam}",dict(h=h,rounds=rounds,family=fam),lambda:cb_fit(f,c,fam,h,rounds=rounds))
            if rec:rows.append(frame(data[f][1],f,c,f"CB_{fam}",v))
        for fam,name in [("F3","LR_name"),("F2","OLS_no_name")]:
            rec,v=attempt("V21",c,f,name,{"family":fam,"tol":1e-9},lambda:lr_fit(*encoded(f,c,fam)))
            if rec:rows.append(frame(data[f][1],f,c,name,v))
    stats=finish("V21",rows).pivot(index=["fold","checkpoint"],columns="model",values="mae_minutes")
    hpath=out/"dev_hierarchical.csv"
    if hpath.exists():
        stats["Hier_REML"]=csv(hpath).set_index(["fold","checkpoint"]).mae_minutes
    for x,y in [("CB_F1","CB_F0"),("CB_F2","CB_F0"),("CB_F2","CB_F1"),("CB_F3","CB_F2"),("Hier_REML","LR_name"),("Hier_REML","OLS_no_name")]:
        if x in stats and y in stats:
            details.append((stats[x]-stats[y]).rename("delta_mae_minutes").reset_index().assign(left=x,right=y))
    write(pd.concat(details),out/"dev_geo_deltas.csv")

data=load()
print(platform.platform(),platform.python_version(),{k:version(k) for k in ["pandas","numpy","pyarrow","scipy","scikit-learn"]},flush=True)
dispatch={"V16":baselines,"V17":lambda:rf_step("V17"),"V18":lambda:rf_step("V18"),"V19":lambda:cat_tune("V19"),
          "V20":hier_step,"V21":geo,"V22":lambda:cat_tune("V22")}
failed=[]
for step in a.steps:
    try:
        dispatch[step]()
    except Exception:
        failed.append(step)
        (logs/f"{step}_job_error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        traceback.print_exc()
if failed: raise SystemExit(f"Failed: {failed}")



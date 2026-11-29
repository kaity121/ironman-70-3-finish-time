import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]
PRE=ROOT/"pipeline/V06_V15/out"
DEV=ROOT/"pipeline/V16_V23"
KHUE=ROOT/"reference/khue"
OUT=BASE/"out"
CACHE=BASE/"cache"
LOG=BASE/"logs"
LOCK=OUT/"design_lock_v2.json"
CP={"C0":[],"C1":["swimtime"],"C2":["swimtime","biketime"]}
F0=["gender","ageband","eventyear"]
FEATURE={"F2":F0+["countryiso"],"F3":F0+["countryiso","eventlocation"]}
CAT={"gender","countryiso","eventlocation"}
PERIODS={"I":{"fit":[2004,2016],"calibration":[2017,2018],"test":[2019,2020]},
         "II":{"fit":[2004,2018],"calibration":[2019,2020],"test":[2021,2023]}}
COUNTS={"I":{"fit":(495489,440),"calibration":(201778,203),"test":(125912,127)},
        "II":{"fit":(697267,643),"calibration":(125912,127),"test":(329366,258)}}
SEEDS=(42,2026,31415)
Q={"q05":.05,"q10":.10,"q50":.50,"q90":.90,"q95":.95}
KEY=["resultid","raceid","eventyear"]
STEPS=[f"V{x}" for x in range(24,41)]
BOOT=10000
LOCK_FILES={
 "sample":PRE/"sample_master.csv","roles":PRE/"split_roles.csv","locations":PRE/"location_tiers.csv",
 "flags":ROOT/"pipeline/V01_V06/out/flagged_ids.csv","checkpoint":PRE/"sample_by_checkpoint.csv",
 "legacy":KHUE/"predictions.parquet","legacy_config":KHUE/"config/run.json",
 "legacy_input_sha":KHUE/"config/input_sha256.json","legacy_manifest":KHUE/"cohort_manifest.parquet",
 "seen":PRE/"test_seen_log.md","source_equivalence":ROOT/"pipeline/V01_V06/out/source_equivalence.csv",
 "transition":ROOT/"pipeline/V01_V06/out/transition_convention.md",
 "dev_delivery":DEV/"out/delivery_status.csv","dev_log":DEV/"logs/completion.log",
 "rf_tuned":DEV/"out/V18_selected.csv","cb_point":DEV/"out/V19_selected.csv",
 "cb_q":DEV/"out/V22_selected.csv","dev_allowlist":DEV/"logs/feature_allowlist_V16.csv",
 "rf_fixed":KHUE/"v1/config_reported.json","checklist":ROOT/"docs/Checklist_V01-V40_V2.txt",
 "plan":ROOT/"docs/Ke_hoach_thuc_nghiem_01-17_V2.txt","outline":ROOT/"docs/De_cuong_thuc_nghiem_IRONMAN_70_3.docx",
 "raw_results":ROOT/"data/dao/results.csv","raw_athletes":ROOT/"data/dao/athletes_rows.csv",
 "raw_races":ROOT/"data/dao/races_rows.csv"}
T_MODELS=["LR","RF_tuned","CB_point","q50"]
P_MODELS=["LR","RF_tuned","CB_point","Hier"]
T_PAIRS=[("q50","CB_point"),("q50","RF_tuned"),("q50","LR"),
         ("CB_point","RF_tuned"),("CB_point","LR"),("RF_tuned","LR")]
P_PAIRS=[("CB_point","RF_tuned"),("Hier","LR"),("CB_point","LR"),("Hier","RF_tuned")]

class InvalidDesign(Exception):
    pass

def check(ok,message):
    if not ok:
        raise InvalidDesign(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def ids(frame):
    return hashlib.sha256(np.sort(frame.resultid.to_numpy(dtype="<i8")).tobytes()).hexdigest()

def csv(path,**kw):
    return pd.read_csv(path,keep_default_na=False,**kw)

def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f"{path.name}.{os.getpid()}.tmp")
    if path.suffix==".csv":
        obj.to_csv(tmp,index=False,encoding="utf-8-sig")
    elif path.suffix==".parquet":
        obj.to_parquet(tmp,index=False,compression="zstd")
    elif path.suffix==".json":
        tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    else:
        tmp.write_text(obj,encoding="utf-8")
    tmp.replace(path)

def state(step,status,detail=""):
    atomic(LOG/"steps"/(step+".json"),dict(step=step,status=status,detail=detail,updated=time.strftime("%Y-%m-%d %H:%M:%S %z")))
    rows=[js(LOG/"steps"/(s+".json")) if (LOG/"steps"/(s+".json")).exists()
          else dict(step=s,status="pending",detail="",updated="") for s in STEPS]
    atomic(OUT/"delivery_status.csv",pd.DataFrame(rows))

def incident(step,file,evidence,impact,handling):
    record={"step":step,"file":str(file),"evidence":evidence,"impact":impact,"handling":handling,
            "time":time.strftime("%Y-%m-%d %H:%M:%S %z")}
    print(json.dumps(record,ensure_ascii=False),flush=True)
    with (LOG/"incidents.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(record,ensure_ascii=False)+"\n")

def log(message):
    print(message,flush=True)

def load_sample():
    cols=KEY+["gender","ageband","agegroup","countryiso","eventlocation","finishtime","runtime","swimtime","biketime",
              "source","flag_inconsistent144","main_scoring_eligible","valid_C0","valid_C1","valid_C2"]
    master=csv(LOCK_FILES["sample"],usecols=cols)
    roles=csv(LOCK_FILES["roles"],usecols=KEY+["D1","D2","I","II"])
    check(master.resultid.is_unique and roles.resultid.is_unique,"Duplicate sample IDs")
    m=master.merge(roles,on=KEY,validate="one_to_one",sort=False)
    check(len(m)==len(master)==len(roles)==1152658,"Sample / roles mismatch")
    t=csv(LOCK_FILES["locations"],usecols=["evaluation","raceid","eventlocation","raw_tier","rows"])
    check(not t.duplicated(["evaluation","raceid"]).any(),"Duplicate location keys")
    for period,windows in PERIODS.items():
        m["tier_"+period]=""
        rr={}
        for role,years in windows.items():
            r=m.loc[m[period].eq(role)]
            check((len(r),r.raceid.nunique())==COUNTS[period][role],f"{period}/{role}: size")
            check(r.eventyear.between(*years).all() and r.main_scoring_eligible.all(),f"{period}/{role}: window or eligibility")
            check(r[["valid_C0","valid_C1","valid_C2"]].all().all(),f"{period}/{role}: invalid checkpoint")
            rr[role]=set(r.raceid)
        check(all(not (x&y) for x,y in itertools.combinations(rr.values(),2)),f"{period}: race overlap")
        t0=t.loc[t.evaluation.eq(period)].set_index("raceid")
        mask=m[period].eq("test")
        held=m.loc[mask]
        expected_rows=held.groupby("raceid").size().sort_index()
        check(expected_rows.equals(t0.rows.sort_index()),f"{period}: raw_tier sample size")
        check(np.array_equal(held.eventlocation,held.raceid.map(t0.eventlocation)),f"{period}: raw_tier names differ")
        names_fit=set(m.loc[m[period].eq("fit"),"eventlocation"])
        names_cal=set(m.loc[m[period].eq("calibration"),"eventlocation"])
        raw=np.select([held.eventlocation.eq(""),held.eventlocation.isin(names_fit),held.eventlocation.isin(names_cal)],
                      ["unverified","seen_fit","calibration_only"],default="new")
        check(np.array_equal(raw,held.raceid.map(t0.raw_tier)),f"{period}: raw_tier rule differs")
        m.loc[mask,"tier_"+period]=raw
    check(int(m.flag_inconsistent144.sum())==144 and m.loc[m.flag_inconsistent144,"II"].eq("test").all(),"Invalid QC144")
    return m

def select_config(source,quantile=False):
    frame=csv(LOCK_FILES[source])
    keys=set()
    chosen={}
    for row in frame.itertuples():
        cp=row.checkpoint
        q=f"q{round(float(row.alpha)*100):02d}" if quantile else ""
        check((cp,q) not in keys,f"Duplicate {source}: {cp}/{q}")
        keys.add((cp,q))
        params=json.loads(row.params)
        if quantile:
            chosen.setdefault(cp,{})[q]=dict(params=params,rounds=int(row.refit_rounds),trial=int(row.trial))
        else:
            chosen[cp]=dict(params=params,trial=int(row.trial))
            if hasattr(row,"refit_rounds"): chosen[cp]["rounds"]=int(row.refit_rounds)
    check(keys==set(itertools.product(CP,Q if quantile else [""])),f"Missing selected {source}")
    if quantile:
        for qrows in chosen.values():
            check(len({json.dumps(x["params"],sort_keys=True) for x in qrows.values()})==1,"Quantile params differ")
    return chosen

def create_lock(m):
    status=csv(LOCK_FILES["dev_delivery"])
    check(set(status.step)=={f"V{x}" for x in range(16,24)} and status.status.eq("complete").all(),"Development incomplete")
    check("Verification exit code 0" in LOCK_FILES["dev_log"].read_text(encoding="utf-8-sig"),"Development log not verified")
    ct=select_config("cb_point")
    check([(ct[c]["params"],ct[c]["rounds"]) for c in CP]==[
        (dict(depth=4,learning_rate=lr,l2_leaf_reg=10),n) for lr,n in [(.03,457),(.08,235),(.03,764)]],
          "V19 report and selected files conflict")
    quant=select_config("cb_q",True)
    check(all(0<x["rounds"]<=2000 for qr in quant.values() for x in qr.values()),"Invalid Quantile rounds")
    allow=csv(LOCK_FILES["dev_allowlist"])
    for f,c in itertools.product(FEATURE,CP):
        match=allow.loc[allow.family.eq(f)&allow.checkpoint.eq(c),"allowed_features"]
        check(len(match)==1 and match.iloc[0].split()==FEATURE[f]+CP[c],f"Allowlist mismatch {f}/{c}")
    fixed=js(LOCK_FILES["rf_fixed"])["rf"]
    check(fixed["random_state"]==42,"RF legacy seed mismatch")
    fixed={k:fixed[k] for k in ("n_estimators","max_depth","min_samples_leaf")}
    fixed["max_features"]=1.0
    input_hashes={k:dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for k,p in LOCK_FILES.items()}
    config={
       "version":"IRONMAN-70.3-V2-V24-1","created":time.strftime("%Y-%m-%d %H:%M:%S %z"),
       "inputs":input_hashes,"windows":PERIODS,"sample_total":len(m),"main_scoring_eligible":int(m.main_scoring_eligible.sum()),
       "sample_ids":{p:{r:{"sha256":ids(m.loc[m[p].eq(r)]),"rows":n,"races":g} for r,(n,g) in windows.items()}
                     for p,windows in COUNTS.items()},
       "development_windows":{"D1":{"fit":[2004,2012],"validation":[2013,2014]},
                              "D2":{"fit":[2004,2014],"validation":[2015,2016]}},
       "checkpoints":CP,"features":FEATURE,"seed":[*SEEDS],"nominal":[.8,.9],"units":{"label":"seconds","prediction":"seconds","scores":"minutes"},
       "rf_fixed":fixed,"rf_tuned":select_config("rf_tuned"),"cb_point":ct,"quantile":quant,
       "encoding":"Fit-only OneHotEncoder(handle_unknown=ignore) and numeric StandardScaler for LR/RF/REML. CatBoost: native text categories. No strip or aliasing.",
       "point_model":"CatBoost RMSE fit with fixed number of trees. Validation and test labels are not passed to fit.",
       "hierarchy":"REML random intercept eventlocation with F2 fixed effects. Unseen names get zero. Test fits do not tune.",
       "raw_tier":"Join period × raceid. Compare eventlocation exactly against fit then calibration. Empty is unverified.",
       "b2":"Median of Y-S_t fit only, back off gender×agegroup -> gender -> overall; minimum 30. B1 only C0. Reuse legacy only on identical fit IDs and exact recomputation.",
       "qc144":"Compare locked test main versus drop exactly flagged 144. Report both if any MAE shift >=0.1 minute, or sign/rank changes. Inspect influential resultid/raceid.",
       "pairing":{"T":T_PAIRS,"P":P_PAIRS,"T_models":T_MODELS,"P_models":P_MODELS,
                  "RF_version_T_P":"RF_tuned","RF_version_RQ1a":"RF_fixed","delta":"left minus right"},
       "bootstrap":{"iterations":BOOT,"seed":42,"unit":"raceid within eventyear","CI":"percentile 2.5/97.5","weights":"records"},
       "scoring":"MAE from absolute errors averaged per resultid across locked seeds. RMSE from mean squared error across seed and resultid. Bias prediction minus actual. P90 on seed-mean absolute error. Equal-race MAE and seed SD separate.",
       "quantile_point":"q50 original, seeds 42/2026/31415. Four bound quantiles use seed 42 in main table.",
       "intervals":"For a given seed and row, sort q05/q10/q90/q95 only. Residual radius is ceil((n+1)*coverage)-th absolute calibration error. CQR uses max(0, same rank of max(lower-y,y-upper)); test not used. Inclusive coverage.",
       "first_gate":"V26 I/C0/F3/seed42. Persist unlabeled predictions, join and check actual, unit, config, keys, time, checkpoint, counts before expansion.",
       "failed_fit":"Record file, configuration, affected scope and evidence; block dependent steps and retain independent output. No edits to locked parameters after test.",
       "V02":"Archived cleaned_data hash matched Khuê input_sha256; three Dao tables agreed across audited keys/columns. Drive link was not independently downloaded.",
       "V15":"Legacy test metrics and exploratory scores previously viewed, listed in test_seen_log.md",
       "V34":{"random_seeds":[42,2026,31415,27182,16180],"race_split":[.7,.15,.15],
              "models":["B2","RF_fixed","CB_point"],"nested_tuning":"Two GroupKFold folds in outer fit; use the V19 CatBoost grid; prefer within 0.1 minute",
              "name_holdout_seed":42,"name_groups":5,"training_seed":42,
              "availability":"Rebuild checkpoint-wise available population from raw tables with original cohort rules, retaining QC for the test cohort. Fit anew where population differs."},
       "V35":"CatBoost point F3 seed 42 C1/C2. Same selected V19 params and rounds, target FinishTime minus observed segments. Paired with V26 F3 seed 42.",
       "V36":"Valid RunTime >0 finite; choose CatBoost direct RunTime on D1/D2 C2 over V19 grid, then freeze branch-only settings before scoring. Compare legacy-form estimate from locked V26 F3 seed 42 less observed swim+bike.",
       "V37":"Conditional. No superiority claim versus V1; report historical V1 only."
    }
    published=js(ROOT/"config/design_lock_reference.json")
    protocol_fields=set(config) - {"inputs","created"}
    for key in sorted(protocol_fields):
        # JSON normalizes tuples from the live config to lists from the reference.
        check(json.loads(json.dumps(config[key]))==published[key],
              f"New V24 differs from original frozen design: {key}")
    atomic(LOCK,config)
    atomic(OUT/"design_lock_v2.sha256",sha(LOCK)+"\n")
    atomic(OUT/"design_lock_v2.md",f"""# IRONMAN 70.3 V2 — V24

Thiết kế {config['version']} khóa trước khi chạy tổ hợp test mới. Mẫu manifest 1.152.658 lượt, mẫu đủ điều kiện 1.152.545 lượt. Hai kỳ và tập ID fit/calibration/test được khóa bằng SHA-256. Các kết quả test legacy đã xem nằm trong test_seen_log.md.

F3 thêm eventlocation nguyên văn vào F2. C0 dùng biến trước giải, C1 thêm bơi, C2 thêm đạp. Dự báo tổng FinishTime tính giây và MAE tính phút. RQ2 ghép raw_tier theo kỳ × raceid.

Cấu hình RF, CatBoost điểm và Quantile lấy trực tiếp từ V18/V19/V22. Seed 42, 2026 và 31415 cho RF, CatBoost điểm và q50. Bốn cận của bảng chính dùng seed 42, các seed còn lại cho độ nhạy khoảng. Bộ T và P dùng RF tinh chỉnh. RQ1a dùng RF cố định.

V24 khóa quy tắc B2, độ nhạy 144 lượt, cặp ΔMAE, bootstrap 10.000 lần theo giải trong năm, công thức residual/CQR và xử lý tên vắng trong fit. Tệp JSON ghi chi tiết nguồn, cấu hình và SHA-256 của đầu vào. Báo riêng tác động thời gian và nguồn ở Evaluation II.

Tổ hợp kiểm đầu tiên là CatBoost điểm F3, kỳ I, C0, seed 42. Chỉ mở rộng sau khi kiểm cấu hình, checkpoint, mẫu ID, nhãn thật và đơn vị. Giữ thiết kế khi kết quả chấm khác kỳ vọng.
""")
    return config

def verify_lock():
    check(LOCK.exists(),"V24 missing")
    check((OUT/"design_lock_v2.sha256").read_text().strip()==sha(LOCK),"V24 lock hash changed")
    lock=js(LOCK)
    for label,r in lock["inputs"].items():
        p=(ROOT/r["path"]).resolve()
        check(p==LOCK_FILES[label].resolve() and p.is_file() and p.stat().st_size==r["bytes"]
              and sha(p)==r["sha256"],f"Locked input missing or changed: {label} ({r['path']})")
    return lock

def pick(m,period):
    return tuple(m.loc[m[period].eq(role)].sort_values("resultid").reset_index(drop=True)
                 for role in ("fit","calibration","test"))

def cols(family,cp):
    return FEATURE[family]+CP[cp]

def encoder(x):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    cat=[n for n in x if n in CAT]
    num=[n for n in x if n not in CAT]
    return ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),cat),("num",StandardScaler(),num)],sparse_threshold=1)

def eval_train(train,held,features,model,seed,param,threads,y=None,alpha=None):
    check(set(features)<=set(FEATURE["F3"]+CP["C2"]) and len(features)==len(set(features)),"Unexpected feature")
    y=train.finishtime.to_numpy() if y is None else np.asarray(y,dtype=float)
    x=train[features]
    xh=[r[features] for r in held]
    if model=="CatBoost":
        from catboost import CatBoostRegressor
        est=CatBoostRegressor(**param["params"],iterations=param["rounds"],thread_count=threads,
                              random_seed=seed,loss_function=f"Quantile:alpha={alpha}" if alpha is not None else "RMSE",
                              allow_writing_files=False,verbose=False)
        est.fit(x,y,cat_features=[n for n in features if n in CAT])
        check(int(est.tree_count_)==int(param["rounds"]) and est.feature_names_==features,"CatBoost rounds or features differ")
        return [est.predict(v) for v in xh],dict(rounds=int(est.tree_count_))
    enc=encoder(x)
    xfit=enc.fit_transform(x).tocsc()
    test=[enc.transform(v).tocsr() for v in xh]
    if model=="RF":
        from sklearn.ensemble import RandomForestRegressor
        est=RandomForestRegressor(**param,random_state=seed,n_jobs=threads)
    else:
        from sklearn.linear_model import LinearRegression
        est=LinearRegression(tol=1e-9)
    est.fit(xfit,y)
    return [est.predict(v) for v in test],{}

def hierarchical(train,held,features):
    from scipy import sparse
    from scipy.linalg import qr
    from scipy.optimize import minimize_scalar
    x=train[features]
    enc=encoder(x)
    f=enc.fit_transform(x).tocsr()
    nobs=len(f.toarray()) if False else f.shape[0]
    X=sparse.hstack([np.ones((nobs,1)),f],format="csr")
    gram=(X.T@X).toarray()
    _,R,piv=qr(gram,mode="economic",pivoting=True)
    rank=int(np.count_nonzero(np.abs(np.diag(R))>abs(R[0,0])*1e-11))
    check(rank>0,"Rank zero")
    X=X[:,piv[:rank]]
    codes,names=pd.factorize(train.eventlocation,sort=True)
    g=sparse.csr_matrix((np.ones(nobs),(codes,np.arange(nobs))),shape=(len(names),nobs))
    n=np.bincount(codes)
    y=train.finishtime.to_numpy()
    sx=(g@X).toarray()
    sy=g@y
    xx=(X.T@X).toarray()
    yy=y@y
    xy=X.T@y
    df=nobs-rank
    def profile(ratio,return_fit=False):
        w=ratio/(1+ratio*n)
        info=xx-sx.T@(w[:,None]*sx)
        rhs=xy-sx.T@(w*sy)
        beta=np.linalg.solve(info,rhs)
        var=(yy-w@(sy**2)-rhs@beta)/df
        value=df*np.log(var)+np.log1p(ratio*n).sum()+np.linalg.slogdet(info)[1]
        return (beta,var,w) if return_fit else value
    fit=minimize_scalar(lambda x:profile(np.exp(x)),bounds=(-24,10),method="bounded",options={"xatol":1e-8})
    check(fit.success,"REML convergence")
    ratio=float(np.exp(fit.x)) if fit.fun<profile(0) else 0.
    beta,var,w=profile(ratio,True)
    effects=pd.Series(w*(sy-sx@beta),index=names)
    out=[]
    for v in held:
        M=sparse.hstack([np.ones((len(v),1)),enc.transform(v[features])],format="csr")[:,piv[:rank]]
        out.append(M@beta+v.eventlocation.map(effects).fillna(0).to_numpy())
    return out,dict(converged=True,group_variance_seconds2=float(var*ratio),residual_variance_seconds2=float(var),rank=rank)

def medians(train,held,cp):
    known=lambda frame:frame[CP[cp]].sum(axis=1).to_numpy()
    fit=train.assign(rem=train.finishtime-known(train))
    result=[]
    for r in held:
        base=np.full(len(r),float(fit.rem.median()))
        for group in [["gender"],["gender","agegroup"]]:
            agg=fit.groupby(group).rem.agg(["median","size"]).query("size >= 30").reset_index()
            v=r[group].merge(agg,on=group,how="left",validate="many_to_one")["median"]
            base=np.where(v.notna(),v,base)
        result.append({"B0":np.full(len(r),fit.finishtime.median()),"B2":known(r)+base})
        if cp=="C0": result[-1]["B1"]=result[-1]["B2"].copy()
    return result

def pieces(step,period,cp,model,family,seed,q=""):
    return CACHE/step/f"{period}_{cp}_{model}_{family}_{seed}{('_'+q) if q else ''}.parquet"

def persist(step,period,cp,model,family,seed,q,held,values,params,extra,seconds,train_id=None):
    path=pieces(step,period,cp,model,family,seed,q)
    side=path.with_suffix(".json")
    pieces_=[]
    for role,d,v in zip(("calibration","test"),held,values,strict=True):
        check(np.isfinite(v).all() and len(v)==len(d),"Invalid predictions")
        pieces_.append(d[KEY+["eventlocation"]].assign(evaluation=period,role=role,checkpoint=cp,model=model,
                       family=family,seed=seed,quantile=q,raw_tier=d["tier_"+period],pred_finish_seconds=v))
    pred=pd.concat(pieces_,ignore_index=True)
    atomic(path,pred)
    disk=pd.read_parquet(path)
    check(disk.equals(pred),"Saved predictions changed")
    # Actual labels enter only after the unlabelled predictions have been persisted.
    scores={}
    for role,d in zip(("calibration","test"),held,strict=True):
        got=disk.loc[disk.role.eq(role)]
        check(got.resultid.is_unique and got[KEY].reset_index(drop=True).equals(d[KEY]),"Wrong prediction keys")
        check(math.isfinite(float(d.finishtime.min())) and float(d.finishtime.min())>0,"Invalid actual")
        check(got.eventlocation.reset_index(drop=True).equals(d.eventlocation),"Wrong location")
        e=got.pred_finish_seconds.to_numpy()-d.finishtime.to_numpy()
        scores[role]=dict(rows=len(d),races=d.raceid.nunique(),id_sha256=ids(d),mae_minutes=float(np.abs(e).mean()/60))
    doc=dict(lock_sha256=sha(LOCK),file_sha256=sha(path),period=period,checkpoint=cp,model=model,family=family,
             seed=seed,quantile=q,parameters=params,features=cols(family,cp) if family in FEATURE else CP[cp],
             units="seconds",fit_id_sha256=train_id,seconds=seconds,extra=extra,scores=scores)
    atomic(side,doc)
    log(f"{step} {period} {cp} {model} {family} {q} seed {seed} test MAE {scores['test']['mae_minutes']:.6f} ({seconds:.1f}s)")
    return path

def get_cache(path,params,fit):
    side=path.with_suffix(".json")
    if path.exists() and side.exists():
        old=js(side)
        check(old["lock_sha256"]==sha(LOCK) and old["file_sha256"]==sha(path) and old["parameters"]==params
              and old["fit_id_sha256"]==ids(fit),f"Cache mismatch: {path}")
        return True
    return False

def model_trial(step,p,c,m,f,s,q,fit,held,cfg,threads):
    dest=pieces(step,p,c,m,f,s,q)
    params=cfg["quantile"][c][q] if q else cfg["cb_point"][c] if m=="CB_point" else (
           cfg["rf_fixed"] if m=="RF_fixed" else cfg["rf_tuned"][c]["params"] if m=="RF_tuned" else
           {"optimizer":"profile_REML_exact","group":"eventlocation"} if m=="Hier" else {"tol":1e-9})
    if get_cache(dest,params,fit):
        return dest
    start=time.perf_counter()
    features=cols(f,c)
    if m=="Hier":
        values,extra=hierarchical(fit,held,features)
    elif m=="LR_name":
        # Same F3 one-hot design and intercept as LR; save the identical paired opponent explicitly.
        other=pieces(step,p,c,"LR",f,s,q)
        check(other.is_file(),"Missing equivalent LR F3")
        disk=pd.read_parquet(other)
        values=[disk.loc[disk.role.eq(r),"pred_finish_seconds"].to_numpy() for r in ("calibration","test")]
        extra={"source":str(other),"reason":"Identical F3 one-hot linear regression"}
    else:
        kind="RF" if m.startswith("RF") else "CatBoost" if m in ("CB_point","CB_quantile") else "LR"
        values,extra=eval_train(fit,held,features,kind,s,params,threads,alpha=Q[q] if q else None)
    return persist(step,p,c,m,f,s,q,held,values,params,extra,time.perf_counter()-start,ids(fit))

def gate(m,cfg,threads):
    file=OUT/"first_combination_gate.json"
    fit,cal,test=pick(m,"I")
    path=model_trial("V26","I","C0","CB_point","F3",42,"",fit,(cal,test),cfg,threads)
    info=js(path.with_suffix(".json"))
    rows=pd.read_parquet(path)
    check(info["parameters"]==cfg["cb_point"]["C0"] and info["features"]==cols("F3","C0"),"First gate configuration")
    check(info["units"]=="seconds" and rows.checkpoint.eq("C0").all() and rows.seed.eq(42).all(),"First gate units or checkpoint")
    calib=rows.loc[rows.role.eq("calibration")]
    held=rows.loc[rows.role.eq("test")]
    check(info["fit_id_sha256"]==cfg["sample_ids"]["I"]["fit"]["sha256"],"First gate fit set")
    check(info["scores"]["test"]["id_sha256"]==cfg["sample_ids"]["I"]["test"]["sha256"],"First gate test set")
    check(info["scores"]["calibration"]["id_sha256"]==cfg["sample_ids"]["I"]["calibration"]["sha256"],"First gate calibration set")
    legacy=legacy_group("I","C0","CatBoost_ref")
    both=test[KEY+["finishtime"]].merge(legacy[KEY+["actual_finish_seconds"]],on=KEY,validate="one_to_one",how="outer",indicator=True)
    check(len(both)==125912 and both._merge.eq("both").all() and np.array_equal(both.finishtime,both.actual_finish_seconds),
          "First gate: legacy independent truth differs")
    for g,d in [(calib,cal),(held,test)]:
        check(g[KEY].reset_index(drop=True).equals(d[KEY]) and g.raw_tier.reset_index(drop=True).equals(d.tier_I),"First gate keys or tier")
        check(g.pred_finish_seconds.between(1000,150000).all(),"First gate scale is inconsistent with seconds")
    atomic(file,dict(passed=True,combination="I/C0/F3/CatBoost point/42",metadata=info,truth_check="125912 labels exactly match Khuê",
                     prediction_file=str(path),lock_sha256=sha(LOCK)))
    log("FIRST GATE PASSED")
    return path

def legacy_group(p,c,m):
    return pq.read_table(LOCK_FILES["legacy"],filters=[("split","=",p),("checkpoint","=",c),("model","=",m)]).to_pandas()

def baseline(m,cfg):
    checks=[]
    legacy_manifest=pd.read_parquet(LOCK_FILES["legacy_manifest"])
    for p,c in itertools.product(PERIODS,CP):
        fit,cal,test=pick(m,p)
        fit_roles=legacy_manifest.loc[legacy_manifest["split_"+p].eq("fit")]
        fit_ok=ids(fit_roles)==ids(fit)
        vals=medians(fit,(cal,test),c)
        for model in vals[0]:
            prior=legacy_group(p,c,model)
            full=prior.set_index("resultid")
            id_ok=prior.resultid.is_unique and ids(prior)==ids(test)
            truth=id_ok and np.array_equal(full.loc[test.resultid,"actual_finish_seconds"],test.finishtime)
            delta=float(np.max(np.abs(full.loc[test.resultid,"pred_finish_seconds"]-vals[1][model]))) if id_ok else None
            version="reused_v1pkg" if fit_ok and id_ok and truth and delta==0 else "recomputed_v2"
            val=[v[model] for v in vals]
            if version=="reused_v1pkg":
                val[-1]=full.loc[test.resultid,"pred_finish_seconds"].to_numpy()
            if model=="B2":
                checks.append(dict(evaluation=p,checkpoint=c,fit_ids_equal=fit_ok,test_ids_equal=id_ok,actual_equal=truth,
                                   max_delta_seconds=delta,test_rows=len(test),test_races=test.raceid.nunique(),provenance=version))
            params={"rule":model,"minimum_group":30}
            dest=pieces("V25a",p,c,model,"baseline",0)
            if not get_cache(dest,params,fit):
                persist("V25a",p,c,model,"baseline",0,"",(cal,test),val,params,{"test_provenance":version},0.,ids(fit))
    atomic(OUT/"b2_check.csv",pd.DataFrame(checks))

def jobs(step):
    for p,c in itertools.product(PERIODS,CP):
        if step=="V25":
            for m,f,ss in [("LR","F3",[42]),("LR_name","F3",[42]),("OLS","F2",[42]),("Hier","F2",[42]),
                            ("RF_fixed","F3",SEEDS),("RF_tuned","F3",SEEDS)]:
                for s in ss: yield p,c,m,f,s,""
        if step=="V26":
            for f,s in itertools.product(("F3","F2"),SEEDS):
                yield p,c,"CB_point",f,s,""
        if step in ("V27","V31_extra"):
            for q,s in itertools.product(Q,SEEDS):
                if (step=="V27" and (q=="q50" or s==42)) or (step=="V31_extra" and q!="q50" and s!=42):
                    yield p,c,"CB_quantile","F3",s,q

def fit_group(step,m,cfg,threads):
    paths=[]
    for p,c,name,family,seed,q in jobs(step):
        fit,cal,test=pick(m,p)
        paths.append(model_trial(step,p,c,name,family,seed,q,fit,(cal,test),cfg,threads))
    return paths

def combine(paths,target):
    tmp=target.with_suffix(".tmp")
    writer=None
    try:
        for path in paths:
            table=pq.read_table(path)
            if writer is None: writer=pq.ParquetWriter(tmp,table.schema,compression="zstd")
            writer.write_table(table)
    finally:
        if writer: writer.close()
    check(writer is not None,"Empty prediction group")
    tmp.replace(target)

def core_steps(step,m,cfg,threads):
    if step=="V25":
        baseline(m,cfg)
        paths=sorted((CACHE/"V25a").glob("*.parquet"))+fit_group(step,m,cfg,threads)
        combine(paths,OUT/"pred_locked_a.parquet")
    if step=="V26":
        combine(fit_group(step,m,cfg,threads),OUT/"pred_locked_catboost.parquet")
    if step=="V27":
        combine(fit_group(step,m,cfg,threads),OUT/"pred_locked_quantile.parquet")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["lock","gate"])
    p.add_argument("--threads",type=int,default=6)
    a=p.parse_args()
    for path in (OUT,CACHE,LOG):path.mkdir(parents=True,exist_ok=True)
    m=load_sample()
    if a.command=="lock":
        if LOCK.exists():
            verify_lock()
        else:
            create_lock(m)
        state("V24","complete","Locked inputs, windows, features, configurations and score rules verified.")
    else:
        cfg=verify_lock()
        try:
            gate(m,cfg,a.threads)
        except Exception as exc:
            incident("V26 first gate",OUT/"first_combination_gate.json",str(exc),"No expansion to other test combinations.","Review evidence before retry.")
            raise


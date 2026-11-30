from locked_eval import *
from score_locked import point, metrics

V19_GRID=[dict(depth=d,learning_rate=l,l2_leaf_reg=r) for d,l,r in itertools.product([4,6,8],[.03,.08],[3,10])]

def group_fit_cached(step,tag,train,test,features,model,param,threads,y=None,known=None,cal=None):
    path=CACHE/step/(tag+".parquet")
    side=path.with_suffix(".json")
    fit_hash=ids(train)
    test_hash=ids(test)
    held=[test] if cal is None else [cal,test]
    roles=["test"] if cal is None else ["calibration","test"]
    spec=dict(lock_sha256=sha(LOCK),fit_ids=fit_hash,test_ids=test_hash,features=features,
              model=model,params=param,seed=42,calibration_ids=ids(cal) if cal is not None else None)
    if path.exists() and side.exists():
        cached=js(side)
        check(cached["spec"]==spec and cached["sha256"]==sha(path),f"Mismatched cache {path}")
        d=pd.read_parquet(path)
        out=d.loc[d.role.eq("test")]
        check(out[KEY].reset_index(drop=True).equals(test[KEY]),f"Wrong test IDs {path}")
        return out.pred_seconds.to_numpy(),out.target_prediction_seconds.to_numpy()
    start=time.perf_counter()
    val,_=eval_train(train,held,features,model,42,param,threads,y=y)
    estimate=val[-1]+known if known is not None else val[-1]
    frames=[]
    for role,df,raw in zip(roles,held,val,strict=True):
        v=estimate if role=="test" else raw
        check(len(raw)==len(df) and np.isfinite(raw).all(),f"Bad predictions at {tag}")
        frames.append(df[KEY].assign(role=role,pred_seconds=v,target_prediction_seconds=raw))
    atomic(path,pd.concat(frames,ignore_index=True))
    atomic(side,dict(spec=spec,sha256=sha(path),seconds=time.perf_counter()-start))
    log(f"{step} {tag}: fit {len(train)} rows; scored {len(test)} rows")
    return estimate,val[-1]

def tune_catboost(folds,cp,threads,step,case,label="finishtime"):
    from catboost import CatBoostRegressor
    trials=[]
    features=cols("F3",cp)
    for i,p in enumerate(V19_GRID):
        for fold,fit,val in folds:
            path=CACHE/step/"tuning"/f"{case}_{cp}_{i}_{fold}.json"
            stamp=dict(lock_sha256=sha(LOCK),fit_ids=ids(fit),val_ids=ids(val),params=p,label=label)
            if path.exists():
                row=js(path)
                check(row["stamp"]==stamp,f"Wrong tuning cache {path}")
                trials.append(row)
                continue
            start=time.perf_counter()
            model=CatBoostRegressor(**p,iterations=2000,loss_function="RMSE",eval_metric="MAE",thread_count=threads,
                                    random_seed=42,allow_writing_files=False,verbose=False)
            model.fit(fit[features],fit[label],cat_features=[f for f in features if f in CAT],
                      eval_set=(val[features],val[label]),early_stopping_rounds=100,use_best_model=True)
            score=float(np.abs(model.predict(val[features])-val[label]).mean()/60)
            row=dict(trial=i,fold=fold,checkpoint=cp,case=case,rounds=int(model.tree_count_),mae_minutes=score,
                     fit_rows=len(fit),validation_rows=len(val),fit_races=fit.raceid.nunique(),validation_races=val.raceid.nunique(),
                     seconds=time.perf_counter()-start,stamp=stamp)
            atomic(path,row)
            trials.append(row)
            log(f"{step} tuning {case}/{cp}/{fold}/{i}: {score:.5f} ({row['seconds']:.1f}s)")
    t=pd.DataFrame(trials)
    check(len(t)==24,"Expected 12 configurations × two folds")
    t["depth"]=t.trial.map(lambda i:V19_GRID[i]["depth"])
    t["learning_rate"]=t.trial.map(lambda i:V19_GRID[i]["learning_rate"])
    t["l2_leaf_reg"]=t.trial.map(lambda i:V19_GRID[i]["l2_leaf_reg"])
    mean=t.groupby("trial").mae_minutes.mean()
    minimum=float(mean.min())
    selected=min([i for i,v in mean.items() if v-minimum<.1],
                 key=lambda i:(V19_GRID[i]["depth"],-V19_GRID[i]["l2_leaf_reg"],V19_GRID[i]["learning_rate"],mean[i]))
    rounds=int(np.floor(np.median(t.loc[t.trial.eq(selected),"rounds"])+.5))
    t["selected"]=t.trial.eq(selected)
    return {"params":V19_GRID[selected],"rounds":rounds,"trial":int(selected)},t.drop(columns="stamp")

def compare_branch(rows,period,cp,test,target,first,other,baseline_name,branch_name):
    for scope,k in [("main",np.ones(len(test),dtype=bool)),("drop144",~test.flag_inconsistent144.to_numpy())]:
        if scope=="drop144" and period=="I":continue
        a=(first[k]-target[k])/60
        b=(other[k]-target[k])/60
        rows.append(dict(evaluation=period,checkpoint=cp,sample=scope,role="test",rows=int(k.sum()),races=test.loc[k].raceid.nunique(),
                         direct_model=branch_name,counterpart=baseline_name,mae_direct_minutes=float(np.abs(a).mean()),
                         mae_counterpart_minutes=float(np.abs(b).mean()),
                         delta_mae_minutes=float(np.mean(np.abs(a)-np.abs(b))),id_sha256=ids(test.loc[k])))

def remaining(m,cfg,threads):
    rows=[]; paths=[]
    for p,c in itertools.product(PERIODS,("C1","C2")):
        fit,cal,test=pick(m,p)
        S=lambda d:d[CP[c]].sum(axis=1).to_numpy()
        y=fit.finishtime.to_numpy()-S(fit)
        direct,remainder=group_fit_cached("V35",f"{p}_{c}_R",fit,test,cols("F3",c),"CatBoost",cfg["cb_point"][c],
                                          threads,y=y,known=S(test),cal=cal)
        check(np.allclose(direct-remainder,S(test),rtol=0,atol=1e-9),"V35 known time added incorrectly")
        original=point(p,c,"CB_point",test,only_seed=42)[0]
        check(len(direct)==len(original),"V35 test sample mismatch")
        compare_branch(rows,p,c,test,test.finishtime.to_numpy(),direct,original,"V26 CatBoost FinishTime seed42","CatBoost R_t seed42")
        # Recover calibration predictions from the identical fit used for test.
        both=pd.read_parquet(CACHE/"V35"/f"{p}_{c}_R.parquet")
        cal_remainder=both.loc[both.role.eq("calibration"),"target_prediction_seconds"].to_numpy()
        cal_direct=S(cal)+cal_remainder
        for role,frame,d,r in [("calibration",cal,cal_direct,cal_remainder),("test",test,direct,remainder)]:
            save=CACHE/"V35_output"/f"{p}_{c}_{role}.parquet"
            atomic(save,frame[KEY].assign(evaluation=p,checkpoint=c,role=role,seed=42,known_seconds=S(frame),
                    pred_r_seconds=r,pred_finish_seconds=d,actual_finish_seconds=frame.finishtime))
            paths.append(save)
    combine(paths,OUT/"pred_v35_r_t.parquet")
    atomic(OUT/"rq_e3_rt.csv",pd.DataFrame(rows))

def runtime(m,cfg,threads):
    valid=lambda d: d.loc[np.isfinite(d.runtime)&d.runtime.gt(0)].reset_index(drop=True)
    dev=[(f,valid(m.loc[m[f].eq("fit")]),valid(m.loc[m[f].eq("validation")])) for f in ("D1","D2")]
    branch=OUT/"v36_branch_lock.json"
    if branch.exists():
        chosen=js(branch)
        check(chosen["parent_sha256"]==sha(LOCK),"V36 branch lock mismatch")
        params=chosen["selected"]
    else:
        params,tune=tune_catboost(dev,"C2",threads,"V36","runtime","runtime")
        atomic(OUT/"v36_runtime_tuning.csv",tune)
        atomic(branch,dict(parent_sha256=sha(LOCK),selected=params,training_seed=42,criterion="MAE RunTime on D1/D2",target="RunTime positive finite seconds"))
    rows=[]; wanted=[]; cover=[]
    for p in PERIODS:
        fit,cal,test=pick(m,p)
        fit0,cal0,test0=map(valid,(fit,cal,test))
        for role,original,subset in [("fit",fit,fit0),("calibration",cal,cal0),("test",test,test0)]:
            cover.append(dict(evaluation=p,role=role,checkpoint="C2",total_rows=len(original),valid_rows=len(subset),
                              valid_races=subset.raceid.nunique(),valid_share=len(subset)/len(original),source="; ".join(sorted(subset.source.unique()))))
        direct,_=group_fit_cached("V36",f"{p}_C2_run",fit0,test0,cols("F3","C2"),"CatBoost",params,
                                   threads,y=fit0.runtime.to_numpy(),cal=cal0)
        original=point(p,"C2","CB_point",test,only_seed=42)[0]
        idx=pd.Series(np.arange(len(test)),index=test.resultid).loc[test0.resultid].to_numpy()
        other=original[idx]-test0[CP["C2"]].sum(axis=1).to_numpy()
        compare_branch(rows,p,"C2",test0,test0.runtime.to_numpy(),direct,other,"V26 FinishTime − SwimTime − BikeTime",
                       "Direct RunTime CatBoost seed42")
        out=CACHE/"V36_output"/f"{p}_C2_test.parquet"
        atomic(out,test0[KEY].assign(evaluation=p,checkpoint="C2",role="test",seed=42,
              pred_run_seconds=direct,pred_derived_seconds=other,actual_run_seconds=test0.runtime))
        wanted.append(out)
    combine(wanted,OUT/"pred_v36_runtime.parquet")
    atomic(OUT/"rq_runtime.csv",pd.DataFrame(rows))
    atomic(OUT/"runtime_label_coverage.csv",pd.DataFrame(cover))

def availability(m,cfg):
    from_raw=csv(LOCK_FILES["raw_results"],usecols=["resultid","raceid","athleteid","swimtime","biketime","finishtime"])
    a=csv(LOCK_FILES["raw_athletes"],usecols=["athleteid","gender","agegroup","ageband","athletetype","countryiso"])
    r=csv(LOCK_FILES["raw_races"],usecols=["raceid","eventlocation","eventyear"])
    eligible=from_raw.merge(a,on="athleteid",validate="many_to_one").merge(r,on="raceid",validate="many_to_one")
    for label in ("swimtime","biketime","finishtime"):
        eligible[label]=pd.to_numeric(eligible[label],errors="coerce")
    codes=js(LOCK_FILES["legacy_config"])["agegroups"]
    eligible=eligible.loc[eligible.gender.isin(["M","F"])&eligible.agegroup.isin(codes)&
                           eligible.athletetype.eq("Age-Group")&np.isfinite(eligible.finishtime)&eligible.finishtime.gt(0)]
    eligible=eligible.assign(countryiso=eligible.countryiso.replace("","__MISSING__")).sort_values("resultid")
    excluded=set(m.loc[~m.main_scoring_eligible,"resultid"])
    pop={"C0":eligible,"C1":eligible.loc[np.isfinite(eligible.swimtime)&eligible.swimtime.gt(0)]}
    q=pop["C1"]
    pop["C2"]=q.loc[np.isfinite(q.biketime)&q.biketime.gt(0)&q.finishtime.gt(q.swimtime+q.biketime)]
    frames={}
    for p,c in itertools.product(PERIODS,CP):
        d=pop[c]
        d=d.loc[~d.resultid.isin(excluded)]
        tables=tuple(d.loc[d.eventyear.between(*PERIODS[p][role])].reset_index(drop=True) for role in ("fit","calibration","test"))
        fit,cal,test=tables
        same=pick(m,p)
        check(all(set(x.resultid)<=set(y.resultid) for x,y in zip(same,tables,strict=True)),"Availability excludes main samples")
        frames[p,c]=tables
    return frames

def robustness(m,cfg,threads):
    from sklearn.model_selection import GroupKFold
    r=[]; distributions=[]; assignments=[]; tuning=[]; history=[]
    def summarize(case,p,c,split_seed,model,fit,cal,test,values,origin):
        e=(values-test.finishtime.to_numpy())/60
        r.append(dict(case=case,evaluation=p,checkpoint=c,split_seed=split_seed,training_seed=42,role="test",model=model,
                  fit_rows=len(fit),fit_races=fit.raceid.nunique(),calibration_rows=len(cal),calibration_races=cal.raceid.nunique(),
                  id_sha256=ids(test),provenance=origin,**metrics(test,e[None,:])))
        for year in sorted(test.eventyear.unique()):
            k=test.eventyear.eq(year).to_numpy()
            history.append(dict(case=case,evaluation=p,checkpoint=c,split_seed=split_seed,model=model,role="test",year=year,
                                source="Kaggle" if year<=2020 else "Endurance",**metrics(test.loc[k],e[k][None,:])))
    def evaluate(case,p,c,ss,fit,cal,test,cb):
        check(not (set(fit.raceid)&set(cal.raceid) or set(fit.raceid)&set(test.raceid) or set(cal.raceid)&set(test.raceid)),
              f"Race leakage in {case}/{p}/{c}")
        baseline=medians(fit,[test],c)[0]["B2"]
        summarize(case,p,c,ss,"B2",fit,cal,test,baseline,"refit baseline")
        for name,kind,params in [("CB_point","CatBoost",cb),("RF_fixed","RF",cfg["rf_fixed"])]:
            out,_=group_fit_cached("V34",f"{case}_{p}_{c}_{ss}_{name}",fit,test,cols("F3",c),kind,params,threads,cal=cal)
            summarize(case,p,c,ss,name,fit,cal,test,out,"refit")
    def dist(case,p,seed,blocks):
        for role,block in zip(("fit","calibration","test"),blocks,strict=True):
            for year,g in block.groupby("eventyear"):
                distributions.append(dict(case=case,evaluation=p,split_seed=seed,role=role,
                                          year=int(year),rows=len(g),races=g.raceid.nunique()))
    d=m.loc[m.eventyear.le(2020)&m.main_scoring_eligible].sort_values("resultid")
    gs=np.array(sorted(d.raceid.unique()))
    n=len(gs)
    for s in cfg["V34"]["random_seeds"]:
        rng=np.random.default_rng(s)
        perm=rng.permutation(gs)
        a,b=int(.7*n),int(.7*n)+int(.15*n)
        blocks=[d.loc[d.raceid.isin(group)].reset_index(drop=True) for group in (perm[:a],perm[a:b],perm[b:])]
        dist("random70", "I",s,blocks)
        for role,group in zip(("fit","calibration","test"),(perm[:a],perm[a:b],perm[b:]),strict=True):
            assignments.extend(dict(case="random70",evaluation="I",split_seed=s,role=role,raceid=int(g)) for g in group)
        fit,cal,test=blocks
        nested=[(f"N{i}",fit.iloc[fit_i].reset_index(drop=True),fit.iloc[val_i].reset_index(drop=True))
                for i,(fit_i,val_i) in enumerate(GroupKFold(n_splits=2).split(fit,groups=fit.raceid),1)]
        for c in CP:
            params,table=tune_catboost(nested,c,threads,"V34",f"random{s}")
            tuning.append(table.assign(outer_split_seed=s,refit_rounds=params["rounds"]))
            atomic(OUT/"robustness_tuning.csv",pd.concat(tuning,ignore_index=True))
            evaluate("random70","I",c,s,fit,cal,test,params)
            atomic(OUT/"robustness_partial.csv",pd.DataFrame(r))
    names=np.array(sorted(m.eventlocation.unique()))
    perm=np.random.default_rng(cfg["V34"]["name_holdout_seed"]).permutation(names)
    chunks=np.array_split(perm,cfg["V34"]["name_groups"])
    atomic(OUT/"name_holdout_groups.csv",pd.DataFrame([(i+1,str(name)) for i,chunk in enumerate(chunks) for name in chunk],
                                                   columns=["group","eventlocation"]))
    for p in PERIODS:
        f0,c0,t0=pick(m,p)
        for g,group in enumerate(chunks,1):
            fit=f0.loc[~f0.eventlocation.isin(group)].reset_index(drop=True)
            cal=c0.loc[~c0.eventlocation.isin(group)].reset_index(drop=True)
            test=t0.loc[t0.eventlocation.isin(group)].reset_index(drop=True)
            if not len(test):
                incident("V34",OUT/"name_holdout_groups.csv",f"{p} group {g} has zero test rows","No score in this group","Report group counts")
                continue
            check(set(test.eventlocation).isdisjoint(set(fit.eventlocation)|set(cal.eventlocation)),"Name holdout leaked")
            dist("name_holdout",p,g,(fit,cal,test))
            for c in CP:
                evaluate("name_holdout",p,c,g,fit,cal,test,cfg["cb_point"][c])
                atomic(OUT/"robustness_partial.csv",pd.DataFrame(r))
    while True:
        states={name:js(LOG/"steps"/f"{name}.json")["status"] for name in ("V25","V26")
                if (LOG/"steps"/f"{name}.json").exists()}
        if all(states.get(name)=="complete" for name in ("V25","V26")):
            break
        check(not ({"blocked","failed"}&set(states.values())),"V34 re-score waits for valid V25/V26 outputs")
        log(f"V34 completed independent random/name holdouts; waiting for locked reference outputs: {states}")
        time.sleep(30)
    for (p,c),(fit,cal,test) in availability(m,cfg).items():
        locked=pick(m,p)
        dist("availability",p,42,(fit,cal,test))
        if all(ids(x)==ids(y) for x,y in zip((fit,cal,test),locked,strict=True)):
            for model in ("B2","RF_fixed","CB_point"):
                v=point(p,c,model,test,only_seed=42 if model!="B2" else None)[0]
                summarize("availability",p,c,42,model,fit,cal,test,v,"re-score: IDs identical")
        else:
            evaluate("availability",p,c,42,fit,cal,test,cfg["cb_point"][c])
        atomic(OUT/"robustness_partial.csv",pd.DataFrame(r))
    for p,c in itertools.product(PERIODS,CP):
        fit,cal,test=pick(m,p)
        for model in ("B2","RF_fixed","CB_point"):
            v=point(p,c,model,test,only_seed=42 if model!="B2" else None)[0]
            summarize("locked_time",p,c,42,model,fit,cal,test,v,"reuse official seed42")
    frame=pd.DataFrame(r)
    random=frame.loc[frame.case.eq("random70")]
    check(random.groupby(["checkpoint","model"]).size().eq(5).all(),"Expected five random split results")
    mean=random.groupby(["checkpoint","model"],as_index=False).mae_minutes.agg(mean_mae_minutes="mean",sd_mae_minutes="std")
    ref=frame.loc[frame.case.eq("locked_time")&frame.evaluation.eq("I"),["checkpoint","model","mae_minutes"]]
    mean=mean.merge(ref.rename(columns={"mae_minutes":"time_I_mae_minutes"}),on=["checkpoint","model"],validate="one_to_one")
    mean["random_minus_time_I"]=mean.mean_mae_minutes-mean.time_I_mae_minutes
    atomic(OUT/"robustness.csv",frame)
    atomic(OUT/"robustness_random_summary.csv",mean)
    atomic(OUT/"robustness_year_source.csv",pd.DataFrame(history))
    atomic(OUT/"robustness_split_distribution.csv",pd.DataFrame(distributions))
    atomic(OUT/"robustness_random_assignments.csv",pd.DataFrame(assignments))


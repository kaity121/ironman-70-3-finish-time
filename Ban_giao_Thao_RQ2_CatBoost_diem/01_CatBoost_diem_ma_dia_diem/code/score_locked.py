from locked_eval import *

POINT={"B0":("V25a","baseline",[0]),"B1":("V25a","baseline",[0]),"B2":("V25a","baseline",[0]),
       "LR":("V25","F3",[42]),"LR_name":("V25","F3",[42]),"OLS":("V25","F2",[42]),"Hier":("V25","F2",[42]),
       "RF_fixed":("V25","F3",SEEDS),"RF_tuned":("V25","F3",SEEDS),"CB_point":("V26","F3",SEEDS),
       "CB_F2":("V26","F2",SEEDS),"q50":("V27","F3",SEEDS)}

def get_vec(path,d,role):
    got=pq.read_table(path,columns=KEY+["role","pred_finish_seconds"],filters=[("role","=",role)]).to_pandas()
    check(got[KEY].reset_index(drop=True).equals(d[KEY]),f"Prediction keys: {path}/{role}")
    v=got.pred_finish_seconds.to_numpy()
    check(np.isfinite(v).all(),f"Nonfinite predictions: {path}")
    return v

def expected_jobs():
    for p,c in itertools.product(PERIODS,CP):
        for name in ["B0","B2"]+(["B1"] if c=="C0" else []):
            yield "V25a",p,c,name,"baseline",0,""
    for step in ("V25","V26","V27"):
        for spec in jobs(step):
            yield step,*spec

def validate(m,cfg):
    table=[]
    locked={p:pick(m,p) for p in PERIODS}
    for step,p,c,name,f,s,q in expected_jobs():
        fit,cal,test=locked[p]
        path=pieces(step,p,c,name,f,s,q)
        info=js(path.with_suffix(".json"))
        check(info["lock_sha256"]==sha(LOCK) and info["file_sha256"]==sha(path),f"File integrity {path}")
        check(info["fit_id_sha256"]==cfg["sample_ids"][p]["fit"]["sha256"],f"Fit ID {path}")
        check((info["period"],info["checkpoint"],info["model"],info["family"],info["seed"],info["quantile"],info["units"])==
              (p,c,name,f,s,q,"seconds"),f"Tuple mismatch {path}")
        for role,d in [("calibration",cal),("test",test)]:
            disk=pq.read_table(path,filters=[("role","=",role)]).to_pandas()
            check(disk.resultid.is_unique and disk[KEY].reset_index(drop=True).equals(d[KEY]),f"Keys {path}/{role}")
            check(disk.eventlocation.reset_index(drop=True).equals(d.eventlocation),f"Names {path}/{role}")
            check(disk.raw_tier.reset_index(drop=True).equals(d["tier_"+p]),f"Tiers {path}/{role}")
            check(ids(d)==cfg["sample_ids"][p][role]["sha256"],f"ID not locked {path}/{role}")
            actual=d.finishtime.to_numpy()
            check(np.isfinite(actual).all() and np.isfinite(disk.pred_finish_seconds).all(),f"Nonfinite {path}/{role}")
            error=np.abs(disk.pred_finish_seconds.to_numpy()-actual).mean()/60
            check(np.isclose(error,info["scores"][role]["mae_minutes"],rtol=0,atol=1e-10),f"MAE recompute {path}/{role}")
            if f in FEATURE:
                base=cols(f,c)
                check(info["features"]==base,"Actual feature allowlist differs")
                if f=="F2":
                    check([x for x in cols("F3",c) if x!="eventlocation"]==base,"F2/F3 differ outside location")
            table.append(dict(evaluation=p,checkpoint=c,role=role,model=name,family=f,seed=s,quantile=q,
                              rows=len(d),races=d.raceid.nunique(),mae_minutes=float(error),test_truth="manifest finishtime",
                              id_sha256=ids(d),pred_sha256=info["file_sha256"],prediction_file=str(path)))
    frame=pd.DataFrame(table)
    check(not frame.duplicated(["evaluation","checkpoint","role","model","family","seed","quantile"]).any(),"Duplicate tuple")
    atomic(OUT/"v28_prediction_checks.csv",frame)
    labels=[]
    crossings=[]
    for p in PERIODS:
        _,cal,test=locked[p]
        for role,d in [("calibration",cal),("test",test)]:
            labels.append(d[KEY].assign(evaluation=p,role=role,actual_finish_seconds=d.finishtime,
                                        raw_tier=d["tier_"+p],flag_inconsistent144=d.flag_inconsistent144))
            for c in CP:
                bounds=np.stack([get_vec(pieces("V27",p,c,"CB_quantile","F3",42,q),d,role)
                                  for q in ("q05","q10","q90","q95")],axis=1)
                flags=(np.diff(bounds,axis=1)<0).any(axis=1)
                crossings.append(d[KEY].assign(evaluation=p,checkpoint=c,role=role,seed=42,crossed_raw=flags))
    atomic(OUT/"locked_scoring_labels.parquet",pd.concat(labels,ignore_index=True))
    atomic(OUT/"v27_quantile_crossing_flags.parquet",pd.concat(crossings,ignore_index=True))
    atomic(OUT/"check_completeness.txt",f"PASS: {len(frame)} evaluation/checkpoint/model/seed/role combinations; {frame.rows.sum():,} prediction rows. Fit/actual/units/location/ID alignment checked. V31 quantile crossing and interval checks run separately.\n")

def point(p,c,name,d,role="test",only_seed=None):
    step,f,ss=POINT[name]
    model="CB_point" if name=="CB_F2" else "CB_quantile" if name=="q50" else name
    q="q50" if name=="q50" else ""
    use=ss if only_seed is None else [only_seed]
    return np.stack([get_vec(pieces(step,p,c,model,f,s,q),d,role) for s in use])

def metrics(d,e):
    a=np.abs(e).mean(axis=0)
    per=pd.Series(a).groupby(d.raceid.to_numpy()).mean()
    return dict(rows=len(d),races=d.raceid.nunique(),mae_minutes=float(a.mean()),rmse_minutes=float(np.mean(e**2)**.5),
                bias_minutes=float(e.mean()),p90_minutes=float(np.quantile(a,.9)),equal_race_mae_minutes=float(per.mean()),
                seed_sd_mae_minutes=float(np.std(np.abs(e).mean(axis=1),ddof=1)) if len(e)>1 else 0.)

def bootstrap(d,delta,n=BOOT):
    agg=pd.DataFrame(dict(race=d.raceid.to_numpy(),year=d.eventyear.to_numpy(),delta=delta)).groupby(["year","race"]).delta.agg(["sum","size"])
    rng=np.random.default_rng(42)
    numer=np.zeros(n,dtype=float); denom=np.zeros(n,dtype=float)
    for year,g in agg.groupby(level=0):
        k=len(g)
        draws=rng.multinomial(k,np.ones(k)/k,size=n)
        numer+=draws@g["sum"].to_numpy()
        denom+=draws@g["size"].to_numpy()
    lo,hi=np.quantile(numer/denom,[.025,.975])
    return dict(delta_mae_minutes=float(delta.mean()),lo95=float(lo),hi95=float(hi),ci_contains_zero=bool(lo<=0<=hi),
                rows=len(d),races=d.raceid.nunique(),id_sha256=ids(d))

def rq1(m):
    rows=[]; years=[]; seeds=[]; pairs=[]
    models=["B0","B2","B1","LR","RF_fixed","RF_tuned","CB_point","q50","Hier"]
    for p in PERIODS:
        d=pick(m,p)[2]
        y=d.finishtime.to_numpy()
        err={}
        for c,name in itertools.product(CP,models):
            if name=="B1" and c!="C0":continue
            e=(point(p,c,name,d)-y)/60
            err[c,name]=np.abs(e).mean(axis=0)
            r=metrics(d,e)
            rows.append(dict(evaluation=p,checkpoint=c,model=name,role="test",**r))
            for yr in sorted(d.eventyear.unique()):
                k=d.eventyear.eq(yr).to_numpy()
                years.append(dict(evaluation=p,checkpoint=c,model=name,year=yr,role="test",**metrics(d.loc[k],e[:,k])))
            for s,x in zip(POINT[name][2],e,strict=True):
                seeds.append(dict(evaluation=p,checkpoint=c,model=name,seed=s,role="test",**metrics(d,x[None,:])))
        for c in CP:
            for scope,pp in [("T",T_PAIRS),("P",P_PAIRS),("B2",[(n,"B2") for n in (*T_MODELS,"Hier","RF_fixed")])]:
                for x,y in pp:
                    pairs.append(dict(evaluation=p,checkpoint=c,group=scope,left=x,right=y,
                                      **bootstrap(d,err[c,x]-err[c,y])))
        for name in ["B2","LR","RF_fixed","RF_tuned","CB_point","q50","Hier"]:
            for left,right in [("C1","C0"),("C2","C1"),("C2","C0")]:
                pairs.append(dict(evaluation=p,checkpoint=f"{left}-{right}",group="checkpoint",left=name,right=name,
                                  **bootstrap(d,err[left,name]-err[right,name])))
    results=pd.DataFrame(rows)
    atomic(OUT/"tables_rq1_final.csv",results)
    atomic(OUT/"rq1_by_year.csv",pd.DataFrame(years))
    atomic(OUT/"rq1_by_seed.csv",pd.DataFrame(seeds))
    atomic(OUT/"ci_dmae_final.csv",pd.DataFrame(pairs))
    atomic(OUT/"rq1_old_new.csv",results.loc[results.model.isin(T_MODELS)].assign(comparison="T: LR/RF_tuned/CB_point/q50 original"))

def rq2(m):
    rows=[]
    for p,c in itertools.product(PERIODS,CP):
        d=pick(m,p)[2]
        y=d.finishtime.to_numpy()
        errs={name:np.abs((point(p,c,name,d)-y)/60).mean(axis=0) for name in ("CB_point","CB_F2","Hier","LR_name","OLS")}
        for tier in ["seen_fit","calibration_only","new","unverified"]:
            k=d["tier_"+p].eq(tier).to_numpy()
            for a,b in [("CB_point","CB_F2"),("Hier","LR_name"),("Hier","OLS")]:
                subset=d.loc[k]
                row=dict(evaluation=p,checkpoint=c,raw_tier=tier,left=a,right=b,rows=int(k.sum()),races=subset.raceid.nunique())
                if row["rows"]>=200 and row["races"]>=20:
                    stats=bootstrap(subset,(errs[a]-errs[b])[k])
                    row.update(stats,mae_left_minutes=float(errs[a][k].mean()),mae_right_minutes=float(errs[b][k].mean()),
                               status="scored")
                else:
                    row["status"]="count_only"
                rows.append(row)
    r=pd.DataFrame(rows)
    check(r.loc[r.evaluation.eq("II")&r.checkpoint.eq("C2")&r.left.eq("CB_point"),"rows"].sum()==329366,"RQ2 total changed")
    atomic(OUT/"rq2_final.csv",r)

def critical(scores,coverage):
    k=math.ceil((len(scores)+1)*coverage)
    check(0<k<=len(scores),"Calibration size too small")
    return float(np.partition(scores,k-1)[k-1])

def interval_stats(lo,hi,y,coverage):
    check(np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo<=hi),"Intervals invalid")
    w=hi-lo
    score=w+2/(1-coverage)*(np.maximum(lo-y,0)+np.maximum(y-hi,0))
    return dict(coverage=float(((lo<=y)&(y<=hi)).mean()),median_width_minutes=float(np.median(w)),
                interval_score_minutes=float(score.mean()))

def intervals(m,cfg,threads):
    # Keep V27 main and V31 sensitivity fits in separate partitions.
    extra=fit_group("V31_extra",m,cfg,threads)
    check(len(extra)==48,"V31 expected 48 sensitivity fits")
    rows=[]; cross=[]; deltas=[]
    for p,c,s in itertools.product(PERIODS,CP,SEEDS):
        _,cal,test=pick(m,p)
        outputs={}
        for role,d in (("calibration",cal),("test",test)):
            qstep="V27" if s==42 else "V31_extra"
            raw=np.stack([get_vec(pieces(qstep,p,c,"CB_quantile","F3",s,q),d,role) for q in ("q05","q10","q90","q95")],axis=1)/60
            bound=np.sort(raw,axis=1)
            crossing=(np.diff(raw,axis=1)<0).any(axis=1)
            cb=point(p,c,"CB_point",d,role,only_seed=s)[0]/60
            y=d.finishtime.to_numpy()/60
            outputs[role]=(bound,cb,y,crossing)
            cross.append(dict(evaluation=p,checkpoint=c,seed=s,role=role,rows=len(d),races=d.raceid.nunique(),
                              crossed=int(crossing.sum()),crossing_rate=float(crossing.mean())))
        b0,p0,y0,_=outputs["calibration"]
        b1,p1,y1,g1=outputs["test"]
        for loidx,level in [(1,.8),(0,.9)]:
            hiidx=3-loidx
            res=critical(np.abs(y0-p0),level)
            correction=max(0.,critical(np.maximum(b0[:,loidx]-y0,y0-b0[:,hiidx]),level))
            l,h=b1[:,loidx],b1[:,hiidx]
            bounds={"Residual":(p1-res,p1+res,res),"Quantile":(l,h,0.),"CQR":(l-correction,h+correction,correction)}
            dst=test[KEY].assign(evaluation=p,checkpoint=c,seed=s,role="test",nominal=level,crossed_raw=g1)
            stats={}
            for method,(lower,upper,radius) in bounds.items():
                dst[method+"_lo_seconds"]=lower*60
                dst[method+"_hi_seconds"]=upper*60
                a=interval_stats(lower,upper,y1,level)
                stats[method]=a
                rows.append(dict(evaluation=p,checkpoint=c,seed=s,nominal=level,method=method,role="test",
                                 rows=len(test),races=test.raceid.nunique(),calibration_rows=len(cal),
                                 calibration_races=cal.raceid.nunique(),correction_minutes=radius,**a))
            atomic(CACHE/"V31_intervals"/f"{p}_{c}_{s}_{int(level*100)}.parquet",dst)
            for x,y in [("Quantile","Residual"),("CQR","Quantile")]:
                deltas.append(dict(evaluation=p,checkpoint=c,seed=s,nominal=level,left=x,right=y,
                                   rows=len(test),races=test.raceid.nunique(),**{k:stats[x][k]-stats[y][k] for k in stats[x]}))
    result=pd.DataFrame(rows)
    check(result.loc[result.seed.eq(42)].groupby("evaluation").size().to_dict()=={"I":18,"II":18},
          "Interval table must have 18 main combinations per evaluation")
    atomic(OUT/"rq3_final.csv",result.loc[result.seed.eq(42)])
    atomic(OUT/"rq3_seed_sensitivity.csv",result.loc[result.seed.ne(42)])
    atomic(OUT/"rq3_crossing_by_seed.csv",pd.DataFrame(cross))
    atomic(OUT/"rq3_method_deltas.csv",pd.DataFrame(deltas))

def sensitivity(m):
    p="II"
    d=pick(m,p)[2]
    keep=~d.flag_inconsistent144.to_numpy()
    check(int((~keep).sum())==144,"Sensitivity selection is not exactly 144")
    flag_ids=csv(LOCK_FILES["flags"])
    check(set(d.loc[~keep,"resultid"])==set(flag_ids.loc[flag_ids.flag_inconsistent144,"resultid"]),"Sensitivity flags differ from V06")
    y=d.finishtime.to_numpy()
    rows=[]; pair=[]; influences=[]; intervals=[]
    abs_err={}
    for c in CP:
        names=["B0","B2","LR","RF_fixed","RF_tuned","CB_point","CB_F2","q50","Hier","LR_name","OLS"]+(["B1"] if c=="C0" else [])
        for name in names:
            e=(point(p,c,name,d)-y)/60
            a=metrics(d,e)
            b=metrics(d.loc[keep],e[:,keep])
            rows.append(dict(evaluation=p,checkpoint=c,model=name,main_rows=a["rows"],drop144_rows=b["rows"],
                             main_races=a["races"],drop144_races=b["races"],main_mae_minutes=a["mae_minutes"],
                             drop144_mae_minutes=b["mae_minutes"],mae_change=b["mae_minutes"]-a["mae_minutes"],
                             main_rmse_minutes=a["rmse_minutes"],drop144_rmse_minutes=b["rmse_minutes"]))
            abs_err[c,name]=np.abs(e).mean(axis=0)
            se=np.mean(e**2,axis=0)
            suspect=d.loc[~keep,KEY].assign(checkpoint=c,model=name,abs_error_minutes=abs_err[c,name][~keep],squared_error_minutes2=se[~keep])
            influences.append(suspect)
        for scope,comparison in [("T",T_PAIRS),("P",P_PAIRS),("RQ2",[(x,y) for x,y in [("CB_point","CB_F2"),("Hier","LR_name"),("Hier","OLS")]]),
                                 ("B2",[(n,"B2") for n in (*T_MODELS,"Hier","RF_fixed")])]:
            for left,right in comparison:
                change=abs_err[c,left]-abs_err[c,right]
                pair.append(dict(evaluation=p,checkpoint=c,group=scope,left=left,right=right,
                                 main_delta=float(change.mean()),drop144_delta=float(change[keep].mean()),
                                 sign_changed=bool(np.sign(change.mean())!=np.sign(change[keep].mean()))))
                if scope in ("T","RQ2"):
                    influences.append(d.loc[~keep,KEY].assign(checkpoint=c,model=f"{left}-{right}",
                                     abs_error_minutes=change[~keep],squared_error_minutes2=np.nan))
        for level in (.8,.9):
            frame=pd.read_parquet(CACHE/"V31_intervals"/f"II_{c}_42_{int(level*100)}.parquet")
            check(frame[KEY].equals(d[KEY]),"Interval IDs changed")
            for method in ("Residual","Quantile","CQR"):
                lo=frame[method+"_lo_seconds"].to_numpy()/60; hi=frame[method+"_hi_seconds"].to_numpy()/60
                imain=interval_stats(lo,hi,y/60,level)
                idrop=interval_stats(lo[keep],hi[keep],y[keep]/60,level)
                intervals.append(dict(evaluation=p,checkpoint=c,seed=42,method=method,nominal=level,main_rows=len(d),
                                      drop144_rows=int(keep.sum()),main_races=d.raceid.nunique(),
                                      drop144_races=d.loc[keep,"raceid"].nunique(),
                                      **{"main_"+k:v for k,v in imain.items()},**{"drop144_"+k:v for k,v in idrop.items()}))
    for name in T_MODELS+["RF_fixed","B2","Hier"]:
        for a,b in [("C1","C0"),("C2","C1"),("C2","C0")]:
            e=abs_err[a,name]-abs_err[b,name]
            pair.append(dict(evaluation=p,checkpoint=f"{a}-{b}",group="checkpoint",left=name,right=name,
                             main_delta=float(e.mean()),drop144_delta=float(e[keep].mean()),
                             sign_changed=bool(np.sign(e.mean())!=np.sign(e[keep].mean()))))
    r=pd.DataFrame(rows)
    for c in CP:
        k=r.checkpoint.eq(c)&r.model.isin(T_MODELS)
        r.loc[k,"T_rank_changed"]=r.loc[k,"main_mae_minutes"].rank(method="min").ne(r.loc[k,"drop144_mae_minutes"].rank(method="min"))
        k=r.checkpoint.eq(c)&r.model.isin(P_MODELS)
        r.loc[k,"P_rank_changed"]=r.loc[k,"main_mae_minutes"].rank(method="min").ne(r.loc[k,"drop144_mae_minutes"].rank(method="min"))
    paired=pd.DataFrame(pair)
    paired["delta_order_changed"]=paired.groupby(["checkpoint","group"])["main_delta"].rank(method="min").ne(
        paired.groupby(["checkpoint","group"])["drop144_delta"].rank(method="min"))
    changed=bool(r.mae_change.abs().ge(.1).any() or paired.sign_changed.any() or paired.delta_order_changed.any() or
                 r.T_rank_changed.eq(True).any() or r.P_rank_changed.eq(True).any())
    atomic(OUT/"qc_sensitivity_final.csv",r)
    atomic(OUT/"qc_sensitivity_pairs.csv",paired)
    atomic(OUT/"qc_sensitivity_intervals.csv",pd.DataFrame(intervals))
    influence=pd.concat(influences,ignore_index=True)
    atomic(OUT/"qc144_influential_ids.csv",influence)
    atomic(OUT/"qc144_influential_races.csv",influence.groupby(["checkpoint","model","raceid"],as_index=False).agg(
        flagged_rows=("resultid","size"),sum_abs_or_pair_delta=("abs_error_minutes","sum"),sum_squared_error=("squared_error_minutes2","sum")))
    atomic(OUT/"qc_sensitivity_decision.json",dict(report_both=changed,excluded_from_sensitivity=144,
           max_abs_mae_change=float(r.mae_change.abs().max()),sign_changes=int(paired.sign_changed.sum()),
           pair_order_changes=int(paired.delta_order_changed.sum()),T_rank_changes=int(r.T_rank_changed.eq(True).sum()),
           P_rank_changes=int(r.P_rank_changed.eq(True).sum())))

def compare_legacy(m):
    rows=[]
    legacy_metrics=csv(KHUE/"metrics/all_models.csv")
    for p,c,(before,after) in itertools.product(PERIODS,CP,[("LR","LR"),("RF","RF_fixed"),("CatBoost_ref","CB_point")]):
        d=pick(m,p)[2]
        old=legacy_group(p,c,before)
        check(old.resultid.is_unique,"Khuê legacy duplicate predictions")
        aligned=d[KEY+["finishtime"]].merge(old[KEY+["pred_finish_seconds","actual_finish_seconds"]],on=KEY,validate="one_to_one",how="inner")
        check(len(aligned)>0 and np.array_equal(aligned.finishtime,aligned.actual_finish_seconds),"Legacy truth differs")
        new=point(p,c,after,d)
        lookup=pd.Series(np.arange(len(d)),index=d.resultid)
        order=lookup.loc[aligned.resultid].to_numpy()
        y=aligned.finishtime.to_numpy()
        old_err=np.abs(aligned.pred_finish_seconds.to_numpy()-y)/60
        full=(np.abs(new[:,order]-y)/60).mean(axis=0)
        first=np.abs(new[0,order]-y)/60
        ref=legacy_metrics.loc[legacy_metrics.split.eq(p)&legacy_metrics.checkpoint.eq(c)&legacy_metrics.model.eq(before),"mae_minutes"]
        check(len(ref)==1,"Legacy metric lookup")
        if len(aligned)==len(old):
            check(np.isclose(old_err.mean(),float(ref.iloc[0]),rtol=0,atol=1e-8),"Legacy CSV disagrees with per-record predictions")
        rows.append(dict(evaluation=p,checkpoint=c,model_legacy=before,model_locked=after,rows=len(aligned),races=aligned.raceid.nunique(),
                         same_all_ids=len(aligned)==len(old)==len(d),id_sha256=ids(aligned),legacy_mae_minutes=float(old_err.mean()),
                         locked_seed42_mae_minutes=float(first.mean()),locked_all_seed_mae_minutes=float(full.mean()),
                         **{k:v for k,v in bootstrap(aligned,full-old_err).items() if k not in ('rows','races','id_sha256')}))
    r=pd.DataFrame(rows)
    for i,row in r.iterrows():
        fit,_,test=pick(m,row.evaluation)
        r.at[i,"fit_raw_names_changed_by_strip"]=int(fit.eventlocation.ne(fit.eventlocation.str.strip()).sum())
        r.at[i,"test_raw_names_changed_by_strip"]=int(test.eventlocation.ne(test.eventlocation.str.strip()).sum())
        r.at[i,"interpretation"]="Paired from Parquet. CatBoost refit uses V19. Legacy RF and CatBoost used one seed. Raw-name strip effect is documented separately."
    atomic(OUT/"legacy_vs_locked.csv",r)
    steps=[]
    for (p,name),g in r.groupby(["evaluation","model_locked"]):
        g=g.set_index("checkpoint")
        for a,b in [("C1","C0"),("C2","C1"),("C2","C0")]:
            check(g.at[a,"id_sha256"]==g.at[b,"id_sha256"],"Legacy checkpoint delta IDs differ")
            steps.append(dict(evaluation=p,model=name,contrast=f"{a}-{b}",rows=int(g.at[a,"rows"]),races=int(g.at[a,"races"]),
                              legacy_delta=float(g.at[a,"legacy_mae_minutes"]-g.at[b,"legacy_mae_minutes"]),
                              locked_delta=float(g.at[a,"locked_all_seed_mae_minutes"]-g.at[b,"locked_all_seed_mae_minutes"])))
    atomic(OUT/"legacy_checkpoint_deltas.csv",pd.DataFrame(steps))


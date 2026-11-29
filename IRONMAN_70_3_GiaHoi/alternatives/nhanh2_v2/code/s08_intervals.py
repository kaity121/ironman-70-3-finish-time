"""M-RQ3: khoang residual / Quantile / CQR o 80% va 90%; bang 2 cu vs 2 moi (t17, t18). Tu kiem tinh day du dau vao."""
import pandas as pd, numpy as np, math, os, sys, json, config as C
from common import ci_boot
BOOT=int(os.environ.get('BOOT_INTERVAL','2000')); BOOT_PAIR=4000
cfg=json.load(open(C.K+'config/run.json')); QS=['q05','q10','q50','q90','q95']
need=[f'{C.Q}{q}_{s}_{cp}.parquet' for q in QS for s in ['I','II'] for cp in ['C0','C1','C2']]+[f'{C.Q}point_cal_{s}_{cp}.parquet' for s in ['I','II'] for cp in ['C0','C1','C2']]
miss=[f for f in need if not os.path.exists(f)]
if miss: sys.exit(f'[s08] chua du {len(miss)} file quantile/calibration; chay s07 den khi bao day du.')
d=pd.read_parquet(C.W+'cohort_features_rebuilt.parquet').set_index('resultid')
kp=pd.read_parquet(C.K+'predictions.parquet',filters=[('model','in',['CatBoost_ref','LR','RF'])])
LV={80:(0.20,'q10','q90'),90:(0.10,'q05','q95')}
rows=[];cq=[];cross=[];grp=[];prs=[];old_new=[];pairs_mod=[];perrace=[];RL=[]
isc=lambda lo,hi,y,a:(hi-lo)+(2/a)*np.maximum(lo-y,0)+(2/a)*np.maximum(y-hi,0)
for s in ['I','II']:
  for cp in ['C0','C1','C2']:
    cb=kp[(kp.split==s)&(kp.checkpoint==cp)&(kp.model=='CatBoost_ref')].sort_values('resultid'); ids=cb.resultid.values
    for mod in ['LR','RF']:   # kiem ghep theo khoa luot thi truoc khi tinh chenh lech
        o=kp[(kp.split==s)&(kp.checkpoint==cp)&(kp.model==mod)].sort_values('resultid'); assert (o.resultid.values==ids).all() and (o.actual_finish_seconds.values==cb.actual_finish_seconds.values).all()
    y=cb.actual_finish_seconds.values/60; P=cb.pred_finish_seconds.values/60; meta=d.loc[ids]; race=meta.raceid.values; yr=meta.eventyear.values; nrace=len(np.unique(race))
    qt={};qc={}
    for q in QS:
        f=pd.read_parquet(f'{C.Q}{q}_{s}_{cp}.parquet'); t=f[f.set=='test'].set_index('resultid').pred; assert t.index.is_unique and set(t.index)==set(ids); qt[q]=t.reindex(ids).values/60; qc[q]=f[f.set=='cal'].set_index('resultid').pred
    pc=pd.read_parquet(f'{C.Q}point_cal_{s}_{cp}.parquet').set_index('resultid').pred; cal=pc.index.values; assert all(set(v.index)==set(cal) for v in qc.values())
    yc=d.loc[cal].finishtime.values/60; Pc=pc.values/60; qc={k:v.reindex(cal).values/60 for k,v in qc.items()}; res=yc-Pc; rt=y-P
    for nm,Z,n_ in [('test',qt,len(ids)),('cal',qc,len(cal))]:
        M=np.column_stack([Z[k] for k in ['q05','q10','q90','q95']]); lo10,hi90=Z['q10'],Z['q90']
        cross.append(dict(split=s,checkpoint=cp,set=nm,n=n_,crossing_any_pct=100*(np.diff(M,axis=1)<0).any(1).mean(),q10_gt_q90_pct=100*(lo10>hi90).mean(),q50_outside_q10_q90_pct=100*((Z['q50']<np.minimum(lo10,hi90))|(Z['q50']>np.maximum(lo10,hi90))).mean()))
    srt=lambda Z:dict(zip(['q05','q10','q90','q95'],np.sort(np.column_stack([Z[k] for k in ['q05','q10','q90','q95']]),axis=1).T))
    qts,qcs=srt(qt),srt(qc); rl=pd.DataFrame({'resultid':ids,'split':s,'checkpoint':cp,'pred_point_min':P,'q50_min':qt['q50'],'actual_min':y,'raceid':race,'eventyear':yr})
    for lev,(al,lk,hk) in LV.items():
        rlo,rhi=np.quantile(res,al/2),np.quantile(res,1-al/2); ints={'residual':(P+rlo,P+rhi),'quantile':(qts[lk],qts[hk])}
        E=np.maximum(qcs[lk]-yc,yc-qcs[hk]); n=len(E); k=min(math.ceil((n+1)*(1-al)),n); c_raw=float(np.sort(E)[k-1]); c=max(0.0,c_raw); ints['CQR']=(qts[lk]-c,qts[hk]+c)
        cq.append(dict(split=s,checkpoint=cp,level=lev,n_cal=n,rank_k=k,c_raw_minutes=c_raw,c_minutes=c,c_clipped_at_0=bool(c_raw<0),raw_quantile_cal_coverage=100*np.mean((yc>=qcs[lk])&(yc<=qcs[hk])),
            resid_lo_min=rlo,resid_hi_min=rhi,resid_cal_coverage=100*np.mean((yc>=Pc+rlo)&(yc<=Pc+rhi)),cal_resid_mean=res.mean(),cal_resid_median=np.median(res),test_resid_mean=rt.mean(),test_resid_median=np.median(rt),
            shift_median_test_minus_cal=np.median(rt)-np.median(res)))
        cd={};ctr={}
        for m,(lo,hi) in ints.items():
            cov=((y>=lo)&(y<=hi)).astype(float); w=hi-lo; sc=isc(lo,hi,y,al); ctr[m]=(cov,w,sc); rl[f'{m}{lev}_lo']=lo; rl[f'{m}{lev}_hi']=hi
            rows.append(dict(split=s,checkpoint=cp,level=lev,target=100-100*al,method=m,n_test=len(y),n_races=nrace,coverage_pct=100*cov.mean(),mean_width=w.mean(),median_width=np.median(w),mean_interval_score=sc.mean(),below_pct=100*(y<lo).mean(),above_pct=100*(y>hi).mean()))
            cd[f'{m}|cov']=100*cov;cd[f'{m}|w']=w;cd[f'{m}|is']=sc
            for gt,gv in [('year',yr),('gender',meta.gender.values),('ageband',meta.ageband.values)]:
                for v in np.unique(gv):
                    mk=gv==v; grp.append(dict(split=s,checkpoint=cp,level=lev,method=m,group_type=gt,group=v,n_test=int(mk.sum()),n_races=len(np.unique(race[mk])),coverage_pct=100*cov[mk].mean(),below_pct=100*(y[mk]<lo[mk]).mean(),above_pct=100*(y[mk]>hi[mk]).mean(),mean_width=w[mk].mean(),median_width=np.median(w[mk]),mean_interval_score=sc[mk].mean()))
            pr=pd.DataFrame({'raceid':race,'cov':cov,'w':w}).groupby('raceid').agg(n=('cov','size'),coverage_pct=('cov',lambda v:100*v.mean()),median_width=('w','median')).reset_index()
            pr.insert(0,'method',m);pr.insert(0,'level',lev);pr.insert(0,'checkpoint',cp);pr.insert(0,'split',s); perrace.append(pr)
        for a,b in [('quantile','residual'),('CQR','quantile'),('CQR','residual')]:
            for j,mt in enumerate(['cov','w','is']): cd[f'{a}-{b}|{mt}']=(100 if mt=='cov' else 1)*(ctr[a][j]-ctr[b][j])
        r=ci_boot(race,yr,cd,B=BOOT)
        for nme,rr in r.iterrows(): prs.append(dict(split=s,checkpoint=cp,level=lev,key=nme,point=rr.point,ci95_lo=rr.lo,ci95_hi=rr.hi,boot_B=BOOT))
    RL.append(rl)
    E_={'LR':kp[(kp.split==s)&(kp.checkpoint==cp)&(kp.model=='LR')].sort_values('resultid').pred_finish_seconds.values/60,'RF':kp[(kp.split==s)&(kp.checkpoint==cp)&(kp.model=='RF')].sort_values('resultid').pred_finish_seconds.values/60,'CatBoost_point':P,'CatBoost_Quantile_q50':qt['q50']}
    err={m:v-y for m,v in E_.items()}
    for m,e in err.items(): old_new.append(dict(split=s,checkpoint=cp,model=m,generation='cu' if m in('LR','RF') else 'moi',n_test=len(y),n_races=nrace,mae=np.abs(e).mean(),rmse=np.sqrt((e**2).mean()),bias=e.mean(),p90_abs=np.quantile(np.abs(e),.9)))
    pl=[('CatBoost_Quantile_q50','CatBoost_point'),('CatBoost_Quantile_q50','RF'),('CatBoost_Quantile_q50','LR'),('CatBoost_point','RF'),('CatBoost_point','LR'),('RF','LR')]
    r=ci_boot(race,yr,{f'{a} - {b}':np.abs(err[a])-np.abs(err[b]) for a,b in pl},B=BOOT_PAIR)
    for a,b in pl:
        rr=r.loc[f'{a} - {b}']; pairs_mod.append(dict(split=s,checkpoint=cp,pair=f'{a} - {b}',n_test=len(y),n_races=nrace,delta_mae=rr.point,ci95_lo=rr.lo,ci95_hi=rr.hi,ci_excludes_0=bool(rr.hi<0 or rr.lo>0),
            delta_rmse=np.sqrt((err[a]**2).mean())-np.sqrt((err[b]**2).mean()),boot_B=BOOT_PAIR,ci_applies_to='delta_mae ghep cap theo luot, bootstrap nguyen giai trong tung nam'))
    print(s,cp,'ok',flush=True)
R=pd.DataFrame(rows); P_=pd.DataFrame(prs).set_index(['split','checkpoint','level','key'])
def pick(r,k,f): return P_.loc[(r.split,r.checkpoint,r.level,f'{r.method}|{k}'),f]
R['cov_ci95_lo']=[pick(r,'cov','ci95_lo') for r in R.itertuples()]; R['cov_ci95_hi']=[pick(r,'cov','ci95_hi') for r in R.itertuples()]
R['obs_coverage_below_target']=R.coverage_pct<R.target; R['ci_upper_below_target']=R.cov_ci95_hi<R.target; R['ci_contains_target']=(R.cov_ci95_lo<=R.target)&(R.target<=R.cov_ci95_hi)
R['boot_B']=BOOT; R.to_csv(C.T+'t12_interval_quality_test.csv',index=False)
chk=R.groupby(['split','level']).agg(cells=('method','size'),obs_below_target=('obs_coverage_below_target','sum'),ci_upper_below_target=('ci_upper_below_target','sum'),ci_contains_target=('ci_contains_target','sum')).reset_index(); chk.to_csv(C.T+'t22_interval_target_check.csv',index=False)
pd.DataFrame(cq).to_csv(C.T+'t13_interval_calibration_params.csv',index=False); pd.DataFrame(cross).to_csv(C.T+'t14_quantile_crossing.csv',index=False)
G=pd.DataFrame(grp); G[G.group_type.isin(['year','gender'])].to_csv(C.T+'t15_interval_by_year_gender.csv',index=False)
mp=pd.read_csv(C.T+'ageband_label_map.csv') if os.path.exists(C.T+'ageband_label_map.csv') else None
A=G[G.group_type=='ageband'].copy(); A['group']=A.group.astype(int)
if mp is not None: A=A.merge(mp.rename(columns={'ageband':'group','agegroup':'agegroup_label'}),on='group',how='left')
A.to_csv(C.T+'t23_interval_by_ageband.csv',index=False)
PR=pd.concat(perrace); PR.to_csv(C.T+'t24_interval_by_race.csv',index=False)
S=PR.merge(R[['split','checkpoint','level','method','target']],on=['split','checkpoint','level','method']).groupby(['split','checkpoint','level','method']).apply(lambda g:pd.Series(dict(n_races=len(g),share_races_cov_below_target=(g.coverage_pct<g.target.iloc[0]).mean(),median_race_coverage=g.coverage_pct.median(),p10_race_coverage=g.coverage_pct.quantile(.1),p90_race_coverage=g.coverage_pct.quantile(.9),median_rows_per_race=g.n.median()))).reset_index()
S.to_csv(C.T+'t24b_interval_by_race_summary.csv',index=False)
P_.reset_index().to_csv(C.T+'t16_interval_ci_and_pairs.csv',index=False)
ON=pd.DataFrame(old_new); ON.to_csv(C.T+'t17_old2_vs_new2_mae_rmse.csv',index=False); pd.DataFrame(pairs_mod).to_csv(C.T+'t18_old2_vs_new2_paired_delta_mae.csv',index=False)
pd.concat(RL).merge(d[['gender','ageband']],left_on='resultid',right_index=True).to_parquet(C.T+'rowlevel_predictions_and_intervals.parquet',index=False)
pd.set_option('display.width',250); pd.set_option('display.float_format','{:.2f}'.format)
print(chk.to_string()); print(R[R.level==80][['split','checkpoint','method','coverage_pct','cov_ci95_lo','cov_ci95_hi','median_width','mean_width','mean_interval_score','below_pct','above_pct']].to_string())
print(ON.round(2).to_string()); print(pd.DataFrame(pairs_mod).round(2).to_string())

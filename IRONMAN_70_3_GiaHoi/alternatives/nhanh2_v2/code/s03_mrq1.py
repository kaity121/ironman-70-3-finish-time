"""M-RQ1: truoc giai -> sau boi -> sau dap tren cung luot test. Nguon: predictions.parquet (Khue), da kiem o s01."""
import pandas as pd, numpy as np
import config as C; K=C.K; O=C.T
p=pd.read_parquet(K+'predictions.parquet')
feat=pd.read_parquet(C.W+'cohort_features_rebuilt.parquet',columns=['resultid','gender','ageband','agegroup','eventlocation','countryiso'])
MODELS=['B0','B2','LR','RF','CatBoost_ref']; CPS=['C0','C1','C2']
rng=np.random.default_rng(20261126); B=10000
def wide(s):
    q=p[p.split==s]
    base=q[(q.model=='B0')&(q.checkpoint=='C0')][['resultid','raceid','eventyear','actual_finish_seconds']].sort_values('resultid').reset_index(drop=True)
    E={}
    for (cp,m),g in q.groupby(['checkpoint','model']):
        g=g.sort_values('resultid'); assert (g.resultid.values==base.resultid.values).all()
        E[(cp,m)]=((g.pred_finish_seconds.values-base.actual_finish_seconds.values)/60)
    # B1 == B2 o C0
    return base,E
def ci_boot(base,contrasts):
    """contrasts: dict name-> per-row difference of abs error. Bootstrap nguyen giai trong tung nam, ghep cap."""
    names=list(contrasts); D=np.column_stack([contrasts[n] for n in names])
    rc,ridx=np.unique(base.raceid.values,return_inverse=True); R=len(rc)
    S=np.zeros((R,D.shape[1]));
    for j in range(D.shape[1]): S[:,j]=np.bincount(ridx,weights=D[:,j],minlength=R)
    N=np.bincount(ridx,minlength=R).astype(float)
    ry=base.groupby('raceid').eventyear.first().reindex(rc).values
    groups=[np.where(ry==y)[0] for y in np.unique(ry)]
    out=np.empty((B,D.shape[1]))
    for st in range(0,B,500):
        b=min(500,B-st); sS=np.zeros((b,D.shape[1])); sN=np.zeros(b)
        for gidx in groups:
            ii=rng.integers(0,len(gidx),(b,len(gidx))); sel=gidx[ii]
            sS+=S[sel].sum(1); sN+=N[sel].sum(1)
        out[st:st+b]=sS/sN[:,None]
    pt=D.mean(0)
    return pd.DataFrame({'name':names,'delta_mae':pt,'ci_lo':np.percentile(out,2.5,axis=0),'ci_hi':np.percentile(out,97.5,axis=0)})
def met(e): return dict(mae=np.abs(e).mean(),rmse=np.sqrt((e**2).mean()),bias=e.mean())
T3=[];T4=[];T5=[];T6=[];perrace=[]
for s in ['I','II']:
    base,E=wide(s); n=len(base); races=base.raceid.nunique()
    A={k:np.abs(v) for k,v in E.items()}
    # t03
    for (cp,m),e in E.items():
        r=met(e); pr=pd.Series(np.abs(e)).groupby(base.raceid.values).mean().mean()
        T3.append(dict(split=s,checkpoint=cp,model=m,n_test=n,n_races=races,mae=r['mae'],rmse=r['rmse'],bias=r['bias'],mae_mean_by_race=pr))
    contr={}
    # transitions
    pairs=[('C0','C1'),('C1','C2'),('C0','C2')]
    for m in ['B2','LR','RF','CatBoost_ref']:
        for a,b in pairs:
            contr[('T',m,a,b)]=A[(b,m)]-A[(a,m)]
    # model vs B2
    for m in ['LR','RF','CatBoost_ref']:
        for cp in CPS: contr[('V',m,cp,'B2')]=A[(cp,m)]-A[(cp,'B2')]
    # algorithm pairs
    for x,y in [('CatBoost_ref','RF'),('CatBoost_ref','LR'),('RF','LR')]:
        for cp in CPS: contr[('P',x,cp,y)]=A[(cp,x)]-A[(cp,y)]
    ci=ci_boot(base,{k:v for k,v in contr.items()}) if False else None
    names=list(contr); res=ci_boot(base,{str(k):v for k,v in contr.items()}); res['key']=names
    cim={k:(r.ci_lo,r.ci_hi) for k,r in zip(names,res.itertuples())}
    for m in ['B2','LR','RF','CatBoost_ref']:
        for a,b in pairs:
            ma,mb=met(E[(a,m)]),met(E[(b,m)]); lo,hi=cim[('T',m,a,b)]
            T4.append(dict(split=s,model=m,from_cp=a,to_cp=b,n_test=n,n_races=races,mae_before=ma['mae'],mae_after=mb['mae'],
              delta_mae=mb['mae']-ma['mae'],reduction_mae_min=ma['mae']-mb['mae'],reduction_mae_pct=100*(ma['mae']-mb['mae'])/ma['mae'],
              ci95_delta_mae_lo=lo,ci95_delta_mae_hi=hi,
              rmse_before=ma['rmse'],rmse_after=mb['rmse'],delta_rmse=mb['rmse']-ma['rmse'],reduction_rmse_min=ma['rmse']-mb['rmse'],reduction_rmse_pct=100*(ma['rmse']-mb['rmse'])/ma['rmse']))
    for m in ['LR','RF','CatBoost_ref']:
        for cp in CPS:
            mm,mb=met(E[(cp,m)]),met(E[(cp,'B2')]); lo,hi=cim[('V',m,cp,'B2')]
            T5.append(dict(split=s,checkpoint=cp,model=m,baseline='B2 cung moc (S_t + trung vi phan con lai theo gioi x nhom tuoi; =B1 o C0)',n_test=n,n_races=races,mae_model=mm['mae'],mae_base=mb['mae'],delta_mae=mm['mae']-mb['mae'],
              ci95_lo=lo,ci95_hi=hi,skill_vs_base_pct=100*(1-mm['mae']/mb['mae']),rmse_model=mm['rmse'],rmse_base=mb['rmse'],delta_rmse=mm['rmse']-mb['rmse']))
    for x,y in [('CatBoost_ref','RF'),('CatBoost_ref','LR'),('RF','LR')]:
        for cp in CPS:
            lo,hi=cim[('P',x,cp,y)]; mx,my=met(E[(cp,x)]),met(E[(cp,y)])
            T6.append(dict(split=s,checkpoint=cp,pair=f'{x} - {y}',n_test=n,n_races=races,delta_mae=mx['mae']-my['mae'],ci95_lo=lo,ci95_hi=hi,delta_rmse=mx['rmse']-my['rmse']))
    # nhom: nam, gioi, tuoi
    meta=base.merge(feat,on='resultid',how='left'); assert meta.gender.notna().all()
    G=[]
    for gname,col in [('year','eventyear'),('gender','gender'),('ageband','ageband')]:
        for val,idx in meta.groupby(col).indices.items():
            for (cp,m),e in E.items():
                if m=='B0': continue
                r=met(e[idx]); G.append(dict(split=s,group_type=gname,group=val,checkpoint=cp,model=m,n_test=len(idx),n_races=meta.raceid.iloc[idx].nunique(),mae=r['mae'],rmse=r['rmse'],bias=r['bias']))
    pd.DataFrame(G).to_csv(O+f'_tmp_groups_{s}.csv',index=False)
    # MAE theo tung giai (phan phoi)
    for (cp,m),e in E.items():
        if m in ['B0']: continue
        pr=pd.DataFrame({'raceid':base.raceid.values,'ae':np.abs(e)}).groupby('raceid').ae.agg(['mean','size']).reset_index()
        pr.insert(0,'model',m);pr.insert(0,'checkpoint',cp);pr.insert(0,'split',s);perrace.append(pr)
pd.DataFrame(T3).to_csv(O+'t03_mae_rmse_by_checkpoint.csv',index=False)
pd.DataFrame(T4).to_csv(O+'t04_checkpoint_transitions.csv',index=False)
pd.DataFrame(T5).to_csv(O+'t05_model_vs_B2_same_info.csv',index=False)
pd.DataFrame(T6).to_csv(O+'t06_algorithm_pairs_fixed_config.csv',index=False)
pd.concat([pd.read_csv(O+f'_tmp_groups_{s}.csv') for s in ['I','II']]).to_csv(O+'t07_by_year_gender_ageband.csv',index=False)
import os; [os.remove(O+f'_tmp_groups_{s}.csv') for s in ['I','II']]
pd.concat(perrace).rename(columns={'mean':'mae_race','size':'n_rows'}).to_csv(O+'t08_mae_per_race.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.float_format','{:.2f}'.format)
print(pd.DataFrame(T3).pivot_table(index=['split','model'],columns='checkpoint',values='mae').to_string())
print(pd.DataFrame(T4)[['split','model','from_cp','to_cp','mae_before','mae_after','reduction_mae_min','reduction_mae_pct','ci95_delta_mae_lo','ci95_delta_mae_hi','reduction_rmse_min']].to_string())
print(pd.DataFrame(T5)[['split','checkpoint','model','mae_model','mae_base','delta_mae','ci95_lo','ci95_hi','skill_vs_base_pct']].to_string())
print(pd.DataFrame(T6).to_string())

# --- v2: chu thich CI + co loai tru 0 ---
import numpy as np
t4=pd.read_csv(O+'t04_checkpoint_transitions.csv'); t4['ci_applies_to']='delta_mae (MAE sau - MAE truoc), ghep cap theo luot, bootstrap 10.000 lan nguyen giai trong tung nam'
t4['ci_excludes_0']=(t4.ci95_delta_mae_hi<0)|(t4.ci95_delta_mae_lo>0); t4.to_csv(O+'t04_checkpoint_transitions.csv',index=False)
t5=pd.read_csv(O+'t05_model_vs_B2_same_info.csv'); t5['ci_applies_to']='delta_mae (MAE mo hinh - MAE B2 cung moc), ghep cap theo luot, bootstrap 10.000 lan nguyen giai trong tung nam'
t5['ci_excludes_0']=(t5.ci95_hi<0)|(t5.ci95_lo>0); t5.to_csv(O+'t05_model_vs_B2_same_info.csv',index=False)
t6=pd.read_csv(O+'t06_algorithm_pairs_fixed_config.csv'); t6['ci_excludes_0']=(t6.ci95_hi<0)|(t6.ci95_lo>0); t6.to_csv(O+'t06_algorithm_pairs_fixed_config.csv',index=False)
print('t05: %d/%d CI loai tru 0 | t04: %d/%d | t06: %d/%d'%(t5.ci_excludes_0.sum(),len(t5),t4.ci_excludes_0.sum(),len(t4),t6.ci_excludes_0.sum(),len(t6)))
print(t5[['split','checkpoint','model','delta_mae','ci95_lo','ci95_hi','skill_vs_base_pct']].round(2).to_string())
print(t6[~t6.ci_excludes_0][['split','checkpoint','pair','delta_mae','ci95_lo','ci95_hi']].round(2).to_string())

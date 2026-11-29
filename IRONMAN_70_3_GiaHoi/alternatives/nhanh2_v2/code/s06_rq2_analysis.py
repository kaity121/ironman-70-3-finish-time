import pandas as pd, numpy as np, glob, json, re, unicodedata, config as C
from common import ci_boot
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
cfg=json.load(open(C.K+'config/run.json')); d=pd.read_parquet(C.W+'cohort_features_rebuilt.parquet')
norm=lambda s:re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s)).strip().lower(); d['loc_n']=d.eventlocation.map(norm)
L=pd.read_csv(C.T+'location_map.csv'); elig=dict(zip(L.location_key,L.tier_eligible))
ex=pd.concat([pd.read_parquet(f) for f in glob.glob(C.X+'*.parquet')])
kp=pd.read_parquet(C.K+'predictions.parquet',filters=[('model','in',['CatBoost_ref','LR'])])
kp=kp.assign(variant=np.where(kp.model=='LR','LR_F3','CB_F3'))[['resultid','split','checkpoint','variant','pred_finish_seconds']]
piv=pd.concat([ex,kp]).pivot_table(index=['split','checkpoint','resultid'],columns='variant',values='pred_finish_seconds').reset_index()
# --- t10: refit F3 (CB, LR) cho du 6 to hop ky x moc, doi chieu du bao Khue ---
res=[]; cats=['gender','countryiso','eventlocation']
for s in ['I','II']:
    fit=d[d['split_'+s]=='fit']; te=d[d['split_'+s]=='test']
    for cp,sp in cfg['checkpoints'].items():
        f=cfg['features_pre']+sp; nums=[x for x in f if x not in cats]
        enc=ColumnTransformer([('category',OneHotEncoder(handle_unknown='ignore'),cats),('numeric',StandardScaler(),nums)],sparse_threshold=1)
        pl=LinearRegression(tol=1e-9).fit(enc.fit_transform(fit[f]),fit.finishtime).predict(enc.transform(te[f]))
        c=dict(cfg['catboost']); c['thread_count']=C.THREADS; pc=CatBoostRegressor(**c).fit(fit[f],fit.finishtime,cat_features=cats).predict(te[f])
        ref=piv[(piv.split==s)&(piv.checkpoint==cp)].set_index('resultid').reindex(te.resultid)
        res+= [dict(split=s,checkpoint=cp,model='LR F3 refit',n=len(te),max_abs_diff_sec=np.abs(pl-ref.LR_F3.values).max()),dict(split=s,checkpoint=cp,model='CatBoost F3 refit',n=len(te),max_abs_diff_sec=np.abs(pc-ref.CB_F3.values).max())]
chk=pd.DataFrame(res); chk.to_csv(C.T+'t10_rq2_procedure_check.csv',index=False); print(chk.to_string()); assert (chk.max_abs_diff_sec<1e-5).all()
# F3n == F3 o ky I (khong doi vi Kaggle da dong nhat kieu chu)
a=piv[piv.split=='I']; print('ky I max|CB_F3n-CB_F3| (s):',np.abs(a.CB_F3n-a.CB_F3).max(),'| LR:',np.abs(a.LR_F3n-a.LR_F3).max())
# --- tang dia diem: 3 cach ---
def tiers(s,scheme,cal):
    col='split_'+s; te=d[d[col]=='test']; fk=d[d[col]=='fit']; ck=d[d.eventyear.between(*cal)&(d[col]=='unused')]
    key='eventlocation' if scheme=='raw' else 'loc_n'; sf,sc=set(fk[key]),set(ck[key])
    t=np.where(te[key].isin(sf),'seen_in_fit',np.where(te[key].isin(sc),'only_in_calibration','new'))
    if scheme=='conservative': t=np.where(te.loc_n.map(lambda k:elig.get(k,False)),t,'unverified')
    return pd.Series(t,index=te.resultid.values)
meta=d.set_index('resultid')[['raceid','eventyear']]; cnt=[]; rows=[]
SCH={'raw':[('CatBoost','CB_F3','CB_F2','F3 (ten tho) - F2'),('LR','LR_F3','LR_F2','F3 (ten tho, one-hot) - F2')],
     'normalized':[('CatBoost','CB_F3n','CB_F2','F3n - F2'),('LR','LR_F3n','LR_F2','F3n - F2')],
     'conservative':[('CatBoost','CB_F3n','CB_F2','F3n - F2'),('LR','LR_F3n','LR_F2','F3n - F2')]}
for s,cal in [('I',(2017,2018)),('II',(2019,2020))]:
    for sch,comps in SCH.items():
        tr=tiers(s,sch,cal); tt=pd.DataFrame({'tier':tr}).join(meta)
        for t,g in tt.groupby('tier'): cnt.append(dict(split=s,tier_scheme=sch,tier=t,n_test=len(g),n_races=g.raceid.nunique()))
        for cp in ['C0','C1','C2']:
            q=piv[(piv.split==s)&(piv.checkpoint==cp)].set_index('resultid'); y=d.set_index('resultid').finishtime.reindex(q.index); q=q.join(meta); q['tier']=tr.reindex(q.index).values
            for model,a_,b_,lab in comps:
                assert q[[a_,b_]].notna().all().all()  # cung tap luot o hai phia
                diff=(np.abs(q[a_]-y)-np.abs(q[b_]-y))/60
                for tier in ['ALL']+sorted(q.tier.unique()):
                    m=np.ones(len(q),bool) if tier=='ALL' else (q.tier==tier).values
                    r=ci_boot(q.raceid[m].values,q.eventyear[m].values,{'x':diff[m]},B=4000).loc['x']
                    rows.append(dict(split=s,checkpoint=cp,model=model,comparison=lab,tier_scheme=sch,tier=tier,n_test=int(m.sum()),n_races=q.raceid[m].nunique(),
                        mae_with=float((np.abs(q[a_]-y)[m]/60).mean()),mae_without=float((np.abs(q[b_]-y)[m]/60).mean()),delta_mae=r.point,ci95_lo=r.lo,ci95_hi=r.hi,
                        ci_excludes_0=bool(r.hi<0 or r.lo>0),small_tier_flag=bool(q.raceid[m].nunique()<20 or m.sum()<200)))
pd.DataFrame(cnt).to_csv(C.T+'t11b_location_tier_counts.csv',index=False); R=pd.DataFrame(rows); R.to_csv(C.T+'t11_rq2_location_value_by_tier.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.float_format','{:.2f}'.format)
print(pd.DataFrame(cnt).to_string())
print(R[(R.model=='CatBoost')&(R.tier_scheme=='conservative')][['split','checkpoint','tier','n_test','n_races','mae_with','mae_without','delta_mae','ci95_lo','ci95_hi']].to_string())
print(R[(R.tier=='ALL')][['split','checkpoint','model','tier_scheme','delta_mae','ci95_lo','ci95_hi']].to_string())

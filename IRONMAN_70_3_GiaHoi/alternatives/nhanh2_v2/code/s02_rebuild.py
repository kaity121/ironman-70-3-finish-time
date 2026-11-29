"""Dung lai bang dac trung theo run.py cua Khue tu data_dao; doi chieu manifest; tai tao CatBoost tu .cbm; kiem B2 theo quy tac."""
import pandas as pd, numpy as np, json, config as C
from catboost import CatBoostRegressor
cfg=json.load(open(C.K+'config/run.json'))
def rd(f,cols):
    d=pd.read_csv(C.D+f,usecols=lambda c:c.lower() in cols,keep_default_na=False,encoding='utf-8-sig'); d.columns=d.columns.str.lower(); return d
times=['swimtime','biketime','finishtime']
df=rd('results.csv',['resultid','athleteid','raceid']+times)
for f,key,cols in [('athletes_rows.csv','athleteid',['gender','agegroup','ageband','athletetype','countryiso']),('races_rows.csv','raceid',['eventyear','eventlocation'])]:
    lk=rd(f,[key]+cols); assert df[key].isin(lk[key]).all(); df=df.merge(lk,on=key,validate='many_to_one',sort=False)
assert df.resultid.is_unique
for c in times+['ageband']: df[c]=pd.to_numeric(df[c],errors='coerce')
ok=df.gender.isin(['M','F'])&df.athletetype.eq('Age-Group')&df.agegroup.isin(cfg['agegroups'])&(np.isfinite(df[times])&df[times].gt(0)).all(axis=1)
data=df.loc[ok].sort_values('resultid').copy()
for c in ['countryiso','eventlocation','gender']: data[c]=data[c].str.strip().replace('','__MISSING__')
m=pd.read_parquet(C.K+'cohort_manifest.parquet'); assert set(data.resultid)==set(m.resultid),'ID dung lai khac manifest'
data=data.merge(m[['resultid','split_I','split_II']],on='resultid',how='left'); data.to_parquet(C.W+'cohort_features_rebuilt.parquet',index=False)
print('cohort dung lai',len(data),'= manifest',len(m))
# tai tao CatBoost tu .cbm
allp=pd.read_parquet(C.K+'predictions.parquet',filters=[('model','==','CatBoost_ref')]); res=[]
for s in ['I','II']:
    test=data[data['split_'+s]=='test']
    for cp,sp in cfg['checkpoints'].items():
        feats=cfg['features_pre']+sp; mdl=CatBoostRegressor(); mdl.load_model(C.K+f'models/{s}_{cp}.cbm'); pr=mdl.predict(test[feats])
        ref=allp[(allp.split==s)&(allp.checkpoint==cp)].set_index('resultid').pred_finish_seconds.reindex(test.resultid).values
        res.append(dict(split=s,checkpoint=cp,n=len(test),max_abs_diff_sec=np.abs(pr-ref).max(),feature_names_ok=list(mdl.feature_names_)==feats))
r=pd.DataFrame(res); r.to_csv(C.T+'t02_cbm_reproduction_check.csv',index=False); print(r.to_string()); assert (r.max_abs_diff_sec<1e-6).all()
# kiem B2 theo quy tac cua Khue: B2 = S_t + trung vi(Y-S_t | gioi x nhom tuoi; <30 luot lui ve gioi; roi toan fit)
pb=pd.read_parquet(C.K+'predictions.parquet',filters=[('model','in',['B0','B1','B2'])]); res=[]
for s in ['I','II']:
    fit=data[data['split_'+s]=='fit']; test=data[data['split_'+s]=='test']
    for cp,sp in cfg['checkpoints'].items():
        known=fit[sp].sum(axis=1) if sp else 0; rem=fit.assign(rem=fit.finishtime-known); kt=test[sp].sum(axis=1).to_numpy() if sp else 0
        base=np.full(len(test),rem.rem.median())
        for keys in [['gender'],['gender','agegroup']]:
            st=rem.groupby(keys).rem.agg(['size','median']); st=st.loc[st['size']>=cfg['baseline_min_group'],'median']
            lk=test[keys].merge(st.rename('v'),left_on=keys,right_index=True,how='left',sort=False); base=np.where(lk.v.notna(),lk.v,base)
        for name,pred in [('B2',kt+base),('B0',np.full(len(test),fit.finishtime.median()))]:
            ref=pb[(pb.split==s)&(pb.checkpoint==cp)&(pb.model==name)].set_index('resultid').pred_finish_seconds.reindex(test.resultid).values
            res.append(dict(split=s,checkpoint=cp,model=name,n=len(test),max_abs_diff_sec=np.abs(pred-ref).max(),
                            rule='S_t + median(FinishTime - S_t | gender x agegroup; n<30 -> gender; then whole fit)' if name=='B2' else 'median(FinishTime) toan fit'))
r=pd.DataFrame(res); r.to_csv(C.T+'t02b_baseline_rule_check.csv',index=False); print(r[['split','checkpoint','model','max_abs_diff_sec']].to_string()); assert (r.max_abs_diff_sec<1e-6).all()

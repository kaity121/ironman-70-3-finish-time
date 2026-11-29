"""Xac minh predictions.parquet (Khue): (a) tinh lai MAE/RMSE theo PHUT, (b) bang doi chieu mau t00, (c) ba pham vi so lieu."""
import pandas as pd, numpy as np, hashlib, config as C
p=pd.read_parquet(C.K+'predictions.parquet'); m=pd.read_parquet(C.K+'cohort_manifest.parquet'); rep=pd.read_csv(C.K+'metrics/all_models.csv')
assert not p.duplicated(['resultid','split','checkpoint','model','seed']).any(),'khoa lap trong predictions'
# (a) tinh lai theo phut (pred, actual la GIAY -> chia 60 dung mot lan)
p['err']=(p.pred_finish_seconds-p.actual_finish_seconds)/60
chk=p.groupby(['split','checkpoint','model']).agg(n_test=('err','size'),races=('raceid','nunique'),mae=('err',lambda e:e.abs().mean()),rmse=('err',lambda e:np.sqrt((e**2).mean())),
   bias=('err','mean'),p90=('err',lambda e:e.abs().quantile(.9))).reset_index()
c=chk.merge(rep,on=['split','checkpoint','model'],how='outer',indicator=True); assert (c._merge=='both').all(),'to hop thieu/thua so voi all_models.csv'
for a,b in [('mae','mae_minutes'),('rmse','rmse_minutes'),('bias','bias_minutes'),('p90','p90_abs_minutes')]: c['d_'+a]=c[a]-c[b]
c['d_n']=c.n_test_x-c.n_test_y; c['d_races']=c.races_x-c.races_y
c.drop(columns=['_merge']).to_csv(C.T+'t01_metric_recompute_vs_khue.csv',index=False)
print('t01: %d to hop; max|dMAE|=%.1e |dRMSE|=%.1e |dBias|=%.1e |dP90|=%.1e dN=%d'%(len(c),c.d_mae.abs().max(),c.d_rmse.abs().max(),c.d_bias.abs().max(),c.d_p90.abs().max(),c.d_n.abs().max()))
assert c.d_mae.abs().max()<1e-9 and c.d_rmse.abs().max()<1e-9 and c.d_n.abs().max()==0
# (b) bang doi chieu mau theo ky x checkpoint x mo hinh
mi=m.set_index('resultid'); rows=[]
for s in ['I','II']:
    test_ids=set(m.loc[m['split_'+s]=='test','resultid'])
    q=p[p.split==s]
    common={mod:set.intersection(*[set(q[(q.model==mod)&(q.checkpoint==cp)].resultid) for cp in ['C0','C1','C2']]) if mod!='B1' else None for mod in q.model.unique()}
    for (cp,mod),g in q.groupby(['checkpoint','model']):
        ids=g.resultid
        rows.append(dict(split=s,checkpoint=cp,model=mod,n_rows=len(g),n_unique_resultid=ids.nunique(),n_in_manifest=int(ids.isin(mi.index).sum()),
            n_manifest_role_test=int(ids.isin(test_ids).sum()),n_expected_test=len(test_ids),n_races=g.raceid.nunique(),
            n_common_3_checkpoints=(len(common[mod]) if common[mod] is not None else np.nan),
            note='B1 chi co o C0 (B1=B2 o C0)' if mod=='B1' else ''))
R=pd.DataFrame(rows); R.to_csv(C.T+'t00_sample_reconciliation.csv',index=False)
assert (R.n_rows==R.n_unique_resultid).all() and (R.n_rows==R.n_manifest_role_test).all() and (R.n_rows==R.n_expected_test).all()
# (c) ba pham vi so lieu
sc=[dict(scope='predictions.parquet: tong dong du bao',value=len(p),detail='32 to hop ky x checkpoint x mo hinh (B0,B1(C0),B2,LR,RF,CatBoost_ref); = 16 x (125.912+329.366)'),
    dict(scope='cohort_manifest: tong ID',value=len(m),detail='gom ca luot co trang thai khong phai test (fit, unused, excluded_total)')]
for s in ['I','II']:
    for k,v in m['split_'+s].value_counts().items(): sc.append(dict(scope=f'manifest split_{s}={k}',value=int(v),detail=''))
    te=m[m['split_'+s]=='test']; sc.append(dict(scope=f'mau test ky {s}',value=len(te),detail=f'{te.raceid.nunique()} giai; nam {sorted(te.eventyear.unique())[0]}-{sorted(te.eventyear.unique())[-1]}'))
assert len(p)==16*(sum(m['split_'+s].eq('test').sum() for s in ['I','II']))
pd.DataFrame(sc).to_csv(C.T+'t00b_scope_numbers.csv',index=False); print(pd.DataFrame(sc).to_string())

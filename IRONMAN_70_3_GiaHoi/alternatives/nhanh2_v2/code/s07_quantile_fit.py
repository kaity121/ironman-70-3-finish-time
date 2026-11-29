"""M-RQ3 (thi nghiem bo sung): CatBoost Quantile q=.05,.10,.50,.90,.95, cung fit/feature/cau hinh CatBoost_ref cua Khue (120 vong, depth 6, lr .08, l2 3, seed 42).
Du bao calibration (I: 2017-2018; II: 2019-2020; ngoai fit) va test. Diem CatBoost_ref tren calibration lay tu .cbm cua Khue.
Resume: bo qua file da co. BUDGET_SEC (mac dinh khong gioi han): het ngan sach ma chua du file => thoat voi ma 2 (runner dung lai, KHONG chay buoc sau)."""
import pandas as pd, numpy as np, json, os, sys, time, config as C
from catboost import CatBoostRegressor
cfg=json.load(open(C.K+'config/run.json')); d=pd.read_parquet(C.W+'cohort_features_rebuilt.parquet')
cats=['gender','countryiso','eventlocation']; CAL={'I':(2017,2018),'II':(2019,2020)}; QS=[0.05,0.10,0.50,0.90,0.95]
budget=float(os.environ.get('BUDGET_SEC','1e12')); t0=time.time()
def needed(): return [f'{C.Q}point_cal_{s}_{cp}.parquet' for s in CAL for cp in cfg['checkpoints']]+[f'{C.Q}q{int(q*100):02d}_{s}_{cp}.parquet' for s in CAL for cp in cfg['checkpoints'] for q in QS]
for s in ['I','II']:
    col='split_'+s; fit=d[d[col]=='fit']; te=d[d[col]=='test']; ca=d[d.eventyear.between(*CAL[s])&(d[col]=='unused')]
    assert fit.eventyear.max()<ca.eventyear.min()<=ca.eventyear.max()<te.eventyear.min(),'calibration phai nam giua fit va test theo thoi gian'
    for cp,sp in cfg['checkpoints'].items():
        feats=cfg['features_pre']+sp; fn=f'{C.Q}point_cal_{s}_{cp}.parquet'
        if not os.path.exists(fn):
            m=CatBoostRegressor(); m.load_model(C.K+f'models/{s}_{cp}.cbm'); pd.DataFrame({'resultid':ca.resultid.values,'pred':m.predict(ca[feats])}).to_parquet(fn,index=False)
        for q in QS:
            fn=f'{C.Q}q{int(q*100):02d}_{s}_{cp}.parquet'
            if os.path.exists(fn): continue
            if time.time()-t0>budget: print('PAUSE: het ngan sach thoi gian; chay lai de tiep tuc'); sys.exit(2)
            c=dict(cfg['catboost']); c['thread_count']=C.THREADS; c['loss_function']=f'Quantile:alpha={q}'
            m=CatBoostRegressor(**c).fit(fit[feats],fit.finishtime,cat_features=cats)
            pd.concat([pd.DataFrame({'resultid':ca.resultid.values,'set':'cal','pred':m.predict(ca[feats])}),pd.DataFrame({'resultid':te.resultid.values,'set':'test','pred':m.predict(te[feats])})]).to_parquet(fn,index=False)
            print(s,cp,q,f'{time.time()-t0:.0f}s',flush=True)
import catboost, sklearn
spec={'catboost_version':catboost.__version__,'thread_count':C.THREADS,'quantiles':QS,'params':{k:v for k,v in cfg['catboost'].items() if k!='loss_function'},'categorical':cats,
      'features':{cp:cfg['features_pre']+sp for cp,sp in cfg['checkpoints'].items()},'fit_rule':'manifest split_<ky>==fit','calibration_years':CAL,'target':'finishtime (giay)'}
json.dump(spec,open(C.Q+'feature_spec.json','w'),indent=1)
miss=[f for f in needed() if not os.path.exists(f)]
if miss: print('THIEU',len(miss),'file'); sys.exit(2)
# kiem tra tinh day du: ID & so dong
for s in ['I','II']:
    n_te=int((d['split_'+s]=='test').sum()); n_ca=int((d.eventyear.between(*CAL[s])&(d['split_'+s]=='unused')).sum())
    for cp in cfg['checkpoints']:
        for q in QS:
            f=pd.read_parquet(f'{C.Q}q{int(q*100):02d}_{s}_{cp}.parquet'); assert (f.set=='test').sum()==n_te and (f.set=='cal').sum()==n_ca and f.pred.notna().all() and f.resultid.is_unique
print('s07 day du va da kiem tra:',len(needed()),'file'); 

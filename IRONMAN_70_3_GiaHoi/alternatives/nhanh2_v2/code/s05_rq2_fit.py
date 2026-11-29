"""Thi nghiem bo sung RQ2: doi chung co/khong eventlocation, cung cau hinh Khue (CatBoost 120 vong depth 6 lr .08 l2 3 seed 42; LR one-hot+scaler).
Bien the: F2 (bo dia diem); F3n (khoa dia diem chuan hoa chu thuong/khoang trang, CHUA xac minh doc lap). F3 = du bao goc Khue.
Chay lai duoc: bo qua lan fit da co file; THREADS tu bien moi truong."""
import pandas as pd, numpy as np, json, os, time, re, unicodedata, config as C
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
cfg=json.load(open(C.K+'config/run.json')); d=pd.read_parquet(C.W+'cohort_features_rebuilt.parquet')
norm=lambda s:re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s)).strip().lower()
d['loc_n']=d.eventlocation.map(norm)
VARS={'CB_F2':(['gender','countryiso'],[]),'CB_F3n':(['gender','countryiso','loc_n'],[]),'LR_F2':(['gender','countryiso'],[]),'LR_F3n':(['gender','countryiso','loc_n'],[])}
for kind in VARS:
    for s in ['I','II']:
        for cp,sp in cfg['checkpoints'].items():
            fn=f'{C.X}{kind}_{s}_{cp}.parquet'
            if os.path.exists(fn): continue
            t0=time.time(); fit=d[d['split_'+s]=='fit']; te=d[d['split_'+s]=='test']; cats=VARS[kind][0]; feats=cats+['ageband','eventyear']+sp
            if kind.startswith('CB'):
                c=dict(cfg['catboost']); c['thread_count']=C.THREADS
                pr=CatBoostRegressor(**c).fit(fit[feats],fit.finishtime,cat_features=cats).predict(te[feats])
            else:
                nums=[x for x in feats if x not in cats]
                enc=ColumnTransformer([('category',OneHotEncoder(handle_unknown='ignore'),cats),('numeric',StandardScaler(),nums)],sparse_threshold=1)
                pr=LinearRegression(tol=1e-9).fit(enc.fit_transform(fit[feats]),fit.finishtime).predict(enc.transform(te[feats]))
            pd.DataFrame({'resultid':te.resultid.values,'split':s,'checkpoint':cp,'variant':kind,'pred_finish_seconds':pr}).to_parquet(fn,index=False)
            print(kind,s,cp,f'{time.time()-t0:.0f}s',flush=True)
need=[f'{C.X}{k}_{s}_{cp}.parquet' for k in VARS for s in ['I','II'] for cp in ['C0','C1','C2']]
miss=[f for f in need if not os.path.exists(f)]; assert not miss,f'thieu {len(miss)} file du bao RQ2'; print('s05 day du:',len(need),'file')

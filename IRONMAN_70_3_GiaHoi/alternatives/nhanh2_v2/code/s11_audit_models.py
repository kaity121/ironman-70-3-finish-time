"""Bang kiem 2 cu (LR, RF) vs 2 moi (CatBoost diem, CatBoost Quantile q50): tap fit, tap test, bien dau vao, target, tien xu ly; kem kiem tra lap trinh."""
import pandas as pd, numpy as np, json, hashlib, importlib.metadata as md, config as C
from catboost import CatBoostRegressor
cfg=json.load(open(C.K+'config/run.json')); spec=json.load(open(C.Q+'feature_spec.json')); m=pd.read_parquet(C.K+'cohort_manifest.parquet')
p=pd.read_parquet(C.K+'predictions.parquet',filters=[('model','in',['LR','RF','CatBoost_ref'])]); checks=[]
H=lambda a:hashlib.md5(np.sort(np.asarray(a)).tobytes()).hexdigest()
for s in ['I','II']:
    te=m[m['split_'+s]=='test']; fit=m[m['split_'+s]=='fit']; fe=cfg['evaluations'][s]['fit_end']
    checks.append(dict(check=f'ky {s}: fit = nam <= {fe}, n={len(fit)}, nam {fit.eventyear.min()}-{fit.eventyear.max()}; khong giai nao vua fit vua test',ok=bool(fit.eventyear.max()<=fe and not set(fit.raceid)&set(te.raceid))))
    for cp,sp in cfg['checkpoints'].items():
        feats=cfg['features_pre']+sp; mdl=CatBoostRegressor(); mdl.load_model(C.K+f'models/{s}_{cp}.cbm')
        checks.append(dict(check=f'ky {s} {cp}: dac trung CatBoost diem (.cbm) == dac trung q50 (feature_spec)',ok=list(mdl.feature_names_)==spec['features'][cp]==feats))
        hs={mod:H(p[(p.split==s)&(p.checkpoint==cp)&(p.model==mod)].resultid) for mod in ['LR','RF','CatBoost_ref']}
        f=pd.read_parquet(f'{C.Q}q50_{s}_{cp}.parquet'); hs['q50']=H(f[f.set=='test'].resultid); hs['manifest_test']=H(te.resultid)
        checks.append(dict(check=f'ky {s} {cp}: tap ID test giong nhau o LR, RF, CatBoost diem, q50 va manifest',ok=len(set(hs.values()))==1))
C_=pd.DataFrame(checks); C_.to_csv(C.T+'t21b_model_audit_checks.csv',index=False); print(C_.to_string()); assert C_.ok.all()
rows=[]
common=dict(target='FinishTime tong (giay) tu xuat phat den dich; danh gia theo phut',fit_I='manifest fit: 2004-2016 (n=495.489)',fit_II='manifest fit: 2004-2018 (n=697.267)',test_I='manifest test: 2019-2020 (n=125.912, 127 giai)',test_II='manifest test: 2021-2023 (n=329.366, 258 giai)',
  features='C0: gender, ageband, countryiso, eventlocation (ten tho), eventyear; C1 = C0 + swimtime; C2 = C1 + biketime')
rows.append(dict(model='LR',origin='[Khue] predictions.parquet (tai tao refit F3: khop 5e-9 giay)',algorithm='LinearRegression(tol=1e-9)',preprocessing='OneHot(gender,countryiso,eventlocation; handle_unknown=ignore) + StandardScaler(ageband,eventyear,split)',loss='binh phuong toi thieu',seed='tat dinh',threads='-',**common))
rows.append(dict(model='RF',origin='[Khue] predictions.parquet (KHONG refit trong phien nay)',algorithm='RandomForestRegressor n=200, depth=12, min_leaf=50',preprocessing='cung OneHot + StandardScaler nhu LR',loss='MSE',seed='42',threads='n_jobs 3 (I) / 5 (II)',**common))
rows.append(dict(model='CatBoost diem (CatBoost_ref)',origin='[Khue] predictions.parquet + .cbm (nap lai khop 5e-9 giay)',algorithm='CatBoostRegressor 120 vong, depth 6, lr 0.08, l2 3 (cau hinh co dinh, chua tuning)',preprocessing='cat_features natively: gender, countryiso, eventlocation (one_hot_max_size=255 -> one-hot); so giu nguyen',loss='RMSE',seed='42',threads='6 (Khue)',**common))
rows.append(dict(model='CatBoost Quantile q50',origin='[MOI] s07_quantile_fit.py (thi nghiem bo sung, nhanh 2)',algorithm='CatBoostRegressor cung tham so, loss Quantile alpha=0.5',preprocessing='giong CatBoost diem',loss='Quantile (pinball) alpha=0.5',seed='42',threads=f"{spec['thread_count']} (nhanh 2)",**common))
A=pd.DataFrame(rows); A['library_khue_requirements']='numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, catboost 1.2.10, pyarrow 26.0.1'
A['library_this_run']=', '.join(f'{k} {md.version(k)}' for k in ['numpy','pandas','scikit-learn','catboost','pyarrow'])
A['difference_noted']=['phien ban pandas/sklearn/numpy khac Khue; refit LR khop','RF chi dung du bao goc; khong refit nen khong kiem duoc voi phien ban thu vien khac','khac q50: loss RMSE, threads 6','khac CatBoost diem: loss Quantile 0.5, thread_count 1 (cung random_seed 42); q50 la trung vi co dieu kien, khong phai trung binh']
A.to_csv(C.T+'t21_model_audit.csv',index=False); print(A.T.to_string()[:3000])

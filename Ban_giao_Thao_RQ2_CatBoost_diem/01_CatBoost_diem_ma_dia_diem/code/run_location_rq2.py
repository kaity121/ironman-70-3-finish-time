import os
import sys
import json
import hashlib
import time
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
project, out = map(Path,sys.argv[1:3])
supp=project/'4_Bổ sung'
old=supp/'V24_V40'
v2=supp/'V07_V15_Codex_Completed/v2/out'
sys.path[:0]=[str(old/'scripts'),str(supp/'V16_V23/.deps')]
import locked_eval as original
import score_locked as scoring
import pandas as pd
import numpy as np
import catboost

cp=original.CP
base=original.FEATURE['F2']
original.FEATURE['F3']=base+['location_id']
original.CAT.add('location_id')
seeds=tuple(original.SEEDS)
tiers=['seen_fit','calibration_only','new','unverified']
names={'C0':'pre-race','C1':'post-swim','C2':'post-bike'}
files={k:v2/n for k,n in dict(sample='sample_master.csv',roles='split_roles.csv',
    mapping='race_location_map_verified.csv',tiers='location_tiers.csv',summary='location_tier_summary.csv',
    map_lock='location_map_lock.json').items()}
files.update(old_lock=old/'V24/design_lock_v2.json',trainer=old/'scripts/locked_eval.py',
             scorer=old/'scripts/score_locked.py',runner=Path(__file__),
             manifest=project/'2.IRONMAN_Khue_Modeling/cohort_manifest.parquet')
fingerprints={k:{'path':str(p),'sha256':original.sha(p)} for k,p in files.items()}
expected=json.loads(files['map_lock'].read_text(encoding='utf8'))
assert expected['sha256']==fingerprints['mapping']['sha256']
cfg=json.loads(files['old_lock'].read_text(encoding='utf-8-sig'))
assert cfg['inputs']['legacy_manifest']['sha256']==fingerprints['manifest']['sha256']
read=lambda k,**kw:pd.read_csv(files[k],keep_default_na=False,**kw)
key=original.KEY
m=read('sample',usecols=key+['gender','ageband','countryiso','swimtime','biketime','finishtime'])
roles=read('roles',usecols=key+['role_I','role_II'])
manifest=pd.read_parquet(files['manifest'],columns=key+['split_I','split_II']).sort_values('resultid')
m=m.merge(roles,on=key,validate='one_to_one').sort_values('resultid').reset_index(drop=True)
assert len(m)==len(roles)==1152658 and m.resultid.is_unique
assert np.array_equal(m[key],manifest[key])
for p in ('I','II'):
    assert np.array_equal(m['role_'+p].replace({'cal':'unused'}),manifest['split_'+p])
assert m[['finishtime','swimtime','biketime']].gt(0).all().all()
mapping=read('mapping',usecols=['raceid','location_id','city_region','status'])
assert len(mapping)==1040
m=m.merge(mapping,on='raceid',validate='many_to_one',how='left',indicator=True)
assert len(m)==1152658 and m['_merge'].eq('both').all()
assert set(m.loc[m.status.ne('verified'),'raceid'])=={91,980}
assert m.loc[m.status.eq('verified'),'location_id'].ne('').all()
v14=read('tiers').set_index(['evaluation','raceid'],verify_integrity=True)
summary=read('summary').set_index(['evaluation','tier'],verify_integrity=True)
blocks={}
joined=[]
for p in ('I','II'):
    role=m['role_'+p]
    fit=m.loc[role.eq('fit')&m.status.eq('verified')].copy()
    cal=m.loc[role.eq('cal')&m.status.eq('verified')].copy()
    full=m.loc[role.eq('test')].copy()
    full['tier']=np.select([full.status.ne('verified'),full.location_id.isin(fit.location_id),
        full.location_id.isin(cal.location_id)],tiers[:3] if False else ['unverified','seen_fit','calibration_only'],default='new')
    assert np.array_equal(full.tier,full.raceid.map(v14.loc[p].tier))
    test=full.loc[full.status.eq('verified')].copy()
    assert (len(fit),len(cal),len(test))=={'I':(494618,201778,125912),'II':(696396,125912,323319)}[p]
    blocks[p]=(fit,cal,test,full)
    for tier in tiers:
        group=full.loc[full.tier.eq(tier)]
        assert (len(group),group.raceid.nunique(),group.loc[group.status.eq('verified'),'location_id'].nunique())==tuple(
            int(summary.loc[(p,tier),col]) for col in ('rows','races','verified_locations'))
        joined.append(dict(evaluation=p,tier=tier,rows=len(group),races=group.raceid.nunique(),
                           location_ids=group.loc[group.status.eq('verified'),'location_id'].nunique()))
run=dict(inputs=fingerprints,features={c:{f:original.cols(f,c) for f in ('F2','F3')} for c in cp},
         catboost=cfg['cb_point'],seeds=seeds,loss='RMSE',target='finishtime seconds',
         catboost_version=catboost.__version__,threads=8,
         controls={'Hier':'original profile REML with location_id groups, unseen group effect zero',
                   'LR_name':'original LR F3 one-hot with location_id','OLS':'original LR F2'},
         policy='Exclude all non-verified raceid in fit/cal/test identically; retain test counts',
         bootstrap={'replicates':original.BOOT,'seed':42,'clusters':'raceid stratified by eventyear'},
         blocks={p:{r:{'rows':len(d),'id_sha256':original.ids(d)} for r,d in zip(('fit','calibration','test','test_full'),ds)} for p,ds in blocks.items()})
out.mkdir(parents=True,exist_ok=True)
config=out/'config_run.json'
payload=json.dumps(run,indent=2,ensure_ascii=False)
if config.exists():
    assert config.read_text(encoding='utf8')==payload
else:
    config.write_text(payload,encoding='utf8')
pd.DataFrame(joined).to_csv(out/'tier_counts.csv',index=False)
print('INPUTS LOCKED',run['blocks'],flush=True)

def atomic_csv(df,path):
    temp=path.with_suffix('.tmp')
    df.to_csv(temp,index=False,encoding='utf-8-sig')
    temp.replace(path)

def fit_one(p,c,method,seed,fit,cal,test):
    f='F3' if method in ('F3','LR_name') else 'F2'
    features=original.cols(f,c)
    path=out/'predictions'/f'{p}_{c}_{method}_{seed}.parquet'
    path.parent.mkdir(exist_ok=True)
    expected=pd.concat([d[key+['finishtime','location_id','city_region']].assign(role=r)
                      for r,d in [('calibration',cal),('test',test)]],ignore_index=True)
    if path.exists():
        pred=pd.read_parquet(path)
    else:
        start=time.perf_counter()
        if method=='Hier':
            # The legacy REML helper reads its group from eventlocation. Supply the verified IDs in that slot.
            def with_group(d):
                return d.assign(eventlocation=d.location_id)
            values,extra=original.hierarchical(with_group(fit),[with_group(cal),with_group(test)],features)
        else:
            is_cb=method in ('F2','F3')
            values,extra=original.eval_train(fit,[cal,test],features,'CatBoost' if is_cb else 'LR',
                                            seed,cfg['cb_point'][c] if is_cb else {},8)
        pred=expected.assign(pred_finish_seconds=np.concatenate(values),model=method,seed=seed,
                             fit_id_sha256=run['blocks'][p]['fit']['id_sha256'])
        tmp=path.with_suffix('.tmp')
        pred.to_parquet(tmp,index=False)
        tmp.replace(path)
        print('DONE',p,c,method,seed,round(time.perf_counter()-start,1),'sec',extra,flush=True)
    assert np.array_equal(pred[expected.columns],expected)
    assert pred.model.eq(method).all() and pred.seed.eq(seed).all()
    assert pred.fit_id_sha256.eq(run['blocks'][p]['fit']['id_sha256']).all()
    values=pred.loc[pred.role.eq('test'),'pred_finish_seconds'].to_numpy()
    assert len(values)==len(test) and np.isfinite(values).all()
    return np.abs(values-test.finishtime.to_numpy())/60

results=[]
controls=[]
failures=[]
for p,(fit,cal,test,full) in blocks.items():
    for c in cp:
        errors={}
        for method in ('F2','F3','Hier','LR_name','OLS'):
            try:
                errors[method]=np.stack([fit_one(p,c,method,s,fit,cal,test) for s in (seeds if method in ('F2','F3') else (42,))]).mean(axis=0)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                failures.append(dict(evaluation=p,checkpoint=c,method=method,error=repr(exc)))
        for t in tiers:
            cnt=full.loc[full.tier.eq(t)]
            mask=test.tier.eq(t).to_numpy()
            for left,right,label in [('F3','F2','main'),('Hier','LR_name','control'),('Hier','OLS','control')]:
                row=dict(evaluation=p,checkpoint=c,forecast_stage=names[c],tier=t,left=left,right=right,
                         rows=len(cnt),races=cnt.raceid.nunique(),locations=cnt.loc[cnt.status.eq('verified'),'location_id'].nunique(),
                         scored_rows=0,mae_left_minutes=None,mae_right_minutes=None,delta_mae_minutes=None,
                         lo95=None,hi95=None,ci_contains_zero=None,status='count_only')
                if t!='unverified' and row['rows']>=200 and row['races']>=20:
                    if left in errors and right in errors:
                        a,b=errors[left][mask],errors[right][mask]
                        ci=scoring.bootstrap(test.loc[mask],a-b)
                        row.update(scored_rows=len(a),mae_left_minutes=float(a.mean()),mae_right_minutes=float(b.mean()),
                                   **{k:ci[k] for k in ('delta_mae_minutes','lo95','hi95','ci_contains_zero')},status='scored')
                    else:
                        row['status']='blocked'
                (results if label=='main' else controls).append(row)
        main=pd.DataFrame(results).rename(columns={'mae_left_minutes':'mae_f3_minutes','mae_right_minutes':'mae_f2_minutes'})
        scored=main.status.eq('scored')
        assert np.allclose(main.loc[scored,'mae_f3_minutes']-main.loc[scored,'mae_f2_minutes'],main.loc[scored,'delta_mae_minutes'])
        atomic_csv(main,out/'rq2_location_final.csv')
        atomic_csv(pd.DataFrame(controls),out/'rq2_location_controls.csv')
        atomic_csv(pd.DataFrame(failures,columns=['evaluation','checkpoint','method','error']),out/'failures.csv')
        print('SCORED',p,c,flush=True)
assert len(results)==24 and len(controls)==48
print('COMPLETE',len(failures),'fit groups blocked',flush=True)

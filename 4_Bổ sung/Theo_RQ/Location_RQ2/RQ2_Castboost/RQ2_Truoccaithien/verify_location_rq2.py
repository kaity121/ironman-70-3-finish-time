import sys,json
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(sys.argv[1])
cfg=json.loads((root/'config_run.json').read_text(encoding='utf8'))
main=pd.read_csv(root/'rq2_location_final.csv')
control=pd.read_csv(root/'rq2_location_controls.csv')
v14=pd.read_csv(cfg['inputs']['tiers']['path'],keep_default_na=False).set_index(['evaluation','raceid'])
reference=pd.read_csv(cfg['inputs']['sample']['path'],usecols=['resultid','raceid','eventyear','finishtime']).set_index('resultid')
failure=pd.read_csv(root/'failures.csv')
assert main.shape[0]==24 and control.shape[0]==48
checks=[]
for (p,c),rows in main.groupby(['evaluation','checkpoint']):
    test_tag=v14.loc[p].tier
    all_errors={}
    for method in ('F2','F3','Hier','LR_name','OLS'):
        seeds=cfg['seeds'] if method in ('F2','F3') else [42]
        file_paths=[root/'predictions'/f'{p}_{c}_{method}_{seed}.parquet' for seed in seeds]
        if not all(path.is_file() for path in file_paths):
            assert ((failure.evaluation==p)&(failure.checkpoint==c)&(failure.method==method)).any()
            continue
        errors=[]
        for seed,path in zip(seeds,file_paths):
            pred=pd.read_parquet(path)
            assert pred.resultid.is_unique and np.isfinite(pred.pred_finish_seconds).all()
            assert pred.model.eq(method).all() and pred.seed.eq(seed).all()
            for role in ('calibration','test'):
                block=pred.loc[pred.role.eq(role)]
                spec=cfg['blocks'][p][role]
                from hashlib import sha256
                assert sha256(np.sort(block.resultid.to_numpy(dtype='<i8')).tobytes()).hexdigest()==spec['id_sha256']
                assert len(block)==spec['rows']
                assert np.array_equal(reference.loc[block.resultid,['raceid','eventyear','finishtime']],block[['raceid','eventyear','finishtime']])
            assert pred.fit_id_sha256.eq(cfg['blocks'][p]['fit']['id_sha256']).all()
            test=pred.loc[pred.role.eq('test')]
            errors.append(np.abs(test.pred_finish_seconds.to_numpy()-test.finishtime.to_numpy())/60)
        all_errors[method]=(np.stack(errors).mean(axis=0),test.raceid.map(test_tag).to_numpy())
    for frame,pairs in ((rows,[('F3','F2')]),(control.loc[control.evaluation.eq(p)&control.checkpoint.eq(c)],[('Hier','LR_name'),('Hier','OLS')])):
        for left,right in pairs:
            for row in frame.loc[frame.left.eq(left)&frame.right.eq(right)].itertuples(index=False):
                if row.status!='scored':
                    assert pd.isna(row.delta_mae_minutes)
                    continue
                a,ta=all_errors[left]; b,tb=all_errors[right]
                assert np.array_equal(ta,tb)
                mask=ta==row.tier
                assert mask.sum()==row.scored_rows==row.rows
                left_value=getattr(row,'mae_f3_minutes',getattr(row,'mae_left_minutes',None))
                right_value=getattr(row,'mae_f2_minutes',getattr(row,'mae_right_minutes',None))
                assert np.allclose([a[mask].mean(),b[mask].mean(),(a[mask]-b[mask]).mean()],
                                   [left_value,right_value,row.delta_mae_minutes],rtol=0,atol=1e-10)
                checks.append(dict(evaluation=p,checkpoint=c,tier=row.tier,left=left,right=right,rows=mask.sum(),status='PASS'))
pd.DataFrame(checks).to_csv(root/'verification.csv',index=False)
print(len(checks),'scored comparisons independently checked')

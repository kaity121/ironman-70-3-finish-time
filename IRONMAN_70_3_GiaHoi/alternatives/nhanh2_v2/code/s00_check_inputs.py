"""Kiem tra dau vao truoc khi chay: bao loi cu the khi thieu file; ghi t00_input_manifest.csv (duong dan, kich thuoc, sha256)."""
import os, sys, hashlib, pandas as pd, config as C
req={'khue':[C.K+x for x in ['predictions.parquet','cohort_manifest.parquet','metrics/all_models.csv','config/run.json','scripts/run.py']+[f'models/{s}_{c}.cbm' for s in 'I II'.split() for c in ['C0','C1','C2']]],
     'dao':[C.D+x for x in ['results.csv','athletes_rows.csv','races_rows.csv','countries_rows.csv']]}
miss=[f for v in req.values() for f in v if not os.path.exists(f)]
if miss: sys.exit('[s00] THIEU FILE:\n  '+'\n  '.join(miss))
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as fh:
        for b in iter(lambda:fh.read(1<<22),b''): h.update(b)
    return h.hexdigest()
rows=[dict(group=g,path=f,bytes=os.path.getsize(f),sha256=sha(f)) for g,v in req.items() for f in v if not f.endswith('.cbm')]
if C.PROJ:
    for n in ['ironman_cleaned_final.csv','ML model.ipynb']:
        for p in list(C.PROJ.rglob(n))[:1]: rows.append(dict(group='proj_v1',path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
pd.DataFrame(rows).to_csv(C.T+'t00_input_manifest.csv',index=False); print('[s00] dau vao day du:',len(rows),'file da ghi hash')

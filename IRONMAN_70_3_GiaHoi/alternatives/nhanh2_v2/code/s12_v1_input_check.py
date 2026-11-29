"""Kiem tra DAU VAO V1 (KHONG tai lap MAE): ironman_cleaned_final.csv co mat? khop 'ML model.ipynb' (so dong/cot, so dong tung buoc loc, train/test)? khop bang data_dao?"""
import pandas as pd, numpy as np, json, re, sys, config as C
if C.PROJ is None: print('[s12] PROJ_DIR chua dat: bo qua (buoc tuy chon).'); sys.exit(0)
csvp=C.PROJ/'ironman_cleaned_final.csv'; nbp=next(C.PROJ.rglob('ML model.ipynb')); nb=json.load(open(nbp,encoding='utf-8'))
src=lambda c:''.join(c['source']); out=lambda c:''.join(''.join(o.get('text','')) for o in c.get('outputs',[]))
cells=[c for c in nb['cells'] if c['cell_type']=='code']; c4=next(c for c in cells if "read_csv('ironman_cleaned_final.csv')" in src(c)); c8=next(c for c in cells if 'train = df[' in src(c))
nums=lambda t:[int(x.replace(',','')) for x in re.findall(r':\s+([\d,]{5,})',t)]
exp4=nums(out(c4))[:6]; exp8=[int(x.replace(',','')) for x in re.findall(r'\(\d{4}[–-]\d{4}\):\s+([\d,]+)',out(c8))]
df=pd.read_csv(csvp); rows=[]
rows.append(dict(check='notebook doc dung ten file',expected="read_csv('ironman_cleaned_final.csv')",observed=csvp.name,ok=True))
rows.append(dict(check='so dong/cot (notebook: 1.186.229 x 15)',expected='1186229 x 15',observed=f'{len(df)} x {df.shape[1]}',ok=(len(df),df.shape[1])==(1186229,15)))
need=['AthleteType','Gender','SwimTime','FinishTime','AgeGroup','AgeBand','CountryISO2','EventYear','BikeTime']; rows.append(dict(check='cot notebook can dung ton tai',expected=str(need),observed=str([c for c in need if c in df]),ok=all(c in df for c in need)))
VALID=['18-24','25-29','30-34','35-39','40-44','45-49','50-54','55-59','60-64','65-69','70-74']; d=df.copy(); steps=[len(d)]
d=d[d.AthleteType!='Relay']; steps.append(len(d)); d=d[d.Gender.isin(['M','F'])]; steps.append(len(d)); d=d[d.SwimTime>0]; steps.append(len(d))
q1,q99=d.FinishTime.quantile(.01),d.FinishTime.quantile(.99); d=d[(d.FinishTime>=q1)&(d.FinishTime<=q99)]; steps.append(len(d)); d=d[d.AgeGroup.isin(VALID+['PRO'])]; steps.append(len(d))
for n,e,o in zip(['raw','sau bo Relay','sau bo gender la','sau bo SwimTime=0','sau cat P1/P99 FinishTime','sau loc AgeGroup'],exp4,steps): rows.append(dict(check='buoc loc: '+n,expected=e,observed=o,ok=e==o))
tr=d[d.EventYear.between(2004,2020)]; te=d[d.EventYear.between(2021,2023)]; rows+= [dict(check='train 2004-2020',expected=exp8[0],observed=len(tr),ok=exp8[0]==len(tr)),dict(check='test 2021-2023',expected=exp8[1],observed=len(te),ok=exp8[1]==len(te))]
for y,e in zip([2021,2022,2023],[92233,119016,112718]): rows.append(dict(check=f'test nam {y} (notebook)',expected=e,observed=int((te.EventYear==y).sum()),ok=e==int((te.EventYear==y).sum())))
# khop voi bang data_dao (day du 1.186.229 dong): bam tung cot de tiet kiem bo nho
import gc
def fp(t,cols):
    h=np.zeros(len(t),dtype=np.uint64)
    for c in cols:
        v=t[c]
        if c in ('s','b','f','y'): v=pd.to_numeric(v,errors='coerce').fillna(-1).astype('int64').astype(str)
        else: v=v.astype(str).str.strip()
        h=h*np.uint64(1000003)+pd.util.hash_array(v.to_numpy(dtype=object)); del v
    return h
cols=['g','a','t','c','y','l','s','b','f']
A=pd.read_csv(csvp,keep_default_na=False,usecols=['Gender','AgeGroup','AthleteType','CountryISO2','EventYear','EventLocation','SwimTime','BikeTime','FinishTime'],dtype=str).rename(columns={'Gender':'g','AgeGroup':'a','AthleteType':'t','CountryISO2':'c','EventYear':'y','EventLocation':'l','SwimTime':'s','BikeTime':'b','FinishTime':'f'})
ha=fp(A,cols); del A,df,d,tr,te; gc.collect()
rd=lambda f,c:pd.read_csv(C.D+f,usecols=lambda x:x.lower() in c,keep_default_na=False,encoding='utf-8-sig',dtype=str).rename(columns=str.lower)
r=rd('results.csv',['resultid','athleteid','raceid','swimtime','biketime','finishtime']); a=rd('athletes_rows.csv',['athleteid','gender','agegroup','athletetype','countryiso']); k=rd('races_rows.csv',['raceid','eventyear','eventlocation'])
j=r.merge(a,on='athleteid').merge(k,on='raceid'); del r,a,k; gc.collect(); L=len(j)
j=j.rename(columns={'gender':'g','agegroup':'a','athletetype':'t','countryiso':'c','eventyear':'y','eventlocation':'l','swimtime':'s','biketime':'b','finishtime':'f'}); hb=fp(j,cols); del j
ua,na=np.unique(ha,return_counts=True); ub,nb_=np.unique(hb,return_counts=True); allk=np.union1d(ua,ub)
ca=np.zeros(len(allk),int); cb=np.zeros(len(allk),int); ca[np.searchsorted(allk,ua)]=na; cb[np.searchsorted(allk,ub)]=nb_; mism=int(np.abs(ca-cb).sum())
rows.append(dict(check='so dong data_dao (results x athletes x races)',expected=1186229,observed=L,ok=L==1186229))
rows.append(dict(check='khop da tap 9 cot (gender,agegroup,athletetype,countryiso,year,location,swim,bike,finish) giua cleaned_final va data_dao: tong |chenh so dem| theo ma bam',expected=0,observed=mism,ok=mism==0))
R=pd.DataFrame(rows); R.to_csv(C.T+'t26_v1_input_check.csv',index=False); print(R.to_string()); print('PHAM VI: chi kiem dau vao + so dong; KHONG tai lap MAE V1 (luot rieng).')

"""Bang anh xa dia diem. NGUON CHI CO: raceid, eventyear, eventlocation (khong co thanh pho/quoc gia/ngay/duong dua) => KHONG co can cu doc lap
de xac minh. Bang nay: (1) chuan hoa chu thuong+khoang trang, (2) gan co 'venue_may_vary' cho ten giai dau luan phien dia diem,
(3) liet ke cap ten gan giong (>=SIM) de nguoi xac minh. Moi trang thai deu la 'chua xac minh doc lap'."""
import pandas as pd, numpy as np, re, unicodedata, difflib, config as C
SIM=0.85
VENUE_VARY=re.compile(r'championship|world|european|asia[- ]?pacific|north american|south american|african|middle east',re.I)
r=pd.read_csv(C.D+'races_rows.csv',encoding='utf-8-sig',keep_default_na=False); r['raw']=r.eventlocation.str.strip()
r['source']=np.where(r.eventyear>=2021,'Endurance','Kaggle')
norm=lambda s:re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s)).strip().lower()
r['key']=r.raw.map(norm)
core=lambda k:re.sub(r'[^a-z0-9 ]',' ',re.sub(r'ironman( 70\.3)?|half|championship','',k)).split()
rows=[]
for k,g in r.groupby('key'):
    rows.append(dict(location_key=k,raw_names_kaggle=' | '.join(sorted(g[g.source=='Kaggle'].raw.unique())),raw_names_endurance=' | '.join(sorted(g[g.source=='Endurance'].raw.unique())),
        n_races_kaggle=int((g.source=='Kaggle').sum()),n_races_endurance=int((g.source=='Endurance').sum()),first_year=int(g.eventyear.min()),last_year=int(g.eventyear.max()),
        venue_may_vary=bool(VENUE_VARY.search(k)),cores=' '.join(core(k))))
L=pd.DataFrame(rows); keys=L.location_key.tolist(); cores=L.cores.tolist(); pairs=[]
for i in range(len(L)):
    for j in range(i+1,len(L)):
        a,b=cores[i],cores[j]
        if not a or not b: continue
        s=difflib.SequenceMatcher(None,a,b).ratio()
        if s>=SIM: pairs.append(dict(key_a=keys[i],key_b=keys[j],similarity=round(s,3),reason='near_name_not_identical'))
P=pd.DataFrame(pairs); near={}
for x in pairs: near.setdefault(x['key_a'],[]).append(x['key_b']); near.setdefault(x['key_b'],[]).append(x['key_a'])
L['near_candidates']=L.location_key.map(lambda k:' | '.join(near.get(k,[])))
L['has_near_candidate']=L.near_candidates.ne('')
L['source_coverage']=np.where((L.n_races_kaggle>0)&(L.n_races_endurance>0),'both_sources',np.where(L.n_races_kaggle>0,'kaggle_only','endurance_only'))
L['name_match_basis']=np.where(L.source_coverage=='both_sources','exact_name_after_case_whitespace_normalization','single_source_name')
L['verification_status']=np.where(L.venue_may_vary|L.has_near_candidate,'unverified_ambiguous','name_only_not_independently_verified')
L['tier_eligible']=~(L.venue_may_vary|L.has_near_candidate)
L['independent_metadata_available']=False
L.insert(0,'location_id',['LOC%03d'%i for i in range(1,len(L)+1)])
L.drop(columns=['cores']).to_csv(C.T+'location_map.csv',index=False)
# cap can xac minh: gan giong + ten luan phien dia diem co mat o ca hai nguon
v=L[L.venue_may_vary&(L.source_coverage=='both_sources')][['location_key']].assign(key_b='',similarity=np.nan,reason='venue_may_vary_present_in_both_sources').rename(columns={'location_key':'key_a'})
pd.concat([P,v]).to_csv(C.T+'location_pairs_to_verify.csv',index=False)
print('khoa chuan hoa:',len(L),'| ten tho:',r.raw.nunique(),'| ca hai nguon:',(L.source_coverage=='both_sources').sum(),'| venue_may_vary:',L.venue_may_vary.sum(),'| near-candidate:',L.has_near_candidate.sum(),'| tier_eligible:',L.tier_eligible.sum(),'| cap gan giong:',len(P))
print(L[L.venue_may_vary][['location_key','source_coverage','n_races_kaggle','n_races_endurance']].to_string()); print(P.head(25).to_string())

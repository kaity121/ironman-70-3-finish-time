from pathlib import Path
from hashlib import file_digest
from itertools import combinations
import json
import platform
import re
import sys
import unicodedata
import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq
import pycountry_convert as pc

sys.stdout.reconfigure(encoding="utf-8")
work = Path(__file__).resolve().parents[1]
root = work.parents[1]
out = work / "out"
logs = work / "logs"
prior = root / "pipeline/V01_V06"
dao = root / "data/dao"
khue = root / "reference/khue"
metrics = khue / "metrics"

def read(path, **kwargs):
    return pd.read_csv(path, keep_default_na=False, **kwargs)

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()

def save(frame, name):
    frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
    print(name, len(frame), flush=True)

def summary(frame, keys):
    return frame.groupby(keys, dropna=False, observed=True).agg(rows=("resultid","size"), races=("raceid","nunique")).reset_index()

inputs = [dao/n for n in ("results.csv","athletes_rows.csv","races_rows.csv","countries_rows.csv")]
inputs += [khue/n for n in ("predictions.parquet","cohort_manifest.parquet","config/run.json","v1/ML_model.ipynb","v1/config_reported.json","v1/metrics_reported.csv")]
inputs += sorted(metrics.glob("*")) + [root/"docs/De_cuong_thuc_nghiem_IRONMAN_70_3.docx"]
inputs += [prior/"out"/name for name in ("flagged_ids.csv","sample_waterfall.csv","transition_convention.md")]
inputs += [root/"data/v1/ironman_cleaned_final.csv",
           work/"scripts/location_review.csv", work/"evidence/web_sources.md"]
print(platform.platform(),platform.python_version(),pd.__version__,np.__version__,pyarrow.__version__,flush=True)
inventory=pd.DataFrame([(p.relative_to(root).as_posix(),p.stat().st_size,digest(p),"selected") for p in inputs],columns=["path","bytes","sha256","use"])
inventory.to_csv(logs/"inputs.csv",index=False,encoding="utf-8-sig")
print("Input inventory:",logs/"inputs.csv",flush=True)

cfg=json.loads((khue/"config/run.json").read_text())
manifest=pd.read_parquet(khue/"cohort_manifest.parquet").sort_values("resultid").reset_index(drop=True)
assert manifest.resultid.is_unique
ts=["swimtime","biketime","runtime","transition1time","transition2time","finishtime"]
raw=pd.read_csv(dao/"results.csv",usecols=["resultid","raceid","athleteid",*ts])
ath=read(dao/"athletes_rows.csv")
race=read(dao/"races_rows.csv")
assert raw.resultid.is_unique
data=raw.merge(ath,on="athleteid",validate="many_to_one").merge(race,on="raceid",validate="many_to_one")
assert len(data)==len(raw)
v1=data.loc[data.athletetype.ne("Relay")]
v1_counts=[("raw",len(data)),("no_relay",len(v1))]
v1=v1.loc[v1.gender.isin(["M","F"])]
v1_counts.append(("known_gender",len(v1)))
v1=v1.loc[v1.swimtime.gt(0)]
v1_counts.append(("positive_swim",len(v1)))
q01,q99=v1.finishtime.quantile([0.01,0.99])
v1=v1.loc[v1.finishtime.between(q01,q99)]
v1_counts.append(("p01_p99_finish",len(v1)))
v1=v1.loc[v1.agegroup.isin(cfg["agegroups"]+["PRO"])]
v1_counts.extend([("allowed_age",len(v1)),("train",int(v1.eventyear.between(2004,2020).sum())),
                  ("test",int(v1.eventyear.between(2021,2023).sum()))])
v1_counts.extend((str(y),int(v1.eventyear.eq(y).sum())) for y in range(2021,2024))
save(pd.DataFrame([(step,n,ref,n-ref) for (step,n),ref in zip(v1_counts,[1186229,1182774,1182774,1173112,1149658,1138682,814715,323967,92233,119016,112718],strict=True)],
                  columns=["stage","dao_actual","notebook_reference","difference"]),"v1_dao_count_crosscheck")
del v1
age_ok=data.gender.isin(["M","F"]) & data.agegroup.isin(cfg["agegroups"]) & data.athletetype.eq("Age-Group")
def positive(column):
    return np.isfinite(data[column]) & data[column].gt(0)
data["valid_C0"]=age_ok & positive("finishtime")
data["valid_C1"]=data.valid_C0 & positive("swimtime")
data["valid_C2"]=data.valid_C1 & positive("biketime") & data.finishtime.gt(data.swimtime+data.biketime)
legacy=data.valid_C1 & positive("biketime")
m=data.loc[legacy].sort_values("resultid").reset_index(drop=True)
key=["resultid","raceid","eventyear"]
diff=m[key].merge(manifest[key],on=key,how="outer",indicator=True)
save(diff.loc[diff._merge.ne("both")],"manifest_key_differences")
assert diff._merge.eq("both").all()
m=m.merge(manifest,on=key,validate="one_to_one")
m["source"]=np.where(m.eventyear.le(2020),"Kaggle 2004-2020","Endurance 2021-2023")
gap=m.finishtime-m.swimtime-m.biketime-m.runtime
m["flag_qc113"]=m.finishtime.le(m.swimtime+m.biketime)
assert m.flag_qc113.equals(m.split_II.eq("excluded_total"))
m["flag_inconsistent144"]=gap.lt(0) & ~m.flag_qc113 & m.eventyear.ge(2021)
assert m.loc[m.flag_inconsistent144,"split_II"].eq("test").all()
assert not (m.flag_qc113 & m.flag_inconsistent144).any()
m["flag_bike_gt_12h"]=m.biketime.gt(43200)
m["flag_swim_lt_10min"]=m.swimtime.lt(600)
m["flag_other_finish_lt_sum"]=gap.lt(0) & ~m.flag_qc113 & ~m.flag_inconsistent144
m["gap_min"]=(gap/60).round(4)
flags=[c for c in m if c.startswith("flag_")]
hand=read(prior/"out/flagged_ids.csv").set_index("resultid")
new=m.loc[m[flags].any(axis=1),hand.columns.tolist()+["resultid"]].set_index("resultid")
assert hand.index.is_unique
comparison=new.reset_index().merge(hand.reset_index(),how="outer",indicator=True,on="resultid",suffixes=("_actual","_handoff"))
bad=comparison._merge.ne("both")
for column in hand.columns:
    bad |= comparison[f"{column}_actual"].ne(comparison[f"{column}_handoff"])
save(comparison.loc[bad],"flagged_id_differences")
if bad.any():
    raise ValueError("V06 mismatch: inspect flagged_id_differences.csv before V07")
save(pd.concat([summary(m.loc[m[flag]],["source","split_II","eventyear"]).assign(flag=flag) for flag in flags]),"v06_flag_summary")
save(new.reset_index().merge(race[["raceid","eventlocation"]],on="raceid",validate="many_to_one").groupby(["raceid","eventyear","eventlocation"],as_index=False).agg(**{f:(f,"sum") for f in flags},min_gap_min=("gap_min","min")),"v06_flagged_races")
remove=hand.index[hand.flag_inconsistent144]
waterfall=read(prior/"out/sample_waterfall.csv")
end=waterfall.loc[waterfall.scope.eq("Endurance 2021-2023") & waterfall.step.eq(9)].iloc[0]
assert int(end.rows_before)==int(m.eventyear.ge(2021).sum())
assert int(end.rows_after)==int(m.split_II.eq("test").sum())
assert int(end.removed)==int(m.flag_qc113.sum())
assert int(end.races_after)==m.loc[m.split_II.eq("test"),"raceid"].nunique()
del raw, data, diff

reported=read(metrics/"all_models.csv")
id_data=m.set_index("resultid")
score=[]
for evaluation in ["I","II"]:
    expected=id_data.loc[id_data[f"split_{evaluation}"].eq("test")]
    for cp in cfg["checkpoints"]:
        p=pq.read_table(khue/"predictions.parquet",filters=[("split","=",evaluation),("checkpoint","=",cp)]).to_pandas()
        expected_models=set(reported.loc[reported.split.eq(evaluation)&reported.checkpoint.eq(cp),"model"])
        assert set(p.model)==expected_models
        for (model,seed),g in p.groupby(["model","seed"],observed=True):
            assert g.resultid.is_unique and len(g)==len(expected) and g.resultid.isin(expected.index).all()
            lookup=expected.reindex(g.resultid)
            assert np.array_equal(g.raceid,lookup.raceid)
            assert np.array_equal(g.eventyear,lookup.eventyear)
            assert np.array_equal(g.actual_finish_seconds,lookup.finishtime)
            assert np.isfinite(g.pred_finish_seconds).all()
            error=(g.pred_finish_seconds-g.actual_finish_seconds).abs()/60
            kept=~g.resultid.isin(remove)
            if evaluation=="II":
                assert g.loc[~kept,"resultid"].isin(remove).all() and (~kept).sum()==len(remove)
            ref=reported.loc[reported.split.eq(evaluation)&reported.checkpoint.eq(cp)&reported.model.eq(model),"mae_minutes"].item()
            assert np.isclose(error.mean(),ref,atol=1e-8,rtol=0)
            score.append((evaluation,cp,model,seed,len(g),g.raceid.nunique(),error.mean(),int(kept.sum()),g.loc[kept,"raceid"].nunique(),error.loc[kept].mean()))
s=pd.DataFrame(score,columns=["split","checkpoint","model","seed","n_main","races_main","mae_main","n_without144","races_without144","mae_without144"])
assert not s.duplicated(["split","checkpoint","model"]).any()
s["delta_remove144"]=s.mae_without144-s.mae_main
for sample in ["main","without144"]:
    mae="mae_"+sample
    s["rank_"+sample]=s.groupby(["split","checkpoint"])[mae].rank(method="min")
    baseline=s.loc[s.model.eq("B2")].set_index(["split","checkpoint"])[mae]
    s["delta_vs_B2_"+sample]=s[mae]-s.set_index(["split","checkpoint"]).index.map(baseline)
s["rank_changed"]=s.rank_main.ne(s.rank_without144)
save(s.loc[s.split.eq("II")],"qc_sensitivity_legacy")
pre=read(metrics/"before_consistency_check.csv")
pre=pre.loc[pre.split.eq("II")].merge(s,on=["split","checkpoint","model"],validate="one_to_one")
pre["delta_main_minus_before113"]=pre.mae_main-pre.mae
save(pre[["split","checkpoint","model","n_test","races","mae","n_main","races_main","mae_main","delta_main_minus_before113"]],"qc113_aggregate_reference")

pair=[]
for evaluation,g in s.groupby("split"):
    for sample in ["main","without144"]:
        if evaluation=="I" and sample!="main":
            continue
        table=g.pivot(index="model",columns="checkpoint",values="mae_"+sample)
        for model,row in table.iterrows():
            for later,earlier in [("C1","C0"),("C2","C1"),("C2","C0")]:
                if pd.notna(row[later]) and pd.notna(row[earlier]):
                    pair.append((evaluation,sample,"checkpoint",model,later,earlier,row[later]-row[earlier]))
        for cp in table:
            for left,right in combinations(["CatBoost_ref","RF","LR","B2","B1","B0"],2):
                if left in table.index and right in table.index and pd.notna(table.at[left,cp]) and pd.notna(table.at[right,cp]):
                    pair.append((evaluation,sample,"model",cp,left,right,table.at[left,cp]-table.at[right,cp]))
deltas=pd.DataFrame(pair,columns=["split","sample","type","fixed","left","right","delta_mae_minutes"])
save(deltas,"qc_legacy_deltas")
ii=deltas.loc[deltas.split.eq("II")].pivot(index=["type","fixed","left","right"],columns="sample",values="delta_mae_minutes").reset_index()
save(ii.loc[np.sign(ii.main).ne(np.sign(ii.without144))],"qc_conclusion_changes")

# V10: retain the complete manifest, including its excluded rows, with role and validity explicit.
m["main_scoring_eligible"]=~m.flag_qc113
m["countryiso"]=m.countryiso.replace("","__MISSING__")
save(m,"sample_master")
long=pd.concat([m[key+["source","split_I","split_II","main_scoring_eligible"]].assign(checkpoint=cp,valid=m[f"valid_{cp}"]) for cp in cfg["checkpoints"]],ignore_index=True)
assert not long.duplicated(["resultid","checkpoint"]).any()
save(long,"sample_by_checkpoint")
save(summary(long,["checkpoint","source","split_I","split_II","main_scoring_eligible","valid"]),"sample_checkpoint_summary")
base=["gender","ageband","eventyear"]
sets={"F0":base,"F1":base+["continent"],"F2":base+["countryiso"],"F3":base+["countryiso","eventlocation"]}
features=[]
for family, cols in sets.items():
    for cp, splits in cfg["checkpoints"].items():
        assert splits=={"C0":[],"C1":["swimtime"],"C2":["swimtime","biketime"]}[cp]
        allowed=cols+splits
        assert not set(allowed)&{"finishtime","runtime","gap_min","percentilerank"}
        features.append((family,cp," ".join(allowed)))
save(pd.DataFrame(features,columns=["family","checkpoint","allowed_features"]),"feature_allowlist")

# V11
names={"AF":"Africa","AN":"Antarctica","AS":"Asia","EU":"Europe","NA":"North America","OC":"Oceania","SA":"South America"}
def continent(code):
    overrides={"EH":"Africa","TF":"Africa","VA":"Europe","NEU":"Neutral","XXX":"Unspecified","__MISSING__":"Missing"}
    if code in overrides:
        return overrides[code]
    try:
        return names[pc.country_alpha2_to_continent_code(code)]
    except KeyError:
        return {"AQ":"Antarctica","TL":"Asia","PN":"Oceania","UM":"Oceania","SX":"North America","CW":"North America","BQ":"North America","SS":"Africa","XK":"Europe","__MISSING__":"Missing"}.get(code,"Unmapped")

countries=read(dao/"countries_rows.csv").set_index("countryiso")
assert countries.index.is_unique
countries.loc["__MISSING__",["countryname","countrytype"]]=["Missing",""]
countries["continent"]=[continent(c) for c in countries.index]
countries["mapping_source"]="pycountry-convert with explicit exceptions"
countries.loc[["EH","TF","VA"],"mapping_source"]="https://unstats.un.org/unsd/methodology/m49/"
countries.loc[["NEU","XXX","__MISSING__"],"mapping_source"]="Non-geographic labels from Dao schema"
countries["sample_rows"]=m.countryiso.value_counts().reindex(countries.index,fill_value=0)
save(countries.reset_index(),"country_continent")
coverage=m.groupby("countryiso",as_index=False).agg(rows=("resultid","size"),races=("raceid","nunique"))
coverage=coverage.merge(countries[["continent"]],left_on="countryiso",right_index=True,how="left",validate="one_to_one")
save(coverage,"country_coverage")
assert countries.loc["NA","continent"]=="Africa"
assert not (coverage.continent.isna()|coverage.continent.eq("Unmapped")).any()

# V12
roles=m[key+["source"]].copy()
windows={"D1":{"fit":(2004,2012),"validation":(2013,2014)},
         "D2":{"fit":(2004,2014),"validation":(2015,2016)},
         "I":{"fit":(2004,2016),"calibration":(2017,2018),"test":(2019,2020)},
         "II":{"fit":(2004,2018),"calibration":(2019,2020),"test":(2021,2023)}}
role_summary=[]
for period, periods in windows.items():
    named=list(periods)
    role=np.select([m.eventyear.between(*periods[label]) for label in named],named,"unused")
    roles[period]=np.where((role=="test")&m.flag_qc113,"excluded_total",role)
    if period in ("I","II"):
        assert np.array_equal(np.where(roles[period].eq("calibration"),"unused",roles[period]),m["split_"+period])
    active=roles.loc[roles[period].isin(named)]
    assert active.groupby("raceid")[period].nunique().max()==1
    role_summary.append(summary(roles,[period]).rename(columns={period:"role"}).assign(evaluation=period))
save(roles,"split_roles")
save(pd.concat(role_summary),"split_role_summary")

# V13: candidates are lexical evidence. Edition-specific review controls verified IDs.
loc=race.loc[race.raceid.isin(m.raceid)].copy().sort_values("raceid")
assert loc.raceid.is_unique and set(loc.raceid)==set(m.raceid)
def normalize(name):
    name=unicodedata.normalize("NFKD",name.casefold())
    name="".join(c for c in name if not unicodedata.combining(c))
    name=re.sub(r"^\s*ironman\s*70[.\s]*3\s*","",name)
    return re.sub(r"[^a-z0-9]+"," ",name).strip()
loc["candidate_name"]=loc.eventlocation.map(normalize)
loc["source"]=np.where(loc.eventyear.le(2020),"Kaggle 2004-2020","Endurance 2021-2023")
loc["status"]="unverified"
loc["location_id"]=""
loc["city"]=""
loc["countryiso"]=""
loc["evidence"]="Check organizer edition results and course guide for city, country, and year"
loc["review_priority"]=np.where(loc.candidate_name.str.contains("championship|world|virtual|tbd"),"verify edition and host","verify city and aliases")
loc["candidate_races"]=loc.groupby("candidate_name").raceid.transform("size")
review=work/"scripts/location_review.csv"
if review.exists():
    manual=read(review).set_index("raceid")
    assert manual.index.is_unique
    loc=loc.set_index("raceid")
    assert manual.index.isin(loc.index).all()
    for c in ["eventyear","eventlocation"]:
        assert np.array_equal(loc.loc[manual.index,c],manual[c])
    for c in ["location_id","city","countryiso","evidence"]:
        assert manual[c].ne("").all()
        loc.loc[manual.index,c]=manual[c]
    loc.loc[manual.index,"status"]="verified"
    loc=loc.reset_index()
loc["web_source_url"]=loc.evidence.where(loc.evidence.str.startswith("https://"),"")
assert loc.loc[loc.status.eq("verified"),"web_source_url"].ne("").all()
save(loc,"location_map")
(logs/"location_map.sha256").write_text(digest(out/"location_map.csv")+"\n")
save(loc.groupby(["source","status"],as_index=False).agg(races=("raceid","size"),raw_names=("eventlocation","nunique")),"location_map_summary")

# V14: count by race then weight by the actual test rows.
tiers=[]
for period in ["I","II"]:
    r=roles.groupby(["raceid",period],as_index=False).size().rename(columns={"size":"rows",period:"role"}).merge(loc,on="raceid",validate="many_to_one")
    for col,label in [("location_id","tier"),("eventlocation","raw_tier")]:
        known=r[col].ne("")
        fit=set(r.loc[r.role.eq("fit")&known,col])
        cal=set(r.loc[r.role.eq("calibration")&known,col])
        r[label]=np.select([~known,r[col].isin(fit),r[col].isin(cal)],["unverified","seen_fit","calibration_only"],"new")
    test=r.loc[r.role.eq("test")].assign(evaluation=period)
    assert test.raceid.is_unique and test.rows.sum()==m[f"split_{period}"].eq("test").sum()
    tiers.append(test)
tiers=pd.concat(tiers)
save(tiers,"location_tiers")
counts=[]
for column in ["tier","raw_tier"]:
    tab=tiers.groupby(["evaluation",column]).agg(rows=("rows","sum"),races=("raceid","nunique"))
    idx=pd.MultiIndex.from_product([["I","II"],["seen_fit","calibration_only","new","unverified"]],names=["evaluation","tier"])
    counts.append(tab.reindex(idx,fill_value=0).reset_index().assign(mapping=column))
save(pd.concat(counts),"location_tier_summary")

# V15
def markdown(frame):
    header="| "+" | ".join(map(str,frame.columns))+" |"
    border="| "+" | ".join("---" for _ in frame.columns)+" |"
    body=["| "+" | ".join(f"{x:.6f}" if isinstance(x,float) else str(x) for x in row)+" |" for row in frame.itertuples(index=False,name=None)]
    return "\n".join([header,border,*body])
sections=[
    (metrics/"all_models.csv","Legacy Evaluation I/II test, all shipped metrics",reported),
    (metrics/"before_consistency_check.csv","Legacy aggregate before the 113 exclusions in II",read(metrics/"before_consistency_check.csv")),
    (out/"qc_sensitivity_legacy.csv","V07 Evaluation II, paired main IDs versus removal of the flagged 144",s.loc[s.split.eq("II")]),
    (out/"qc_legacy_deltas.csv","Exploratory differences in minutes, left minus right",deltas),
    (khue/"v1/metrics_reported.csv","V1 test 2021–2023, notebook's own cohort",read(khue/"v1/metrics_reported.csv"))]
v1_rerun=out/"v1_mae_reproduction.csv"
if v1_rerun.exists():
    table=read(v1_rerun)
    if len(table)==4:
        sections.append((v1_rerun,"V09 replay of V1 test 2021–2023, MAE versus notebook",table))
with (out/"test_seen_log.md").open("w",encoding="utf-8") as f:
    f.write("# V15 · Tham chiếu chưa khóa\n\nKết quả test đã xem trước khi khóa thiết kế. I test 2019–2020, II test 2021–2023. MAE tính theo phút.\n")
    for path,title,frame in sections:
        f.write(f"\n## {title}\n\n{path.relative_to(root).as_posix()}\n\n{markdown(frame)}\n")


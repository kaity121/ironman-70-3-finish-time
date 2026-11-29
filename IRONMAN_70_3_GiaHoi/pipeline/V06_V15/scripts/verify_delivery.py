from pathlib import Path
from hashlib import file_digest
import pandas as pd

work = Path(__file__).resolve().parents[1]
out = work / "out"
logs = work / "logs"

def read(name, **kwargs):
    return pd.read_csv(out / (name + ".csv"), keep_default_na=False, **kwargs)

def check(condition, label):
    if not condition:
        raise ValueError(label)
    print(label)

check(read("manifest_key_differences").empty,"V10 manifest keys: zero differences")
check(read("flagged_id_differences").empty,"V06 flagged IDs and fields: zero differences")
flags=read("v06_flag_summary").groupby("flag").rows.sum()
check(flags.to_dict()=={"flag_bike_gt_12h":75,"flag_inconsistent144":144,"flag_other_finish_lt_sum":1,"flag_qc113":113,"flag_swim_lt_10min":61},"V06 all five flag counts match")
qc=read("qc_sensitivity_legacy")
check(len(qc)==16 and (qc.n_main-qc.n_without144).eq(144).all() and not qc.rank_changed.any() and read("qc_conclusion_changes").empty,"V07 16 groups, ranks and signs unchanged")
print("V07 max absolute change (minutes)",qc.delta_remove144.abs().max())
check(read("v1_dao_count_crosscheck").difference.eq(0).all(),"V08 all 11 Dao count checks match")
counts=read("v1_count_reproduction")
check(counts.loc[counts.reference.ne(""),"difference"].astype(float).eq(0).all(),"V08 all notebook counts match")
v1=out/"v1_mae_reproduction.csv"
if v1.exists():
    auc=read("v1_mae_reproduction")
    check(len(auc)==4 and auc.delta_mae.abs().lt(.01).all(),"V09 all four MAEs within 0.01 minute")
master=read("sample_master",usecols=["resultid","raceid","main_scoring_eligible"],dtype={"resultid":"int64"})
check(master.resultid.is_unique and len(master)==1152658 and master.main_scoring_eligible.sum()==1152545,"V10 serialized master unique and correctly sized")
check(read("sample_checkpoint_summary").rows.sum()==3*len(master),"V10 checkpoint summary covers all IDs at all three checkpoints")
coverage=read("country_coverage")
check(coverage.rows.sum()==len(master) and coverage.loc[coverage.countryiso.eq("NA"),"continent"].item()=="Africa","V11 all rows have a label, NA maps to Africa")
split=read("split_role_summary")
check(split.groupby("evaluation").rows.sum().eq(len(master)).all(),"V12 all four role assignments cover the manifest")
location=read("location_map")
check(location.raceid.is_unique and set(location.raceid)==set(master.raceid),"V13 location table exactly covers sample races")
web=(out/"web_sources.md").read_text(encoding="utf-8-sig")
verified=location.status.eq("verified")
check(location.loc[verified,"web_source_url"].map(lambda u: bool(u) and u in web).all(),"V13 every verified URL appears in web_sources.md")
check(location.loc[~verified,["location_id","web_source_url"]].eq("").all().all(),"V13 pending races carry empty verified keys and URLs")
with (out/"location_map.csv").open("rb") as stream:
    check(file_digest(stream,"sha256").hexdigest()==(logs/"location_map.sha256").read_text().strip(),"V13 map SHA-256 matches")
tier=read("location_tier_summary")
check(tier.groupby(["evaluation","mapping"]).rows.sum().to_dict()=={("I","tier"):125912,("I","raw_tier"):125912,("II","tier"):329366,("II","raw_tier"):329366},"V14 both mappings sum to each test population")
check(tier.groupby(["evaluation","mapping"]).races.sum().to_dict()=={("I","tier"):127,("I","raw_tier"):127,("II","tier"):258,("II","raw_tier"):258},"V14 each race belongs to a single tier")
print(tier.to_string(index=False))

test_log=out/"test_seen_log.md"
heading="\n## Số thăm dò đã báo trong checklist V01–V40\n"
text=test_log.read_text(encoding="utf-8").split(heading)[0]
test_log.write_text(text+heading+"""
Nguồn ghi chú bổ sung V01–V40, phần T4 và bảng phương án chạy, trong
docs/Checklist_V01-V40_V2.txt, phần T4.

Mẫu là test chính của hai kỳ trong gói Khuê. Đây là ΔMAE phút đã xem trước khi khóa thiết kế.

| Kỳ | So sánh | Mốc hoặc chuyển mốc | ΔMAE đã báo |
|---|---|---|---|
| I | RF | C1−C0, C2−C1 | −8,40 / −13,47 |
| II | RF | C1−C0, C2−C1 | −8,42 / −17,83 |
| I | CatBoost_ref−RF | C0, C1, C2 | −0,69 / −0,23 / −0,40 |
| II | CatBoost_ref−RF | C0, C1, C2 | −0,34 / −0,19 / −0,03 |

Ghi chú mô tả bootstrap thăm dò 2.000 lần cho RF. Bảng V07 ghi chênh lệch MAE gộp theo lượt tính trực tiếp từ Parquet.
""",encoding="utf-8")


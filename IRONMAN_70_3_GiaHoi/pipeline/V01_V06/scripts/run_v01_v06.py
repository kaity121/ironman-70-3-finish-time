# Codex V01–V06, portable repository layout.
import argparse, hashlib, json, platform, sys, time, re
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DAO = ROOT.parents[1] / "data/dao"
KHUE = ROOT.parents[1] / "reference/khue"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
(ROOT / "logs").mkdir(exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--old-cleaned", type=Path, default=ROOT.parents[1] / "data/legacy_cleaned")
args = ap.parse_args()
OLD = args.old_cleaned.resolve()

AGEGROUPS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64", "65-69", "70-74"]
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rd(path, **kw):
    # keep_default_na=False de giu ma quoc gia "NA" (Namibia); doc tat ca la chuoi
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", **kw)


t0 = time.time()
# =====================================================================
# V01 - kiem ke dau vao
# =====================================================================
log("== V01 kiem ke")
inv = []


def add_inv(name, path, kind, rows, cols, keys, key_unique, note=""):
    inv.append(dict(file=name, path=path.relative_to(ROOT.parents[1]).as_posix() if path.is_relative_to(ROOT.parents[1]) else path.name,
                    kind=kind, bytes=path.stat().st_size, sha256=sha256(path), rows=rows,
                    n_columns=len(cols), columns="|".join(cols), key=keys, key_unique=key_unique, note=note))


dao_keys = {"athletes_rows.csv": "athleteid", "races_rows.csv": "raceid", "results.csv": "resultid",
            "countries_rows.csv": "countryiso"}
for f in sorted(DAO.glob("*.csv")):
    d = rd(f)
    k = dao_keys.get(f.name, "")
    add_inv(f.name, f, "csv(Dao)", len(d), list(d.columns), k, (d[k].is_unique if k else ""))
    log(f"  {f.name}: {len(d)} dong, {len(d.columns)} cot")
    del d
for n in ["Athletes.csv", "Races.csv", "Results.csv"]:
    d = rd(OLD / n)
    k = {"Athletes.csv": "AthleteID", "Races.csv": "RaceID", "Results.csv": "ResultID"}[n]
    add_inv(n, OLD / n, "csv(nhom, cleaned_data)", len(d), list(d.columns), k, d[k].is_unique)
    del d
pf = pq.ParquetFile(KHUE / "predictions.parquet")
pred_cols = ["resultid", "split", "checkpoint", "model", "seed"]
pred = pq.read_table(KHUE / "predictions.parquet", columns=pred_cols + ["pred_finish_seconds", "actual_finish_seconds", "raceid", "eventyear"]).to_pandas()
pk_unique = not pred.duplicated(pred_cols).any()
add_inv("predictions.parquet", KHUE / "predictions.parquet", "parquet(Khue)", pf.metadata.num_rows,
        [f.name for f in pf.schema_arrow], "resultid,split,checkpoint,model,seed", pk_unique)
man = pd.read_parquet(KHUE / "cohort_manifest.parquet")
mf = pq.ParquetFile(KHUE / "cohort_manifest.parquet")
add_inv("cohort_manifest.parquet", KHUE / "cohort_manifest.parquet", "parquet(Khue)", mf.metadata.num_rows,
        [f.name for f in mf.schema_arrow], "resultid", man.resultid.is_unique)
for jf in ["config/run.json", "config/sources.json", "config/input_sha256.json"]:
    p = KHUE / jf
    add_inv(jf, p, "json(Khue)", len(json.loads(p.read_text())), list(json.loads(p.read_text()).keys()), "", "")
inv_df = pd.DataFrame(inv)
inv_df.to_csv(OUT / "inventory_v01.csv", index=False)

sha_cfg = json.loads((KHUE / "config/input_sha256.json").read_text())
sha_ok = {}
for n in ["Athletes.csv", "Races.csv", "Results.csv"]:
    sha_ok[n] = (sha256(OLD / n) == sha_cfg[n])
    log(f"  SHA-256 {n} khop config/input_sha256.json: {sha_ok[n]}")
log(f"  predictions: {len(pred)} dong; khoa 5 cot duy nhat: {pk_unique}; split={sorted(pred.split.unique())}; "
    f"checkpoint={sorted(pred.checkpoint.unique())}; model={sorted(pred.model.unique())}; seed={sorted(pred.seed.unique())}")
log(f"  manifest: {len(man)} dong; resultid duy nhat: {man.resultid.is_unique}; "
    f"split_I={man.split_I.value_counts().to_dict()}; split_II={man.split_II.value_counts().to_dict()}")
env = dict(python=sys.version.split()[0], platform=platform.platform(), pandas=pd.__version__, numpy=np.__version__)
import pyarrow
env["pyarrow"] = pyarrow.__version__

# =====================================================================
# V02 - doi chieu ba CSV cua nhom (cleaned_data) voi goi Dao
# =====================================================================
log("== V02 doi chieu nguon")
G = {"Results": rd(OLD / "Results.csv"), "Athletes": rd(OLD / "Athletes.csv"), "Races": rd(OLD / "Races.csv")}
D = {"Results": rd(DAO / "results.csv"), "Athletes": rd(DAO / "athletes_rows.csv"), "Races": rd(DAO / "races_rows.csv")}
spec = {"Results": ("ResultID", "resultid"), "Athletes": ("AthleteID", "athleteid"), "Races": ("RaceID", "raceid")}
rows = []


def num_equal(a, b, tol=1e-9):
    # chenh lech nho hon 1e-9 duoc coi la cung gia tri (khac nhau chi o bieu dien dau phay dong)
    x = pd.to_numeric(a, errors="coerce"); y = pd.to_numeric(b, errors="coerce")
    both_nan = x.isna() & y.isna()
    return ((x - y).abs() <= tol) | both_nan


for tab, (gk, dk) in spec.items():
    g, d = G[tab], D[tab]
    g.columns = [c.lower() for c in g.columns]
    gk = gk.lower()
    dupg, dupd = int(g[gk].duplicated().sum()), int(d[dk].duplicated().sum())
    sg, sd = set(g[gk]), set(d[dk])
    miss_in_d, miss_in_g = len(sg - sd), len(sd - sg)
    gi = g.drop_duplicates(gk).set_index(gk)
    di = d.drop_duplicates(dk).set_index(dk)
    common = gi.index.intersection(di.index)
    gi, di = gi.loc[common], di.loc[common]
    cols = [c for c in gi.columns if c in di.columns]
    only_g = [c for c in gi.columns if c not in di.columns]
    only_d = [c for c in di.columns if c not in gi.columns]
    for c in cols:
        a, b = gi[c], di[c]
        exact = int((a != b).sum())
        if c in {"eventlocation"}:
            strip = int((a.str.strip() != b.str.strip()).sum())
        else:
            strip = ""
        if c in {"gender", "agegroup", "athletetype", "countryiso", "eventlocation"}:
            numd = ""
        else:
            numd = int((~num_equal(a, b)).sum())
        status = "khop" if exact == 0 else ("khop_so_hoc_khac_dinh_dang" if numd == 0 else "KHAC")
        maxd = ""
        if numd != "" and exact != 0:
            maxd = float((pd.to_numeric(a, errors="coerce") - pd.to_numeric(b, errors="coerce")).abs().max())
        if c == "eventlocation" and exact != 0 and strip == 0:
            status = "khop_sau_strip"
        rows.append(dict(table=tab, column=c, key=gk, n_group=len(g), n_dao=len(d), n_common=len(common),
                         dup_key_group=dupg, dup_key_dao=dupd, key_missing_in_dao=miss_in_d,
                         key_missing_in_group=miss_in_g, diff_exact=exact, diff_after_strip=strip,
                         diff_numeric=numd, max_abs_numeric_diff=maxd, status=status,
                         note=("so sanh voi ma 'NA' giu nguyen" if c == "countryiso" else
                               ("chuoi khac nhau chi o dang bieu dien so thuc (vi du 0.44999999999999996 so voi 0.45); chenh lech so <= 1e-9" if (numd == 0 and exact != 0) else ""))))
    for c in only_g:
        rows.append(dict(table=tab, column=c, key=gk, n_group=len(g), n_dao=len(d), n_common=len(common),
                         status="chi co o nhom", note="cot khong co trong goi Dao"))
    for c in only_d:
        rows.append(dict(table=tab, column=c, key=gk, n_group=len(g), n_dao=len(d), n_common=len(common),
                         status="chi co o Dao", note="cot khong co trong cleaned_data cua nhom"))
    log(f"  {tab}: nhom={len(g)} Dao={len(d)} chung={len(common)} thieu_o_Dao={miss_in_d} thieu_o_nhom={miss_in_g} trung_khoa={dupg}/{dupd}")
eq = pd.DataFrame(rows)
# hang meta: SHA va nguon Drive
meta = [dict(table="(meta)", column=f"SHA-256 {n}", status="khop config/input_sha256.json" if ok else "KHONG khop",
             note="cleaned_data trong ZIP cu la dung snapshot Khue da dung" if ok else "") for n, ok in sha_ok.items()]
meta.append(dict(table="(meta)", column="link config/sources.json (Drive)", status="chua truy cap",
                 note="Ban sao cleaned_data trong ban luu DBI202 da xac minh bang SHA-256. Quyen truy cap lien ket cu chua duoc xac nhan."))
eq = pd.concat([eq, pd.DataFrame(meta)], ignore_index=True)
eq.to_csv(OUT / "source_equivalence.csv", index=False)
n_na = int((D["Athletes"].countryiso == "NA").sum()); n_empty = int((D["Athletes"].countryiso == "").sum())
log(f"  Athletes.countryiso: 'NA'={n_na} dong, rong={n_empty} dong (giu nguyen)")
bad = eq[eq.status.isin(["KHAC"])]
log(f"  so (bang,cot) khac nhau: {len(bad)}")
del G

# =====================================================================
# V03 - athleteid
# =====================================================================
log("== V03 athleteid")
A = D["Athletes"].copy()
R = D["Results"].copy()
Rk = D["Races"].copy()
A["athleteid_i"] = A.athleteid.astype(int)
combo_cols = ["gender", "agegroup", "ageband", "athletetype", "countryiso"]
n_ids = A.athleteid.nunique()
n_combo = len(A[combo_cols].drop_duplicates())
n_combo_ex = len(A[["gender", "agegroup", "athletetype", "countryiso"]].drop_duplicates())
# id duoc gan theo thu tu sap xep cua to hop?
A_sorted = A.sort_values(["gender", "agegroup", "countryiso"], kind="stable").reset_index(drop=True)
mono_gac = bool(A_sorted.athleteid_i.is_monotonic_increasing)
A_sorted2 = A.sort_values(["gender", "athletetype", "agegroup", "countryiso"], kind="stable")
mono_any = {"gender,agegroup,countryiso": mono_gac}
R["athleteid_i"] = R.athleteid.astype(int)
per_id = R.groupby("athleteid_i").size()
pair = R.groupby(["raceid", "athleteid"]).size()
multi_pair = int((pair > 1).sum())
log(f"  ID={n_ids}; to hop (gioi,nhom tuoi,tuoi,loai,quoc gia)={n_combo}; khong tinh ageband={n_combo_ex}")
log(f"  ket qua/ID: min={per_id.min()} trung vi={int(per_id.median())} max={per_id.max()}")
log(f"  cap (raceid,athleteid) co >1 ket qua: {multi_pair} / {len(pair)}; max trong mot giai={int(pair.max())}")
log(f"  ID tang theo sap xep (gioi,nhom tuoi,quoc gia): {mono_gac}")
yrs = R.merge(Rk, on="raceid").assign(y=lambda x: x.eventyear.astype(int)).groupby("athleteid_i").y.agg(["min", "max"])
span = int(((yrs["max"] - yrs["min"]) >= 10).sum())
# Preserve the verified scan of the original archive; the new repo contains different source files.
old_sources = json.loads((ROOT/"evidence/v03_schema_audit.json").read_text(encoding="utf-8"))
schema_hits = [line for f in old_sources if f["path"].endswith(".sql") for line in f["line_numbers"]]
etl_hits = [line for f in old_sources if not f["path"].endswith(".sql") for line in f["line_numbers"]]
schema = ROOT/"evidence/Triathlon_Schema.sql"
schema_sha, = [f["sha256"] for f in old_sources if f["path"].endswith("/Triathlon_Schema.sql")]
assert sha256(schema) == schema_sha
log(f"  tim 'athleteid' trong schema/ETL cu: sql={len(schema_hits)} dong, py/ipynb={len(etl_hits)} dong")
note = f"""# athleteid_note.md - nghia cua athleteid

Chay: `python3 scripts/run_v01_v06.py ...` (V03). Du lieu: `data/dao/athletes_rows.csv`, `results.csv`, `races_rows.csv`.

## Ket luan
**athleteid khong phai ID ca nhan. Day la ID dai dien cho mot nhom ho so (to hop gioi x nhom tuoi x loai VDV x quoc gia).** Ket luan nay dua tren bang chung du lieu duoi day; nguon goc (ETL tao ID) **chua xac minh** (xem muc 'Chua xac minh').

## Bang chung (da chay)
| # | Kiem tra | Ket qua |
|---|---|---|
| 1 | So athleteid duy nhat | {n_ids} |
| 2 | So to hop duy nhat (gender, agegroup, ageband, athletetype, countryiso) | {n_combo} (bang so ID; quan he mot-mot) |
| 3 | So ket qua tren moi athleteid | min {per_id.min()}, trung vi {int(per_id.median())}, max {per_id.max()} |
| 4 | So cap (raceid, athleteid) co hon 1 ket qua | {multi_pair} / {len(pair)}; nhieu nhat {int(pair.max())} ket qua cua cung mot athleteid trong mot giai |
| 5 | So athleteid xuat hien cach nhau >= 10 nam | {span} |
| 6 | ID tang dan theo thu tu sap xep (gender, agegroup, countryiso) | {mono_gac} |
| 7 | Cot dinh danh ca nhan (ten, ngay sinh, bib) trong athletes_rows.csv | khong co; cot: {', '.join(A.columns[:6])} |

Doc bang chung: (2) cho thay ID khong them thong tin ngoai to hop thuoc tinh; (3)-(4) mot ID co hang nghin ket qua va co nhieu ket qua trong cung mot giai, dieu khong the xay ra voi mot nguoi chay mot cu ly mot lan; (1)-(2) cung gioi han ID o con so {n_ids}, qua nho de la tong so VDV trong 20 nam.

## He qua cho thiet ke
- Khong gom, khong chia tap, khong bootstrap theo athleteid nhu theo ca nhan. Don vi lay mau lai la **giai** (raceid).
- Khong dem so VDV duy nhat tu athleteid; 'luot' = resultid.
- Khong suy luan hanh vi ca nhan hay su phu thuoc giua cac lan thi cua mot nguoi tu bang nay.

## Chua xac minh
- Schema SQL trong ZIP cu (`Week 3/File code/Triathlon_Schema.sql`): bang Athletes khai bao `AthleteID INT PRIMARY KEY` kem Gender, AgeGroup, AgeBand, AthleteType, CountryISO; khong co cot dinh danh ca nhan. So dong chua 'athleteid' trong file .sql: {len(schema_hits)}.
- ETL tao ID: tim 'athleteid' trong `*.py`/`*.ipynb` cua ZIP cu cho {len(etl_hits)} dong. {'Khong tim thay ma tao ID; ' if not etl_hits else ''}can hoi nhom (nguoi dung ETL Week 2-3) de xac nhan co chu y gan ID theo to hop hay khong.
"""
(OUT / "athleteid_note.md").write_text(note, encoding="utf-8")

# =====================================================================
# V04 - waterfall tu goi Dao den manifest cua Khue
# =====================================================================
log("== V04 waterfall")
df = R.merge(A[["athleteid", "gender", "agegroup", "ageband", "athletetype", "countryiso"]], on="athleteid", how="left", validate="many_to_one") \
      .merge(Rk, on="raceid", how="left", validate="many_to_one")
assert len(df) == len(R) and df.gender.notna().all() and df.eventyear.notna().all()
for c in ["swimtime", "transition1time", "biketime", "transition2time", "runtime", "finishtime"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["resultid_i"] = df.resultid.astype(int)
df["raceid_i"] = df.raceid.astype(int)
df["year"] = df.eventyear.astype(int)
df["source"] = np.where(df.year <= 2020, "Kaggle 2004-2020", "Endurance 2021-2023")
tcols = ["swimtime", "biketime", "finishtime"]
steps = [
    ("Relay", "athletetype != 'Relay'", lambda d: d.athletetype != "Relay"),
    ("Professional", "athletetype != 'Professional'", lambda d: d.athletetype != "Professional"),
    ("AgeGroup 00", "agegroup != '00'", lambda d: d.agegroup != "00"),
    ("AgeGroup ngoai 18-74", "agegroup in 18-24..70-74", lambda d: d.agegroup.isin(AGEGROUPS)),
    ("Gioi khac M/F", "gender in {M,F}", lambda d: d.gender.isin(["M", "F"])),
    ("SwimTime <= 0 hoac thieu", "swimtime > 0 va huu han", lambda d: np.isfinite(d.swimtime) & (d.swimtime > 0)),
    ("BikeTime <= 0 hoac thieu", "biketime > 0 va huu han", lambda d: np.isfinite(d.biketime) & (d.biketime > 0)),
    ("FinishTime <= 0 hoac thieu", "finishtime > 0 va huu han", lambda d: np.isfinite(d.finishtime) & (d.finishtime > 0)),
]
wf = []
for scope in ["Tong", "Kaggle 2004-2020", "Endurance 2021-2023"]:
    cur = df if scope == "Tong" else df[df.source == scope]
    wf.append(dict(scope=scope, step=0, rule="Tong dong results.csv", rows_before=len(cur), rows_after=len(cur), removed=0,
                   races_after=cur.raceid_i.nunique()))
    for i, (name, rule, fn) in enumerate(steps, 1):
        before = len(cur)
        cur = cur[fn(cur)]
        wf.append(dict(scope=scope, step=i, rule=f"Giu: {rule}  (loai: {name})", rows_before=before, rows_after=len(cur),
                       removed=before - len(cur), races_after=cur.raceid_i.nunique()))
    if scope == "Tong":
        main = cur.copy()
# so sanh voi manifest
mset, mid = set(man.resultid), set(main.resultid_i)
log(f"  mau dung lai: {len(main)} dong; manifest: {len(man)}; ID chi o minh: {len(mid - mset)}; chi o manifest: {len(mset - mid)}")
mm = main.merge(man.rename(columns={"resultid": "resultid_i"}), on="resultid_i", how="left")
assert mm.split_I.notna().all()
mm["valid_total"] = mm.finishtime > (mm.swimtime + mm.biketime)
# QC: re-derive vai tro tu quy tac cua Khue (doc-lap voi cot split trong manifest)
exp_I = np.select([mm.year.between(2004, 2016), mm.year.between(2019, 2020) & mm.valid_total, mm.year.between(2019, 2020) & ~mm.valid_total], ["fit", "test", "excluded_total"], "unused")
exp_II = np.select([mm.year.between(2004, 2018), mm.year.between(2021, 2023) & mm.valid_total, mm.year.between(2021, 2023) & ~mm.valid_total], ["fit", "test", "excluded_total"], "unused")
role_ok_I = bool((exp_I == mm.split_I.to_numpy()).all()); role_ok_II = bool((exp_II == mm.split_II.to_numpy()).all())
log(f"  vai tro fit/test dung lai khop manifest: I={role_ok_I} II={role_ok_II}")
endur = mm[mm.source == "Endurance 2021-2023"]
qc_before = len(endur[endur.year >= 2021])
wf.append(dict(scope="Endurance 2021-2023", step=len(steps) + 1, rule="QC cua Khue: giu FinishTime > SwimTime+BikeTime (test II)",
               rows_before=len(endur), rows_after=int((endur.valid_total).sum()), removed=int((~endur.valid_total).sum()),
               races_after=endur[endur.valid_total].raceid_i.nunique()))
wf.append(dict(scope="Tong", step=len(steps) + 1, rule="QC cua Khue: giu FinishTime > SwimTime+BikeTime",
               rows_before=len(mm), rows_after=int(mm.valid_total.sum()), removed=int((~mm.valid_total).sum()),
               races_after=mm[mm.valid_total].raceid_i.nunique()))
wf_df = pd.DataFrame(wf)
wf_df.to_csv(OUT / "sample_waterfall.csv", index=False)
for _, r in wf_df[wf_df.scope == "Tong"].iterrows():
    log(f"  Tong b{r.step}: {r.rows_before} -> {r.rows_after} (-{r.removed}) giai={r.races_after}")
for _, r in wf_df[wf_df.scope == "Endurance 2021-2023"].iterrows():
    log(f"  Endurance b{r.step}: {r.rows_before} -> {r.rows_after} (-{r.removed}) giai={r.races_after}")
for _, r in wf_df[wf_df.scope == "Kaggle 2004-2020"].iterrows():
    log(f"  Kaggle b{r.step}: {r.rows_before} -> {r.rows_after} (-{r.removed}) giai={r.races_after}")

# --- doi chieu so tham chieu
def cnt(mask):
    return int(mask.sum())

e_all = df[df.source == "Endurance 2021-2023"]
k_all = df[df.source == "Kaggle 2004-2020"]
sw0_all = cnt(df.swimtime == 0)
sw0_after_rp = cnt((df.swimtime == 0) & ~df.athletetype.isin(["Relay", "Professional"]))
sw0_after_75 = cnt((df.swimtime == 0) & df.athletetype.eq("Age-Group") & df.agegroup.isin(AGEGROUPS) & df.gender.isin(["M", "F"]))
tr = lambda s: wf_df[(wf_df.scope == s)].set_index("step").rows_after
te = tr("Endurance 2021-2023"); tk = tr("Kaggle 2004-2020")
# chuoi Endurance theo checklist: 346171, 342716, 339356, 339082, 329479, 329366
end_chain = [len(e_all)]
cur = e_all
for name, rule, fn in steps[:2]:
    cur = cur[fn(cur)]; end_chain.append(len(cur))
cur = cur[steps[3][2](cur)]; end_chain.append(len(cur))   # 75+/00
cur = cur[steps[5][2](cur)]; end_chain.append(len(cur))   # swim
end_chain.append(int(te[len(steps)]))                      # sau cac buoc loc (= 329.479)
end_chain.append(int(te[len(steps) + 1]))                  # sau QC (= 329.366)
refs = [
    ("Tong dong results.csv", 1186229, len(df)),
    ("Kaggle 2004-2020 (tong)", 840058, len(k_all)),
    ("Kaggle sau loc dan so, truoc QC", 823179, int(tk[len(steps)])),
    ("Endurance 2021-2023 (tong)", 346171, end_chain[0]),
    ("Endurance sau bo Relay", 342716, end_chain[1]),
    ("Endurance sau bo PRO", 339356, end_chain[2]),
    ("Endurance sau bo nhom tuoi ngoai 18-74", 339082, end_chain[3]),
    ("Endurance sau bo SwimTime=0 (truoc QC)", 329479, end_chain[4]),
    ("Endurance sau QC FinishTime>Swim+Bike", 329366, end_chain[6]),
    ("SwimTime=0, tat ca dong", 9724, sw0_all),
    ("SwimTime=0 sau bo Relay/PRO", 9609, sw0_after_rp),
    ("SwimTime=0 sau bo nhom tuoi ngoai 18-74", 9603, sw0_after_75),
    ("Hieu: Relay+PRO co SwimTime=0", 115, sw0_all - sw0_after_rp),
    ("Hieu: 75+ co SwimTime=0", 6, sw0_after_rp - sw0_after_75),
    ("Hieu 339082-329479 (bo swim=0)", 9603, end_chain[3] - end_chain[4]),
    ("Hieu 329479-329366 (QC)", 113, end_chain[4] - end_chain[6]),
    ("Manifest: tong dong", 1152658, len(man)),
    ("Manifest: I fit", 495489, int((man.split_I == "fit").sum())),
    ("Manifest: I test", 125912, int((man.split_I == "test").sum())),
    ("Manifest: II fit", 697267, int((man.split_II == "fit").sum())),
    ("Manifest: II test", 329366, int((man.split_II == "test").sum())),
    ("Manifest: II excluded_total", 113, int((man.split_II == "excluded_total").sum())),
    ("Manifest: I test so giai", 127, int(man[man.split_I == "test"].raceid.nunique())),
    ("Manifest: II test so giai", 258, int(man[man.split_II == "test"].raceid.nunique())),
]
ref_df = pd.DataFrame(refs, columns=["muc", "so_tham_chieu", "so_chay_lai"])
ref_df["lech"] = ref_df.so_chay_lai - ref_df.so_tham_chieu
ref_df["trang_thai"] = np.where(ref_df.lech == 0, "khop", "LECH")
ref_df.to_csv(OUT / "reference_check_v04.csv", index=False)
log(f"  doi chieu tham chieu: {int((ref_df.lech == 0).sum())}/{len(ref_df)} khop; lech={ref_df[ref_df.lech != 0].muc.tolist()}")
# doi chieu bang snapshot theo nam cua Dao
snap = rd(DAO / "dao_snapshot_by_year_rows.csv")
snap = snap.apply(pd.to_numeric, errors="ignore") if False else snap
chk = []
for _, s in snap.iterrows():
    y = int(s.eventyear)
    yd = df[df.year == y]
    c0 = yd[(yd.athletetype == "Age-Group") & (yd.agegroup != "00") & yd.gender.isin(["M", "F"])]
    c12 = c0[(c0.swimtime > 0) & (c0.biketime > 0)]
    chk.append(dict(eventyear=y, sogiai=(int(s.sogiai), yd.raceid_i.nunique()), tongluot=(int(s.tongluot), len(yd)),
                    luothoplec0=(int(s.luothoplec0), len(c0)), luothoplec1_c2=(int(s.luothoplec1_c2), len(c12)),
                    pro_loai=(int(s.pro_loai), cnt(yd.athletetype == "Professional")),
                    relay_loai=(int(s.relay_loai), cnt(yd.athletetype == "Relay")),
                    agegroup00_loai=(int(s.agegroup00_loai), cnt(yd.agegroup == "00")),
                    swimtime0_missing=(int(s.swimtime0_missing), cnt(yd.swimtime == 0))))
snap_rows = []
for c in chk:
    for k, v in c.items():
        if k == "eventyear":
            continue
        snap_rows.append(dict(eventyear=c["eventyear"], cot=k, dao=v[0], chay_lai=v[1], lech=v[1] - v[0]))
snap_chk = pd.DataFrame(snap_rows)
snap_chk.to_csv(OUT / "dao_snapshot_check_v04.csv", index=False)
log(f"  bang snapshot theo nam cua Dao: {int((snap_chk.lech == 0).sum())}/{len(snap_chk)} o khop; o lech: {snap_chk[snap_chk.lech != 0][['eventyear','cot','dao','chay_lai']].values.tolist()[:10]}")

# --- audit_time_by_race
log("== audit thoi gian theo giai")
df["gap_s"] = df.finishtime - (df.swimtime + df.biketime + df.runtime)  # = T1+T2 (nguon 1) hoac chuyen tiep ngam (nguon 2)
df["sum5_diff_s"] = df.finishtime - (df.swimtime + df.transition1time + df.biketime + df.transition2time + df.runtime)
m2 = mm.merge(df[["resultid_i", "gap_s", "sum5_diff_s"]], on="resultid_i")
m2["f_lt_sum"] = m2.finishtime < (m2.swimtime + m2.biketime + m2.runtime)
m2["sb_ge_f"] = m2.finishtime <= (m2.swimtime + m2.biketime)
m2["bike_gt12h"] = m2.biketime > 12 * 3600
m2["swim_lt10m"] = m2.swimtime < 600
g_all = df.groupby("raceid_i")
a1 = pd.DataFrame({
    "eventyear": g_all.year.first(), "source": g_all.source.first(), "eventlocation": g_all.eventlocation.first(),
    "rows_all": g_all.size(),
    "swim_zero_share_all": g_all.swimtime.apply(lambda s: (s == 0).mean()),
    "t1_zero_share_all": g_all.transition1time.apply(lambda s: (s == 0).mean()),
    "t2_zero_share_all": g_all.transition2time.apply(lambda s: (s == 0).mean()),
    "run_zero_share_all": g_all.runtime.apply(lambda s: (s == 0).mean()),
})
a1["race_all_swim_zero"] = a1.swim_zero_share_all == 1.0
a1["race_all_t1t2_zero"] = (a1.t1_zero_share_all == 1.0) & (a1.t2_zero_share_all == 1.0)
g_m = m2.groupby("raceid_i")
a2 = pd.DataFrame({
    "rows_main_pre_qc": g_m.size(),
    "finish_lt_swim_bike_run_n": g_m.f_lt_sum.sum(),
    "finish_le_swim_bike_n(QC113)": g_m.sb_ge_f.sum(),
    "bike_gt_12h_n": g_m.bike_gt12h.sum(),
    "swim_lt_10min_n": g_m.swimtime.apply(lambda s: int((s < 600).sum())),
    "median_gap_min(finish-swim-bike-run)": g_m.gap_s.median() / 60,
    "p95_abs_gap_min": g_m.gap_s.apply(lambda s: s.abs().quantile(.95) / 60),
    "sum5_mismatch_gt5s_n": g_m.sum5_diff_s.apply(lambda s: int((s.abs() > 5).sum())),
})
audit = a1.join(a2, how="left")
audit.index.name = "raceid"
audit.to_csv(OUT / "audit_time_by_race.csv", float_format="%.4f")
k_main = m2[m2.source == "Kaggle 2004-2020"]
e_main = m2[m2.source == "Endurance 2021-2023"]
log(f"  Kaggle main: sum5 lech>5s = {int((k_main.sum5_diff_s.abs() > 5).sum())}/{len(k_main)} (lech >1s: {int((k_main.sum5_diff_s.abs() > 1).sum())}; lech lon nhat {float(k_main.sum5_diff_s.abs().max()):.0f}s); Endurance: T1==0 {float((e_all.transition1time == 0).mean()):.4f}, T2==0 {float((e_all.transition2time == 0).mean()):.4f}, T1/T2 khac 0: {int(((e_all.transition1time != 0) | (e_all.transition2time != 0)).sum())}")
log(f"  gioi so giai toan bo SwimTime=0: {int(a1.race_all_swim_zero.sum())} ({a1[a1.race_all_swim_zero].index.tolist()})")
log(f"  Endurance main: finish<swim+bike+run = {int(e_main.f_lt_sum.sum())}; trong do QC113 = {int((e_main.f_lt_sum & e_main.sb_ge_f).sum())}; ")
log(f"  bike>12h (main pre-QC) = {int(m2.bike_gt12h.sum())}; swim<10min = {int(m2.swim_lt10m.sum())}")

# =====================================================================
# V06 - flagged_ids
# =====================================================================
log("== V06 flagged_ids")
m2["flag_qc113"] = m2.split_II.eq("excluded_total")
m2["flag_inconsistent144"] = m2.f_lt_sum & ~m2.sb_ge_f & m2.source.eq("Endurance 2021-2023")
m2["flag_bike_gt_12h"] = m2.bike_gt12h
m2["flag_swim_lt_10min"] = m2.swim_lt10m
m2["flag_other_finish_lt_sum"] = m2.f_lt_sum & ~m2.flag_qc113 & ~m2.flag_inconsistent144   # ngoai Endurance (ky vong 0)
flagcols = [c for c in m2.columns if c.startswith("flag_")]
fl = m2[m2[flagcols].any(axis=1)].copy()
fl["gap_min"] = fl.gap_s / 60
out = fl[["resultid_i", "raceid_i", "year", "source", "split_I", "split_II"] + flagcols +
         ["swimtime", "biketime", "runtime", "transition1time", "transition2time", "finishtime", "gap_min"]].rename(
    columns={"resultid_i": "resultid", "raceid_i": "raceid", "year": "eventyear"})
out.to_csv(OUT / "flagged_ids.csv", index=False, float_format="%.4f")
f113 = set(m2[m2.flag_qc113].resultid_i); f144 = set(m2[m2.flag_inconsistent144].resultid_i)
inter = f113 & f144
predII = pred[(pred.split == "II") & (pred.checkpoint == "C2") & (pred.model == "B2")]
pset = set(predII.resultid)
men_test = set(man[man.split_II == "test"].resultid)
f144_in_test_manifest = len(f144 & men_test)
f144_in_pred = len(f144 & pset)
f113_in_pred = len(f113 & set(pred.resultid))
log(f"  113: {len(f113)}; 144: {len(f144)}; giao={len(inter)}; 144 thuoc test II theo manifest={f144_in_test_manifest}; 144 co trong predictions II/C2/B2={f144_in_pred}; 113 co trong predictions (moi dong)={f113_in_pred}")
log(f"  113 theo vai tro: I={m2[m2.flag_qc113].split_I.value_counts().to_dict()} II={m2[m2.flag_qc113].split_II.value_counts().to_dict()}; nam={m2[m2.flag_qc113].groupby('year').size().to_dict()}")
log(f"  flag cuc tri bike>12h: {int(m2.flag_bike_gt_12h.sum())} (fit={int((m2.flag_bike_gt_12h & m2.split_II.eq('fit')).sum())}, test II={int((m2.flag_bike_gt_12h & m2.split_II.eq('test')).sum())}); swim<10min: {int(m2.flag_swim_lt_10min.sum())} (fit II={int((m2.flag_swim_lt_10min & m2.split_II.eq('fit')).sum())}, test II={int((m2.flag_swim_lt_10min & m2.split_II.eq('test')).sum())})")
log(f"  flag 'finish<sum' ngoai Endurance: {int(m2.flag_other_finish_lt_sum.sum())}")
# so sanh B2 C2 + do nhay: kiem tra pred test II co dung 329.366 ID
log(f"  predictions II/C2/B2: {len(pset)} ID; bang test II manifest: {len(men_test)}; trung nhau: {pset == men_test}")
log(f"  actual_finish_seconds trong predictions khop finishtime nguon (khong lech): "
    f"{bool((predII.merge(df[['resultid_i','finishtime']], left_on='resultid', right_on='resultid_i').eval('abs(actual_finish_seconds-finishtime)').max() == 0))}")

# bang thong ke de dung o transition_convention.md
chk_races = [780, 800, 825, 827, 934]
rc = audit.loc[[r for r in chk_races if r in audit.index]].reset_index()
rc.to_csv(OUT / "v05_checklist_races.csv", index=False, float_format="%.4f")
stats_e = dict(
    n_e=len(e_all), t1z=float((e_all.transition1time == 0).mean()), t2z=float((e_all.transition2time == 0).mean()),
    t1nz=int((e_all.transition1time != 0).sum()), t2nz=int((e_all.transition2time != 0).sum()),
    run_gt0=float((e_all.runtime > 0).mean()), run_eq0=int((e_all.runtime == 0).sum()),
    gap_med=float(e_main.gap_s.median() / 60), gap_q25=float(e_main.gap_s.quantile(.25) / 60), gap_q75=float(e_main.gap_s.quantile(.75) / 60),
    gap_neg=int((e_main.gap_s < 0).sum()),
    gap_med_k=float(k_main.gap_s.median() / 60), t12_med_k=float(((k_main.transition1time + k_main.transition2time).median()) / 60),
    k_sum5=int((k_main.sum5_diff_s.abs() > 5).sum()), k_sum5_gt1=int((k_main.sum5_diff_s.abs() > 1).sum()), k_sum5_max=float(k_main.sum5_diff_s.abs().max()), k_n=len(k_main),
    all_t1t2_zero_races=int(a1[(a1.source == "Endurance 2021-2023")].race_all_t1t2_zero.sum()), n_e_races=int((a1.source == "Endurance 2021-2023").sum()),
    run_med_e=float(e_main.runtime.median() / 60), run_med_k=float(k_main.runtime.median() / 60),
)
json.dump(stats_e, open(OUT / "v05_stats.json", "w"), indent=1)
log(f"  v05 stats: {stats_e}")

# =====================================================================
# run_log.md
# =====================================================================
dur = time.time() - t0
md = ["# run_log.md - luot V01-V06", "",
      f"Thoi gian chay: {time.strftime('%Y-%m-%d %H:%M:%S')} ({dur:.0f} s). Script: `scripts/run_v01_v06.py`. Khong co buoc ngau nhien; khong huan luyen mo hinh.", "",
      "## Moi truong", *[f"- {k}: {v}" for k, v in env.items()], "",
      "## Phien ban du lieu (SHA-256)", "| file | SHA-256 |", "|---|---|"]
md += [f"| {r.file} | `{r.sha256}` |" for r in inv_df.itertuples()]
md += ["", "## Ghi chep", "```", *LOG, "```"]
(ROOT / "run_log.md").write_text("\n".join(md), encoding="utf-8")
(ROOT / "logs/run_v01_v06.log").write_text("\n".join(LOG), encoding="utf-8")
print("XONG", f"{dur:.0f}s")

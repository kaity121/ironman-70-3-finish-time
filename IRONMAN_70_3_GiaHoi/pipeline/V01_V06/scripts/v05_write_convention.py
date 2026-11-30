#!/usr/bin/env python3
"""V05 - viet transition_convention.md tu out/v05_stats.json, out/v05_site_vs_data.csv, out/audit_time_by_race.csv.
Chay sau run_v01_v06.py:  python3 scripts/v05_write_convention.py
Phan doi chieu trang nguon (endurance-data.com, slowtwitch.com) da lam bang tim kiem web; ket qua luu trong out/v05_site_vs_data.csv (5 VDV)."""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
st = json.loads((ROOT / "out/v05_stats.json").read_text())
sv = pd.read_csv(ROOT / "out/v05_site_vs_data.csv")
au = pd.read_csv(ROOT / "out/audit_time_by_race.csv")
n_main_e = int(au[au.source == "Endurance 2021-2023"].rows_main_pre_qc.sum())
zero = au[au.race_all_swim_zero][["raceid", "eventyear", "eventlocation", "rows_all"]]
zr = "; ".join(f"{r.raceid} ({r.eventlocation}, {r.eventyear}, {r.rows_all} luot)" for r in zero.itertuples())
(ROOT / "out/v04_notes.md").write_text(
    f"# v04_notes.md\n\nSau giai toan bo SwimTime = 0 (6 giai): {zr}.\n"
    "Nguon: out/audit_time_by_race.csv, cot race_all_swim_zero.\n", encoding="utf-8")
tab = "\n".join(f"| {r.site} | {r.swim} / {r.bike} / {r.run} / {r.finish} | {r.gap_min} | {r.n_match} | {r.t1}/{r.t2} |" for r in sv.itertuples())
md = f"""# transition_convention.md - T1, T2, RunTime o nguon Endurance (2021-2023)

Chay: `python3 scripts/run_v01_v06.py --old-cleaned <cleaned_data>` roi `python3 scripts/v05_write_convention.py`.

## Ket luan (kem muc do bang chung)
1. **T1 va T2 bang 0 o moi luot Endurance la khuyet cau truc cua nguon, khong phai thieu ngau nhien.** [Da kiem trong du lieu] {st['n_e']:,} luot Endurance, T1=0: {st['t1z']:.0%}, T2=0: {st['t2z']:.0%}, so luot co T1 khac 0 = {st['t1nz']}, co T2 khac 0 = {st['t2nz']}; {st['all_t1t2_zero_races']}/{st['n_e_races']} giai co T1=T2=0 tren moi luot. [Da kiem tren trang nguon, chi giai Augusta 2021 = raceid 780] trang ket qua cua endurance-data.com chi liet ke 4 moc thoi gian (boi, dap, chay, tong), khong co cot T1/T2.
2. **FinishTime o Endurance la thoi gian tong gom ca chuyen tiep.** [Da kiem] o 5/5 van dong vien doi chieu (Augusta 2021), bo (SwimTime, BikeTime, RunTime, FinishTime) trong du lieu trung chinh xac tung giay voi 4 gia tri hien tren trang, moi VDV khop dung 1 dong du lieu, T1/T2 trong du lieu = 0, va FinishTime - (boi+dap+chay) = 6,3 - 15,3 phut. Tren {n_main_e:,} luot Endurance cua mau chinh (truoc QC): phan chenh nay co trung vi {st['gap_med']:.1f} phut (phan vi 25-75%: {st['gap_q25']:.1f}-{st['gap_q75']:.1f}); o Kaggle T1+T2 co trung vi {st['t12_med_k']:.1f} phut.
3. **RunTime o Endurance la thoi gian chang chay, khong gom chuyen tiep.** [Suy luan tu thu tu cot va phep tru] cot thu ba tren trang trung RunTime, va tong boi+dap+chay nho hon tong thoi gian mot khoang bang thoi gian chuyen tiep. Tieu de cot khong hien trong ban trich cua trang, nen gan nhan dua vao do lon (boi ~22 phut, dap ~2,5 gio, chay ~2 gio) va thu tu. RunTime > 0 o {st['run_gt0']:.0%} luot Endurance.
4. **Phan con lai Rt = FinishTime - SwimTime - BikeTime gom T1 + T2 + chay o ca hai nguon**; o Endurance khong tach duoc T1/T2 ra rieng. Nhan RunTime (V36) va nhan Rt (V35) khac nhau o phan chuyen tiep: o Endurance phan nay nam trong Rt, khong nam trong RunTime.
5. **Nguon Kaggle (2004-2020)**: [Da kiem] FinishTime = boi + T1 + dap + T2 + chay trong sai so lam tron 4 giay o {st['k_n']-1:,}/{st['k_n']:,} luot cua mau chinh (lech > 1 giay: {st['k_sum5_gt1']:,} luot, tat ca <= 4 giay tru 1 luot); ngoai le: resultid 516125 (giai 452, 2017, vai tro fit cua II), lech {st['k_sum5_max']:.0f} giay.

## Bang chung (nguon, vi du kiem tra)
- Trang nguon: endurance-data.com, giai "Ironman 70.3 Augusta 2021" (https://www.endurance-data.com/en/results/589-ironman-703-augusta/all/6/ ; /statistics/589-ironman-703-augusta ; cac trang `/en/result/589/<bib>-<ten>`). Du lieu nhom: raceid 780 (Ironman 70.3 Augusta, 2021, 2.221 luot).
- Doi chieu mot VDV (tu trang, so sanh 4 gia tri voi du lieu; file `out/v05_site_vs_data.csv`):

| VDV (trang nguon) | boi / dap / chay / tong (giay, tu trang) | chenh (phut) | so dong khop trong du lieu | T1/T2 trong du lieu |
|---|---|---|---|---|
{tab}

- Doi chieu phu (khong phai nguon cua du lieu): Slowtwitch, "Salthouse, Azevedo Eke Out Close Wins at Augusta 70.3", ket qua pro nam (S 19:44, T1 2:13, B 2:05:18, T2 1:44, R 1:10:05, TOT 3:39:03). Tong 5 thanh phan = 3:39:04, lech 1 giay do lam tron. Cho thay giai Augusta 2021 co do T1/T2 rieng, trong khi trang endurance-data.com khong hien thi chung.
- Audit theo giai: `out/audit_time_by_race.csv`; 5 giai nhac trong checklist: `out/v05_checklist_races.csv` (raceid 780, 800, 825, 827, 934 deu co T1=T2=0 o 100% luot).

## Chua xac minh
- **Chi giai 780 (Augusta 2021) duoc doi chieu voi trang nguon.** Raceid 800 (Gdynia), 825 (Oceanside), 827 (Oregon), 934 (Texas) chua kiem tren trang; chi co so lieu trong du lieu (T1=T2=0 o 100% luot).
- Khong co ten hay ma dinh danh VDV trong du lieu, nen **khong doi chieu duoc cac luot bat nhat** (257 luot Endurance co FinishTime < boi+dap+chay, trong do 113 luot FinishTime <= boi+dap) voi trang nguon: chua biet loi nam o nguon, o buoc cao du lieu hay o buoc ghep.
- Chua xac minh SwimTime o Endurance co gom T1 hay khong (cac VDV doi chieu cho thay SwimTime bang gia tri o cot dau tien cua trang, nghia la boi thuan; neu co T1 nam trong thoi gian boi thi khong thay duoc o day).
- Chua doc tai lieu nguon cua Kaggle 2004-2020; ket luan o muc 5 chi dua tren du lieu.
- Chenh trung vi 11,1 phut (Endurance) so voi 8,3 phut (Kaggle) chua duoc giai thich: co the do khac biet cach do hoac cu ly thuc te; khong ket luan.
"""
(ROOT / "out/transition_convention.md").write_text(md, encoding="utf-8")
print("ok")

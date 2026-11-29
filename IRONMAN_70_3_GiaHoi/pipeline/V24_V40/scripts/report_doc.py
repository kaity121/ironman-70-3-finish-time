import csv
import json
import sys
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

base=Path(sys.argv[1])
out=base/"out"
def read(name):
    with (out/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def js(name):return json.loads((out/name).read_text(encoding="utf-8-sig"))
def num(x):return f"{int(float(x)):,}".replace(",",".")
def dec(x,n=2):return f"{float(x):.{n}f}".replace(".",",").replace("-","−")
def percent(x):return dec(float(x)*100,1)+"%"
def match(data,**keys):
    found=[r for r in data if all(r.get(k)==str(v) for k,v in keys.items())]
    if len(found)!=1:raise ValueError(f"Expected single row, got {len(found)}: {keys}")
    return found[0]
def rowsr(r):return f'{num(r["rows"])} / {num(r["races"])}'

lock=js("design_lock_v2.json")
gate=js("first_combination_gate.json")
conclusion=js("final_numbers.json")
assert gate["passed"]
names={"LR":"LR","RF_tuned":"RF tinh chỉnh","RF_fixed":"RF cố định","CB_point":"CatBoost điểm",
       "q50":"Quantile q50 gốc","Hier":"Phân cấp REML","B2":"B2"}
cp=("C0","C1","C2")
periods=("I","II")
checklist=read("delivery_status.csv")
rq1=read("final_rq1_numbers.csv")
rq2=read("final_rq2_numbers.csv")
rq3=read("final_rq3_numbers.csv")
ci=read("ci_dmae_final.csv")
legacy=read("legacy_vs_locked.csv")
qc=read("qc_sensitivity_final.csv")
qc_pairs=read("qc_sensitivity_pairs.csv")
qc_intervals=read("qc_sensitivity_intervals.csv")
sensitivity=js("qc_sensitivity_decision.json")
robust=read("robustness_random_summary.csv")
robust_detail=read("robustness.csv")
rem=read("rq_e3_rt.csv")
run=read("rq_runtime.csv")
b2=read("b2_check.csv")
doc=Document()
doc.core_properties.title="Báo cáo đánh giá IRONMAN 70.3 V2"
doc.core_properties.subject="Đánh giá sau khóa thiết kế V24–V40"
sec=doc.sections[0]
sec.page_width=Cm(21)
sec.page_height=Cm(29.7)
sec.top_margin=Cm(1.65)
sec.bottom_margin=Cm(1.65)
sec.left_margin=Cm(1.9)
sec.right_margin=Cm(1.9)
sec.header_distance=Cm(.7)
sec.footer_distance=Cm(.7)
styles=doc.styles
for label in ("Normal","Title","Subtitle","Heading 1","Heading 2"):
    s=styles[label]
    s.font.name="Calibri"
    s.font.color.rgb=RGBColor.from_string("192428" if label=="Normal" else "000000")
styles["Normal"].font.size=Pt(11)
styles["Normal"].paragraph_format.space_after=Pt(6)
styles["Normal"].paragraph_format.line_spacing=1.12
styles["Title"].font.size=Pt(23)
for label in ("Title","Subtitle"):
    ppr=styles[label]._element.get_or_add_pPr()
    for border in ppr.findall(qn("w:pBdr")): ppr.remove(border)
styles["Title"].font.bold=True
styles["Title"].paragraph_format.space_after=Pt(5)
styles["Subtitle"].font.size=Pt(11)
styles["Subtitle"].font.italic=False
styles["Subtitle"].paragraph_format.space_after=Pt(11)
for label,size in [("Heading 1",15),("Heading 2",12)]:
    styles[label].font.size=Pt(size)
    styles[label].font.bold=True
    styles[label].paragraph_format.space_before=Pt(9)
    styles[label].paragraph_format.space_after=Pt(4)
    styles[label].paragraph_format.keep_with_next=True
p=sec.header.paragraphs[0]
p.paragraph_format.space_after=Pt(0)
r=p.add_run("IRONMAN 70.3 V2  /  ĐÁNH GIÁ")
r.font.size=Pt(8)
r.font.color.rgb=RGBColor.from_string("42636D")
p=sec.footer.paragraphs[0]
p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
r=p.add_run("V24–V40  /  ")
r.font.size=Pt(9)
r.font.color.rgb=RGBColor.from_string("42636D")
field=OxmlElement("w:fldSimple")
field.set(qn("w:instr"),"PAGE")
p._p.append(field)

def heading(t): doc.add_heading(t,1)
def sub(t): doc.add_heading(t,2)
def para(t): return doc.add_paragraph(t)
def note(t):
    p=doc.add_paragraph()
    p.paragraph_format.space_before=Pt(4)
    r=p.add_run(t)
    r.font.size=Pt(9)
    r.font.color.rgb=RGBColor.from_string("354A52")
    return p
def table(headers,rows,widths,numeric=()):
    t=doc.add_table(rows=1,cols=len(headers))
    t.alignment=WD_TABLE_ALIGNMENT.CENTER
    t.autofit=False
    for col,w in zip(t.columns,widths): col.width=Cm(w)
    for i,row in enumerate([headers,*rows]):
        cells=t.rows[0].cells if i==0 else t.add_row().cells
        trpr=cells[0]._tc.getparent().get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if i==0: trpr.append(OxmlElement("w:tblHeader"))
        for j,(c,txt,w) in enumerate(zip(cells,row,widths)):
            c.width=Cm(w)
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            sh=OxmlElement("w:shd")
            sh.set(qn("w:fill"),"E4EDF0" if i==0 else ("F4F7F8" if i%2==0 else "FFFFFF"))
            c._tc.get_or_add_tcPr().append(sh)
            p=c.paragraphs[0]
            p.paragraph_format.space_before=Pt(3)
            p.paragraph_format.space_after=Pt(3)
            p.paragraph_format.line_spacing=1.03
            if j in numeric:p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
            r=p.add_run(str(txt))
            r.bold=i==0
            r.font.size=Pt(9.5)


def page(title):
    doc.add_page_break()
    heading(title)

doc.add_paragraph("Báo cáo đánh giá IRONMAN 70.3 V2",style="Title")
doc.add_paragraph("V24–V40 · Kết quả trên các tập test đã khóa",style="Subtitle")
para("Báo cáo trình bày độ chính xác dự báo FinishTime, giá trị của tên giải và độ phủ của khoảng dự báo sau khi khóa cấu hình. Evaluation I và II được báo riêng. Kỳ II đồng thời đổi năm và nguồn dữ liệu từ Kaggle sang Endurance.")
sub("Kết quả chính")
for p in periods:
    a=match(conclusion["rq1_leaders"],evaluation=p,checkpoint="C2")
    b=match(rq1,evaluation=p,checkpoint="C2")
    para(f'Ở C2 kỳ {p}, {names[a["model"]]} có MAE thấp nhất trong bộ T, {dec(a["mae_minutes"])} phút. B2 đạt {dec(b["B2"])} phút. Tập test có {num(a["rows"])} lượt ở {num(a["races"])} giải.')
    z=match(rq2,evaluation=p,checkpoint="C2",raw_tier="new")
    para(f'Với tên chưa xuất hiện trong fit và calibration của kỳ {p}, ΔMAE F3 − F2 ở C2 là {dec(z["delta_mae_minutes"])} phút trên {num(z["rows"])} lượt ở {num(z["races"])} giải.')
heading("V24  Khóa mẫu và cấu hình")
para("Chọn RF, CatBoost điểm và năm phân vị từ D1/D2. Fit lại theo số vòng đã khóa. Calibration chỉ dùng để hiệu chỉnh khoảng. Không dùng test để chọn tham số, số vòng hay cận.")
trows=[]
for p in periods:
    for role in ("fit","calibration","test"):
        s=lock["sample_ids"][p][role]
        years="–".join(map(str,lock["windows"][p][role]))
        trows.append([p,role,years,num(s["rows"]),num(s["races"])])
table(["Kỳ","Vai trò","Năm","Lượt","Giải"],trows,[1.6,4.4,3.6,4.0,3.6],(3,4))
para("C0 dùng biến trước giải. C1 thêm SwimTime. C2 thêm BikeTime. F3 thêm eventlocation nguyên văn vào F2. Tất cả mốc dự báo tổng FinishTime. Dự báo lưu theo giây và sai số báo theo phút.")
note("Hồ sơ nguồn gồm design_lock_v2.json, design_lock_v2.sha256, test_seen_log.md và checklist hiện hành.")

page("Tạo dự báo và xác minh")
sub("V24–V26  Kiểm đầu tiên và tái huấn luyện")
a=gate["metadata"]["scores"]["test"]
para(f'Tổ hợp đầu tiên là CatBoost điểm I/C0/F3/seed 42. Tập test có {num(a["rows"])} lượt ở {num(a["races"])} giải, MAE {dec(a["mae_minutes"],4)} phút. Kiểm đúng cấu hình, checkpoint, tập ID, nhãn thật theo giây và quy đổi MAE. Cả {num(a["rows"])} nhãn test khớp bản bàn giao Khuê. Sau khi đạt kiểm tra mới mở rộng các tổ hợp khác.')
n=sum(r["provenance"]=="reused_v1pkg" for r in b2)
para(f'V25a đối chiếu 6 tổ hợp B2, trong đó {n}/6 dùng lại dự báo test Khuê sau khi khớp tập fit, tập test, nhãn thật và dự báo tính lại. V25b dùng LR, OLS, phân cấp và hai bản RF. V26 chạy CatBoost điểm trên F3 và F2 theo 3 seed.')
configs=[]
for c in cp:
    r=lock["rf_tuned"][c]["params"]
    b=lock["cb_point"][c]
    q=lock["quantile"][c]
    configs.append([c,f'{r["max_depth"] or "Không giới hạn"} / {r["min_samples_leaf"]} / {dec(r["max_features"],1)}',
                   f'{b["params"]["depth"]} / {dec(b["params"]["learning_rate"])} / {b["params"]["l2_leaf_reg"]} / {b["rounds"]}',
                   " / ".join(str(q[name]["rounds"]) for name in ("q05","q10","q50","q90","q95"))])
table(["Mốc","RF depth / leaf / features","CB depth / LR / L2 / vòng","Quantile vòng q05–q95"],configs,[1.3,5.3,4.9,5.7])
sub("V27  Dự báo phân vị")
para("Lưu q50 gốc của seed 42, 2026 và 31415 để tính MAE. Bốn cận q05, q10, q90, q95 dùng seed 42 cho bảng chính và hai seed còn lại cho độ nhạy V31. Mỗi seed lưu calibration và test. Việc sắp thứ tự cận không sửa q50 gốc.")
sub("V28  Kiểm khóa và đối chiếu nhãn")
v28=read("v28_prediction_checks.csv")
para(f'V28 đã kiểm {len(v28)} tổ hợp mô hình, mốc, seed và vai trò. Ghép theo resultid và đối chiếu raceid, năm, nhãn FinishTime, đơn vị giây, tập ID, checkpoint và raw_tier. Các MAE tính lại khớp metadata lần fit. Dự báo calibration và test được lưu trước khi ghép nhãn chấm.')
note("Đầu ra gồm first_combination_gate.json, b2_check.csv, pred_locked_a.parquet, pred_locked_catboost.parquet, pred_locked_quantile.parquet, v28_prediction_checks.csv và check_completeness.txt.")

page("V29  RQ1 Hiệu quả dự báo")
para("Bộ T so LR, RF tinh chỉnh, CatBoost điểm và CatBoost Quantile q50 gốc. Bộ P thay Quantile bằng hồi quy phân cấp. RF cố định 200 cây dùng cho câu hỏi về thay đổi thông tin giữa C0, C1 và C2. RF và CatBoost dùng trung bình sai số tuyệt đối từng lượt qua ba seed.")
table(["Kỳ","Mốc","B2","LR","RF tinh","CB điểm","q50 gốc","Phân cấp"],[
 [p,c,dec(r["B2"]),dec(r["LR"]),dec(r["RF_tuned"]),dec(r["CB_point"]),dec(r["q50"]),dec(r["Hier"])]
 for p in periods for c in cp for r in [match(rq1,evaluation=p,checkpoint=c)]
 ],[1.4,1.3,2.4,2.4,2.4,2.4,2.4,2.5],range(2,8))
note("MAE theo phút. Test I có 125.912 lượt / 127 giải, test II có 329.366 lượt / 258 giải. Cùng tập ID trong mỗi kỳ và mốc.")
sub("RF cố định khi thêm thông tin chặng")
table(["Kỳ","Chuyển mốc","ΔMAE","CI 95%","Có chứa 0"],[
 [r["evaluation"],r["checkpoint"],dec(r["delta_mae_minutes"]),f'[{dec(r["lo95"])}; {dec(r["hi95"])}]',
  "Có" if r["ci_contains_zero"]=="True" else "Không"]
 for r in ci if r["group"]=="checkpoint" and r["left"]=="RF_fixed"
 ],[1.8,3.6,3.2,5.3,3.3],(2,))
sub("Các cặp chính ở C2")
table(["Kỳ","Bộ","Cặp trái − phải","ΔMAE","CI 95%"],[
 [r["evaluation"],r["group"],names[r["left"]]+" − "+names[r["right"]],dec(r["delta_mae_minutes"]),
  f'[{dec(r["lo95"])}; {dec(r["hi95"])}]']
 for r in ci if r["checkpoint"]=="C2" and (
 (r["group"]=="T" and (r["left"],r["right"]) in (("q50","CB_point"),("CB_point","RF_tuned"))) or
 (r["group"]=="P" and (r["left"],r["right"])==("Hier","LR")))
 ],[1.5,1.4,7.5,2.7,4.1],(3,))
para("CI 95% lấy từ 10.000 lần lấy mẫu lại nguyên giải trong từng năm. Cặp so giữ ghép theo lượt. ΔMAE âm cho biết MAE của vế trái thấp hơn.")
note("Bảng chi tiết có RMSE, bias, P90, MAE đều theo giải, theo năm và độ lệch giữa seed. Nguồn là tables_rq1_final.csv, rq1_by_year.csv, rq1_by_seed.csv và ci_dmae_final.csv.")

page("V30  RQ2 Giá trị của tên giải")
para("So CatBoost F3 với F2 trên cùng lượt, checkpoint, cấu hình, số vòng và seed. F3 chỉ thêm eventlocation vào F2. raw_tier ghép theo kỳ và raceid. Tên được so nguyên văn theo lịch sử xuất hiện trong fit và calibration.")
tiers={"seen_fit":"Đã gặp khi fit","calibration_only":"Chỉ gặp khi calibration","new":"Chưa gặp ở cả hai","unverified":"Tên rỗng"}
georows=[]
for p in periods:
    for tier,label in tiers.items():
        a=match(rq2,evaluation=p,checkpoint="C0",raw_tier=tier)
        georows.append([p,label,rowsr(a)]+[dec(r["delta_mae_minutes"],3) if r["status"]=="scored" else "—"
                         for c in cp for r in [match(rq2,evaluation=p,checkpoint=c,raw_tier=tier)]])
table(["Kỳ","raw_tier","Lượt / giải","C0","C1","C2"],georows,[1.3,6.0,4.2,1.9,1.9,1.9],(3,4,5))
note("ΔMAE = MAE(F3) − MAE(F2), tính bằng phút. Tầng dưới 20 giải hoặc dưới 200 lượt chỉ có số lượng.")
para("Kỳ II chỉ có tên chưa gặp trong cả fit lẫn calibration. Kết quả nói về tên trong dữ liệu. Hồ sơ xác minh địa điểm vật lý của V13 được lưu riêng.")
sub("Đối chứng tuyến tính ở C2")
all_q2=read("rq2_final.csv")
lin=[]
for p in periods:
    for tier,label in tiers.items():
        for opposite,label2 in [("LR_name","LR theo tên"),("OLS","OLS bỏ tên")]:
            a=match(all_q2,evaluation=p,checkpoint="C2",raw_tier=tier,left="Hier",right=opposite)
            if a["status"]=="scored":
                lin.append([p,label,label2,dec(a["delta_mae_minutes"]),f'[{dec(a["lo95"])}; {dec(a["hi95"])}]'])
table(["Kỳ","Nhóm tên","REML trừ","ΔMAE","CI 95%"],lin,[1.4,5.5,4.0,2.5,3.8],(3,))
note("rq2_final.csv lưu MAE từng vế, CI và số lượt theo từng checkpoint. Tầng thiếu trong kỳ được giữ bằng số 0 và ô chênh lệch trống.")

page("V31  RQ3 Chất lượng khoảng dự báo")
para("Residual dùng sai số tuyệt đối từ calibration. Quantile sắp thứ tự bốn cận riêng trong cùng lượt và seed. CQR mở cận theo phân vị hữu hạn của sai số khoảng trên calibration, với mức hiệu chỉnh tối thiểu 0. Cả ba phương pháp dùng seed 42 trong bảng chính.")
interval_rows=[]
for p in periods:
    for c in cp:
        for lv in ("0.8","0.9"):
            vals=[]
            for method in ("Residual","Quantile","CQR"):
                r=match(rq3,evaluation=p,checkpoint=c,nominal=lv,method=method)
                vals.append(f'{percent(r["coverage"])} / {dec(r["median_width_minutes"],1)} / {dec(r["interval_score_minutes"],1)}')
            interval_rows.append([p,c,percent(lv),*vals])
table(["Kỳ","Mốc","Mức","Residual","Quantile","CQR"],interval_rows,[1.1,1.1,1.6,4.47,4.47,4.46])
note("Mỗi ô ghi độ phủ / độ rộng trung vị / interval score. Hai đại lượng sau tính theo phút.")
para("Calibration I có 201.778 lượt ở 203 giải từ 2017–2018. Calibration II có 125.912 lượt ở 127 giải từ 2019–2020. Test II đến từ Endurance 2021–2023, nên mức phủ thực tế phản ánh cả thay đổi thời gian lẫn thay đổi nguồn.")
sub("Kiểm đủ và độ nhạy theo seed")
q3s=read("rq3_seed_sensitivity.csv")
q3cross=read("rq3_crossing_by_seed.csv")
assert len(rq3)==36 and len(q3s)==72
para(f'Có đủ 18 tổ hợp chính mỗi kỳ. Hai seed độ nhạy bổ sung {len(q3s)} tổ hợp. Cờ giao nhau trước khi sắp được đếm theo từng vai trò và seed trong rq3_crossing_by_seed.csv. Tỷ lệ tối đa trong các nhóm đã kiểm là {percent(max(float(x["crossing_rate"]) for x in q3cross))}.')
note("Nguồn gồm rq3_final.csv, rq3_seed_sensitivity.csv, rq3_method_deltas.csv và các cận dự báo trong cache/V31_intervals.")

page("Độ nhạy và đối chiếu dự báo trước đây")
sub("V32  Bỏ 144 lượt đã gắn cờ")
para(f'Mẫu chính kỳ II có 329.366 lượt, mẫu độ nhạy còn 329.222 lượt. Mức thay đổi MAE tuyệt đối lớn nhất là {dec(sensitivity["max_abs_mae_change"],4)} phút. Có {sensitivity["sign_changes"]} phép so đổi dấu ΔMAE và {sensitivity["pair_order_changes"]} phép so đổi thứ tự của ΔMAE.')
if sensitivity["report_both"]:
    para("Quy tắc khóa yêu cầu báo cả hai mẫu. Các kết luận có thay đổi được gắn điều kiện theo mẫu.")
else:
    para("Theo quy tắc khóa, giữ mẫu chính và lưu kết quả độ nhạy để đối chiếu.")
qs=[]
for c in cp:
    for model in ("LR","RF_tuned","CB_point","q50"):
        a=match(qc,checkpoint=c,model=model)
        qs.append([c,names[model],dec(a["main_mae_minutes"],4),dec(a["drop144_mae_minutes"],4),dec(a["mae_change"],4)])
table(["Mốc","Mô hình","MAE chính","MAE bỏ 144","Độ lệch"],qs,[1.5,5.0,3.6,3.6,3.5],(2,3,4))
note("qc144_influential_ids.csv và qc144_influential_races.csv giữ các lượt và kỳ giải đóng góp vào sai số. qc_sensitivity_intervals.csv giữ độ phủ và độ rộng trước và sau lọc.")
sub("V33  CatBoost điểm khóa so với CatBoost_ref")
lrows=[]
for r in legacy:
    if r["model_legacy"]=="CatBoost_ref":
        lrows.append([r["evaluation"],r["checkpoint"],rowsr(r),dec(r["legacy_mae_minutes"]),dec(r["locked_all_seed_mae_minutes"]),dec(r["delta_mae_minutes"])])
table(["Kỳ","Mốc","ID chung · lượt / giải","Khuê","V19 khóa","Δ khóa − Khuê"],lrows,[1.5,1.5,4.8,2.7,3.0,3.7],(3,4,5))
para("So sánh ghép từng lượt và đối chiếu nhãn cùng checkpoint. CatBoost_ref của Khuê dùng cấu hình 120 vòng và một seed. Cấu hình khóa dùng tham số V19 và ba seed. Bảng đối chiếu đầy đủ có cả LR, RF cố định và riêng seed 42 để xem khác biệt do gộp seed.")
note("Nguồn gồm legacy_vs_locked.csv và legacy_checkpoint_deltas.csv. Kết quả legacy từng xem ghi trong hồ sơ V15.")

page("Độ vững và các nhánh bổ sung")
sub("V34  Chia ngẫu nhiên, giữ ngoài tên và mẫu khả dụng")
para("V34 chạy 5 seed chia ngẫu nhiên theo raceid trên Kaggle với tỷ lệ 70/15/15. CatBoost được chọn qua hai fold bên trong tập fit. Các nhóm tên giữ ngoài loại trọn chuỗi eventlocation khỏi fit và calibration. Phép kiểm mẫu khả dụng dùng tập theo checkpoint và ghi rõ trường hợp phải fit lại.")
table(["Mốc","Mô hình","MAE ngẫu nhiên","SD 5 lần","MAE time split I","Δ ngẫu nhiên − time"],[
 [r["checkpoint"],names[r["model"]],dec(r["mean_mae_minutes"]),dec(r["sd_mae_minutes"]),dec(r["time_I_mae_minutes"]),dec(r["random_minus_time_I"])]
 for r in robust
 ],[1.3,3.7,3.0,2.5,3.2,3.5],range(2,6))
n_cases=len(robust_detail)
para(f'Bảng độ vững có {n_cases} dòng đánh giá gồm chia theo giải, giữ ngoài tên, thay mẫu khả dụng và mốc tham chiếu khóa. Số lượt, số giải, năm và nguồn của từng lần lưu cùng kết quả. Chênh ngẫu nhiên và time split có thể phản ánh khác biệt phân bố mẫu.')
sub("V35 và V36  Mục tiêu theo chặng")
trows=[]
for pname,source in [("V35 · Phần còn lại",rem),("V36 · RunTime",run)]:
    for r in source:
        if r["sample"]=="main":
            trows.append([pname,r["evaluation"],r["checkpoint"],rowsr(r),dec(r["mae_direct_minutes"]),
                         dec(r["mae_counterpart_minutes"]),dec(r["delta_mae_minutes"])])
table(["Nhánh","Kỳ","Mốc","Lượt / giải","MAE trực tiếp","MAE đối chứng","ΔMAE"],trows,
      [4.0,1.2,1.2,3.5,2.5,2.5,2.3],(4,5,6))
para("V35 học tổng phần còn lại ở C1/C2 và cộng lại phần thời gian đã biết đúng một lần để chấm FinishTime. V36 học RunTime dương hữu hạn ở C2. Đối chứng V36 lấy FinishTime dự báo trừ bơi và đạp, nên có thể gồm thời gian chuyển tiếp. Cả hai nhánh giữ đối chiếu bỏ 144 lượt ở II.")
note("Nguồn gồm robustness.csv, robustness_random_summary.csv, robustness_year_source.csv, rq_e3_rt.csv, rq_runtime.csv và runtime_label_coverage.csv.")

page("Kết luận và truy vết")
sub("V37  V1 là mốc lịch sử")
para("V1 đã tái lập ở V09 trên mẫu lịch sử của notebook. V37 chỉ cần khi đặt giả thuyết V2 vượt V1 trên cùng mẫu. Phạm vi báo cáo dùng V1 làm tham chiếu lịch sử và giữ kết luận so sánh chính ở các cặp cùng lượt của V2.")
sub("V38  Số đã chốt")
para("Đọc kết quả theo ba câu hỏi. RQ1 dùng ΔMAE giữa mốc và giữa thuật toán trên cùng lượt. RQ2 dùng F3 − F2 và raw_tier theo kỳ. RQ3 đọc độ phủ cùng độ rộng và interval score. CI của ΔMAE mô tả sai số của phép so mô hình, còn khoảng dự báo mô tả thời gian về đích của một lượt thi.")
sub("V39 và V40  Báo cáo và poster")
poster=(out/"poster_V40.pdf").is_file()
para("Báo cáo lưu bảng chính và giới hạn diễn giải theo kỳ. "+("Poster PDF V40 được dựng từ bảng V38 đã chốt, gồm hai kỳ RQ1, chênh lệch theo tầng RQ2 và độ phủ C2 ở RQ3." if poster
     else "Poster V40 dùng cùng các bảng đã chốt và được xuất sau khi tạo bản Word."))
trace=[
 ("V24","design_lock_v2.json, design_lock_v2.md, first_combination_gate.json"),
 ("V25–V28","b2_check.csv, pred_locked_*.parquet, v28_prediction_checks.csv"),
 ("V29–V31","tables_rq1_final.csv, ci_dmae_final.csv, rq2_final.csv, rq3_final.csv"),
 ("V32–V33","qc_sensitivity_final.csv, legacy_vs_locked.csv"),
 ("V34–V37","robustness.csv, rq_e3_rt.csv, rq_runtime.csv, v37_scope.md"),
 ("V38–V40","final_numbers.json, report_data.json, poster_V40.pdf, poster_plot_data_*.csv")
]
table(["Bước","Kết quả đầu ra trong out/"],trace,[3.2,14.0])
sub("Giới hạn")
para("Dữ liệu chỉ đại diện các lượt thi đủ điều kiện. Bảng athletes dùng nhóm thuộc tính nên không cho phép tách chính xác người thi nhiều lần. Evaluation II đổi thời gian và nguồn. Tên mới trong RQ2 áp dụng ở cấp eventlocation. Kết quả chấm test legacy đã được xem trước khi khóa và được ghi trong V15.")
note("README_rerun.md ghi lệnh PowerShell từ cache. delivery_status.csv và logs/resume.log ghi tiến độ. Logs lưu cache và SHA-256 để truy lần fit, seed và tập ID.")
dest=base/"Bao_cao_Codex_V24_V40.docx"
tmp=dest.with_name(dest.stem+".tmp.docx")
doc.save(tmp)
tmp.replace(dest)
print(dest)


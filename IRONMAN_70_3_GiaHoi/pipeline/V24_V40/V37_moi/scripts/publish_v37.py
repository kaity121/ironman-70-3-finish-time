"""Publish the standalone V37 and the revised IRONMAN handover from verified tables."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

NEW = Path(__file__).resolve().parents[1]
OLD = NEW.parent
OUT = NEW / "out"
OLD_OUT = OLD / "out"
ORIGINAL_DOC = OLD / "Bao_cao_Codex_V24_V40.docx"
ORIGINAL_PDF = OLD_OUT / "poster_V40.pdf"

MODELS = {
    "LR": "LR F3", "RF_fixed": "RF cố định F3", "RF_tuned": "RF tinh chỉnh F3",
    "CB_point": "CatBoost điểm F3", "q50": "Quantile q50 gốc F3", "Hier": "REML F2 + tên",
}
PERIODS = ("I", "II")
CHECKPOINTS = ("C0", "C2")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, content):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def write_json(path, value):
    write(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def number(n):
    return f"{int(n):,}".replace(",", ".")


def dec(n, places=3):
    return f"{float(n):.{places}f}".replace(".", ",").replace("-", "−")


def signed(n, places=3):
    return ("+" if float(n) > 0 else "") + dec(n, places)


def find(rows, **keys):
    selected = [r for r in rows if all(r[key] == value for key, value in keys.items())]
    if len(selected) != 1:
        raise ValueError(f"Thiếu hoặc trùng kết quả {keys}")
    return selected[0]


def add_table(doc, headers, rows, widths, number_cols=()):
    tb = doc.add_table(rows=1, cols=len(headers))
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    tb.autofit = False
    for col, width in zip(tb.columns, widths, strict=True):
        col.width = Cm(width)
    for i, row in enumerate([headers, *rows]):
        cells = tb.rows[0].cells if i == 0 else tb.add_row().cells
        trpr = cells[0]._tc.getparent().get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trpr.append(OxmlElement("w:tblHeader"))
        for j, (c, value, width) in enumerate(zip(cells, row, widths, strict=True)):
            c.width = Cm(width)
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            sh = OxmlElement("w:shd")
            sh.set(qn("w:fill"), "E4EDF0" if i == 0 else ("F4F7F8" if i % 2 == 0 else "FFFFFF"))
            c._tc.get_or_add_tcPr().append(sh)
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.03
            if j in number_cols:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(str(value))
            run.bold = i == 0
            run.font.size = Pt(9)
    return tb


def save_doc(doc, path):
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.docx")
    doc.save(tmp)
    check = Document(tmp)
    assert len(check.tables) >= 5 and any("V37" in p.text for p in check.paragraphs)
    tmp.replace(path)


def subset_sentence(rows, period, cp):
    group = [r for r in rows if (r["evaluation"], r["checkpoint"]) == (period, cp)]
    gain = [r for r in group if float(r["delta_mae_minutes"]) > 0]
    loss = [r for r in group if float(r["delta_mae_minutes"]) < 0]
    rf = find(group, v2_model="RF_tuned")
    n_positive_ci = sum(float(r["lo95_minutes"]) > 0 for r in group)
    n_negative_ci = sum(float(r["hi95_minutes"]) < 0 for r in group)
    return (
        f"{cp} có {len(gain)}/{len(group)} cặp giảm MAE và {len(loss)}/{len(group)} cặp tăng MAE. "
        f"RF tinh chỉnh so RF V1 có ΔMAE {signed(rf['delta_mae_minutes'])} phút. "
        f"Có {n_positive_ci} khoảng tin cậy nằm hoàn toàn trên 0 và {n_negative_ci} khoảng nằm hoàn toàn dưới 0."
    )


def add_v37(doc, rows, hist, c1, protocol, standalone):
    if standalone:
        doc.add_paragraph("Đối chiếu V1 và V2 cho IRONMAN 70.3", style="Title")
        doc.add_paragraph("V37  |  Kết quả trên cùng điều kiện huấn luyện và chấm", style="Subtitle")
    else:
        doc.add_heading("V37 Đối chiếu V1 và V2", 1)
    doc.add_paragraph(
        "Phép thử chấm 24 cặp dự báo tổng FinishTime ở C0 trước đua và C2 sau đạp. "
        "V1 là notebook gốc trong thư mục v1 của gói Khuê. V2 lấy dự báo Evaluation đã khóa ở V24. "
        "CatBoost_ref của Khuê là đối chiếu riêng ở V33.")
    improved = sum(float(r["delta_mae_minutes"]) > 0 for r in rows)
    doc.add_paragraph(f"V2 giảm MAE ở {improved}/{len(rows)} cặp. Đọc hiệu quả theo từng mô hình, mốc và kỳ.")
    doc.add_heading("Mốc lịch sử V1 từ V09", 2)
    add_table(doc, ("Mốc", "V1", "Fit và số lượt", "Test và số lượt", "MAE gốc", "MAE V09"),
        [(r["checkpoint"], r["model"], f"{r['fit_years']} · {number(r['n_fit'])}",
          f"{r['test_years']} · {number(r['n_test'])}", dec(r["mae_minutes"], 2),
          dec(r["rerun_mae"], 4)) for r in hist], [1.4, 1.4, 4.1, 4.2, 2.8, 3.3], (4, 5))
    doc.add_paragraph("Đơn vị MAE là phút. Các số lịch sử đến từ mẫu và tiền xử lý notebook. "
                      "Nguồn gồm metrics_reported.csv và v1_mae_reproduction.csv.")
    doc.add_heading("Điều kiện chung đã kiểm", 2)
    samples = protocol["sample_ids"]
    titles = protocol["windows"]
    add_table(doc, ("Kỳ", "Fit", "Lượt / giải fit", "Test", "Lượt / giải test"),
        [(p, "–".join(map(str, titles[p]["fit"])),
          f"{number(samples[p]['fit']['rows'])} / {number(samples[p]['fit']['races'])}",
          "–".join(map(str, titles[p]["test"])),
          f"{number(samples[p]['test']['rows'])} / {number(samples[p]['test']['races'])}")
         for p in PERIODS], [1.2, 3.5, 4.6, 3.1, 4.8])
    doc.add_paragraph(
        "V1 dùng LR và RF 200 cây, độ sâu tối đa 12, lá tối thiểu 50 mẫu, seed 42 cho RF. "
        "V1 mã hóa giới, AgeBand, châu lục, loại VĐV và năm. C2 thêm thời gian bơi và đạp. "
        "Trên mẫu chung, bộ mã hóa học ở fit. Quy ước NA của notebook xếp vào Other trong nhánh V1. "
        "Mẫu chung theo V24 là Age Group và giữ phân bố FinishTime, nên phần lọc PRO và P1/P99 của V1 lịch sử chỉ thuộc bảng mốc.")
    doc.add_paragraph(
        "V2 F3 dùng quốc gia VĐV và tên eventlocation trong dataset. Hồi quy phân cấp dùng F2 với chặn theo tên. "
        "RF, CatBoost điểm và q50 dùng trung bình sai số từng lượt qua ba seed theo V29. "
        "Cả hai bên khớp hash fit và test, nhãn FinishTime theo giây và khóa lượt, giải, kỳ, checkpoint.")
    doc.add_paragraph(
        "Ghép LR V1 với LR và REML V2. Ghép RF V1 với RF cố định, RF tinh chỉnh, CatBoost điểm và q50 V2. "
        "Các cặp được định theo nhóm mô hình trước khi chấm. "
        "Chênh lệch giữa hai bên phản ánh cả bộ biến và cách triển khai.")
    for period in PERIODS:
        doc.add_page_break()
        doc.add_heading(f"V37 Kết quả cùng mẫu kỳ {period}", 1)
        grp = [r for r in rows if r["evaluation"] == period]
        add_table(doc, ("Kỳ", "Mốc", "V1", "V2", "Lượt", "Giải", "MAE V1", "MAE V2", "ΔMAE", "% giảm", "CI 95%"),
            [(r["evaluation"], r["checkpoint"], r["v1_model"], MODELS[r["v2_model"]],
              number(r["rows"]), number(r["races"]), dec(r["mae_v1_minutes"]), dec(r["mae_v2_minutes"]),
              signed(r["delta_mae_minutes"]), signed(r["reduction_percent"], 2),
              f"[{dec(r['lo95_minutes'])} | {dec(r['hi95_minutes'])}]")
             for r in grp], [1.0, 1.15, .85, 3.3, 1.45, .9, 1.3, 1.3, 1.35, 1.3, 3.2], range(4, 10))
        doc.add_paragraph(
            "MAE và ΔMAE tính bằng phút. ΔMAE = MAE V1 − MAE V2. Tỷ lệ giảm chia ΔMAE cho MAE V1 rồi nhân 100. "
            "Số dương có nghĩa V2 giảm sai số. Tính trên số chưa làm tròn. "
            "CI 95% lấy từ 10.000 lần bootstrap nguyên giải trong từng năm, dùng chênh lệch sai số ghép từng lượt. "
            "CI báo theo từng cặp và chưa hiệu chỉnh nhiều phép so.")
        for cp in CHECKPOINTS:
            doc.add_paragraph(subset_sentence(rows, period, cp))
        doc.add_heading("C1 Sau bơi trong V2", 2)
        add_table(doc, ("Kỳ", "Lượt / giải", "LR", "RF cố định", "RF tinh chỉnh", "CB điểm", "q50 gốc", "REML"),
            [(period, f"{number(grp[0]['rows'])} / {number(grp[0]['races'])}",
              *(dec(find(c1, evaluation=period, v2_model=m)["mae_v2_minutes"]) for m in MODELS))],
            [0.8, 3.4, 1.6, 2.4, 2.4, 2.3, 2.2, 2.1], range(2, 8))
        doc.add_paragraph("Bảng C1 ghi MAE V2 theo phút. V1 lịch sử có hai mốc C0 và C2. "
                          "Nguồn là v37_v2_c1.csv, trích từ bảng số V38 đã chốt.")
        p = doc.add_paragraph("Truy vết từng cặp trong v1_vs_v2_same_ids.csv, v37_run_conditions.csv và v37_paired_predictions.parquet.")
        p.runs[0].font.size = Pt(9)



def update_docx(rows, hist, c1, protocol):
    standalone = Document(ORIGINAL_DOC)
    body = standalone.element.body
    for child in list(body)[:-1]:
        body.remove(child)
    standalone.core_properties.title = "Đối chiếu V1 và V2 cho IRONMAN 70.3"
    standalone.core_properties.subject = "V37 trên tập Evaluation đã khóa"
    standalone.sections[0].footer.paragraphs[0].runs[0].text = "V37  /  "
    add_v37(standalone, rows, hist, c1, protocol, standalone=True)
    save_doc(standalone, NEW / "Bao_cao_V37.docx")

    combined = Document(ORIGINAL_DOC)
    combined.core_properties.subject = "Đánh giá V24–V40 có đối chiếu V37"
    for p in combined.paragraphs:
        if p.text == "V24–V40 · Kết quả trên các tập test đã khóa":
            p.text = "V24–V40 · Bản có đối chiếu V37 trên cùng mẫu"
        elif p.text == "V37  V1 là mốc lịch sử":
            p.text = "V37 Đối chiếu V1 và V2 trên cùng điều kiện"
        elif p.text.startswith("V1 đã tái lập ở V09"):
            p.text = ("V09 tái lập kết quả lịch sử V1. V37 bổ sung 24 phép so ghép trên hai kỳ ở C0 và C2. "
                      "Đọc ΔMAE theo từng cặp và từng kỳ. Chênh lệch phản ánh các bộ biến và quy trình đã dùng.")
        elif p.text.startswith("README_rerun.md ghi lệnh PowerShell từ cache."):
            p.runs[0].text = ("Các bảng V24–V36 lấy từ lượt gốc. Tệp V37 và bản cập nhật V38–V40 nằm "
                              "trong V37_moi. Xem README_rerun.md và logs/ của thư mục này để chạy lại và truy vết.")
        elif p.text.startswith("Báo cáo lưu bảng chính và giới hạn diễn giải theo kỳ."):
            p.text = ("V39 lưu các bảng chính và bảng V37. V40 giữ các biểu đồ từ V38, "
                      "bổ sung chú thích về phép so RF tinh chỉnh ở C2 trên cùng mẫu.")
    for tb in combined.tables:
        for row in tb.rows:
            if row.cells[0].text == "V34–V37":
                row.cells[1].paragraphs[0].runs[0].text = "robustness.csv, rq_e3_rt.csv, rq_runtime.csv, v1_vs_v2_same_ids.csv"
    anchor = next(p for p in combined.paragraphs if p.text == "Kết luận và truy vết")
    break_before = anchor._p.getprevious()
    assert break_before is not None and break_before.xpath(".//w:br[@w:type='page']")
    body = combined.element.body
    before = len(body)-1
    combined.add_page_break()
    add_v37(combined, rows, hist, c1, protocol, standalone=False)
    for element in list(body)[before:-1]:
        break_before.addprevious(element)
    save_doc(combined, NEW / "Bao_cao_Codex_V24_V40.docx")


def summary(rows):
    groups = []
    for p in PERIODS:
        for cp in CHECKPOINTS:
            group = [r for r in rows if (r["evaluation"], r["checkpoint"]) == (p, cp)]
            groups.append(dict(evaluation=p, checkpoint=cp,
                               reduced=sum(float(r["delta_mae_minutes"]) > 0 for r in group),
                               increased=sum(float(r["delta_mae_minutes"]) < 0 for r in group),
                               pairs=[dict(v1=r["v1_model"], v2=r["v2_model"],
                                           delta=float(r["delta_mae_minutes"]),
                                           lo95=float(r["lo95_minutes"]), hi95=float(r["hi95_minutes"]))
                                      for r in group]))
    return groups


def update_conclusions(rows, verified):
    verdict = summary(rows)
    update = load(OLD_OUT / "final_numbers.json")
    if update["lock_sha256"] != verified["v24_sha256"]:
        raise ValueError("V38 dùng khóa V24 khác")
    update["V37"] = {
        "status": "complete", "design": "V37 common V24 fit/test, both evaluations, C0 and C2",
        "scope": "Pair-specific results. Input features and encoding differ between implementations.",
        "v37_protocol_sha256": verified["protocol_sha256"],
        "reference": "v1_vs_v2_same_ids.csv", "n_pairs": len(rows),
        "sign": "V1 minus V2, positive is reduction",
        "groups": verdict,
    }
    for name in ("final_numbers.json", "report_data.json"):
        write_json(OUT / name, update)
    head = (OLD_OUT / "v38_conclusions.md").read_text(encoding="utf-8-sig").rstrip()
    lines = ["", "## V37 So cùng điều kiện", ""]
    for p in PERIODS:
        for cp in CHECKPOINTS:
            lines.append(f"- Kỳ {p}, {subset_sentence(rows, p, cp)}")
    lines.extend(["", "Bảng [v1_vs_v2_same_ids.csv](v1_vs_v2_same_ids.csv) chứa 24 so sánh và CI theo từng cặp. "
                  "Đọc bảng như so sánh triển khai ở mỗi kỳ và checkpoint. C1 là phần V2 bổ sung."])
    write(OUT / "v38_conclusions.md", head + "\n" + "\n".join(lines) + "\n")


def update_poster(rows):
    reader = PdfReader(ORIGINAL_PDF)
    assert len(reader.pages) == 1
    page = reader.pages[0]
    w, h = float(page.mediabox.width), float(page.mediabox.height)
    rf = {p: find(rows, evaluation=p, checkpoint="C2", v2_model="RF_tuned") for p in PERIODS}
    from matplotlib import font_manager
    font = font_manager.findfont("DejaVu Sans")
    pdfmetrics.registerFont(TTFont("V37Arial", str(font)))
    buf = io.BytesIO()
    layer = canvas.Canvas(buf, pagesize=(w, h))
    layer.setFillColor(HexColor("#F5F8F8"))
    layer.rect(0, 0, w, h*0.076, fill=1, stroke=0)
    layer.setFont("V37Arial", 11)
    layer.setFillColor(HexColor("#28434B"))
    layer.drawString(w*.07, h*.051,
        "Test I 2019–2020 · Test II 2021–2023. Kỳ II đồng thời đổi năm và nguồn dữ liệu.")
    layer.setFont("V37Arial", 10)
    layer.drawString(w*.07, h*.032,
        f"V37 cùng mẫu · RF tinh chỉnh V2 ở C2, ΔMAE V1 − V2 (phút) · Kỳ I {signed(rf['I']['delta_mae_minutes'])} · Kỳ II {signed(rf['II']['delta_mae_minutes'])}.")
    layer.setFont("V37Arial", 9)
    layer.drawString(w*.07, h*.013,
        "Nguồn biểu đồ là bảng V38. Chú thích V37 lấy từ v1_vs_v2_same_ids.csv. ΔMAE dương là giảm sai số.")
    layer.save()
    buf.seek(0)
    page.merge_page(PdfReader(buf).pages[0])
    writer = PdfWriter()
    writer.add_page(page)
    writer.add_metadata({"/Title": "IRONMAN 70.3 V2 · V40 có đối chiếu V37"})
    target = OUT / "poster_V40.pdf"
    temp = target.with_suffix(".tmp.pdf")
    with temp.open("wb") as handle:
        writer.write(handle)
    assert len(PdfReader(temp).pages) == 1
    temp.replace(target)


def main():
    status = read(OUT / "delivery_status.csv")
    if find(status, step="V37")["status"] != "complete":
        raise ValueError("V37 chưa đủ kiểm tra để xuất báo cáo")
    rows = read(OUT / "v1_vs_v2_same_ids.csv")
    hist = read(OUT / "v1_historical.csv")
    c1 = read(OUT / "v37_v2_c1.csv")
    checked = load(OUT / "v37_verification.json")
    protocol = load(OUT / "v37_protocol.json")
    if checked["result_rows"] != len(rows) or len(rows) != 24 or len(hist) != 4 or len(c1) != 12:
        raise ValueError("Thiếu dòng so V37 hoặc bảng lịch sử/C1")
    for p in PERIODS:
        for cp in CHECKPOINTS:
            for model in MODELS:
                r = find(rows, evaluation=p, checkpoint=cp, v2_model=model)
                actual = float(r["mae_v1_minutes"])-float(r["mae_v2_minutes"])
                if not math.isclose(actual, float(r["delta_mae_minutes"]), abs_tol=1e-12):
                    raise ValueError(f"ΔMAE không khớp {p}/{cp}/{model}")
    update_conclusions(rows, checked)
    update_docx(rows, hist, c1, protocol)
    update_poster(rows)
    write_json(OUT / "v37_publication.json", {
        "original_word_sha256": sha(ORIGINAL_DOC), "original_poster_sha256": sha(ORIGINAL_PDF),
        "original_status_sha256": sha(OLD_OUT / "delivery_status.csv"),
        "revised_word_sha256": sha(NEW / "Bao_cao_Codex_V24_V40.docx"),
        "standalone_word_sha256": sha(NEW / "Bao_cao_V37.docx"),
        "revised_poster_sha256": sha(OUT / "poster_V40.pdf"),
        "direct_comparison_sha256": sha(OUT / "v1_vs_v2_same_ids.csv"),
    })
    for step, detail in (
        ("V38", "Updated numbers including 24 verified V37 pairs."),
        ("V39", "Generated Word with V1 historical and shared-cohort results."),
        ("V40", "Generated poster from V38 and V37."),
    ):
        entry = find(status, step=step)
        entry.update(status="complete", detail=detail)
    status_path = OUT / "delivery_status.csv"
    tmp = status_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(status[0]))
        writer.writeheader()
        writer.writerows(status)
    tmp.replace(status_path)
    print("Published V37 Word, revised V38–V39 and revised V40 poster", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=OLD, help="Evaluation result directory")
    args = parser.parse_args()
    OLD = args.base.resolve()
    NEW = OLD / "V37_moi"
    OUT = NEW / "out"
    OLD_OUT = OLD / "out"
    ORIGINAL_DOC = OLD / "Bao_cao_Codex_V24_V40.docx"
    ORIGINAL_PDF = OLD_OUT / "poster_V40.pdf"
    main()


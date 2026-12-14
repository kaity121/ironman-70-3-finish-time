"""Chấm MAE theo quy tắc RQ2 gốc cho hai phiên bản có mã địa điểm."""

from itertools import product

import numpy as np
import pandas as pd

from phan_tich import ACTUAL, CHAT1, OUT, SEEDS, STAGES, aligned_error, bootstrap, load_test, require, save_csv
from phan_tich_theo_thoi_tiet import GROUP, GROUPS, assign_weather


MODELS = ("F2+location_id", "F2+location_id+ERA5")
THRESHOLD = 19.175
COUNTS = dict(zip(GROUPS, [(43, 48525), (42, 44441)]))
CSV = "bang_MAE_ERA5_theo_nhom_nhiet_do.csv"
REPORT = OUT / "ket_luan_MAE_ERA5_theo_nhom_nhiet_do.md"
LOW, HIGH = "KTC 95% dưới (phút)", "KTC 95% trên (phút)"
BASE_MAE, ERA5_MAE = "MAE có địa điểm (phút)", "MAE có địa điểm và ERA5 (phút)"
DELTA = "ΔMAE (phút)"
CONCLUSION = "Diễn giải"
TIE_TOLERANCE = 1e-9


def summarize_offsets(delta):
    lower = delta[delta < -TIE_TOLERANCE]
    higher = delta[delta > TIE_TOLERANCE]
    n = len(delta)
    reduction, increase = lower.sum() / n, higher.sum() / n
    np.testing.assert_allclose(reduction + increase, delta.mean(), atol=TIE_TOLERANCE, rtol=0)
    return {
        "n": n, "lower": len(lower), "higher": len(higher), "equal": n - len(lower) - len(higher),
        "mean_lower": -lower.mean(), "mean_higher": higher.mean(),
        "reduction": reduction, "increase": increase, "net": delta.mean(),
    }


def score(test):
    pred = pd.read_parquet(CHAT1, filters=[("model", "in", list(MODELS))]).rename(
        columns={"actual_finish_seconds": ACTUAL}
    )
    require(pred.location_group.eq("new").all(), "Có dự báo ngoài nhóm địa điểm mới")
    panels = pred.groupby(["checkpoint", "model", "seed"], dropna=False, sort=False)
    require(set(panels.indices) == set(product(STAGES, MODELS, SEEDS)), "Thiếu hoặc thừa tổ hợp dự báo")
    source_mae = pd.read_csv(CHAT1.with_name("mae.csv")).set_index(["checkpoint", "model"])
    results, contrasts, offsets = [], [], {}
    for stage, label in STAGES.items():
        errors = []
        for model in MODELS:
            per_seed = [
                np.abs(aligned_error(panels.get_group((stage, model, seed)), test, f"{stage}/{model}/{seed}"))
                for seed in SEEDS
            ]
            per_result = np.mean(per_seed, axis=0)
            np.testing.assert_allclose(per_result.mean(), source_mae.loc[(stage, model), "mae_minutes"],
                                       atol=1e-9, rtol=0)
            errors.append(per_result)
        base, era5 = errors
        group_shifts = {}
        for group, (races, n) in COUNTS.items():
            mask = test[GROUP].eq(group).to_numpy()
            delta = (era5[mask] - base[mask])[:, None]
            if stage == "C2":
                offsets[group] = summarize_offsets(delta[:, 0])
            subset = test.loc[mask]
            center, draws = bootstrap(subset, delta)
            lo, hi = np.quantile(draws[:, 0], (.025, .975))
            interpretation = "Sai số giảm" if hi < 0 else "Sai số tăng" if lo > 0 else "Chưa xác định rõ chiều thay đổi"
            results.append({GROUP: group, "Mốc": label, "Số kỳ giải": races, "Số lượt": n,
                            BASE_MAE: base[mask].mean(), ERA5_MAE: era5[mask].mean(), DELTA: center[0],
                            LOW: lo, HIGH: hi, CONCLUSION: interpretation})
            # Keep the original group intervals, with independent draws for the contrast.
            if group == GROUPS[1]:
                _, draws = bootstrap(subset, delta, seed=43)
            group_shifts[group] = center[0], draws[:, 0]
        (cool, cool_draws), (warm, warm_draws) = (group_shifts[group] for group in GROUPS)
        lo, hi = np.quantile(warm_draws - cool_draws, (.025, .975))
        if hi < 0:
            interpretation = "ΔMAE thấp hơn ở nhóm ấm hơn"
        elif lo > 0:
            interpretation = "ΔMAE cao hơn ở nhóm ấm hơn"
        else:
            interpretation = "Chưa xác định rõ khác biệt giữa hai nhóm"
        contrasts.append({"Mốc": label, DELTA: warm - cool, LOW: lo, HIGH: hi, CONCLUSION: interpretation})
    by_group = pd.DataFrame(results).sort_values(
        GROUP, key=lambda col: col.map({g: i for i, g in enumerate(GROUPS)}), kind="stable"
    )
    return by_group, pd.DataFrame(contrasts), offsets


def vi(value, signed=False):
    return format(value, "+.3f" if signed else ".3f").replace(".", ",").replace("-", "−")


def write_report(results, contrasts, offsets):
    lines = []
    for row in results.to_dict("records"):
        rows = f"{row['Số lượt']:,}".replace(",", ".")
        interval = f"[{vi(row[LOW], True)} đến {vi(row[HIGH], True)}]"
        lines.append(f"| {row[GROUP]} | {row['Mốc']} | {row['Số kỳ giải']} | {rows} | "
                     f"{vi(row[BASE_MAE])} | {vi(row[ERA5_MAE])} | {vi(row[DELTA], True)} | "
                     f"{interval} | {row[CONCLUSION]} |")
    body = "\n".join(lines)
    summary = []
    for group in GROUPS:
        selected = results.loc[results[GROUP].eq(group)]
        statements = []
        for row in selected.to_dict("records"):
            text = row[CONCLUSION].lower()
            statements.append(f"{row['Mốc'].lower()} {text} (ΔMAE {vi(row[DELTA], True)} phút)")
        sentence = ", ".join(statements)
        summary.append(f"- **{group}**. {sentence[0].upper()}{sentence[1:]}.")
    conclusion = "\n".join(summary)
    contrast_lines = []
    for row in contrasts.to_dict("records"):
        interval = f"[{vi(row[LOW], True)} đến {vi(row[HIGH], True)}]"
        contrast_lines.append(f"| {row['Mốc']} | {vi(row[DELTA], True)} | {interval} | {row[CONCLUSION]} |")
    contrast_body = "\n".join(contrast_lines)
    contrast_summary = ""
    if (contrasts[LOW].le(0) & contrasts[HIGH].ge(0)).all():
        contrast_summary = "Cả ba KTC 95% đều chứa 0, nên chưa xác định rõ tác động của ERA5 lên MAE khác nhau giữa hai nhóm ở mốc nào."
    offset_lines = []
    for group, row in offsets.items():
        counts = []
        for key in ("lower", "higher", "equal"):
            count = f"{row[key]:,}".replace(",", ".")
            counts.append(f"{count} ({vi(100 * row[key] / row['n'])}%)")
        offset_lines.append(
            f"| {group} | {counts[0]} | {vi(row['mean_lower'])} | {counts[1]} | {vi(row['mean_higher'])} | "
            f"{counts[2]} | {vi(row['reduction'], True)} | {vi(row['increase'], True)} | {vi(row['net'], True)} |"
        )
    offset_body = "\n".join(offset_lines)
    REPORT.write_text(f"""# RQ2 kỳ II — MAE khi thêm ERA5 vào mô hình đã có mã địa điểm

{conclusion}

## Sáu phép so trên cùng mẫu test

| Nhóm nhiệt độ | Mốc | Số kỳ giải | Số lượt | MAE có địa điểm | MAE có địa điểm và ERA5 | ΔMAE | KTC 95% của ΔMAE | Diễn giải |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
{body}

MAE, ΔMAE và KTC đều tính bằng phút. ΔMAE bằng MAE của F2 + `location_id` + ERA5 trừ MAE của F2 + `location_id`. ΔMAE âm nghĩa là sai số giảm. Các kết luận dùng KTC 95% theo từng phép so.

## Chênh lệch tác động của ERA5 giữa hai nhóm nhiệt độ

{contrast_summary}

| Mốc | ΔMAE nhóm ấm hơn trừ ΔMAE nhóm mát hơn (phút) | KTC 95% (phút) | Diễn giải |
| --- | ---: | ---: | --- |
{contrast_body}

**Vì sao sau đạp xe hai nhóm dịch theo hai hướng, còn ΔMAE chưa khác rõ?** Khi thêm ERA5 vào mô hình đã có mã địa điểm, nhóm mát hơn chuyển từ dự báo muộn trung bình **0,37 phút** sang sớm **3,06 phút**, tức dịch sớm **3,44 phút**. Nhóm ấm hơn chuyển từ dự báo sớm **4,94 phút** sang sớm **1,99 phút**, tức dịch muộn **2,95 phút**. [Kết quả sai lệch có dấu theo thời tiết](./bao_cao_RQ2_theo_thoi_tiet.md)

Sai lệch có dấu giữ lại hướng sớm hoặc muộn. MAE lấy trị tuyệt đối theo từng lượt và seed, nên đo khoảng cách đến thời gian thực tế. Một dịch chuyển về phía sớm có thể kéo lượt đang được dự báo muộn về gần thực tế và đẩy lượt vốn được dự báo sớm ra xa hơn. Hiệu ΔMAE giữa hai nhóm là **−0,292 phút** (KTC 95% **[−0,943 đến +0,390]**), nên chưa xác định rõ nhóm nào được lợi hơn về độ chính xác.

### Kiểm tra bù trừ sai số trên từng lượt sau đạp xe

Trong cả hai nhóm, sai số tuyệt đối giảm ở một số lượt và tăng ở các lượt khác. Bảng dưới cho thấy các phần giảm và tăng bù nhau như thế nào khi tính ΔMAE.

| Nhóm | Lượt giảm sai số | Giảm trung bình (phút) | Lượt tăng sai số | Tăng trung bình (phút) | Lượt giữ nguyên | Phần giảm trên toàn nhóm (phút) | Phần tăng trên toàn nhóm (phút) | ΔMAE (phút) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{offset_body}

Với mỗi lượt, lấy trung bình sai số tuyệt đối qua ba seed cho từng phiên bản rồi lấy bản có ERA5 trừ bản có địa điểm. Chênh lệch có độ lớn không quá 10⁻⁹ phút được tính là giữ nguyên để xử lý sai số số học. Mức giảm và tăng trung bình tính riêng trên các lượt tương ứng. Hai cột phần giảm và phần tăng lấy tổng thay đổi có dấu của từng phía chia cho toàn bộ lượt trong nhóm. Cộng hai phần trước khi làm tròn cho đúng ΔMAE đã báo.

Ở mỗi lần bootstrap, lấy mẫu lại các cụm kỳ giải độc lập trong từng nhóm nhiệt độ và phân tầng theo năm. Giữ nguyên phép ghép hai phiên bản theo lượt trong mỗi cụm. Tính hiệu giữa hai ΔMAE ở từng lần trong 10.000 lần lặp, rồi lấy bách phân vị 2,5% và 97,5% của các hiệu. Dùng seed bootstrap 42 cho nhóm mát hơn và 43 cho nhóm ấm hơn trong phép so giữa nhóm.

## Mẫu và cách tính

Đây là **phân tích thăm dò và hồi cứu** với thời tiết thực tế cả ngày thi. Ngưỡng **19,175 °C** là trung vị nhiệt độ trung bình cả ngày của 85 kỳ test địa điểm mới kỳ II. Nhóm mát hơn gồm các kỳ **≤ 19,175 °C**, nhóm ấm hơn gồm các kỳ **> 19,175 °C**. Phân nhóm theo đúng quy tắc của [báo cáo sai lệch theo thời tiết](./bao_cao_RQ2_theo_thoi_tiet.md).

Đã ghép bảng thời tiết theo `raceid, eventyear`, đối chiếu đúng 85 kỳ và 92.966 lượt. Cả 18 tổ hợp mốc × phiên bản × seed đều khớp ID lượt, mã kỳ giải, năm, mã địa điểm và FinishTime thực tế với mẫu nguồn. Do các tổ hợp cùng khớp tập ID đã phân nhóm, mỗi phép so dùng đúng cùng lượt trong nhóm. MAE tái tính trên toàn bộ 85 kỳ cũng khớp bảng MAE bàn giao.

Với từng lượt, lấy sai số tuyệt đối tính bằng phút cho từng seed 42, 2026 và 31415, rồi lấy trung bình qua ba seed. MAE là trung bình các giá trị này theo lượt trong nhóm. Lấy chênh lệch giữa hai phiên bản trên từng lượt, rồi dùng 10.000 mẫu bootstrap theo cụm kỳ giải, phân tầng theo năm, seed bootstrap 42, riêng cho mỗi nhóm. Hai phiên bản dùng cùng các lượt trong từng mẫu bootstrap. Chỉ số và diễn giải ở đây đo độ lớn sai số. Hướng dự báo sớm hoặc muộn được trình bày trong báo cáo sai lệch theo thời tiết.

[Bảng sáu phép so](./{CSV}) · [Dự báo đã lưu](../RQ2_Dia_diem_ERA5_cung_mau/predictions.parquet) · [Thời tiết theo kỳ](../RQ2_Dia_diem_ERA5_cung_mau/weather_by_edition.csv)
""", encoding="utf-8")


def main():
    blocks, _ = load_test()
    test = blocks["II"][1].loc[lambda rows: rows.tier.eq("new")]
    test, _, threshold = assign_weather(test)
    require(threshold == THRESHOLD, "Ngưỡng nhiệt độ khác báo cáo nguồn")
    for group, expected in COUNTS.items():
        subset = test.loc[test[GROUP].eq(group)]
        require((subset.raceid.nunique(), len(subset)) == expected, f"Số kỳ hoặc lượt lệch ở nhóm {group}")
    results, contrasts, offsets = score(test)
    save_csv(results, CSV)
    write_report(results, contrasts, offsets)
    print(f"Verified and scored {len(results)} within-group and {len(contrasts)} between-group comparisons.")


if __name__ == "__main__":
    main()

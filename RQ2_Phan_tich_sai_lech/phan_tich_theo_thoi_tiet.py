"""Phân tích sai lệch khi thêm ERA5, phân nhóm theo nhiệt độ ngày thi."""

from itertools import product

import numpy as np
import pandas as pd

from phan_tich import (
    CHAT1, METRICS, MODELS, OUT, SEEDS, STAGES, aligned_error, bootstrap,
    cell, estimates, integer, load_test, metric_matrix, number, read_chat1, require, save_csv, table,
)


WEATHER = CHAT1.with_name("weather_by_edition.csv")
EDITION = ["raceid", "eventyear"]
TEMP = "temperature_c"
GROUP = "Nhóm nhiệt độ"
GROUPS = ("Mát hơn", "Ấm hơn")
COMPARISONS = (("F2+ERA5", "F2"), ("F3+ERA5", "F3"))
LABELS = ("Chưa có mã địa điểm", "Đã có mã địa điểm")
REPORT = OUT / "bao_cao_RQ2_theo_thoi_tiet.md"
CSV = "bang_sai_lech_theo_thoi_tiet.csv"
PAIRED_CSV = "bang_chenh_lech_ERA5_theo_thoi_tiet.csv"


def assign_weather(test):
    source = pd.read_csv(WEATHER, usecols=EDITION + ["role", "location_group", "matched_rows", TEMP])
    weather = source.loc[source.role.eq("test")].copy().set_index(EDITION)
    require(weather.index.is_unique and weather.location_group.eq("new").all(), "Khóa thời tiết test không hợp lệ")
    observed = test.groupby(EDITION).size().sort_index()
    require(len(weather) == len(observed) == 85 and observed.equals(weather.matched_rows.sort_index()),
            "Tập kỳ giải hoặc số lượt theo kỳ lệch bảng thời tiết")
    require(np.isfinite(weather[TEMP]).all(), "Thiếu nhiệt độ ngày thi")
    threshold = weather[TEMP].median()
    weather[GROUP] = np.where(weather[TEMP].le(threshold), *GROUPS)
    return test.join(weather[[TEMP, GROUP]], on=EDITION, validate="many_to_one"), weather, threshold


def score(test):
    pred, _ = read_chat1(CHAT1, {})
    panels = pred.groupby(["checkpoint", "model", "seed"], dropna=False)
    require(set(panels.indices) == set(product(STAGES, MODELS, SEEDS)), "Thiếu tổ hợp dự báo Chat 1")
    model_rows, paired_rows, contrasts = [], [], []
    for stage, description in STAGES.items():
        errors = {
            model: np.mean([
                aligned_error(panels.get_group((stage, model, seed)), test, f"{stage}/{model}/{seed}")
                for seed in SEEDS
            ], axis=0)
            for model in MODELS
        }
        shifts_by_group = {}
        for group, rng_seed in zip(GROUPS, (42, 43)):
            mask = test[GROUP].eq(group).to_numpy()
            subset = test.loc[mask]
            n, races = len(subset), subset.raceid.nunique()
            require(n >= 200 and races >= 20, f"{group} dưới ngưỡng chấm RQ2")
            values = np.concatenate([metric_matrix(errors[model][mask]) for model in MODELS], axis=1)
            center, draws = bootstrap(subset, values, seed=rng_seed)
            centers = dict(zip(MODELS, np.split(center, len(MODELS))))
            samples = dict(zip(MODELS, np.split(draws, len(MODELS), axis=1)))
            base = {"Mốc": description, GROUP: group, "Số kỳ giải": races, "Số lượt test": n,
                    "Trạng thái": "Có chấm"}
            for model in MODELS:
                model_rows.append(dict(base, **{"Phiên bản": model}, **estimates(centers[model], samples[model])))
            for label, (new, old) in zip(LABELS, COMPARISONS):
                delta, simulated = centers[new] - centers[old], samples[new] - samples[old]
                shifts_by_group[(group, label)] = (delta[0], simulated[:, 0])
                paired_rows.append(dict(base, **{"Phép so thêm ERA5": label}, **estimates(delta, simulated)))
        for label in LABELS:
            cool, cool_draws = shifts_by_group[(GROUPS[0], label)]
            warm, warm_draws = shifts_by_group[(GROUPS[1], label)]
            lo, hi = np.quantile(warm_draws - cool_draws, (.025, .975))
            contrasts.append({"Mốc": description, "Phép so thêm ERA5": label, "Số kỳ giải": 85,
                              "Số lượt test": len(test), "Trạng thái": "Có chấm", METRICS[0]: warm - cool,
                              f"{METRICS[0]} · KTC dưới": lo, f"{METRICS[0]} · KTC trên": hi})
    return pd.DataFrame(model_rows), pd.DataFrame(paired_rows), pd.DataFrame(contrasts)


def write_report(weather, threshold, rows, pairs, contrasts):
    metric = METRICS[0]
    group_lines = []
    for group in GROUPS:
        subset = weather.loc[weather[GROUP].eq(group)]
        comparison = "≤" if group == GROUPS[0] else ">"
        limit = f"{threshold:.3f}".replace(".", ",")
        group_lines.append(f"| {group} | {comparison} {limit} °C | {len(subset)} | "
                           f"{integer(subset.matched_rows.sum())} |")
    group_table = "\n".join(group_lines)

    notes = []
    for label in LABELS:
        for group in GROUPS:
            selection = pairs.loc[pairs[GROUP].eq(group) & pairs["Phép so thêm ERA5"].eq(label)]
            changes = []
            for row in selection.to_dict("records"):
                lo, hi = row[f"{metric} · KTC dưới"], row[f"{metric} · KTC trên"]
                direction = "sớm hơn" if hi < 0 else "muộn hơn" if lo > 0 else "KTC chứa 0"
                changes.append(f"{row['Mốc'].lower()} {cell(row, metric, True)} ({direction})")
            changes[0] = changes[0].capitalize()
            notes.append(f"- **{label}, nhóm {group.lower()}**. " + ", ".join(changes) + ".")
    summary = "\n".join(notes)
    c2 = rows.loc[rows["Mốc"].eq("Sau đạp xe")].set_index([GROUP, "Phiên bản"])
    c2_bias = [
        number(c2.loc[group, model][metric], signed=True)
        for group, model in product(GROUPS, ("F3", "F3+ERA5"))
    ]
    differences = contrasts.loc[
        contrasts[f"{metric} · KTC dưới"].gt(0) | contrasts[f"{metric} · KTC trên"].lt(0)
    ]
    comparison_summary = (
        "Cả sáu KTC của chênh lệch giữa hai nhóm đều chứa 0."
        if differences.empty else
        "KTC của chênh lệch giữa hai nhóm nằm ngoài 0 ở " +
        ", ".join(f"{row['Mốc'].lower()} ({row['Phép so thêm ERA5'].lower()})"
                  for row in differences.to_dict("records")) + "."
    )
    REPORT.write_text(f"""# RQ2 bổ sung — ERA5 và sai lệch dự báo theo nhiệt độ ngày thi

## ERA5 dịch dự báo sớm hay muộn?

Các giá trị dưới đây là thay đổi sai lệch trung bình theo phút khi thêm ERA5, kèm KTC 95%. Số âm nghĩa là dự báo dịch về phía sớm.

{summary}

Sau đạp xe với mã địa điểm, sai lệch trung bình khi thêm ERA5 chuyển từ **{c2_bias[0]}** sang **{c2_bias[1]} phút** ở nhóm mát hơn. Ở nhóm ấm hơn, sai lệch chuyển từ **{c2_bias[2]}** sang **{c2_bias[3]} phút**, tức dự báo bớt sớm.

{comparison_summary}

## Cách chia 85 kỳ test

Chọn một biến thời tiết là nhiệt độ trung bình cả ngày thi theo giờ địa phương (`temperature_c`). Ngưỡng là trung vị của 85 kỳ test, mỗi kỳ có trọng số bằng nhau khi chọn ngưỡng. Kỳ đúng bằng ngưỡng thuộc nhóm mát hơn. Hai nhóm phản ánh nhiệt độ tương đối trong mẫu.

| Nhóm | Ngưỡng nhiệt độ | Số kỳ giải | Số lượt test |
| --- | --- | ---: | ---: |
{group_table}

Đã ghép đúng 85 kỳ địa điểm mới kỳ II và 92.966 lượt với bảng thời tiết trên `raceid, eventyear`. Mỗi nhóm có ít nhất 20 kỳ và 200 lượt theo quy tắc RQ2. Nguồn là [thời tiết theo kỳ](../RQ2_Dia_diem_ERA5_cung_mau/weather_by_edition.csv) và [dự báo Chat 1](../RQ2_Dia_diem_ERA5_cung_mau/predictions.parquet). Đây là phân tích thăm dò hồi cứu với ERA5 của cả ngày thi. Nhóm dựa trên nhiệt độ, còn phiên bản ERA5 dùng đồng thời các biến thời tiết đã bàn giao.

## Phép so ghép cặp trong từng nhóm

Sai số tính bằng (dự báo − thực tế) / 60, lấy trung bình ba seed trên mỗi lượt trước khi tính các chỉ số. Chênh lệch tính bằng phiên bản có ERA5 trừ phiên bản tương ứng. MAE và sai lệch tính bằng phút, thay đổi tỷ lệ tính bằng điểm phần trăm. KTC lấy từ 10.000 mẫu bootstrap theo cụm kỳ giải, phân tầng theo năm, dùng chung các lần lấy mẫu cho các phiên bản trong mỗi nhóm. Các số trung bình theo trọng số số lượt.

{table(pairs, ["Mốc", GROUP, "Phép so thêm ERA5", "Số kỳ giải", "Số lượt test"], list(METRICS[:4]), paired=True)}

## Mức thay đổi do ERA5 giữa hai nhóm

Bảng dưới lấy thay đổi ở nhóm ấm hơn trừ thay đổi ở nhóm mát hơn. KTC dùng hai chuỗi bootstrap độc lập cho hai nhóm kỳ giải rời nhau. KTC theo từng phép so.

{table(contrasts, ["Mốc", "Phép so thêm ERA5"], [metric], paired=True)}

[Bảng chỉ số của bốn phiên bản](./{CSV}) · [Bảng chênh lệch do ERA5](./{PAIRED_CSV})
""", encoding="utf-8")


def main():
    blocks, _ = load_test()
    test = blocks["II"][1].loc[lambda data: data.tier.eq("new")]
    require(len(test) == 92966, "Số lượt test khác mẫu khóa")
    test, weather, threshold = assign_weather(test)
    rows, pairs, contrasts = score(test)
    save_csv(rows, CSV)
    details = pairs.assign(**{"Phạm vi": "Trong nhóm"})
    compare = contrasts.assign(**{GROUP: "Ấm hơn trừ mát hơn", "Phạm vi": "Giữa hai nhóm"})
    save_csv(pd.concat([details, compare], ignore_index=True), PAIRED_CSV)
    write_report(weather, threshold, rows, pairs, contrasts)
    print(f"Weather analysis scored: {len(weather)} editions, {len(test)} results, median {threshold:.3f} °C.")


if __name__ == "__main__":
    main()

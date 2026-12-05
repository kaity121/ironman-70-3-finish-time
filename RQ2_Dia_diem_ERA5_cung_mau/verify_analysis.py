"""Check the published RQ2 II tables against the handoff Parquet."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EDITION = ["raceid", "eventyear"]
KEY = ["resultid", *EDITION, "location_id", "location_group"]
SEEDS = [42, 2026, 31415]
CHECKPOINTS = ["C0", "C1", "C2"]
MODELS = ["F2", "F2+location_id", "F2+ERA5", "F2+location_id+ERA5"]
COMPARISONS = ["add_era5_given_location", "add_location_given_era5"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", type=Path, help="Write the regenerated base report to a new file")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "run_manifest.json").read_text(encoding="utf-8"))
    sample = pd.read_parquet(ROOT / "sample_ids.parquet")
    assert sample.resultid.is_unique and sample.groupby("role").size().to_dict() == {"fit": 689346, "test": 92966}
    assert sample.groupby("role").raceid.nunique().to_dict() == {"fit": 640, "test": 85}
    editions = pd.read_csv(ROOT / "weather_by_edition.csv")
    expected_editions = sample.groupby(["role", *KEY[1:]], as_index=False).size()
    aligned = expected_editions.merge(editions, on=["role", *KEY[1:]], how="outer", validate="one_to_one")
    assert len(aligned) == 725
    assert aligned["size"].eq(aligned.matched_rows).all()
    assert aligned.race_date.eq(aligned.local_date).all()

    rows = pd.read_parquet(ROOT / "predictions.parquet")
    assert len(rows) == 36 * 92966
    assert not rows.duplicated(["checkpoint", "model", "seed", "resultid"]).any()
    test = sample.loc[sample.role.eq("test"), KEY].set_index("resultid").sort_index()
    panel_groups = rows.groupby(["checkpoint", "model", "seed"])
    assert set(panel_groups.groups) == {(c, m, s) for c in CHECKPOINTS for m in MODELS for s in SEEDS}
    for _, panel in panel_groups:
        pd.testing.assert_frame_equal(panel.set_index("resultid")[KEY[1:]].sort_index(), test, check_dtype=False)
    assert rows.groupby("resultid").actual_finish_seconds.nunique().eq(1).all()
    assert np.isfinite(rows[["actual_finish_seconds", "pred_finish_seconds"]]).all().all()

    rows["error"] = (rows.pred_finish_seconds - rows.actual_finish_seconds).abs() / 60
    per_seed = rows.groupby(["checkpoint", "model", "seed"]).error.mean()
    reported_seed = pd.read_csv(ROOT / "mae_by_seed.csv").set_index(per_seed.index.names)
    np.testing.assert_allclose(reported_seed.mae_minutes.reindex(per_seed.index), per_seed, atol=1e-10, rtol=0)
    errors = rows.groupby(["checkpoint", "model", *EDITION, "resultid"]).error.mean()
    means = errors.groupby(["checkpoint", "model"]).mean()
    mae = pd.read_csv(ROOT / "mae.csv").set_index(means.index.names)
    np.testing.assert_allclose(mae.mae_minutes.reindex(means.index), means, atol=1e-10, rtol=0)
    ci = pd.read_csv(ROOT / "paired_ci.csv").set_index(["checkpoint", "comparison"])
    setup = manifest["bootstrap"]
    for (checkpoint, _), row in ci.iterrows():
        paired = errors.loc[checkpoint, row.augmented] - errors.loc[checkpoint, row.baseline]
        clusters = paired.groupby(level=["eventyear", "raceid"]).agg(["sum", "count"])
        rng = np.random.default_rng(setup["seed"])
        draws = np.zeros((setup["replicates"], 2))
        for _, year in clusters.groupby(level="eventyear"):
            size = len(year)
            draws += rng.multinomial(size, np.full(size, 1 / size), size=len(draws)) @ year.to_numpy()
        np.testing.assert_allclose(
            [row.delta_mae_minutes, row.lo95, row.hi95],
            [paired.mean(), *np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])],
            atol=1e-10, rtol=0,
        )
    old = ROOT.parent / "Ban_giao_Thao_RQ2_CatBoost_diem/02_CatBoost_diem_ERA5_ca_ngay/mae_by_seed.csv"
    original = pd.read_csv(old).set_index(per_seed.index.names)
    gap = (per_seed.reindex(original.index) - original.mae_minutes).abs().max()
    print(f"PASS: 36 full test panels, {len(rows):,} predictions, 725 weather editions, "
          f"12 MAEs, 36 seed MAEs and six paired intervals.")
    print(f"Max absolute MAE difference from the prior ERA5 run across 18 seed scores: {gap:.12g} minutes.")
    if args.write_report is not None:
        write_report(mae, ci, args.write_report)


def write_report(mae, ci, destination):
    def num(value):
        return f"{value:.3f}".replace("-", "−").replace(".", ",")

    labels = dict(C0="C0 · Trước đua", C1="C1 · Sau bơi", C2="C2 · Sau đạp")
    table = [
        "| Mốc | F2 | F2 + mã địa điểm | F2 + ERA5 | F2 + mã địa điểm + ERA5 "
        "| Thêm ERA5 khi đã có mã địa điểm | Thêm mã địa điểm khi đã có ERA5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for checkpoint in CHECKPOINTS:
        row = [labels[checkpoint], *(num(mae.loc[(checkpoint, model), "mae_minutes"]) for model in MODELS)]
        for name in COMPARISONS:
            result = ci.loc[checkpoint, name]
            row.append(f"{num(result.delta_mae_minutes)} [{num(result.lo95)} đến {num(result.hi95)}]")
        table.append("| " + " | ".join(row) + " |")

    primary = ci.xs(COMPARISONS[0], level="comparison")
    reverse = ci.xs(COMPARISONS[1], level="comparison")
    conclusion = []
    for title, results in (("Thêm ERA5 khi đã có mã địa điểm", primary),
                           ("Thêm mã địa điểm khi đã có ERA5", reverse)):
        for checkpoint in CHECKPOINTS:
            result = results.loc[checkpoint]
            direction = "giảm" if result.delta_mae_minutes < 0 else "tăng"
            contains = "gồm 0" if result.ci_contains_zero else "nằm dưới 0" if result.hi95 < 0 else "nằm trên 0"
            conclusion.append(f"- {title} ở {checkpoint} làm MAE {direction} {num(abs(result.delta_mae_minutes))} "
                              f"phút theo ước lượng điểm. KTC 95% {contains}.")
    content = [
        "# RQ2 kỳ II · CatBoost điểm trên mẫu chung của địa điểm và ERA5",
        "",
        "Đây là phân tích hồi cứu trên nhóm địa điểm mới. ERA5 tổng hợp điều kiện thời tiết thực tế "
        "của cả ngày thi theo giờ địa phương.",
        "",
        *table,
        "",
        "MAE và chênh lệch MAE tính bằng phút. Hai cột cuối ghi ΔMAE và KTC 95% trong ngoặc vuông. "
        "Mỗi ΔMAE bằng MAE của mô hình thêm biến trừ MAE của mô hình đối chiếu. Giá trị âm biểu thị giảm sai số.",
        "",
        *conclusion,
        "",
        "## Mẫu và phương pháp",
        "",
        "- Giữ đúng 640 kỳ fit (689.346 lượt) và 85 kỳ test địa điểm mới (92.966 lượt) theo khóa "
        "của lượt ERA5 mới nhất trong gói bàn giao. Đối chiếu bộ khóa `resultid, raceid, eventyear` "
        "giữa mẫu, phân vai và manifest. Ghép mã địa điểm theo `raceid, eventyear` và kiểm tra ngày "
        "ERA5 qua `local_date` cho từng kỳ.",
        "- Loại 7.050 lượt thuộc hai kỳ fit nhiều ngày 541 và 645 theo quy tắc hiện có vì chưa có "
        "ánh xạ lượt sang ngày thi. Áp dụng mã đã xác minh `mx-cozumel` cho kỳ fit 114. "
        "Ba ngày test đã hiệu chỉnh trong lượt ERA5 nguồn là các kỳ 941, 972 và 1032.",
        "- Huấn luyện mới 36 tổ hợp với CatBoost 1.2.10, RMSE, cấu hình điểm đã khóa và các seed 42, "
        "2026, 31415. Giữ cùng mẫu ở mọi tổ hợp. Mã địa điểm là biến phân loại. ERA5 gồm nhiệt độ, "
        "độ ẩm, tốc độ gió, sin và cos hướng gió, cùng tổng mưa.",
        "- Tính trung bình sai số tuyệt đối của ba seed theo từng lượt rồi tính MAE trên toàn bộ lượt "
        "test. KTC 95% dùng 10.000 mẫu bootstrap ghép cặp theo cụm kỳ giải, phân tầng theo năm, seed 42.",
        "",
        "## Bàn giao",
        "",
        "- [Dự báo cho Chat 2](predictions.parquet) có 3.346.776 dòng. Khóa dòng là "
        "`resultid, checkpoint, model, seed`. `location_group` mang giá trị `new` theo nhóm test RQ2.",
        "- [Thời tiết theo kỳ](weather_by_edition.csv) có 725 dòng fit và test. Chat 2 có thể ghép "
        "dự báo với bảng thời tiết bằng `raceid, eventyear`.",
        "- [MAE](mae.csv), [MAE theo seed](mae_by_seed.csv) và [KTC ghép cặp](paired_ci.csv).",
        "- [Danh sách kỳ](matched_editions.csv), [danh sách ID lượt fit và test](sample_ids.parquet) "
        "và [đối chiếu kỳ, địa điểm và ngày thi](edition_audit.csv).",
        "- [Kiểm tra 36 tổ hợp dự báo](prediction_validation.csv) và [cấu hình, dấu vết đầu vào](run_manifest.json).",
        "",
    ]
    with destination.open("x", encoding="utf-8") as file:
        file.write("\n".join(content))


if __name__ == "__main__":
    main()

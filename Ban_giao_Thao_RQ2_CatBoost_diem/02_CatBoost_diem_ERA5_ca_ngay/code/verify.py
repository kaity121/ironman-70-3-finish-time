"""Verify saved metrics and write the report from the completed run."""
import json
from pathlib import Path

from run import CONFIG, OUT, SOURCE, digest, np, pd, table


def interval_from_clusters(clusters):
    rng = np.random.default_rng(CONFIG["bootstrap"]["seed"])
    reps = CONFIG["bootstrap"]["replicates"]
    numerator, denominator = np.zeros(reps), np.zeros(reps)
    for _, year in clusters.sort_values(["eventyear", "raceid"]).groupby("eventyear"):
        count = len(year)
        sample = rng.multinomial(count, np.full(count, 1 / count), size=reps)
        numerator += sample @ year.paired_delta_minutes.to_numpy()
        denominator += sample @ year.rows.to_numpy()
    return np.quantile(numerator / denominator, [0.025, 0.975])


def main():
    lock = json.loads((OUT / "locked_inputs.json").read_text(encoding="utf-8"))
    audit = table(OUT / "edition_audit.csv")
    matched = table(OUT / "matched_editions.csv")
    metrics = table(OUT / "mae.csv")
    seeds = table(OUT / "mae_by_seed.csv")
    for filename, expected in lock["tables"].items():
        assert digest(Path(filename)) == expected, filename
    assert len(matched) == 725 and not matched.duplicated(["raceid", "eventyear"]).any()
    assert set(matched.role) == {"fit", "test"}
    assert audit.query("selection == 'excluded_multiday'").locked_rows.sum() == 7050
    assert len(seeds) == 18 and set(metrics.checkpoint) == {"C0", "C1", "C2"} and len(metrics) == 3
    assert metrics.retrospective.eq(True).all()
    for name, value in lock["scope"].items():
        assert metrics[name].eq(value).all(), name
    for name in ("fit_sha256", "test_sha256"):
        assert seeds[name].eq(lock["scope"][name]).all()
    counts = matched.groupby("role").agg(editions=("raceid", "nunique"), rows=("matched_rows", "sum"))
    assert tuple(counts.loc["fit"]) == (640, 689346)
    assert tuple(counts.loc["test"]) == (85, 92966)
    names = {"C0": "Trước đua", "C1": "Sau bơi", "C2": "Sau đạp"}
    lines = []
    for metric in metrics.itertuples(index=False):
        checkpoint = metric.checkpoint
        clusters = table(OUT / f"paired_clusters_{checkpoint}.csv")
        assert len(clusters) == 85 and clusters.rows.sum() == 92966
        assert clusters[["raceid", "eventyear"]].equals(
            matched.query("role == 'test'")[["raceid", "eventyear"]].sort_values(["raceid", "eventyear"])
            .reset_index(drop=True))
        values = [metric.mae_f2_minutes, metric.mae_augmented_minutes, metric.delta_mae_minutes,
                  metric.lo95, metric.hi95]
        assert np.isfinite(values).all() and metric.lo95 <= metric.hi95
        assert np.allclose(clusters[["f2_abs_minutes", "era5_abs_minutes", "paired_delta_minutes"]].sum()
                           / clusters.rows.sum(), values[:3], atol=1e-10, rtol=0)
        assert np.isclose(values[1] - values[0], values[2], atol=1e-10, rtol=0)
        assert np.allclose(interval_from_clusters(clusters), values[3:], atol=1e-10, rtol=0)
        for model, value in zip(["F2", "F2+ERA5"], values[:2], strict=True):
            group = seeds.loc[seeds.checkpoint.eq(checkpoint) & seeds.model.eq(model)]
            assert group.seed.tolist() == CONFIG["seeds"]
            assert group.rounds.eq(CONFIG["catboost"][checkpoint]["rounds"]).all()
            assert np.isclose(group.mae_minutes.mean(), value, atol=1e-10, rtol=0)
        a, b, delta, lo, hi = (f"{x:.3f}".replace(".", ",") for x in values)
        lines.append(f"| {names[checkpoint]} ({checkpoint}) | {a} | {b} | {delta} | [{lo}, {hi}] |")
    old = table(SOURCE / "evaluation" / "mae.csv").query(
        "branch == 'weather_local_day_low_resolution' and tier == 'new' and coordinate_type == 'all'")
    assert len(old) == 3
    assert (old.fit_editions.eq(545) & old.fit_rows.eq(593438)
            & old.test_editions.eq(76) & old.test_rows.eq(82103)).all()
    report_header = """# CatBoost điểm RQ2 kỳ II với ERA5 cả ngày

## Kết quả ba mốc trên test địa điểm mới

Đơn vị phút. ΔMAE bằng MAE của F2 + ERA5 trừ MAE của F2. Giá trị âm biểu thị giảm sai số. **ERA5 cả ngày là dữ liệu hồi cứu ở cả ba mốc**, vì bản tổng hợp sử dụng điều kiện thực tế trong toàn bộ ngày thi địa phương.

| Mốc | MAE F2 | MAE F2 + ERA5 | ΔMAE | KTC 95% của ΔMAE |
|---|---:|---:|---:|---:|
"""
    report_body = """

## Đối chiếu mẫu đã khóa và khóa ghép

| Mẫu | Kỳ trong thiết kế khóa | Lượt trong thiết kế khóa | Kỳ thực dùng | Lượt thực dùng |
|---|---:|---:|---:|---:|
| Fit kỳ II | 642 | 696.396 | 640 | 689.346 |
| Test địa điểm mới | 85 | 92.966 | 85 | 92.966 |

Kiểm tra SHA-256 của các tệp khóa RQ2, khớp bộ khóa `resultid, raceid, eventyear` với manifest và bảng vai trò, rồi đối chiếu số lượt và địa điểm theo từng kỳ. Bảng ERA5 được kiểm tra theo `raceid, eventyear, local_date`. Với các kỳ một ngày, ghép nhiều lượt thi vào một dòng thời tiết đã kiểm tra.

## Kiểm tra ngày thi thực tế

- Fit có 644 dòng ERA5 ngày cho 642 kỳ. Hai kỳ nhiều ngày là `541` (09 và 10/09/2017, 3.642 lượt) và `645` (01 và 02/09/2018, 3.408 lượt). Tệp kết quả gốc DAO, mẫu đã khóa, bảng vai trò và manifest chỉ có khóa lượt và kỳ, không có ngày thi của từng lượt. Loại toàn bộ 7.050 lượt thuộc hai kỳ khỏi cả hai mô hình ở cả ba mốc theo quy tắc RQ2.
- Fit `114` dùng thời tiết tại Cozumel ngày 23/09/2012 theo bảng xác minh ERA5 và giữ nguyên `raceid` của RQ2 để ghép.
- Test dùng hồ sơ ngày thi đi cùng bảng ERA5 cả ngày. Ba ngày hiệu chỉnh so với trạng thái gốc là `941` sang 05/06/2022, `972` sang 22/10/2023 và `1032` sang 04/06/2023. Ngày ERA5 khớp với hồ sơ ở cả 85 kỳ test. [Bản tin ngày thi 2022](https://www.29news.com/2022/06/05/carilion-clinic-ironman-703-returns-roanoke-valley/) · [Hướng dẫn giải Hy Lạp](https://www.ezgreece.gr/files/IM-AG-EN-2023.pdf#page=10) · [Hướng dẫn giải Virginia 2023](https://cdn1.sportngin.com/attachments/document/705e-2955725/2023_70.3_VBR_Athlete_Guide_rs.pdf#page=4)

## Huấn luyện và kiểm tra MAE, KTC

Huấn luyện 18 lượt CatBoost 1.2.10 với RMSE, cấu hình điểm đã khóa và các seed 42, 2026, 31415. Mỗi cặp dùng cùng lượt fit và test. Nhánh mở rộng thêm nhiệt độ, độ ẩm, tốc độ gió, sin/cos của hướng gió và tổng mưa cả ngày địa phương.

Lấy trung bình sai số tuyệt đối của ba seed theo từng lượt test, đổi sang phút rồi tính MAE. Tính KTC 95% cho chênh lệch ghép cặp bằng 10.000 lần bootstrap theo cụm kỳ giải, phân tầng theo năm, seed 42. Đã tính lại MAE, ΔMAE và hai cận KTC từ bảng cộng dồn sai số theo kỳ và đối chiếu với kết quả xuất.

## Phạm vi so với lượt trước

Nhánh thời tiết ngày ở lượt trước dùng 545 kỳ fit với 593.438 lượt và 76 kỳ test địa điểm mới với 82.103 lượt. Lượt này dùng 640 kỳ fit với 689.346 lượt và 85 kỳ test với 92.966 lượt. Chênh lệch kết quả giữa hai lượt phản ánh cả thay đổi mẫu ghép.

[MAE và KTC](mae.csv) · [MAE theo seed](mae_by_seed.csv) · [Danh sách kỳ thực dùng](matched_editions.csv) · [Đối chiếu kỳ và ngày](edition_audit.csv) · [Nhật ký chạy](catboost_run.log) · [Nhật ký kiểm tra](verification.log)
"""
    (OUT / "bao_cao_catboost_era5_ky_II.md").write_text(report_header + "\n".join(lines) + report_body, encoding="utf-8")
    details = "Validated 3 checkpoints, 18 model/seed scores, all frozen weather and cohort input tables.\n"
    details += "Recomputed all MAE, paired differences and 95% intervals from 85 year/edition clusters per checkpoint.\n"
    details += "Fit: 640 editions, 689346 rows; new-location test: 85 editions, 92966 rows.\n"
    (OUT / "verification.log").write_text(details, encoding="utf-8")
    print(details)


if __name__ == "__main__":
    main()

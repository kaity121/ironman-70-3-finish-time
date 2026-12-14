# RQ2 kỳ II · CatBoost điểm trên mẫu chung của địa điểm và ERA5

Đây là phân tích hồi cứu trên nhóm địa điểm mới. ERA5 tổng hợp điều kiện thời tiết thực tế của cả ngày thi theo giờ địa phương.

| Mốc | F2 | F2 + mã địa điểm | F2 + ERA5 | F2 + mã địa điểm + ERA5 | Thêm ERA5 khi đã có mã địa điểm | Thêm mã địa điểm khi đã có ERA5 |
|---|---:|---:|---:|---:|---:|---:|
| C0 · Trước đua | 41,270 | 42,506 | 41,519 | 42,726 | 0,220 [0,024 đến 0,402] | 1,206 [0,579 đến 1,837] |
| C1 · Sau bơi | 35,338 | 37,047 | 36,070 | 36,835 | −0,211 [−0,688 đến 0,239] | 0,766 [0,241 đến 1,285] |
| C2 · Sau đạp | 15,903 | 15,613 | 15,715 | 15,528 | −0,085 [−0,415 đến 0,250] | −0,187 [−0,368 đến −0,016] |

MAE và chênh lệch MAE tính bằng phút. Hai cột cuối ghi ΔMAE và KTC 95% trong ngoặc vuông. Mỗi ΔMAE bằng MAE của mô hình thêm biến trừ MAE của mô hình đối chiếu. Giá trị âm biểu thị giảm sai số.

- Thêm ERA5 khi đã có mã địa điểm ở C0 làm MAE tăng 0,220 phút theo ước lượng điểm. KTC 95% nằm trên 0.
- Thêm ERA5 khi đã có mã địa điểm ở C1 làm MAE giảm 0,211 phút theo ước lượng điểm. KTC 95% gồm 0.
- Thêm ERA5 khi đã có mã địa điểm ở C2 làm MAE giảm 0,085 phút theo ước lượng điểm. KTC 95% gồm 0.
- Thêm mã địa điểm khi đã có ERA5 ở C0 làm MAE tăng 1,206 phút theo ước lượng điểm. KTC 95% nằm trên 0.
- Thêm mã địa điểm khi đã có ERA5 ở C1 làm MAE tăng 0,766 phút theo ước lượng điểm. KTC 95% nằm trên 0.
- Thêm mã địa điểm khi đã có ERA5 ở C2 làm MAE giảm 0,187 phút theo ước lượng điểm. KTC 95% nằm dưới 0.

## Mẫu và phương pháp

- Giữ đúng 640 kỳ fit (689.346 lượt) và 85 kỳ test địa điểm mới (92.966 lượt) theo khóa của lượt ERA5 mới nhất trong gói bàn giao. Đối chiếu bộ khóa `resultid, raceid, eventyear` giữa mẫu, phân vai và manifest. Ghép mã địa điểm theo `raceid, eventyear` và kiểm tra ngày ERA5 qua `local_date` cho từng kỳ.
- Loại 7.050 lượt thuộc hai kỳ fit nhiều ngày 541 và 645 theo quy tắc hiện có vì chưa có ánh xạ lượt sang ngày thi. Áp dụng mã đã xác minh `mx-cozumel` cho kỳ fit 114. Ba ngày test đã hiệu chỉnh trong lượt ERA5 nguồn là các kỳ 941, 972 và 1032.
- Huấn luyện mới 36 tổ hợp với CatBoost 1.2.10, RMSE, cấu hình điểm đã khóa và các seed 42, 2026, 31415. Giữ cùng mẫu ở mọi tổ hợp. Mã địa điểm là biến phân loại. ERA5 gồm nhiệt độ, độ ẩm, tốc độ gió, sin và cos hướng gió, cùng tổng mưa.
- Tính trung bình sai số tuyệt đối của ba seed theo từng lượt rồi tính MAE trên toàn bộ lượt test. KTC 95% dùng 10.000 mẫu bootstrap ghép cặp theo cụm kỳ giải, phân tầng theo năm, seed 42.

## Mục 1 — Bản kết hợp so với F2 gốc

Phần bổ sung dùng dự báo đã lưu của đúng 85 kỳ test địa điểm mới (92.966 lượt) ở cả ba mốc, không huấn luyện lại. Cả 36 tổ hợp khớp khóa lượt và thời gian hoàn thành thực tế. Sai số tuyệt đối của từng lượt được lấy trung bình qua ba seed 42, 2026 và 31415. ERA5 cả ngày là dữ liệu hồi cứu.

| Mốc | MAE F2 | MAE F2 + địa điểm + ERA5 | ΔMAE | KTC 95% | Số kỳ | Số lượt |
|---|---:|---:|---:|---:|---:|---:|
| C0 · Trước đua | 41,270 | 42,726 | +1,455 | [0,717 đến 2,121] | 85 | 92.966 |
| C1 · Sau bơi | 35,338 | 36,835 | +1,497 | [0,618 đến 2,370] | 85 | 92.966 |
| C2 · Sau đạp | 15,903 | 15,528 | −0,375 | [−0,710 đến −0,032] | 85 | 92.966 |

MAE tính theo lượt, đơn vị phút. ΔMAE bằng MAE bản kết hợp trừ MAE F2. Giá trị âm biểu thị giảm sai số. KTC 95% dùng 10.000 mẫu bootstrap ghép cặp theo cụm kỳ giải, phân tầng theo năm, seed 42. Bản kết hợp làm MAE tăng ở C0 và C1, giảm ở C2. [Bảng kết quả mục 1](bo_sung_1_ket_hop_vs_F2.csv)

## Mục 2 — Chênh lệch ΔMAE giữa nhóm ấm hơn và mát hơn

Kết quả dưới đây chép từ Hướng 3 theo độ chính xác đã công bố. Trong mỗi nhóm, ΔMAE là MAE của F2 + `location_id` + ERA5 trừ MAE của F2 + `location_id`. Phép so giữa nhóm lấy ΔMAE nhóm ấm hơn trừ ΔMAE nhóm mát hơn. Nguồn xác nhận ngưỡng **19,175 °C**, với **43 kỳ mát hơn** (≤ ngưỡng, 48.525 lượt) và **42 kỳ ấm hơn** (> ngưỡng, 44.441 lượt).

| Mốc | ΔMAE ấm hơn trừ ΔMAE mát hơn (phút) | KTC 95% (phút) |
|---|---:|---:|
| C0 · Trước đua | −0,319 | [−0,717 đến +0,038] |
| C1 · Sau bơi | +0,280 | [−0,677 đến +1,162] |
| C2 · Sau đạp | −0,292 | [−0,943 đến +0,390] |

Cả ba KTC đều chứa 0. Kết quả Hướng 3 chưa cho thấy mức thay đổi MAE khi thêm ERA5 khác nhau rõ ràng giữa hai nhóm nhiệt độ. [Bảng chép lại](bo_sung_2_chenh_lech_nhom_nhiet_do.csv) · [Nguồn `ket_luan_MAE_ERA5_theo_nhom_nhiet_do.md`](../RQ2_Phan_tich_sai_lech/ket_luan_MAE_ERA5_theo_nhom_nhiet_do.md) · [Bảng xác nhận số kỳ và số lượt theo nhóm](../RQ2_Phan_tich_sai_lech/bang_MAE_ERA5_theo_nhom_nhiet_do.csv)

## Mục 3 — MAE với trọng số bằng nhau cho mỗi kỳ giải

Tính MAE theo lượt trong từng kỳ rồi lấy trung bình của 85 MAE kỳ giải. Mỗi kỳ có trọng số 1/85. Hai phiên bản trong từng phép so dùng cùng các kỳ được lấy mẫu trong mỗi lần bootstrap. KTC 95% dùng 10.000 mẫu bootstrap theo kỳ, phân tầng theo năm, seed 42.

| Mốc | F2 | F2 + địa điểm | F2 + ERA5 | F2 + địa điểm + ERA5 |
|---|---:|---:|---:|---:|
| C0 · Trước đua | 40,794 | 42,043 | 41,200 | 42,182 |
| C1 · Sau bơi | 34,187 | 35,612 | 34,905 | 35,508 |
| C2 · Sau đạp | 15,498 | 15,424 | 15,222 | 15,102 |

| Mốc | Phép so | ΔMAE theo lượt [KTC 95%] | ΔMAE trọng số đều theo kỳ [KTC 95%] | Số kỳ giảm | Số kỳ tăng | Số kỳ bằng nhau |
|---|---|---:|---:|---:|---:|---:|
| C0 | Thêm ERA5 khi đã có địa điểm | +0,220 [0,024 đến 0,402] | +0,140 [−0,046 đến 0,315] | 29 | 56 | 0 |
| C0 | Thêm địa điểm khi đã có ERA5 | +1,206 [0,579 đến 1,837] | +0,982 [0,264 đến 1,663] | 22 | 63 | 0 |
| C0 | Thêm cả hai so với F2 | +1,455 [0,717 đến 2,121] | +1,389 [0,825 đến 1,919] | 19 | 66 | 0 |
| C1 | Thêm ERA5 khi đã có địa điểm | −0,211 [−0,688 đến 0,239] | −0,104 [−0,526 đến 0,326] | 48 | 37 | 0 |
| C1 | Thêm địa điểm khi đã có ERA5 | +0,766 [0,241 đến 1,285] | +0,603 [−0,031 đến 1,206] | 31 | 54 | 0 |
| C1 | Thêm cả hai so với F2 | +1,497 [0,618 đến 2,370] | +1,320 [0,718 đến 1,918] | 25 | 60 | 0 |
| C2 | Thêm ERA5 khi đã có địa điểm | −0,085 [−0,415 đến 0,250] | −0,322 [−0,656 đến 0,009] | 41 | 44 | 0 |
| C2 | Thêm địa điểm khi đã có ERA5 | −0,187 [−0,368 đến −0,016] | −0,120 [−0,345 đến 0,088] | 47 | 38 | 0 |
| C2 | Thêm cả hai so với F2 | −0,375 [−0,710 đến −0,032] | −0,395 [−0,728 đến −0,076] | 52 | 33 | 0 |

MAE và ΔMAE tính bằng phút. Số kỳ giảm, tăng và bằng nhau được đếm từ chênh lệch MAE của từng kỳ trước khi làm tròn. [Bảng MAE trọng số đều theo kỳ](bo_sung_3_mae_trong_so_deu_theo_ky.csv) · [Bảng đối chiếu hai cách tính trọng số](bo_sung_3_so_sanh_trong_so.csv)

Dấu ΔMAE giữ nguyên ở cả chín phép so. Ba KTC chuyển sang chứa 0 khi dùng trọng số đều theo kỳ. Đó là thêm ERA5 khi đã có địa điểm ở C0, thêm địa điểm khi đã có ERA5 ở C1, và thêm địa điểm khi đã có ERA5 ở C2. Với bản kết hợp so với F2, cả hai cách tính đều cho thấy MAE tăng ở C0 và C1, giảm ở C2.

## Bàn giao

- [Dự báo cho Chat 2](predictions.parquet) có 3.346.776 dòng. Khóa dòng là `resultid, checkpoint, model, seed`. `location_group` mang giá trị `new` theo nhóm test RQ2.
- [Thời tiết theo kỳ](weather_by_edition.csv) có 725 dòng fit và test. Chat 2 có thể ghép dự báo với bảng thời tiết bằng `raceid, eventyear`.
- [MAE](mae.csv), [MAE theo seed](mae_by_seed.csv) và [KTC ghép cặp](paired_ci.csv).
- [Danh sách kỳ](matched_editions.csv), [danh sách ID lượt fit và test](sample_ids.parquet) và [đối chiếu kỳ, địa điểm và ngày thi](edition_audit.csv).
- [Kiểm tra 36 tổ hợp dự báo](prediction_validation.csv) và [cấu hình, dấu vết đầu vào](run_manifest.json).

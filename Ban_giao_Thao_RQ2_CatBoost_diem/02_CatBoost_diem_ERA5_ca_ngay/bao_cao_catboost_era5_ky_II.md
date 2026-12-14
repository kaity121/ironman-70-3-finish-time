# CatBoost điểm RQ2 kỳ II với ERA5 cả ngày

## Kết quả ba mốc trên test địa điểm mới

Đơn vị phút. ΔMAE bằng MAE của F2 + ERA5 trừ MAE của F2. Giá trị âm biểu thị giảm sai số. **ERA5 cả ngày là dữ liệu hồi cứu ở cả ba mốc**, vì bản tổng hợp sử dụng điều kiện thực tế trong toàn bộ ngày thi địa phương.

| Mốc | MAE F2 | MAE F2 + ERA5 | ΔMAE | KTC 95% của ΔMAE |
|---|---:|---:|---:|---:|
| Trước đua (C0) | 41,270 | 41,519 | 0,249 | [-0,134, 0,632] |
| Sau bơi (C1) | 35,338 | 36,070 | 0,731 | [-0,024, 1,540] |
| Sau đạp (C2) | 15,903 | 15,715 | -0,188 | [-0,578, 0,216] |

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

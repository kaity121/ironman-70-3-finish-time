# M-RQ2 · Địa điểm tổ chức thực tế

CatBoost F3 thêm location_id vào F2. ΔMAE là F3 trừ F2, tính bằng phút. KTC bootstrap 95% theo cụm raceid trong năm, 10.000 lần. Một phép so được báo khi có ít nhất 20 kỳ và 200 lượt.

Trong 12 phép so đạt ngưỡng đã chấm, 2 giảm MAE, 2 tăng MAE và 8 chưa rõ theo KTC.

- Giảm MAE ở I post-bike, Đã gặp trong fit (-0,770 phút) · II post-bike, Đã gặp trong fit (-0,464 phút).
- Tăng MAE ở II pre-race, Mới hoàn toàn (+1,358 phút) · II post-swim, Mới hoàn toàn (+1,384 phút).
- Chưa rõ ở I pre-race, Đã gặp trong fit (-0,376 phút) · I pre-race, Chỉ gặp trong calibration (+0,292 phút) · I post-swim, Đã gặp trong fit (-0,550 phút) · I post-swim, Chỉ gặp trong calibration (+0,282 phút) · I post-bike, Chỉ gặp trong calibration (+0,895 phút) · II pre-race, Đã gặp trong fit (+0,541 phút) · II post-swim, Đã gặp trong fit (-0,304 phút) · II post-bike, Mới hoàn toàn (-0,265 phút).

## Bảng chính

| Kỳ | Mốc | Tầng | Kỳ giải | Lượt | MAE F2 | MAE F3 | ΔMAE | KTC 95% | Kết luận |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| I | pre-race | Đã gặp trong fit | 79 | 79.744 | 36,534 | 36,157 | -0,376 | [-0,971 đến 0,211] | Chưa rõ |
| I | pre-race | Chỉ gặp trong calibration | 31 | 30.071 | 35,405 | 35,697 | +0,292 | [-0,583 đến 1,045] | Chưa rõ |
| I | pre-race | Mới hoàn toàn | 17 | 16.097 | — | — | — | — | Chỉ báo số lượng |
| I | pre-race | Chưa xác minh | 0 | 0 | — | — | — | — | Chỉ báo số lượng |
| I | post-swim | Đã gặp trong fit | 79 | 79.744 | 28,972 | 28,422 | -0,550 | [-1,332 đến 0,243] | Chưa rõ |
| I | post-swim | Chỉ gặp trong calibration | 31 | 30.071 | 27,913 | 28,196 | +0,282 | [-0,618 đến 1,009] | Chưa rõ |
| I | post-swim | Mới hoàn toàn | 17 | 16.097 | — | — | — | — | Chỉ báo số lượng |
| I | post-swim | Chưa xác minh | 0 | 0 | — | — | — | — | Chỉ báo số lượng |
| I | post-bike | Đã gặp trong fit | 79 | 79.744 | 14,364 | 13,594 | -0,770 | [-1,229 đến -0,316] | Giảm MAE |
| I | post-bike | Chỉ gặp trong calibration | 31 | 30.071 | 16,974 | 17,869 | +0,895 | [-0,178 đến 1,829] | Chưa rõ |
| I | post-bike | Mới hoàn toàn | 17 | 16.097 | — | — | — | — | Chỉ báo số lượng |
| I | post-bike | Chưa xác minh | 0 | 0 | — | — | — | — | Chỉ báo số lượng |
| II | pre-race | Đã gặp trong fit | 154 | 206.199 | 41,706 | 42,247 | +0,541 | [-0,055 đến 1,163] | Chưa rõ |
| II | pre-race | Chỉ gặp trong calibration | 18 | 24.154 | — | — | — | — | Chỉ báo số lượng |
| II | pre-race | Mới hoàn toàn | 85 | 92.966 | 41,233 | 42,591 | +1,358 | [0,733 đến 1,939] | Tăng MAE |
| II | pre-race | Chưa xác minh | 1 | 6.047 | — | — | — | — | Chỉ báo số lượng |
| II | post-swim | Đã gặp trong fit | 154 | 206.199 | 32,359 | 32,054 | -0,304 | [-1,029 đến 0,362] | Chưa rõ |
| II | post-swim | Chỉ gặp trong calibration | 18 | 24.154 | — | — | — | — | Chỉ báo số lượng |
| II | post-swim | Mới hoàn toàn | 85 | 92.966 | 35,294 | 36,679 | +1,384 | [0,699 đến 2,090] | Tăng MAE |
| II | post-swim | Chưa xác minh | 1 | 6.047 | — | — | — | — | Chỉ báo số lượng |
| II | post-bike | Đã gặp trong fit | 154 | 206.199 | 15,730 | 15,265 | -0,464 | [-0,766 đến -0,144] | Giảm MAE |
| II | post-bike | Chỉ gặp trong calibration | 18 | 24.154 | — | — | — | — | Chỉ báo số lượng |
| II | post-bike | Mới hoàn toàn | 85 | 92.966 | 15,848 | 15,583 | -0,265 | [-0,626 đến 0,121] | Chưa rõ |
| II | post-bike | Chưa xác minh | 1 | 6.047 | — | — | — | — | Chỉ báo số lượng |

## Tập dữ liệu và kiểm tra

- Ghép mẫu và vai trò theo resultid/raceid/năm, nối ánh xạ theo raceid. Đã kiểm toàn bộ ID và vai trò với manifest Khuê, số lượt sau nối là 1.152.658. Các tầng và số đếm khớp V14.
- Giữ các kỳ đã xác minh cho cả F2 và F3. Loại 871 lượt Port Macquarie 2011 khỏi fit của mỗi kỳ. Giữ số đếm 6.047 lượt Lahti 2023 trong tầng chưa xác minh của II, ngoài phép chấm.
- Fit/calibration/test thực dùng tương ứng 494.618/201.778/125.912 lượt ở I và 696.396/125.912/323.319 lượt ở II. Vì tập fit thay đổi, cả F2 và F3 đều được huấn luyện lại.
- Dùng lại tham số CatBoost V30 theo mốc, ba seed 42, 2026 và 31415, nhãn FinishTime tính giây và loss RMSE. MAE lấy trung bình lỗi tuyệt đối qua các seed như V30.
- Đã kiểm khóa lượt, kỳ, năm, nhãn thật, vai trò và hash ID fit trên từng tệp dự báo. Lưu cả dự báo calibration và test. Các đối chứng Hier, LR biến giả và OLS có bảng riêng.
- V30 dùng EventLocation nguyên văn. Bảng này dùng địa điểm đã xác minh. Không suy ra mức lợi ích giữa hai tầng từ hai KTC riêng.

Số tổ hợp phương pháp bị chặn là 0. Xem failures.csv nếu có.

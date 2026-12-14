# RQ2 — Giá trị dự báo của mã địa điểm tổ chức với CatBoost điểm

## 1. Câu hỏi nghiên cứu

Với CatBoost điểm, bổ sung mã địa điểm tổ chức đã xác minh có giúp giảm sai số dự báo thời gian về đích (FinishTime) ở các kỳ IRONMAN 70.3 tương lai hay không, đặc biệt ở những nơi mô hình chưa từng gặp trong tập huấn luyện? Lượt phân tích này dùng mã thành phố hoặc khu vực để nhận diện nhất quán những kỳ giải tổ chức tại cùng một nơi.

## 2. Lý do chọn CatBoost điểm

Checklist V01–V40 của V2 xác định trước phép so CatBoost F3 − F2 cho RQ2 tại cả ba mốc. Bước V26 quy định cùng ID, cấu hình, số vòng và seed cho hai bộ biến. Bước V30 quy định chấm theo tầng địa điểm. Lượt chạy lại giữ thiết kế này và thay nhãn tên giải bằng mã thành phố hoặc khu vực đã xác minh. Mã chạy đưa location_id vào cat_features, cho phép CatBoost xử lý trực tiếp mã địa điểm như một biến phân loại nhiều mức.

Trong mỗi cặp, F2 và F3 dùng cùng thuật toán, cấu hình, seed và dữ liệu đánh giá. Việc giữ các yếu tố này cố định giúp quy chênh lệch quan sát được trong phép so cho việc bổ sung location_id vào bộ biến của mô hình.

## 3. Thiết kế so sánh

CatBoost F2 là đối chứng trực tiếp. Ở mốc trước đua, F2 dùng giới tính (gender), nhóm tuổi (ageband), năm tổ chức (eventyear) và quốc gia của vận động viên (countryiso). Ở mốc sau bơi, F2 thêm thời gian bơi (swimtime). Ở mốc sau đạp xe, F2 dùng thêm cả thời gian bơi và thời gian đạp xe (biketime). F3 giữ toàn bộ biến F2 của từng mốc và bổ sung location_id.

Kỳ I dùng giai đoạn 2004–2016 để huấn luyện, 2017–2018 để hiệu chỉnh và 2019–2020 để kiểm tra. Kỳ II dùng các giai đoạn tương ứng là 2004–2018, 2019–2020 và 2021–2023. Địa điểm đã xác minh được xếp là đã gặp nếu mã xuất hiện trong tập huấn luyện của đúng kỳ. Nếu mã chỉ có trong tập hiệu chỉnh, địa điểm thuộc tầng chỉ gặp trong hiệu chỉnh. Nếu mã vắng mặt trong cả hai tập, địa điểm thuộc tầng mới hoàn toàn.

Hai mô hình cùng loại 871 lượt của Port Macquarie 2011 khỏi tập huấn luyện ở mỗi kỳ vì hồ sơ xác minh còn mở. Kỳ II có 6.047 lượt Lahti 2023 nằm trong tầng chưa xác minh. Các lượt này có trong số đếm phân tầng và được loại trước khi chấm. Theo đó, mỗi mốc có 125.912 lượt test ghép cặp ở kỳ I và 323.319 lượt ở kỳ II, trên tổng số lượt phân tầng tương ứng là 125.912 và 329.366.

F2 và F3 được đối chiếu theo cùng ID lượt test, mã kỳ giải và FinishTime thực tế tại từng mốc và seed. MAE lấy trung bình sai số tuyệt đối theo lượt qua ba seed 42, 2026 và 31415. Quy ước ΔMAE = MAE(F3) − MAE(F2), tính bằng phút. Giá trị âm nghĩa là F3 giảm sai số. Khoảng tin cậy 95% (KTC 95%) được tính bằng bootstrap ghép cặp 10.000 lần theo cụm kỳ giải trong từng năm.

## 4. Kết quả

**Bảng 1. So sánh CatBoost F2 và F3 theo kỳ đánh giá, mốc dự báo và nhóm địa điểm**

| Kỳ đánh giá | Mốc | Nhóm địa điểm | Số lượt thi | Số kỳ giải | Số lượt được chấm | MAE F2 | MAE F3 | ΔMAE | KTC 95% | Diễn giải trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| I | Trước đua | Đã gặp trong huấn luyện | 79.744 | 79 | 79.744 | 36,534 | 36,157 | −0,376 | [−0,971 đến +0,211] | Có chấm |
| I | Trước đua | Chỉ gặp trong hiệu chỉnh | 30.071 | 31 | 30.071 | 35,405 | 35,697 | +0,292 | [−0,583 đến +1,045] | Có chấm |
| I | Trước đua | Mới hoàn toàn | 16.097 | 17 | 0 | — | — | — | — | Chỉ báo số lượng · chưa đủ ngưỡng |
| I | Trước đua | Chưa xác minh | 0 | 0 | 0 | — | — | — | — | Chỉ báo số lượng · chưa xác minh |
| I | Sau bơi | Đã gặp trong huấn luyện | 79.744 | 79 | 79.744 | 28,972 | 28,422 | −0,550 | [−1,332 đến +0,243] | Có chấm |
| I | Sau bơi | Chỉ gặp trong hiệu chỉnh | 30.071 | 31 | 30.071 | 27,913 | 28,196 | +0,282 | [−0,618 đến +1,009] | Có chấm |
| I | Sau bơi | Mới hoàn toàn | 16.097 | 17 | 0 | — | — | — | — | Chỉ báo số lượng · chưa đủ ngưỡng |
| I | Sau bơi | Chưa xác minh | 0 | 0 | 0 | — | — | — | — | Chỉ báo số lượng · chưa xác minh |
| I | Sau đạp xe | Đã gặp trong huấn luyện | 79.744 | 79 | 79.744 | 14,364 | 13,594 | −0,770 | [−1,229 đến −0,316] | Có chấm |
| I | Sau đạp xe | Chỉ gặp trong hiệu chỉnh | 30.071 | 31 | 30.071 | 16,974 | 17,869 | +0,895 | [−0,178 đến +1,829] | Có chấm |
| I | Sau đạp xe | Mới hoàn toàn | 16.097 | 17 | 0 | — | — | — | — | Chỉ báo số lượng · chưa đủ ngưỡng |
| I | Sau đạp xe | Chưa xác minh | 0 | 0 | 0 | — | — | — | — | Chỉ báo số lượng · chưa xác minh |
| II | Trước đua | Đã gặp trong huấn luyện | 206.199 | 154 | 206.199 | 41,706 | 42,247 | +0,541 | [−0,055 đến +1,163] | Có chấm |
| II | Trước đua | Chỉ gặp trong hiệu chỉnh | 24.154 | 18 | 0 | — | — | — | — | Chỉ báo số lượng · chưa đủ ngưỡng |
| II | Trước đua | Mới hoàn toàn | 92.966 | 85 | 92.966 | 41,233 | 42,591 | +1,358 | [+0,733 đến +1,939] | Có chấm |
| II | Trước đua | Chưa xác minh | 6.047 | 1 | 0 | — | — | — | — | Chỉ báo số lượng · chưa xác minh |
| II | Sau bơi | Đã gặp trong huấn luyện | 206.199 | 154 | 206.199 | 32,359 | 32,054 | −0,304 | [−1,029 đến +0,362] | Có chấm |
| II | Sau bơi | Chỉ gặp trong hiệu chỉnh | 24.154 | 18 | 0 | — | — | — | — | Chỉ báo số lượng · chưa đủ ngưỡng |
| II | Sau bơi | Mới hoàn toàn | 92.966 | 85 | 92.966 | 35,294 | 36,679 | +1,384 | [+0,699 đến +2,090] | Có chấm |
| II | Sau bơi | Chưa xác minh | 6.047 | 1 | 0 | — | — | — | — | Chỉ báo số lượng · chưa xác minh |
| II | Sau đạp xe | Đã gặp trong huấn luyện | 206.199 | 154 | 206.199 | 15,730 | 15,265 | −0,464 | [−0,766 đến −0,144] | Có chấm |
| II | Sau đạp xe | Chỉ gặp trong hiệu chỉnh | 24.154 | 18 | 0 | — | — | — | — | Chỉ báo số lượng · chưa đủ ngưỡng |
| II | Sau đạp xe | Mới hoàn toàn | 92.966 | 85 | 92.966 | 15,848 | 15,583 | −0,265 | [−0,626 đến +0,121] | Có chấm |
| II | Sau đạp xe | Chưa xác minh | 6.047 | 1 | 0 | — | — | — | — | Chỉ báo số lượng · chưa xác minh |

*Chú thích.* MAE, ΔMAE và KTC tính bằng phút. Dấu gạch ngang biểu thị hàng chỉ báo số lượng. Một tầng cần tối thiểu 20 kỳ giải và 200 lượt mới được báo MAE. Chênh lệch được tính trước khi làm tròn.

*Nguồn Bảng 1.* `D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\Theo_RQ\Location_RQ2\RQ2_Castboost\RQ2_Truoccaithien\rq2_location_final.csv`. Đối chiếu với `D:\ChatGPT\Ironman\Location_RQ2\RQ2_Castboost\RQ2_Truoccaithien\mae.csv` và `D:\ChatGPT\Ironman\Location_RQ2\rq2_f2_f3.csv` (các dòng CatBoost điểm). Sáu cặp đều đạt kiểm tra trong `D:\ChatGPT\Ironman\Location_RQ2\RQ2_Castboost\RQ2_Truoccaithien\verification.log`. Các nguồn khớp về số lượt, số kỳ giải và trạng thái chấm. Các chỉ số chỉ khác ở độ chính xác số thực (chênh lệch lớn nhất 7.1e-15 phút), nên bảng dùng số liệu nguồn của lượt chạy đã khóa manifest.

Nhóm địa điểm mới hoàn toàn của kỳ II gồm **92.966 lượt tại 85 kỳ giải**. Trước đua, thêm mã địa điểm làm tăng MAE, với ΔMAE **+1,358 phút (KTC 95% [+0,733 đến +1,939])**. Sau bơi, MAE tiếp tục tăng, với ΔMAE **+1,384 phút (KTC 95% [+0,699 đến +2,090])**. Sau đạp xe, ước lượng điểm nghiêng về giảm MAE, với ΔMAE **−0,265 phút (KTC 95% [−0,626 đến +0,121])**. KTC của mốc sau đạp xe chứa 0 nên chưa xác định rõ chiều tác động.

Ở nhóm địa điểm đã gặp trong huấn luyện, thêm mã địa điểm làm giảm MAE sau đạp xe ở cả kỳ I, với ΔMAE **−0,770 phút (KTC 95% [−1,229 đến −0,316])**, và kỳ II, với ΔMAE **−0,464 phút (KTC 95% [−0,766 đến −0,144])**. Ở hai mốc sớm hơn của nhóm này và cả ba mốc của nhóm chỉ gặp trong hiệu chỉnh kỳ I, KTC chứa 0 nên chưa xác định rõ chiều tác động. Nhóm địa điểm mới kỳ I và nhóm chỉ gặp trong hiệu chỉnh kỳ II chỉ báo số lượng vì có lần lượt 17 và 18 kỳ giải.

## 5. Kết luận và phạm vi

Với CatBoost điểm và cách biểu diễn mã địa điểm đã thử, thêm location_id giúp giảm sai số sau đạp xe ở nơi đã gặp trong huấn luyện. Tại địa điểm mới kỳ II, mã địa điểm làm tăng sai số trước đua và sau bơi. Sau đạp xe ở nhóm mới kỳ II và ở các phép so có KTC chứa 0, chiều tác động vẫn chưa rõ. Kết luận áp dụng cho từng nhóm và từng mốc trong hai kỳ đã đánh giá.

*Nguồn thiết kế và kiểm tra.* `D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\Checklist_V01-V40_V2.txt` (mục RQ2, V26 và V30), `D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\Theo_RQ\Location_RQ2\RQ2_Castboost\RQ2_Truoccaithien\config_run.json`, `D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\Theo_RQ\Location_RQ2\RQ2_Castboost\RQ2_Truoccaithien\run_location_rq2.py`, `D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\Theo_RQ\Location_RQ2\RQ2_Castboost\RQ2_Truoccaithien\verification.csv` và `D:\ChatGPT\Ironman\Location_RQ2\RQ2_Castboost\RQ2_Truoccaithien\status.csv`.

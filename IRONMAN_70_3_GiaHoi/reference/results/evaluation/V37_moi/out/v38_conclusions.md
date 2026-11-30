# V38 · Số chốt

Bảng RQ1: final_rq1_numbers.csv, CI: ci_dmae_final.csv. Bảng RQ2: final_rq2_numbers.csv. Bảng RQ3: final_rq3_numbers.csv.

MAE nhỏ nhất trong bộ T theo từng kỳ và mốc

- I C0: RF_tuned, 36.065 phút, 125912 lượt / 127 giải.
- I C1: q50, 27.964 phút, 125912 lượt / 127 giải.
- I C2: q50, 14.151 phút, 125912 lượt / 127 giải.
- II C0: RF_tuned, 41.666 phút, 329366 lượt / 258 giải.
- II C1: RF_tuned, 33.396 phút, 329366 lượt / 258 giải.
- II C2: RF_tuned, 15.694 phút, 329366 lượt / 258 giải.

RQ2 diễn giải theo tên trong dữ liệu. Chỉ báo chênh lệch ở tầng đủ dữ liệu theo quy tắc đã khóa.
RQ3 báo riêng coverage, độ rộng và interval score. Điểm interval nhỏ nhất không mặc định đáp ứng mức phủ.
Evaluation II đồng thời đổi năm và nguồn giữa calibration và test.

V32 báo cả hai mẫu theo ngưỡng khóa: False. Max |ΔMAE| = 0.025377 phút.

## V37 So cùng điều kiện

- Kỳ I, C0 có 5/6 cặp giảm MAE và 1/6 cặp tăng MAE. RF tinh chỉnh so RF V1 có ΔMAE +0,712 phút. Có 4 khoảng tin cậy nằm hoàn toàn trên 0 và 0 khoảng nằm hoàn toàn dưới 0.
- Kỳ I, C2 có 6/6 cặp giảm MAE và 0/6 cặp tăng MAE. RF tinh chỉnh so RF V1 có ΔMAE +0,250 phút. Có 4 khoảng tin cậy nằm hoàn toàn trên 0 và 0 khoảng nằm hoàn toàn dưới 0.
- Kỳ II, C0 có 3/6 cặp giảm MAE và 3/6 cặp tăng MAE. RF tinh chỉnh so RF V1 có ΔMAE +0,284 phút. Có 3 khoảng tin cậy nằm hoàn toàn trên 0 và 1 khoảng nằm hoàn toàn dưới 0.
- Kỳ II, C2 có 4/6 cặp giảm MAE và 2/6 cặp tăng MAE. RF tinh chỉnh so RF V1 có ΔMAE +0,100 phút. Có 0 khoảng tin cậy nằm hoàn toàn trên 0 và 0 khoảng nằm hoàn toàn dưới 0.

Bảng [v1_vs_v2_same_ids.csv](v1_vs_v2_same_ids.csv) chứa 24 so sánh và CI theo từng cặp. Đọc bảng như so sánh triển khai ở mỗi kỳ và checkpoint. C1 là phần V2 bổ sung.

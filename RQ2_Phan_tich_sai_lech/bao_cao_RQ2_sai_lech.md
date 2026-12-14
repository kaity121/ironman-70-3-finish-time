# RQ2 bổ sung — Mô hình dự báo về đích sớm hay muộn?

## Kết luận về địa điểm

- **Dự báo sớm tập trung rõ nhất ở nhóm địa điểm đã gặp trong huấn luyện, kỳ II.** Trước đua, F2 lệch **−9,13 phút** và F3 lệch **−10,33 phút**. Khoảng 32,62–33,57% lượt được dự báo sớm hơn thực tế trên 30 phút, so với 23,32–23,88% muộn hơn trên 30 phút. Xu hướng sớm giảm còn khoảng 5 phút sau bơi và 1,6–1,8 phút sau đạp xe. KTC của sai lệch trung bình đều nằm dưới 0 ở cả ba mốc.
- **Dự báo muộn tập trung ở nhóm chỉ gặp trong hiệu chỉnh, kỳ I.** Sau bơi, F2 lệch **+5,64 phút** và F3 **+6,70 phút**. Tỷ lệ muộn trên 30 phút lần lượt là 24,10% và 25,80%, so với 14,43% và 13,88% sớm trên 30 phút. Sau đạp xe, F2 lệch **+7,41 phút** với KTC hoàn toàn trên 0. F3 lệch **+7,19 phút**, với KTC còn chứa 0. Kỳ I ở nhóm đã gặp trong huấn luyện, KTC của sai lệch trung bình chứa 0 ở cả ba mốc.
- **Thêm mã địa điểm làm dự báo sớm hơn rõ nhất ở nhóm địa điểm mới kỳ II sau đạp xe.** Trên 85 kỳ và 92.966 lượt, sai lệch trung bình từ **+0,06 phút** (F2) chuyển thành **−3,02 phút** (F3). Chênh lệch ghép cặp là **−3,08 phút** (KTC 95% [−3,98 đến −2,15]). Tỷ lệ sớm trên 30 phút tăng từ 7,92% lên 9,48% và tỷ lệ muộn trên 30 phút giảm từ 5,54% xuống 3,86%. Tỷ lệ dự báo sớm ở mọi mức tăng từ 46,50% lên 53,19%. Ở 11 tổ hợp còn lại được chấm, KTC ghép cặp của chênh lệch sai lệch trung bình đều chứa 0.

Sai lệch trung bình đo hướng và độ lớn tính theo phút. Tỷ lệ sớm hoặc muộn đo tần suất theo lượt. Chẳng hạn, sau đạp xe ở nhóm đã gặp kỳ II, hơn một nửa số lượt được dự báo muộn, đồng thời sai lệch trung bình âm và tỷ lệ sớm trên 30 phút cao hơn tỷ lệ muộn trên 30 phút.

## Phạm vi và đối chiếu

Đã đối chiếu 36 tệp dự báo theo từng kỳ đánh giá, mốc, phiên bản và seed. Kỳ I có 125.912 lượt test tại 127 kỳ giải, tất cả đều có dự báo. Kỳ II có 329.366 lượt test tại 258 kỳ giải, trong đó 323.319 lượt tại 257 kỳ giải có dự báo. Đã khớp tập ID test với manifest và khóa SHA-256, đồng thời khớp mã kỳ giải, năm, mã địa điểm và FinishTime thực tế theo từng ID. Nhóm chưa xác minh kỳ II gồm 6.047 lượt tại Lahti 2023, được giữ trong số đếm nguồn.

Nguồn trong gói bàn giao `01_CatBoost_diem_ma_dia_diem` gồm `predictions/`, `config_run.json`, `inputs/cohort_manifest.parquet`, `inputs/sample_master.csv.gz`, `inputs/split_roles.csv.gz`, `inputs/location_tiers.csv`, `inputs/location_tier_summary.csv` và `rq2_location_final.csv`. Tái tính MAE theo công thức gốc để kiểm tra đầu vào cho chênh lệch tuyệt đối lớn nhất 0 phút so với bảng RQ2 nguồn.

## Cách tính

- Sai số từng seed bằng (dự báo − FinishTime thực tế) / 60, tính bằng phút. Lấy trung bình ba seed 42, 2026 và 31415 theo từng lượt. Giá trị âm nghĩa là dự báo sớm và dương nghĩa là dự báo muộn.
- Sai lệch trung bình lấy trung bình các lượt. MAE lấy trung bình trị tuyệt đối **sau khi** đã lấy trung bình sai số ba seed trên mỗi lượt. RQ2 gốc lấy trị tuyệt đối trước khi gộp seed, nên hai bảng MAE có thể khác nhau.
- Sớm trên 30 phút dùng sai số < −30 và muộn trên 30 phút dùng sai số > +30. Hai tỷ lệ lấy tất cả lượt được chấm làm mẫu số. CSV cũng có tỷ lệ sớm và muộn ở mọi mức theo dấu của sai số.
- KTC 95% dùng bách phân vị 2,5% và 97,5% của 10.000 mẫu bootstrap theo cụm kỳ giải (`raceid`), phân tầng theo năm, seed 42. Mỗi lần lấy lại cả cụm và tính theo trọng số số lượt. Các phiên bản trong phép so ghép cặp dùng chung mẫu bootstrap. KTC là theo từng chỉ số và từng tổ hợp.
- Quy tắc RQ2 yêu cầu ít nhất 20 kỳ giải và 200 lượt trong nhóm đã xác minh để báo chỉ số. Các hàng chỉ báo số lượng áp dụng cho cả ba mốc.

## Số kỳ và số lượt theo bảng nguồn

| Kỳ đánh giá | Nhóm địa điểm | Số kỳ giải | Số lượt test | Trạng thái |
| --- | --- | --- | --- | --- |
| I | Đã gặp trong huấn luyện | 79 | 79.744 | Có chấm |
| I | Chỉ gặp trong hiệu chỉnh | 31 | 30.071 | Có chấm |
| I | Mới hoàn toàn | 17 | 16.097 | Chỉ báo số lượng · chưa đủ ngưỡng |
| I | Chưa xác minh | 0 | 0 | Chỉ báo số lượng · chưa xác minh |
| II | Đã gặp trong huấn luyện | 154 | 206.199 | Có chấm |
| II | Chỉ gặp trong hiệu chỉnh | 18 | 24.154 | Chỉ báo số lượng · chưa đủ ngưỡng |
| II | Mới hoàn toàn | 85 | 92.966 | Có chấm |
| II | Chưa xác minh | 1 | 6.047 | Chỉ báo số lượng · chưa xác minh |

## Sai lệch, MAE và tỷ lệ quá 30 phút

Mỗi ô ghi ước lượng và KTC 95%. Các tỷ lệ tính theo phần trăm số lượt.

| Kỳ đánh giá | Mốc | Nhóm địa điểm | Phiên bản | Số kỳ giải | Số lượt test | Lệch (phút) | MAE (phút) | Sớm >30 (%) | Muộn >30 (%) |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| I | Trước đua | Đã gặp trong huấn luyện | F2 | 79 | 79.744 | +0,98 [−2,04 đến +4,17] | 36,53 [35,31 đến 37,80] | 23,33 [21,12 đến 25,51] | 28,16 [25,64 đến 30,84] |
| I | Trước đua | Đã gặp trong huấn luyện | F3 | 79 | 79.744 | +0,66 [−2,21 đến +3,82] | 36,15 [34,82 đến 37,53] | 23,52 [21,52 đến 25,41] | 27,38 [24,83 đến 30,16] |
| I | Trước đua | Chỉ gặp trong hiệu chỉnh | F2 | 31 | 30.071 | +5,22 [−0,67 đến +10,22] | 35,40 [33,46 đến 37,67] | 19,88 [15,81 đến 24,67] | 31,15 [26,83 đến 34,87] |
| I | Trước đua | Chỉ gặp trong hiệu chỉnh | F3 | 31 | 30.071 | +3,15 [−3,71 đến +8,97] | 35,69 [33,92 đến 37,88] | 21,16 [16,51 đến 26,62] | 30,36 [25,45 đến 34,65] |
| I | Sau bơi | Đã gặp trong huấn luyện | F2 | 79 | 79.744 | +0,76 [−2,91 đến +4,27] | 28,97 [27,63 đến 30,50] | 18,81 [16,13 đến 21,69] | 21,58 [18,49 đến 24,89] |
| I | Sau bơi | Đã gặp trong huấn luyện | F3 | 79 | 79.744 | +1,84 [−1,32 đến +5,07] | 28,41 [27,03 đến 29,94] | 17,75 [15,65 đến 20,09] | 21,47 [18,18 đến 25,05] |
| I | Sau bơi | Chỉ gặp trong hiệu chỉnh | F2 | 31 | 30.071 | +5,64 [+0,59 đến +10,53] | 27,91 [25,17 đến 31,15] | 14,43 [11,43 đến 18,23] | 24,10 [18,47 đến 31,00] |
| I | Sau bơi | Chỉ gặp trong hiệu chỉnh | F3 | 31 | 30.071 | +6,70 [+2,04 đến +11,03] | 28,11 [25,84 đến 30,87] | 13,88 [10,77 đến 17,83] | 25,80 [21,24 đến 31,44] |
| I | Sau đạp xe | Đã gặp trong huấn luyện | F2 | 79 | 79.744 | −0,68 [−2,69 đến +1,35] | 14,36 [13,58 đến 15,19] | 7,25 [5,60 đến 9,09] | 2,80 [2,02 đến 3,73] |
| I | Sau đạp xe | Đã gặp trong huấn luyện | F3 | 79 | 79.744 | −0,85 [−2,44 đến +0,78] | 13,58 [12,86 đến 14,34] | 6,44 [5,20 đến 7,77] | 2,42 [1,77 đến 3,20] |
| I | Sau đạp xe | Chỉ gặp trong hiệu chỉnh | F2 | 31 | 30.071 | +7,41 [+1,16 đến +14,38] | 16,97 [13,68 đến 21,00] | 4,10 [2,41 đến 6,31] | 11,25 [3,48 đến 21,67] |
| I | Sau đạp xe | Chỉ gặp trong hiệu chỉnh | F3 | 31 | 30.071 | +7,19 [−0,55 đến +15,35] | 17,85 [13,85 đến 22,52] | 4,96 [2,60 đến 8,18] | 14,19 [3,45 đến 28,26] |
| II | Trước đua | Đã gặp trong huấn luyện | F2 | 154 | 206.199 | −9,13 [−12,00 đến −5,97] | 41,71 [40,64 đến 42,95] | 32,62 [30,51 đến 34,59] | 23,88 [21,82 đến 26,25] |
| II | Trước đua | Đã gặp trong huấn luyện | F3 | 154 | 206.199 | −10,33 [−13,77 đến −6,41] | 42,24 [41,14 đến 43,51] | 33,57 [31,22 đến 35,77] | 23,32 [20,77 đến 26,41] |
| II | Trước đua | Mới hoàn toàn | F2 | 85 | 92.966 | −3,64 [−8,65 đến +1,79] | 41,23 [39,17 đến 43,67] | 28,61 [25,70 đến 31,72] | 27,45 [24,17 đến 31,08] |
| II | Trước đua | Mới hoàn toàn | F3 | 85 | 92.966 | −4,60 [−10,26 đến +1,18] | 42,56 [40,76 đến 44,62] | 29,71 [26,20 đến 33,44] | 28,03 [24,34 đến 31,91] |
| II | Sau bơi | Đã gặp trong huấn luyện | F2 | 154 | 206.199 | −5,03 [−8,01 đến −1,96] | 32,35 [31,11 đến 33,84] | 25,43 [23,20 đến 27,73] | 19,32 [17,18 đến 21,49] |
| II | Sau bơi | Đã gặp trong huấn luyện | F3 | 154 | 206.199 | −4,93 [−7,81 đến −1,85] | 32,04 [30,95 đến 33,40] | 25,11 [23,03 đến 27,14] | 18,95 [16,62 đến 21,43] |
| II | Sau bơi | Mới hoàn toàn | F2 | 85 | 92.966 | −2,57 [−8,48 đến +4,36] | 35,29 [32,31 đến 39,10] | 24,83 [20,91 đến 28,72] | 23,53 [19,55 đến 28,31] |
| II | Sau bơi | Mới hoàn toàn | F3 | 85 | 92.966 | −4,10 [−11,11 đến +3,57] | 36,56 [33,38 đến 40,39] | 26,32 [21,70 đến 31,06] | 23,53 [18,87 đến 28,87] |
| II | Sau đạp xe | Đã gặp trong huấn luyện | F2 | 154 | 206.199 | −1,83 [−3,46 đến −0,15] | 15,72 [15,07 đến 16,50] | 9,42 [8,21 đến 10,68] | 3,35 [2,45 đến 4,52] |
| II | Sau đạp xe | Đã gặp trong huấn luyện | F3 | 154 | 206.199 | −1,63 [−3,10 đến −0,12] | 15,26 [14,59 đến 16,03] | 8,84 [7,68 đến 10,06] | 3,18 [2,39 đến 4,26] |
| II | Sau đạp xe | Mới hoàn toàn | F2 | 85 | 92.966 | +0,06 [−1,82 đến +2,01] | 15,84 [14,95 đến 16,89] | 7,92 [6,75 đến 9,14] | 5,54 [3,83 đến 7,52] |
| II | Sau đạp xe | Mới hoàn toàn | F3 | 85 | 92.966 | −3,02 [−4,88 đến −1,11] | 15,55 [14,61 đến 16,65] | 9,48 [7,88 đến 11,19] | 3,86 [2,48 đến 5,56] |

## Thay đổi khi thêm mã địa điểm

Chênh lệch dưới đây tính bằng F3 trừ F2. Chênh lệch tỷ lệ dùng điểm phần trăm. Hai bảng CSV lưu đủ chỉ số và KTC, kể cả tỷ lệ theo dấu ở mọi mức.

| Kỳ đánh giá | Mốc | Nhóm địa điểm | Lệch (phút) | MAE (phút) | Sớm >30 (%) | Muộn >30 (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| I | Trước đua | Đã gặp trong huấn luyện | −0,31 [−2,28 đến +1,73] | −0,38 [−0,97 đến +0,21] | +0,18 [−0,96 đến +1,27] | −0,78 [−2,53 đến +1,00] |
| I | Trước đua | Chỉ gặp trong hiệu chỉnh | −2,07 [−5,15 đến +0,55] | +0,29 [−0,59 đến +1,04] | +1,28 [−0,27 đến +3,06] | −0,78 [−3,57 đến +1,54] |
| I | Sau bơi | Đã gặp trong huấn luyện | +1,09 [−1,15 đến +3,78] | −0,56 [−1,34 đến +0,24] | −1,06 [−2,91 đến +0,42] | −0,11 [−2,25 đến +2,16] |
| I | Sau bơi | Chỉ gặp trong hiệu chỉnh | +1,06 [−1,21 đến +2,97] | +0,20 [−0,69 đến +0,92] | −0,55 [−1,68 đến +0,70] | +1,70 [−0,97 đến +3,99] |
| I | Sau đạp xe | Đã gặp trong huấn luyện | −0,17 [−1,43 đến +1,11] | −0,77 [−1,23 đến −0,32] | −0,81 [−1,84 đến +0,11] | −0,38 [−1,14 đến +0,36] |
| I | Sau đạp xe | Chỉ gặp trong hiệu chỉnh | −0,22 [−2,12 đến +1,42] | +0,88 [−0,19 đến +1,82] | +0,86 [+0,04 đến +2,01] | +2,94 [−0,89 đến +6,80] |
| II | Trước đua | Đã gặp trong huấn luyện | −1,20 [−3,26 đến +0,78] | +0,54 [−0,06 đến +1,16] | +0,95 [−0,36 đến +2,31] | −0,56 [−1,95 đến +0,87] |
| II | Trước đua | Mới hoàn toàn | −0,96 [−2,83 đến +0,98] | +1,33 [+0,71 đến +1,91] | +1,10 [+0,06 đến +2,12] | +0,58 [−0,95 đến +2,17] |
| II | Sau bơi | Đã gặp trong huấn luyện | +0,10 [−1,73 đến +1,92] | −0,31 [−1,04 đến +0,35] | −0,32 [−1,79 đến +1,10] | −0,37 [−1,80 đến +1,03] |
| II | Sau bơi | Mới hoàn toàn | −1,53 [−3,34 đến +0,19] | +1,27 [+0,58 đến +1,98] | +1,49 [+0,29 đến +2,78] | −0,00 [−1,40 đến +1,38] |
| II | Sau đạp xe | Đã gặp trong huấn luyện | +0,20 [−0,68 đến +1,10] | −0,47 [−0,77 đến −0,15] | −0,58 [−1,25 đến +0,11] | −0,17 [−0,73 đến +0,38] |
| II | Sau đạp xe | Mới hoàn toàn | −3,08 [−3,98 đến −2,15] | −0,29 [−0,65 đến +0,09] | +1,56 [+0,84 đến +2,32] | −1,69 [−2,54 đến −0,87] |

## Đối chiếu với Chat 1

Đã đối chiếu đúng cùng 85 kỳ giải địa điểm mới kỳ II và 92.966 ID test mỗi mốc, phiên bản và seed. Nhãn trong tệp được ánh xạ như sau. `F2` → F2, `F2+ERA5` → F2+ERA5, `F2+location_id` → F3, `F2+location_id+ERA5` → F3+ERA5. Phạm vi là toàn bộ 85 kỳ ghép, dùng chung quy tắc chấm ở trên.

Phép so này dùng dự báo từ lượt fit chung của Chat 1 với 640 kỳ giải và 689.346 lượt. Đây là phân tích hồi cứu dùng ERA5 của cả ngày thi. Các chỉ số được tính chung trên 85 kỳ. MAE trong hai bảng dưới đo sai số của dự báo đã gộp seed theo yêu cầu của phân tích này. Bảng MAE của Chat 1 dùng công thức RQ2 gốc.

### ERA5 thay đổi hướng sai lệch ở đâu?

- **Khi chưa có mã địa điểm**, ERA5 dịch dự báo về phía sớm ở cả ba mốc. Chênh lệch sai lệch có dấu lần lượt là **−2,96 [−4,12 đến −1,80]**, **−2,55 [−4,19 đến −1,03]** và **−2,51 [−3,69 đến −1,34] phút** theo thứ tự trước đua, sau bơi và sau đạp xe.
- **Khi đã có mã địa điểm**, tác động rõ nhất ở mốc sau bơi. ERA5 dịch dự báo về phía sớm **−3,47 [−4,00 đến −2,91] phút**. Tỷ lệ sớm trên 30 phút tăng từ **24,48% lên 26,52%**, tỷ lệ muộn trên 30 phút giảm từ **26,95% xuống 23,86%**. KTC của chênh lệch sai lệch có dấu trước đua và sau đạp xe đều chứa 0.
- **Thêm mã địa điểm khi chưa có ERA5** làm dự báo sớm hơn sau đạp xe **−2,60 [−3,45 đến −1,72] phút**, cùng chiều với kết quả địa điểm ở trên. Khi đã có ERA5, chênh lệch ở mốc này là **−0,47 [−1,07 đến +0,12] phút** và KTC chứa 0. KTC của tác động lên sai lệch có dấu trước đua và sau bơi cũng chứa 0, ở cả hai phép so thêm địa điểm.

### Sai lệch của bốn phiên bản

| Mốc | Phiên bản | Số kỳ giải | Số lượt test | Lệch (phút) | MAE (phút) | Sớm >30 (%) | Muộn >30 (%) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Trước đua | F2 | 85 | 92.966 | −2,58 [−7,59 đến +2,84] | 41,27 [39,23 đến 43,72] | 27,99 [25,09 đến 31,08] | 28,30 [24,98 đến 31,95] |
| Trước đua | F3 | 85 | 92.966 | −4,37 [−10,00 đến +1,39] | 42,49 [40,69 đến 44,55] | 29,57 [26,08 đến 33,25] | 28,12 [24,46 đến 31,97] |
| Trước đua | F2+ERA5 | 85 | 92.966 | −5,54 [−10,64 đến −0,12] | 41,51 [39,51 đến 43,81] | 29,77 [26,64 đến 33,07] | 26,21 [22,90 đến 29,90] |
| Trước đua | F3+ERA5 | 85 | 92.966 | −4,14 [−9,87 đến +1,72] | 42,72 [40,99 đến 44,66] | 29,56 [25,98 đến 33,32] | 28,43 [24,67 đến 32,36] |
| Sau bơi | F2 | 85 | 92.966 | −2,10 [−8,03 đến +4,84] | 35,33 [32,37 đến 39,14] | 24,58 [20,69 đến 28,44] | 24,06 [20,06 đến 28,88] |
| Sau bơi | F3 | 85 | 92.966 | −0,71 [−7,76 đến +6,95] | 36,99 [33,92 đến 40,79] | 24,48 [19,99 đến 29,09] | 26,95 [22,01 đến 32,53] |
| Sau bơi | F2+ERA5 | 85 | 92.966 | −4,65 [−11,38 đến +2,63] | 36,05 [32,90 đến 39,74] | 26,37 [21,84 đến 30,99] | 22,59 [18,06 đến 27,76] |
| Sau bơi | F3+ERA5 | 85 | 92.966 | −4,18 [−11,27 đến +3,43] | 36,80 [33,68 đến 40,46] | 26,52 [21,90 đến 31,27] | 23,86 [19,00 đến 29,35] |
| Sau đạp xe | F2 | 85 | 92.966 | +0,43 [−1,46 đến +2,39] | 15,90 [14,99 đến 16,94] | 7,74 [6,58 đến 8,95] | 5,78 [4,04 đến 7,76] |
| Sau đạp xe | F3 | 85 | 92.966 | −2,17 [−4,07 đến −0,20] | 15,58 [14,65 đến 16,66] | 8,94 [7,41 đến 10,54] | 4,32 [2,84 đến 6,12] |
| Sau đạp xe | F2+ERA5 | 85 | 92.966 | −2,08 [−3,87 đến −0,18] | 15,70 [14,80 đến 16,73] | 8,98 [7,70 đến 10,26] | 4,42 [2,84 đến 6,23] |
| Sau đạp xe | F3+ERA5 | 85 | 92.966 | −2,55 [−4,27 đến −0,71] | 15,50 [14,64 đến 16,52] | 8,85 [7,66 đến 10,05] | 4,18 [2,69 đến 5,94] |

### Tác động của địa điểm và ERA5 trên cùng mẫu

Các ô là chênh lệch ghép cặp và KTC 95%. Chênh lệch tỷ lệ tính bằng điểm phần trăm.

| Mốc | Phép so | Lệch (phút) | MAE (phút) | Sớm >30 (%) | Muộn >30 (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Trước đua | F3 trừ F2 | −1,79 [−3,56 đến +0,04] | +1,22 [+0,60 đến +1,79] | +1,58 [+0,59 đến +2,57] | −0,19 [−1,60 đến +1,28] |
| Trước đua | F3+ERA5 trừ F2+ERA5 | +1,40 [−0,51 đến +3,40] | +1,21 [+0,58 đến +1,84] | −0,21 [−1,25 đến +0,80] | +2,22 [+0,57 đến +3,99] |
| Trước đua | F2+ERA5 trừ F2 | −2,96 [−4,12 đến −1,80] | +0,24 [−0,14 đến +0,63] | +1,78 [+1,04 đến +2,53] | −2,09 [−2,89 đến −1,26] |
| Trước đua | F3+ERA5 trừ F3 | +0,23 [−0,42 đến +0,87] | +0,23 [+0,03 đến +0,41] | −0,01 [−0,39 đến +0,39] | +0,31 [−0,18 đến +0,77] |
| Trước đua | F3+ERA5 trừ F2 | −1,57 [−3,67 đến +0,55] | +1,45 [+0,71 đến +2,12] | +1,57 [+0,44 đến +2,73] | +0,12 [−1,58 đến +1,89] |
| Sau bơi | F3 trừ F2 | +1,39 [−0,50 đến +3,18] | +1,65 [+0,93 đến +2,37] | −0,11 [−1,34 đến +1,18] | +2,89 [+1,17 đến +4,63] |
| Sau bơi | F3+ERA5 trừ F2+ERA5 | +0,47 [−0,77 đến +1,70] | +0,75 [+0,23 đến +1,27] | +0,15 [−0,66 đến +0,97] | +1,27 [−0,03 đến +2,66] |
| Sau bơi | F2+ERA5 trừ F2 | −2,55 [−4,19 đến −1,03] | +0,72 [−0,04 đến +1,52] | +1,79 [+0,71 đến +2,94] | −1,47 [−2,67 đến −0,20] |
| Sau bơi | F3+ERA5 trừ F3 | −3,47 [−4,00 đến −2,91] | −0,19 [−0,66 đến +0,27] | +2,04 [+1,62 đến +2,48] | −3,09 [−3,67 đến −2,52] |
| Sau bơi | F3+ERA5 trừ F2 | −2,08 [−4,10 đến −0,14] | +1,47 [+0,59 đến +2,34] | +1,94 [+0,61 đến +3,31] | −0,20 [−1,88 đến +1,55] |
| Sau đạp xe | F3 trừ F2 | −2,60 [−3,45 đến −1,72] | −0,31 [−0,64 đến +0,03] | +1,20 [+0,55 đến +1,87] | −1,46 [−2,27 đến −0,67] |
| Sau đạp xe | F3+ERA5 trừ F2+ERA5 | −0,47 [−1,07 đến +0,12] | −0,20 [−0,38 đến −0,03] | −0,13 [−0,53 đến +0,28] | −0,25 [−0,79 đến +0,21] |
| Sau đạp xe | F2+ERA5 trừ F2 | −2,51 [−3,69 đến −1,34] | −0,19 [−0,58 đến +0,21] | +1,24 [+0,45 đến +2,04] | −1,36 [−2,31 đến −0,41] |
| Sau đạp xe | F3+ERA5 trừ F3 | −0,38 [−1,34 đến +0,59] | −0,08 [−0,41 đến +0,25] | −0,09 [−0,84 đến +0,63] | −0,15 [−0,75 đến +0,46] |
| Sau đạp xe | F3+ERA5 trừ F2 | −2,98 [−3,93 đến −2,05] | −0,40 [−0,73 đến −0,05] | +1,12 [+0,51 đến +1,72] | −1,61 [−2,42 đến −0,86] |


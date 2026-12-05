# RQ2 bổ sung — ERA5 và sai lệch dự báo theo nhiệt độ ngày thi

## ERA5 dịch dự báo sớm hay muộn?

Các giá trị dưới đây là thay đổi sai lệch trung bình theo phút khi thêm ERA5, kèm KTC 95%. Số âm nghĩa là dự báo dịch về phía sớm.

- **Chưa có mã địa điểm, nhóm mát hơn**. Trước đua −5,31 [−6,34 đến −4,29] (sớm hơn), sau bơi −3,22 [−5,13 đến −1,39] (sớm hơn), sau đạp xe −5,41 [−6,70 đến −4,19] (sớm hơn).
- **Chưa có mã địa điểm, nhóm ấm hơn**. Trước đua −0,40 [−2,12 đến +1,46] (ktc chứa 0), sau bơi −1,81 [−4,57 đến +0,74] (KTC chứa 0), sau đạp xe +0,66 [−0,53 đến +1,92] (KTC chứa 0).
- **Đã có mã địa điểm, nhóm mát hơn**. Trước đua −0,60 [−1,41 đến +0,15] (ktc chứa 0), sau bơi −3,46 [−4,29 đến −2,61] (sớm hơn), sau đạp xe −3,44 [−4,10 đến −2,77] (sớm hơn).
- **Đã có mã địa điểm, nhóm ấm hơn**. Trước đua +1,12 [+0,23 đến +2,06] (muộn hơn), sau bơi −3,48 [−4,08 đến −2,86] (sớm hơn), sau đạp xe +2,95 [+1,97 đến +3,96] (muộn hơn).

Sau đạp xe với mã địa điểm, sai lệch trung bình khi thêm ERA5 chuyển từ **+0,37** sang **−3,06 phút** ở nhóm mát hơn. Ở nhóm ấm hơn, sai lệch chuyển từ **−4,94** sang **−1,99 phút**, tức dự báo bớt sớm.

KTC của chênh lệch giữa hai nhóm nằm ngoài 0 ở trước đua (chưa có mã địa điểm), trước đua (đã có mã địa điểm), sau đạp xe (chưa có mã địa điểm), sau đạp xe (đã có mã địa điểm).

## Cách chia 85 kỳ test

Chọn một biến thời tiết là nhiệt độ trung bình cả ngày thi theo giờ địa phương (`temperature_c`). Ngưỡng là trung vị của 85 kỳ test, mỗi kỳ có trọng số bằng nhau khi chọn ngưỡng. Kỳ đúng bằng ngưỡng thuộc nhóm mát hơn. Hai nhóm phản ánh nhiệt độ tương đối trong mẫu.

| Nhóm | Ngưỡng nhiệt độ | Số kỳ giải | Số lượt test |
| --- | --- | ---: | ---: |
| Mát hơn | ≤ 19,175 °C | 43 | 48.525 |
| Ấm hơn | > 19,175 °C | 42 | 44.441 |

Đã ghép đúng 85 kỳ địa điểm mới kỳ II và 92.966 lượt với bảng thời tiết trên `raceid, eventyear`. Mỗi nhóm có ít nhất 20 kỳ và 200 lượt theo quy tắc RQ2. Nguồn là [thời tiết theo kỳ](../RQ2_Dia_diem_ERA5_cung_mau/weather_by_edition.csv) và [dự báo Chat 1](../RQ2_Dia_diem_ERA5_cung_mau/predictions.parquet). Đây là phân tích thăm dò hồi cứu với ERA5 của cả ngày thi. Nhóm dựa trên nhiệt độ, còn phiên bản ERA5 dùng đồng thời các biến thời tiết đã bàn giao.

## Phép so ghép cặp trong từng nhóm

Sai số tính bằng (dự báo − thực tế) / 60, lấy trung bình ba seed trên mỗi lượt trước khi tính các chỉ số. Chênh lệch tính bằng phiên bản có ERA5 trừ phiên bản tương ứng. MAE và sai lệch tính bằng phút, thay đổi tỷ lệ tính bằng điểm phần trăm. KTC lấy từ 10.000 mẫu bootstrap theo cụm kỳ giải, phân tầng theo năm, dùng chung các lần lấy mẫu cho các phiên bản trong mỗi nhóm. Các số trung bình theo trọng số số lượt.

| Mốc | Nhóm nhiệt độ | Phép so thêm ERA5 | Số kỳ giải | Số lượt test | Lệch (phút) | MAE (phút) | Sớm >30 (%) | Muộn >30 (%) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Trước đua | Mát hơn | Chưa có mã địa điểm | 43 | 48.525 | −5,31 [−6,34 đến −4,29] | +0,30 [−0,14 đến +0,78] | +3,07 [+2,36 đến +3,84] | −3,94 [−4,61 đến −3,24] |
| Trước đua | Mát hơn | Đã có mã địa điểm | 43 | 48.525 | −0,60 [−1,41 đến +0,15] | +0,38 [+0,21 đến +0,55] | +0,54 [+0,11 đến +1,01] | −0,18 [−0,87 đến +0,44] |
| Trước đua | Ấm hơn | Chưa có mã địa điểm | 42 | 44.441 | −0,40 [−2,12 đến +1,46] | +0,18 [−0,49 đến +0,81] | +0,38 [−0,79 đến +1,54] | −0,08 [−1,16 đến +1,08] |
| Trước đua | Ấm hơn | Đã có mã địa điểm | 42 | 44.441 | +1,12 [+0,23 đến +2,06] | +0,06 [−0,29 đến +0,37] | −0,60 [−1,22 đến −0,03] | +0,85 [+0,29 đến +1,45] |
| Sau bơi | Mát hơn | Chưa có mã địa điểm | 43 | 48.525 | −3,22 [−5,13 đến −1,39] | +0,61 [−0,25 đến +1,57] | +2,27 [+1,06 đến +3,62] | −2,59 [−4,26 đến −0,71] |
| Sau bơi | Mát hơn | Đã có mã địa điểm | 43 | 48.525 | −3,46 [−4,29 đến −2,61] | −0,32 [−0,75 đến +0,13] | +2,07 [+1,47 đến +2,69] | −3,52 [−4,45 đến −2,58] |
| Sau bơi | Ấm hơn | Chưa có mã địa điểm | 42 | 44.441 | −1,81 [−4,57 đến +0,74] | +0,83 [−0,44 đến +2,14] | +1,26 [−0,51 đến +3,24] | −0,25 [−1,92 đến +1,41] |
| Sau bơi | Ấm hơn | Đã có mã địa điểm | 42 | 44.441 | −3,48 [−4,08 đến −2,86] | −0,04 [−0,88 đến +0,71] | +2,01 [+1,46 đến +2,57] | −2,63 [−3,18 đến −2,14] |
| Sau đạp xe | Mát hơn | Chưa có mã địa điểm | 43 | 48.525 | −5,41 [−6,70 đến −4,19] | −0,30 [−0,94 đến +0,41] | +2,93 [+2,03 đến +3,92] | −2,94 [−4,18 đến −1,78] |
| Sau đạp xe | Mát hơn | Đã có mã địa điểm | 43 | 48.525 | −3,44 [−4,10 đến −2,77] | +0,06 [−0,41 đến +0,52] | +1,87 [+1,40 đến +2,36] | −1,61 [−2,30 đến −1,04] |
| Sau đạp xe | Ấm hơn | Chưa có mã địa điểm | 42 | 44.441 | +0,66 [−0,53 đến +1,92] | −0,08 [−0,45 đến +0,33] | −0,59 [−1,51 đến +0,24] | +0,37 [−0,65 đến +1,56] |
| Sau đạp xe | Ấm hơn | Đã có mã địa điểm | 42 | 44.441 | +2,95 [+1,97 đến +3,96] | −0,23 [−0,71 đến +0,25] | −2,22 [−3,18 đến −1,31] | +1,45 [+0,73 đến +2,30] |

## Mức thay đổi do ERA5 giữa hai nhóm

Bảng dưới lấy thay đổi ở nhóm ấm hơn trừ thay đổi ở nhóm mát hơn. KTC dùng hai chuỗi bootstrap độc lập cho hai nhóm kỳ giải rời nhau. KTC theo từng phép so.

| Mốc | Phép so thêm ERA5 | Lệch (phút) |
| --- | --- | ---: |
| Trước đua | Chưa có mã địa điểm | +4,91 [+2,90 đến +7,06] |
| Trước đua | Đã có mã địa điểm | +1,72 [+0,56 đến +2,94] |
| Sau bơi | Chưa có mã địa điểm | +1,41 [−1,85 đến +4,55] |
| Sau bơi | Đã có mã địa điểm | −0,03 [−1,05 đến +1,04] |
| Sau đạp xe | Chưa có mã địa điểm | +6,07 [+4,31 đến +7,89] |
| Sau đạp xe | Đã có mã địa điểm | +6,39 [+5,19 đến +7,58] |

[Bảng chỉ số của bốn phiên bản](./bang_sai_lech_theo_thoi_tiet.csv) · [Bảng chênh lệch do ERA5](./bang_chenh_lech_ERA5_theo_thoi_tiet.csv)

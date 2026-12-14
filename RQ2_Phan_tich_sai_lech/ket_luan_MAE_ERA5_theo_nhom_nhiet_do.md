# RQ2 kỳ II — MAE khi thêm ERA5 vào mô hình đã có mã địa điểm

- **Mát hơn**. Trước đua sai số tăng (ΔMAE +0,372 phút), sau bơi chưa xác định rõ chiều thay đổi (ΔMAE −0,345 phút), sau đạp xe chưa xác định rõ chiều thay đổi (ΔMAE +0,055 phút).
- **Ấm hơn**. Trước đua chưa xác định rõ chiều thay đổi (ΔMAE +0,053 phút), sau bơi chưa xác định rõ chiều thay đổi (ΔMAE −0,065 phút), sau đạp xe chưa xác định rõ chiều thay đổi (ΔMAE −0,237 phút).

## Sáu phép so trên cùng mẫu test

| Nhóm nhiệt độ | Mốc | Số kỳ giải | Số lượt | MAE có địa điểm | MAE có địa điểm và ERA5 | ΔMAE | KTC 95% của ΔMAE | Diễn giải |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Mát hơn | Trước đua | 43 | 48.525 | 40,856 | 41,228 | +0,372 | [+0,202 đến +0,544] | Sai số tăng |
| Mát hơn | Sau bơi | 43 | 48.525 | 34,504 | 34,159 | −0,345 | [−0,778 đến +0,105] | Chưa xác định rõ chiều thay đổi |
| Mát hơn | Sau đạp xe | 43 | 48.525 | 14,303 | 14,357 | +0,055 | [−0,408 đến +0,518] | Chưa xác định rõ chiều thay đổi |
| Ấm hơn | Trước đua | 42 | 44.441 | 44,307 | 44,360 | +0,053 | [−0,288 đến +0,373] | Chưa xác định rõ chiều thay đổi |
| Ấm hơn | Sau bơi | 42 | 44.441 | 39,823 | 39,758 | −0,065 | [−0,906 đến +0,723] | Chưa xác định rõ chiều thay đổi |
| Ấm hơn | Sau đạp xe | 42 | 44.441 | 17,043 | 16,806 | −0,237 | [−0,703 đến +0,229] | Chưa xác định rõ chiều thay đổi |

MAE, ΔMAE và KTC đều tính bằng phút. ΔMAE bằng MAE của F2 + `location_id` + ERA5 trừ MAE của F2 + `location_id`. ΔMAE âm nghĩa là sai số giảm. Các kết luận dùng KTC 95% theo từng phép so.

## Chênh lệch tác động của ERA5 giữa hai nhóm nhiệt độ

Cả ba KTC 95% đều chứa 0, nên chưa xác định rõ tác động của ERA5 lên MAE khác nhau giữa hai nhóm ở mốc nào.

| Mốc | ΔMAE nhóm ấm hơn trừ ΔMAE nhóm mát hơn (phút) | KTC 95% (phút) | Diễn giải |
| --- | ---: | ---: | --- |
| Trước đua | −0,319 | [−0,717 đến +0,038] | Chưa xác định rõ khác biệt giữa hai nhóm |
| Sau bơi | +0,280 | [−0,677 đến +1,162] | Chưa xác định rõ khác biệt giữa hai nhóm |
| Sau đạp xe | −0,292 | [−0,943 đến +0,390] | Chưa xác định rõ khác biệt giữa hai nhóm |

**Vì sao sau đạp xe hai nhóm dịch theo hai hướng, còn ΔMAE chưa khác rõ?** Khi thêm ERA5 vào mô hình đã có mã địa điểm, nhóm mát hơn chuyển từ dự báo muộn trung bình **0,37 phút** sang sớm **3,06 phút**, tức dịch sớm **3,44 phút**. Nhóm ấm hơn chuyển từ dự báo sớm **4,94 phút** sang sớm **1,99 phút**, tức dịch muộn **2,95 phút**. [Kết quả sai lệch có dấu theo thời tiết](./bao_cao_RQ2_theo_thoi_tiet.md)

Sai lệch có dấu giữ lại hướng sớm hoặc muộn. MAE lấy trị tuyệt đối theo từng lượt và seed, nên đo khoảng cách đến thời gian thực tế. Một dịch chuyển về phía sớm có thể kéo lượt đang được dự báo muộn về gần thực tế và đẩy lượt vốn được dự báo sớm ra xa hơn. Hiệu ΔMAE giữa hai nhóm là **−0,292 phút** (KTC 95% **[−0,943 đến +0,390]**), nên chưa xác định rõ nhóm nào được lợi hơn về độ chính xác.

### Kiểm tra bù trừ sai số trên từng lượt sau đạp xe

Trong cả hai nhóm, sai số tuyệt đối giảm ở một số lượt và tăng ở các lượt khác. Bảng dưới cho thấy các phần giảm và tăng bù nhau như thế nào khi tính ΔMAE.

| Nhóm | Lượt giảm sai số | Giảm trung bình (phút) | Lượt tăng sai số | Tăng trung bình (phút) | Lượt giữ nguyên | Phần giảm trên toàn nhóm (phút) | Phần tăng trên toàn nhóm (phút) | ΔMAE (phút) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mát hơn | 23.381 (48,183%) | 3,363 | 25.144 (51,817%) | 3,233 | 0 (0,000%) | −1,620 | +1,675 | +0,055 |
| Ấm hơn | 22.825 (51,360%) | 3,452 | 21.616 (48,640%) | 3,158 | 0 (0,000%) | −1,773 | +1,536 | −0,237 |

Với mỗi lượt, lấy trung bình sai số tuyệt đối qua ba seed cho từng phiên bản rồi lấy bản có ERA5 trừ bản có địa điểm. Chênh lệch có độ lớn không quá 10⁻⁹ phút được tính là giữ nguyên để xử lý sai số số học. Mức giảm và tăng trung bình tính riêng trên các lượt tương ứng. Hai cột phần giảm và phần tăng lấy tổng thay đổi có dấu của từng phía chia cho toàn bộ lượt trong nhóm. Cộng hai phần trước khi làm tròn cho đúng ΔMAE đã báo.

Ở mỗi lần bootstrap, lấy mẫu lại các cụm kỳ giải độc lập trong từng nhóm nhiệt độ và phân tầng theo năm. Giữ nguyên phép ghép hai phiên bản theo lượt trong mỗi cụm. Tính hiệu giữa hai ΔMAE ở từng lần trong 10.000 lần lặp, rồi lấy bách phân vị 2,5% và 97,5% của các hiệu. Dùng seed bootstrap 42 cho nhóm mát hơn và 43 cho nhóm ấm hơn trong phép so giữa nhóm.

## Mẫu và cách tính

Đây là **phân tích thăm dò và hồi cứu** với thời tiết thực tế cả ngày thi. Ngưỡng **19,175 °C** là trung vị nhiệt độ trung bình cả ngày của 85 kỳ test địa điểm mới kỳ II. Nhóm mát hơn gồm các kỳ **≤ 19,175 °C**, nhóm ấm hơn gồm các kỳ **> 19,175 °C**. Phân nhóm theo đúng quy tắc của [báo cáo sai lệch theo thời tiết](./bao_cao_RQ2_theo_thoi_tiet.md).

Đã ghép bảng thời tiết theo `raceid, eventyear`, đối chiếu đúng 85 kỳ và 92.966 lượt. Cả 18 tổ hợp mốc × phiên bản × seed đều khớp ID lượt, mã kỳ giải, năm, mã địa điểm và FinishTime thực tế với mẫu nguồn. Do các tổ hợp cùng khớp tập ID đã phân nhóm, mỗi phép so dùng đúng cùng lượt trong nhóm. MAE tái tính trên toàn bộ 85 kỳ cũng khớp bảng MAE bàn giao.

Với từng lượt, lấy sai số tuyệt đối tính bằng phút cho từng seed 42, 2026 và 31415, rồi lấy trung bình qua ba seed. MAE là trung bình các giá trị này theo lượt trong nhóm. Lấy chênh lệch giữa hai phiên bản trên từng lượt, rồi dùng 10.000 mẫu bootstrap theo cụm kỳ giải, phân tầng theo năm, seed bootstrap 42, riêng cho mỗi nhóm. Hai phiên bản dùng cùng các lượt trong từng mẫu bootstrap. Chỉ số và diễn giải ở đây đo độ lớn sai số. Hướng dự báo sớm hoặc muộn được trình bày trong báo cáo sai lệch theo thời tiết.

[Bảng sáu phép so](./bang_MAE_ERA5_theo_nhom_nhiet_do.csv) · [Dự báo đã lưu](../RQ2_Dia_diem_ERA5_cung_mau/predictions.parquet) · [Thời tiết theo kỳ](../RQ2_Dia_diem_ERA5_cung_mau/weather_by_edition.csv)

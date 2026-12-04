# Tóm Tắt Khoa Học RQ2 — Đánh Giá `EventName`, Địa Điểm Vật Lý Xác Minh (`location_id`) và Thời Tiết ERA5 Trong Dự Báo Thời Gian Hoàn Thành IRONMAN 70.3

- **Đề tài:** IRONMAN 70.3 Finish-Time Prediction V2 (`IRONMAN_70_3_GiaHoi/`)
- **Phụ trách RQ2:** Thảo
- **Báo cáo đầy đủ (tiếng Anh học thuật):** `reports/RQ2/RQ2_REPORT.md`
- **Kiểm toán Location & Weather (PR #12):** `reports/RQ2/RQ2_LOCATION_WEATHER_AUDIT.md`
- **Kiểm toán gốc & Kiểm thử tái lập:** `reports/RQ2/RQ2_AUDIT.md`, `reports/RQ2/RQ2_VALIDATION.md`

---

## 1. Câu Hỏi Nghiên Cứu & Ba Tầng Thực Nghiệm Tách Biệt

- **Tầng A — Mốc nền gốc `EventName` (PR #8, giữ nguyên vẹn):** *"Việc bổ sung tên cuộc thi nguyên văn (`EventName`) có cải thiện dự báo cho các tên cuộc thi chưa gặp trong tập huấn luyện hay không?"*
- **Tầng B — Cập nhật Địa điểm vật lý đã xác minh (`location_id`, PR #12 Nhánh 01):** Thay `EventName` nguyên văn bằng mã địa điểm vật lý chuẩn hóa (`location_id`, `233` mã xác minh trên `1.038` giải; loại `2` giải chưa xác minh: `raceid 91` Port Macquarie 2011 ở fit và `raceid 980` Lahti 2023 ở test Kỳ II).
- **Tầng C — Thực nghiệm cắt bỏ 4 nhánh ghép cặp đồng nhất trên Evaluation II `Unseen` (Mới):** Huấn luyện lại đồng bộ cả 4 cấu hình CatBoost 1.2.10 (**`F2`**, **`F2 + Location`**, **`F2 + ERA5`**, **`F2 + Location + ERA5`**) trên **đúng cùng tập fit (`640` giải / `689.346` dòng)** và **đúng cùng tập test (`85` giải địa điểm mới / `92.966` dòng)** có phủ 100% địa điểm xác minh và 100% thời tiết ERA5 một ngày (`36` mô hình = `4` cấu hình × `3` checkpoint × `3` seed `42, 2026, 31415`).

> **CẢNH BÁO RÒ RỈ THỜI GIAN (THỜI TIẾT ERA5):** Cả `6` biến thời tiết ERA5 (`temperature_c`, `humidity_pct`, `wind_kmh`, `wind_sin`, `wind_cos`, `rain_mm`) là tổng hợp **24 giờ quan trắc/tái phân tích cả ngày địa phương (`00:00–23:00`)** của ngày đua (nguồn Open-Meteo ERA5, lưới `~0,25°`, trong đó `610/640` giải fit và `74/85` giải test dùng tọa độ `city_proxy`). Vì cửa sổ này bao gồm cả giờ đang đua và sau khi kết thúc ở **cả 3 mốc `C0`, `C1`, `C2`**, hai cấu hình `F2 + ERA5` và `F2 + Location + ERA5` **chỉ là mốc đối chứng hậu nghiệm (retrospective)**, **KHÔNG** khả dụng khi dự báo thực tế trước/trong giải.

### Quy ước thống kê & phạm vi suy luận (áp dụng đồng nhất cho cả 3 tầng)
- **Công thức:** $\Delta\text{MAE} = \text{MAE}_{\text{Trái}} - \text{MAE}_{\text{Phải}}$ (phút). $\Delta\text{MAE} < 0$: mô hình Trái giảm sai số; $\Delta\text{MAE} > 0$: mô hình Trái tăng sai số.
- **Không khẳng định nhân quả:** Mọi phép so sánh cặp đo **đóng góp dự báo gia tăng** (*incremental predictive contribution*) dưới cấu hình CatBoost V19 đã khóa (`depth=4`, `457`/`235`/`764` cây cho `C0`/`C1`/`C2`, loss `RMSE`, 3 seed), **không** chứng minh quan hệ nhân quả.
- **CI 95% danh nghĩa (chưa hiệu chỉnh đa so sánh):** Bootstrap cụm `10.000` lần theo `raceid` phân tầng theo `eventyear` (seed `42`, ước lượng tỉ số có trọng số theo dòng). Không áp dụng hiệu chỉnh đa so sánh (FWER/FDR); CI loại 0 chỉ là bằng chứng cho riêng từng cặp so dưới quy trình bootstrap đã khóa, không phải chứng minh toàn cục.
- **Không so trực tiếp MAE thô giữa các quần thể khác nhau:** Tập `Unseen` của Kỳ II ở Tầng A (`258` giải / `329.366` dòng do lệch chữ hoa/thường Kaggle vs Endurance) khác quần thể với tập `Unseen` vật lý ở Tầng B/C (`85` giải / `92.966` dòng). Mọi $\Delta\text{MAE}$ đều chỉ so cặp trên đúng cùng bản ghi trong nội bộ tầng đó.

---

## 2. Kết Quả Tầng A — Mốc Nền Gốc `EventName` (PR #8, Giữ Nguyên)

| Kỳ test | Mốc | Nhóm `EventName` | Số lượt / giải | MAE Có `EventName` | MAE Không (`F2`) | $\Delta\text{MAE}$ (phút) | CI 95% danh nghĩa (phút) | Diễn giải |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Eval I** | **C0** | Seen in Training | 77.565 / 72 | 35,832 | 36,289 | −0,457 | [−1,168; +0,253] | CI chứa 0 |
| **Eval I** | **C0** | Calibration-only | 27.828 / 34 | 36,780 | 36,630 | +0,150 | [−0,919; +1,312] | CI chứa 0 |
| **Eval I** | **C0** | **Unseen** | 20.519 / 21 | 36,908 | 34,807 | **+2,101** | **[+0,818; +3,565]** | **MAE cao hơn (CI loại 0)** |
| **Eval I** | **C1** | Seen in Training | 77.565 / 72 | 28,327 | 28,822 | −0,495 | [−1,365; +0,406] | CI chứa 0 |
| **Eval I** | **C1** | Calibration-only | 27.828 / 34 | 28,837 | 28,871 | −0,034 | [−0,797; +0,821] | CI chứa 0 |
| **Eval I** | **C1** | **Unseen** | 20.519 / 21 | 28,167 | 27,238 | **+0,929** | **[+0,014; +1,974]** | **MAE cao hơn (CI loại 0)** |
| **Eval I** | **C2** | **Seen in Training** | 77.565 / 72 | 14,444 | 15,463 | **−1,019** | **[−1,709; −0,379]** | **MAE thấp hơn (CI loại 0)** |
| **Eval I** | **C2** | Calibration-only | 27.828 / 34 | 14,830 | 14,462 | +0,368 | [−0,482; +1,367] | CI chứa 0 |
| **Eval I** | **C2** | Unseen | 20.519 / 21 | 13,248 | 13,532 | −0,284 | [−0,889; +0,368] | CI chứa 0 |
| **Eval II** | **C0** | **Unseen (100%)** | 329.366 / 258 | 42,132 | 41,303 | **+0,829** | **[+0,561; +1,088]** | **MAE cao hơn (CI loại 0)** |
| **Eval II** | **C1** | **Unseen (100%)** | 329.366 / 258 | 33,825 | 32,952 | **+0,873** | **[+0,570; +1,179]** | **MAE cao hơn (CI loại 0)** |
| **Eval II** | **C2** | Unseen (100%) | 329.366 / 258 | 15,720 | 15,584 | +0,136 | [−0,077; +0,355] | CI chứa 0 (gần 0) |

---

## 3. Kết Quả Tầng B — Địa Điểm Vật Lý Đã Xác Minh (`location_id`, PR #12 Nhánh 01)

Khi chuẩn hóa sang mã địa điểm vật lý `location_id` (khả dụng tiền nghiệm), Kỳ II tách rõ thành **`154` giải `Seen in Training` (`206.199` dòng)**, **`18` giải `Calibration-only` (`24.154` dòng, `<20` giải → `count_only`)**, **`85` giải `Unseen` vật lý thực sự (`92.966` dòng)** và `1` giải chưa xác minh (`raceid 980` Lahti 2023, `6.047` dòng, loại trước khi chấm). Kỳ I có `79` giải `Seen`, `31` giải `Cal-only`, và `17` giải `Unseen` (`<20` giải → `count_only`).

| Kỳ | Mốc | Nhóm `location_id` | Số lượt / giải / địa điểm | MAE `F2` | MAE `F2+Loc` | $\Delta\text{MAE}$ (phút) | CI 95% danh nghĩa (phút) | Trạng thái / Diễn giải |
|---|---|---|---:|---:|---:|---:|---:|---|
| **I** | **C0** | Seen in Training | 79.744 / 79 / 66 | 36,534 | 36,157 | −0,376 | [−0,971; +0,211] | CI chứa 0 |
| **I** | **C0** | Calibration-only | 30.071 / 31 / 28 | 35,405 | 35,697 | +0,292 | [−0,583; +1,045] | CI chứa 0 |
| **I** | **C1** | Seen in Training | 79.744 / 79 / 66 | 28,972 | 28,422 | −0,550 | [−1,332; +0,243] | CI chứa 0 |
| **I** | **C1** | Calibration-only | 30.071 / 31 / 28 | 27,913 | 28,196 | +0,282 | [−0,618; +1,009] | CI chứa 0 |
| **I** | **C2** | **Seen in Training** | 79.744 / 79 / 66 | 14,364 | 13,594 | **−0,770** | **[−1,229; −0,316]** | **MAE thấp hơn (CI loại 0)** |
| **I** | **C2** | Calibration-only | 30.071 / 31 / 28 | 16,974 | 17,869 | +0,895 | [−0,178; +1,829] | CI chứa 0 |
| **II** | **C0** | Seen in Training | 206.199 / 154 / 71 | 41,706 | 42,247 | +0,541 | [−0,055; +1,163] | CI chứa 0 |
| **II** | **C0** | **Unseen (địa điểm mới)** | 92.966 / 85 / 46 | 41,233 | 42,591 | **+1,358** | **[+0,733; +1,939]** | **MAE cao hơn (CI loại 0)** |
| **II** | **C1** | Seen in Training | 206.199 / 154 / 71 | 32,359 | 32,054 | −0,304 | [−1,029; +0,362] | CI chứa 0 |
| **II** | **C1** | **Unseen (địa điểm mới)** | 92.966 / 85 / 46 | 35,294 | 36,679 | **+1,384** | **[+0,699; +2,090]** | **MAE cao hơn (CI loại 0)** |
| **II** | **C2** | **Seen in Training** | 206.199 / 154 / 71 | 15,730 | 15,265 | **−0,464** | **[−0,766; −0,144]** | **MAE thấp hơn (CI loại 0)** |
| **II** | **C2** | Unseen (địa điểm mới) | 92.966 / 85 / 46 | 15,848 | 15,583 | −0,265 | [−0,626; +0,121] | CI chứa 0 |

*(Nhóm `Eval I Unseen` [17 giải / 16.097 dòng] và `Eval II Calibration-only` [18 giải / 24.154 dòng] ở dưới ngưỡng khóa 20 giải nên chỉ báo cáo số lượng `count_only`.)*

---

## 4. Kết Quả Tầng C — Thực Nghiệm 4 Nhánh Ghép Cặp Trên Evaluation II `Unseen` (`640` Fit / `85` Test, `N = 92.966`)

Trên đúng cùng tập fit (`640` giải / `689.346` dòng, loại `raceid 91` chưa xác minh và `raceid 541, 645` giải VĐTG 2 ngày không có ngày đua theo VĐV) và tập test (`85` giải địa điểm mới / `92.966` dòng), cả `F2` và `F2 + ERA5` tái lập chính xác PR #12 Nhánh 02 tới mức `1,42e-14` phút:

### Bảng MAE 4 cấu hình (phút, trung bình 3 seed `42, 2026, 31415`)

| Mốc | `F2` (Tiền nghiệm — nền) | `F2 + Location` (Tiền nghiệm) | `F2 + ERA5`* (**Hậu nghiệm**) | `F2 + Location + ERA5`* (**Hậu nghiệm**) | Tốt nhất (chỉ xét tiền nghiệm) |
|---|---:|---:|---:|---:|---|
| **C0** (Trước đua) | **41,270** | 42,537 | 41,519 | 42,731 | **`F2`** (`41,270`) |
| **C1** (Sau bơi) | **35,338** | 36,862 | 36,070 | 36,936 | **`F2`** (`35,338`) |
| **C2** (Sau đạp) | 15,903 | **15,574** | 15,715 | **15,508*** | `F2 + Location` (`15,574`; CI so với `F2` chứa 0) |

### Bảng toàn bộ 15 phép so cặp $\Delta\text{MAE}$ (phút, CI 95% danh nghĩa chưa hiệu chỉnh đa so sánh)

| Mốc | Phép so (Trái − Phải) | Dùng ERA5 hậu nghiệm? | $\Delta\text{MAE}$ (phút) | CI 95% danh nghĩa (phút) | CI loại 0? | Nhận xét (từng cặp riêng lẻ) |
|---|---|---:|---:|---:|:---:|---|
| **C0** | **`F2+Location − F2`** | Không | **+1,267** | **[+0,638; +1,831]** | **Có** | **MAE cao hơn (CI loại 0)** |
| **C0** | `F2+ERA5 − F2` | **Có** | +0,249 | [−0,134; +0,632] | Không | Chưa đủ bằng chứng |
| **C0** | **`F2+Location+ERA5 − F2`** | **Có** | **+1,460** | **[+0,706; +2,142]** | **Có** | **MAE cao hơn (CI loại 0)** |
| **C0** | `F2+Location+ERA5 − F2+Location` | **Có** | +0,194 | [−0,015; +0,386] | Không | Thêm ERA5 trên Location: CI chứa 0 |
| **C0** | **`F2+Location+ERA5 − F2+ERA5`** | **Có** | **+1,212** | **[+0,569; +1,858]** | **Có** | **Location vẫn làm tệ hơn dù đã có ERA5** |
| **C1** | **`F2+Location − F2`** | Không | **+1,524** | **[+0,850; +2,193]** | **Có** | **MAE cao hơn (CI loại 0)** |
| **C1** | `F2+ERA5 − F2` | **Có** | +0,731 | [−0,024; +1,540] | Không | Chưa đủ bằng chứng |
| **C1** | **`F2+Location+ERA5 − F2`** | **Có** | **+1,597** | **[+0,756; +2,433]** | **Có** | **MAE cao hơn (CI loại 0)** |
| **C1** | `F2+Location+ERA5 − F2+Location` | **Có** | +0,074 | [−0,227; +0,395] | Không | Thêm ERA5 trên Location: gần 0 |
| **C1** | **`F2+Location+ERA5 − F2+ERA5`** | **Có** | **+0,866** | **[+0,272; +1,455]** | **Có** | **Location vẫn làm tệ hơn dù đã có ERA5** |
| **C2** | `F2+Location − F2` | Không | −0,328 | [−0,650; +0,009] | Không | Điểm ước lượng âm; CI danh nghĩa chạm/chứa 0 |
| **C2** | `F2+ERA5 − F2` | **Có** | −0,188 | [−0,578; +0,216] | Không | Chưa đủ bằng chứng |
| **C2** | **`F2+Location+ERA5 − F2`** | **Có** | **−0,395** | **[−0,737; −0,053]** | **Có** | **Giảm MAE nhưng CHỈ ở chế độ hậu nghiệm*** |
| **C2** | `F2+Location+ERA5 − F2+Location` | **Có** | −0,067 | [−0,394; +0,266] | Không | Đóng góp biên của ERA5 rất nhỏ / CI chứa 0 |
| **C2** | **`F2+Location+ERA5 − F2+ERA5`** | **Có** | **−0,207** | **[−0,395; −0,032]** | **Có** | **Thấp hơn `F2+ERA5` (hậu nghiệm)*** |

---

## 5. Bốn Phát Hiện Chính & Cảnh Báo Khoa Học

1. **Chuẩn hóa sang địa điểm vật lý `location_id` KHÔNG xóa được mức suy giảm dự báo ở `C0` và `C1` trên địa điểm mới:** Trên `85` giải địa điểm hoàn toàn mới của Kỳ II (`92.966` dòng), thêm `location_id` vẫn làm tăng MAE rõ rệt ở `C0` (**+1,358** phút trên 642 giải fit; **+1,267** phút trên 640 giải fit) và `C1` (**+1,384** / **+1,524** phút), mọi CI 95% danh nghĩa đều loại 0. Điều này chứng minh mức suy giảm ở Tầng A (`EventName`) **không chỉ** là hệ quả của lỗi khác chữ hoa/thường giữa Kaggle và Endurance.
2. **Thời tiết ERA5 cả ngày (dù mang tính hậu nghiệm) cũng không cải thiện `C0`/`C1` và không bù đắp được bất lợi của `location_id`:** `F2 + ERA5` có điểm ước lượng dương (tệ hơn `F2`) ở `C0` (`+0,249`) và `C1` (`+0,731`) với CI chứa 0; còn `F2 + Location + ERA5` làm tăng MAE **+1,460 phút** (`C0`) và **+1,597 phút** (`C1`) so với `F2`.
3. **Lợi ích tiền nghiệm có CI loại 0 của định danh địa điểm (`location_id`) lặp lại ổn định ở cả hai kỳ NHƯNG chỉ riêng tại mốc `C2` của nhóm `Seen in Training`:** Giảm **−0,770 phút** (`[-1,229; -0,316]`) ở Kỳ I (`79` giải) và **−0,464 phút** (`[-0,766; -0,144]`) ở Kỳ II (`154` giải). Tại `C0` và `C1`, ngay cả nhóm `Seen in Training` cũng không có CI loại 0.
4. **Cần diễn giải cực kỳ thận trọng mức giảm tại `C2` của `F2 + Location + ERA5` (`−0,395` phút, CI `[-0,737; -0,053]`):** Đây **không** phải kết quả triển khai được trong thực tế vì (i) ERA5 cả ngày (`00:00–23:00`) rò rỉ dữ liệu thời tiết sau mốc `C2` (chặng chạy bộ và sau khi kết thúc), (ii) chênh lệch biên khi thêm ERA5 vào `F2 + Location` chỉ là `−0,067` phút (`[-0,394; +0,266]`, CI chứa 0), và (iii) các CI đều là CI danh nghĩa chưa hiệu chỉnh đa so sánh.
5. **Tách biệt phát hiện thực nghiệm và giả thuyết cơ chế:** Các giải thích về hấp thụ phương sai/công suất cây CatBoost, độ nhiễu của tọa độ `city_proxy` trên lưới `0,25°`, hay đặc thù cung đường chạy bộ ở `C2` đều là **giả thuyết làm việc chưa kiểm chứng trực tiếp**.

---

## 6. Kết Luận Ngắn Gọn Trong Phạm Vi Điều Kiện Đã Đánh Giá

- **Câu trả lời trực tiếp cho RQ2 cập nhật:** **KHÔNG.** Dưới giao thức CatBoost V2 đã khóa, trên các giải/địa điểm chưa gặp trong tập huấn luyện, không cấu hình nào (từ `EventName` nguyên văn, `location_id` đã xác minh, đến thời tiết ERA5 cả ngày đơn lẻ hay kết hợp) cải thiện MAE ở mốc trước đua (`C0`) hoặc sau bơi (`C1`); mô hình nền **`F2` không dùng định danh địa điểm và không dùng ERA5 đạt MAE thấp nhất ở cả `C0` (`41,270`) và `C1` (`35,338`)**.
- **Hàm ý giới hạn trong điều kiện test đã đánh giá:** Định danh địa điểm vật lý đã xác minh (`location_id`) chỉ mang lại mức giảm MAE nhất quán (CI 95% danh nghĩa loại 0 ở cả Kỳ I và Kỳ II) cho các **địa điểm lặp lại (`Seen in Training`) tại mốc `C2`** (`−0,770` và `−0,464` phút). Hướng nghiên cứu kế tiếp muốn kiểm tra vai trò thời tiết tiền nghiệm cần dùng bản tin dự báo thời tiết trước giờ xuất phát (không dùng tái phân tích cả ngày sau giải) kết hợp thuộc tính cung đường vật lý đo trực tiếp (độ dốc, mặt đường, kiểu nước bơi).

---

## 7. Hướng Dẫn Tái Lập & Kiểm Thử Nhanh

Từ thư mục `IRONMAN_70_3_GiaHoi/`:

```powershell
# 1. Kiểm thử toàn vẹn mốc nền EventName gốc (PR #8) — 11/11 PASS
python tools/run_rq2_eventname.py --validate-only

# 2. Kiểm thử toàn vẹn Location + ERA5 (tính lại bootstrap 10.000 lần từ cluster CSV, không cần file nặng) — 10/10 PASS
python tools/run_rq2_location_weather.py --validate-only

# 3. Huấn luyện lại toàn bộ 36 mô hình CatBoost 1.2.10 (khi có thư mục bàn giao PR #12)
python tools/run_rq2_location_weather.py --retrain --handoff-dir "<path-to>/Ban_giao_Thao_RQ2_CatBoost_diem" --threads 8
```

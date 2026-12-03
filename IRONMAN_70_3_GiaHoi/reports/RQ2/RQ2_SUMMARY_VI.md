# Tóm Tắt Khoa Học RQ2 — Tác Động Của Biến `EventName` Đến Dự Báo Thời Gian Hoàn Thành IRONMAN 70.3

- **Đề tài:** IRONMAN 70.3 Finish-Time Prediction V2 (`IRONMAN_70_3_GiaHoi/`)
- **Phụ trách RQ2:** Thảo
- **Tài liệu đầy đủ (tiếng Anh học thuật):** `reports/RQ2/RQ2_REPORT.md`
- **Tài liệu kiểm toán & kiểm thử:** `reports/RQ2/RQ2_AUDIT.md`, `reports/RQ2/RQ2_VALIDATION.md`

---

## 1. Câu Hỏi Nghiên Cứu (RQ2)

> **"Việc bổ sung tên cuộc thi (`EventName`) có giúp cải thiện dự báo thời gian hoàn thành IRONMAN 70.3 hay không, đặc biệt đối với các tên cuộc thi chưa từng xuất hiện trong tập huấn luyện?"**

### Chuẩn hóa tên biến (`EventLocation` → `EventName`)
- Trong dữ liệu nguồn (`dbo.Races.EventLocation` / `races_rows.csv`), cột `EventLocation` thực chất lưu **tên cuộc thi nguyên văn** (ví dụ: `"IRONMAN 70.3 Florida"`, `"IRONMAN 70.3 World Championship"`, `"Ironman 70.3 Alcúdia-Mallorca"`), không phải tên thành phố hay địa điểm vật lý chuẩn hóa.
- Trong phần phân tích RQ2, biến này đã được chuẩn hóa thành **`EventName`** đồng bộ ở config, code, bảng kết quả, biểu đồ và báo cáo, đồng thời **giữ nguyên 100% giá trị gốc từng dòng** (không cắt khoảng trắng, không gộp alias, không đổi chữ hoa/thường, không xóa dữ liệu gốc).

---

## 2. Thiết Kế So Sánh Đã Khóa (V24–V40)

- **Phép so chính (CatBoost):** So sánh cùng một mô hình **CatBoost RMSE** (cùng cấu hình V19, cùng số cây, cùng 3 seed `42, 2026, 31415`, cùng tập huấn luyện và cùng tập test) ở hai điều kiện:
  - **CÓ `EventName` (`CB_point`, bộ biến F3):** `gender`, `ageband`, `eventyear`, `countryiso`, **`EventName`** + chặng đã biết.
  - **KHÔNG có `EventName` (`CB_F2`, bộ biến F2):** `gender`, `ageband`, `eventyear`, `countryiso` + chặng đã biết.
- **Đối chứng tuyến tính (seed 42):** Hồi quy phân cấp chặn ngẫu nhiên REML theo `EventName` (`Hier`, gán hiệu ứng $u = 0$ cho tên chưa gặp) so với `OLS` (không có `EventName`) và `LR_name` (hồi quy tuyến tính mã hóa one-hot `EventName`).
- **Ba checkpoint dự báo tổng `FinishTime`:** `C0` (Trước đua), `C1` (Sau bơi: thêm `SwimTime`), `C2` (Sau đạp: thêm `SwimTime` + `BikeTime`).
- **Hai kỳ đánh giá:**
  - **Evaluation I (cùng nguồn Kaggle):** Fit 2004–2016 (495.489 lượt / 440 giải) → Calibration 2017–2018 (201.778 / 203) → **Test 2019–2020 (125.912 lượt / 127 giải / 110 tên giải duy nhất)**.
  - **Evaluation II (đổi cả thời gian lẫn nguồn Kaggle → Endurance):** Fit 2004–2018 (697.267 / 643) → Calibration 2019–2020 (125.912 / 127) → **Test 2021–2023 (329.366 lượt / 258 giải / 128 tên giải duy nhất)**.
- **Công thức đánh giá:** $\Delta\text{MAE} = \text{MAE}_{\text{có EventName}} - \text{MAE}_{\text{không có EventName}}$ (đơn vị: **phút**).
  - $\Delta\text{MAE} < 0$: Thêm `EventName` **giảm sai số** (có lợi).
  - $\Delta\text{MAE} > 0$: Thêm `EventName` **tăng sai số** (gây hại).
- **Phạm vi suy luận:** Phép so sánh cặp này đo **đóng góp dự báo gia tăng** (*incremental predictive contribution*) của `EventName` trong cùng cấu hình mô hình đã khóa, **không** khẳng định nhận dạng nhân quả (*causal identification*).
- **Khoảng tin cậy 95% danh nghĩa (CI):** Bootstrap cụm phân tầng `10.000` lần theo `raceid` trong từng `eventyear` (seed `42`, ghép cặp theo từng `resultid`, phân vị 2,5%–97,5%). Các CI 95% là **khoảng danh nghĩa (chưa hiệu chỉnh đa so sánh)**; việc một CI loại 0 là bằng chứng cho riêng cặp so đó theo quy trình bootstrap đã khóa, không phải chứng minh cho giả thuyết toàn cục trên toàn bộ các phép so sánh. Không tự tạo thêm p-value hay CI hiệu chỉnh.

---

## 3. Kết Quả Chính (Trình Bày Trước Giảng Viên)

### Bảng tóm tắt phép so chính CatBoost (`CB_point` có `EventName` − `CB_F2` không có `EventName`, đơn vị: phút; CI 95% danh nghĩa chưa hiệu chỉnh đa so sánh)

| Kỳ test | Checkpoint | Nhóm `EventName` | Số lượt / giải / tên duy nhất | MAE Có `EventName` | MAE Không `EventName` | $\Delta\text{MAE}$ (phút) | CI 95% danh nghĩa (phút) | Diễn giải (từng cặp riêng lẻ) |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Eval I** | **C0** | Seen in Training | 77.565 / 72 / 62 | 35,832 | 36,289 | −0,457 | [−1,168; +0,253] | Quan sát giảm; CI danh nghĩa chứa 0 |
| **Eval I** | **C0** | Calibration-only | 27.828 / 34 / 30 | 36,780 | 36,630 | +0,150 | [−0,919; +1,312] | Chưa đủ bằng chứng |
| **Eval I** | **C0** | **Unseen** | 20.519 / 21 / 18 | 36,908 | 34,807 | **+2,101** | **[+0,818; +3,565]** | **MAE cao hơn (CI danh nghĩa loại 0)** |
| **Eval I** | **C1** | Seen in Training | 77.565 / 72 / 62 | 28,327 | 28,822 | −0,495 | [−1,365; +0,406] | Quan sát giảm; CI danh nghĩa chứa 0 |
| **Eval I** | **C1** | Calibration-only | 27.828 / 34 / 30 | 28,837 | 28,871 | −0,034 | [−0,797; +0,821] | Gần 0; CI danh nghĩa chứa 0 |
| **Eval I** | **C1** | **Unseen** | 20.519 / 21 / 18 | 28,167 | 27,238 | **+0,929** | **[+0,014; +1,974]** | **MAE cao hơn (CI danh nghĩa loại 0)** |
| **Eval I** | **C2** | **Seen in Training** | 77.565 / 72 / 62 | 14,444 | 15,463 | **−1,019** | **[−1,709; −0,379]** | **MAE thấp hơn (CI danh nghĩa loại 0)** |
| **Eval I** | **C2** | Calibration-only | 27.828 / 34 / 30 | 14,830 | 14,462 | +0,368 | [−0,482; +1,367] | Chưa đủ bằng chứng |
| **Eval I** | **C2** | Unseen | 20.519 / 21 / 18 | 13,248 | 13,532 | −0,284 | [−0,889; +0,368] | Chưa đủ bằng chứng |
| **Eval II** | **C0** | Seen / Cal-only | 0 / 0 / 0 | N/A | N/A | N/A | N/A | Không có tên khớp nguyên văn |
| **Eval II** | **C0** | **Unseen (100%)** | 329.366 / 258 / 128 | 42,132 | 41,303 | **+0,829** | **[+0,561; +1,088]** | **MAE cao hơn (CI danh nghĩa loại 0)** |
| **Eval II** | **C1** | **Unseen (100%)** | 329.366 / 258 / 128 | 33,825 | 32,952 | **+0,873** | **[+0,570; +1,179]** | **MAE cao hơn (CI danh nghĩa loại 0)** |
| **Eval II** | **C2** | Unseen (100%) | 329.366 / 258 / 128 | 15,720 | 15,584 | +0,136 | [−0,077; +0,355] | Chưa đủ bằng chứng (gần 0) |

*(Tổng hợp toàn tập Evaluation I — 125.912 lượt: C0 $\Delta\text{MAE} = +0,094$ phút, C1 $= -0,161$ phút, C2 $= -0,593$ phút; CI gộp toàn tập Eval I không có sẵn trong Git vì file Parquet dự báo từng lượt nằm ngoài kho mã.)*

---

## 4. Ba Phát Hiện Thực Nghiệm Trọng Tâm

1. **Thêm `EventName` gắn với MAE cao hơn (CI 95% danh nghĩa loại 0 cho từng cặp) trên nhóm `Unseen` ở cả `C0` và `C1`, lặp lại qua cả hai kỳ test:**
   - Evaluation I (`Unseen`): `C0` tăng **+2,101 phút** (`[+0,818; +3,565]`), `C1` tăng **+0,929 phút** (`[+0,014; +1,974]`).
   - Evaluation II (`Unseen`): `C0` tăng **+0,829 phút** (`[+0,561; +1,088]`), `C1` tăng **+0,873 phút** (`[+0,570; +1,179]`).
   - Đối chứng tuyến tính (`Hier − OLS`) cho cùng chiều ở Eval I `C0` (`+0,328` phút, `[+0,087; +0,594]`) và Eval II `C0` (`+0,194` phút, `[+0,065; +0,337]`), `C1` (`+0,305` phút, `[+0,095; +0,538]`).
   - **Giả thuyết cơ chế (chưa kiểm chứng trực tiếp):** Một giải thích hợp lý — nhưng chưa được đo trực tiếp trong nghiên cứu này — là khi đưa `EventName` vào huấn luyện, mô hình có thể hấp thụ một phần phương sai từ các biến nền dùng chung (`countryiso`, `eventyear`, `ageband`, `gender`, `swimtime`), dịch chuyển hệ số cố định (điều kiện hóa theo chặn ngẫu nhiên) và phân bổ công suất cây CatBoost sang các nhánh đặc thù theo tên giải. Đây là giả thuyết làm việc chứ không phải phát hiện thực nghiệm đã được chứng minh.

2. **Mức giảm MAE có CI 95% danh nghĩa loại 0 chỉ xuất hiện ở nhóm `Seen in Training` tại mốc `C2` (sau đạp xe):**
   - Evaluation I (`Seen in Training`, `C2`): CatBoost giảm **−1,019 phút** (`[-1,709; -0,379]`), song hành với `Hier − OLS` (**−0,946 phút**, `[-1,487; -0,430]`).
   - Ở `C0` và `C1`, nhóm `Seen in Training` có điểm ước lượng âm (`−0,457` và `−0,495` phút) nhưng **CI 95% danh nghĩa đều chứa 0**, chưa đủ bằng chứng cho một khác biệt khác 0.
   - **Giả thuyết cơ chế (chưa kiểm chứng trực tiếp):** Một giả thuyết hợp lý — chưa thể kiểm chứng trực tiếp vì dữ liệu không có biến độ dốc cung đường hay thời tiết — là đến mốc `C2`, khi thời gian bơi và đạp đã quan sát trực tiếp, phần biến thiên còn lại có thể gắn với đặc thù độ khó đường chạy bộ hoặc điều kiện nhiệt/thời tiết thường gặp của các giải lặp lại; đồng thời trên nhóm `Unseen` ở `C2`, tín hiệu mạnh từ `SwimTime` và `BikeTime` có thể làm mờ tác động bất lợi của tên chưa gặp (chênh lệch gần 0 và CI danh nghĩa chứa 0).

3. **Nhóm `Calibration-only` không có lợi ích trên mô hình điểm, và lý do Evaluation II có 100% `Unseen`:**
   - Trong Evaluation I, nhóm `Calibration-only` (27.828 lượt / 34 giải) có $\Delta\text{MAE}$ gần 0 và mọi CI 95% danh nghĩa đều chứa 0 — phù hợp trực tiếp với quy trình huấn luyện đã khóa (`locked_eval.py`) vì tập calibration không tham gia fit mô hình điểm.
   - Trong Evaluation II, **100% lượt test (329.366 lượt / 258 giải)** rơi vào nhóm `Unseen` do quy ước viết hoa tiền tố khác nhau giữa hai nguồn dữ liệu: Kaggle (2004–2020) dùng `"IRONMAN 70.3 ..."` (chữ hoa), còn Endurance (2021–2023) dùng `"Ironman 70.3 ..."` (chữ thường). Nếu chỉ đổi về chữ thường (chẩn đoán mô tả, không dùng khi fit), **59,2% lượt test Eval II (154/258 giải)** trùng tên với fit/calibration.

---

## 5. Cảnh Báo Phạm Vi & Giới Hạn Cần Nhấn Mạnh Khi Báo Cáo

- **KHÔNG được kết luận về "thành phố mới" hay "địa điểm vật lý mới":** Tên cuộc thi chưa xuất hiện trong training (`Unseen`) **không đồng nghĩa** với thành phố/địa điểm chưa từng xuất hiện (ví dụ: ở Eval I có `"IRONMAN 70.3 Zell am See Kaprun"` thiếu dấu gạch ngang so với `"IRONMAN 70.3 Zell am See-Kaprun"` trong fit; ở Eval II 59,2% lệch chữ hoa/thường tiền tố). Mọi kết luận RQ2 chỉ áp dụng ở cấp **tên cuộc thi nguyên văn (`EventName`)**. Khả năng khái quát theo thành phố/khu vực vật lý cần bộ dữ liệu `location_id` được xác minh đầy đủ ở hướng nghiên cứu tiếp theo.
- **Không khẳng định quan hệ nhân quả & không hiệu chỉnh đa so sánh:** Thiết kế chỉ đánh giá đóng góp dự báo gia tăng trong mô hình V2. Mọi CI 95% đều là **khoảng danh nghĩa (chưa hiệu chỉnh đa so sánh)** trên nhiều kỳ/mốc/nhóm/mô hình; CI loại 0 chỉ là bằng chứng cho từng cặp riêng lẻ, không phải xác nhận toàn cục. Không suy diễn khi CI chứa 0 (`Seen in Training` tại `C0`/`C1`, toàn bộ `Calibration-only`, và `Unseen` tại `C2`).
- **Tách biệt phát hiện thực nghiệm và giả thuyết cơ chế:** Các giải thích về hấp thụ phương sai, công suất cây CatBoost, điều kiện hóa hiệu ứng ngẫu nhiên, độ khó đường chạy hay thời tiết đều là giả thuyết hợp lý chưa kiểm chứng trực tiếp.
- **Phát hiện lỗi kiểm toán nhỏ ở file cũ:** File `final_numbers.json` gốc có lỗi ép kiểu `bool("False") == True` tại dòng 25 của `report_locked.py` làm sai 5 cờ `ci_contains_zero` của RQ2. Báo cáo này sử dụng đúng số liệu gốc từ `rq2_final.csv` / `final_rq2_numbers.csv`, và code `report_locked.py` đã được vá lỗi cho các lượt chạy sau.

---

## 6. Kết Luận Ngắn Gọn Trả Lời RQ2

- **Câu trả lời trực tiếp:** **KHÔNG.** Trong điều kiện thực nghiệm đã khóa của IRONMAN 70.3 V2, việc thêm `EventName` nguyên văn **không** cải thiện dự báo cho tên cuộc thi chưa gặp trong huấn luyện; trái lại, nó gắn với **MAE cao hơn ở mốc trước đua (`C0`) và sau bơi (`C1`) qua cả hai kỳ đánh giá** (+2,101 và +0,929 phút ở Eval I; +0,829 và +0,873 phút ở Eval II; các CI 95% danh nghĩa đều loại 0).
- **Hàm ý trong phạm vi điều kiện test đã đánh giá:** Trong các điều kiện kiểm thử V2 hiện tại, giữ `EventName` (`F3`) chỉ giảm MAE có CI danh nghĩa loại 0 cho nhóm giải lặp lại `Seen in Training` tại `C2` ở Evaluation I (−1,019 phút, CI `[−1,709; −0,379]`). Ngược lại, với các tên giải chưa xuất hiện nguyên văn trong tập huấn luyện (`Unseen`), bộ biến không có `EventName` (`F2`) đạt MAE thấp hơn rõ rệt ở `C0` và `C1` trên cả hai kỳ test, trong khi ở `C2` chênh lệch nhỏ và CI danh nghĩa chứa 0. Nhận định này giới hạn trong phạm vi các tập test và quy ước mã hóa V2 đã đánh giá; việc chuẩn hóa chữ hoa/alias hoặc dùng thuộc tính cung đường vật lý cần được kiểm nghiệm trực tiếp ở nghiên cứu tiếp theo.

---

## 7. Hướng Dẫn Tái Lập Nhanh

Từ thư mục `IRONMAN_70_3_GiaHoi/`, chạy:

```powershell
python tools/run_rq2_eventname.py
```

Lệnh này tái tạo toàn bộ dữ liệu chuẩn hóa `EventName`, 7 bảng CSV, 4 biểu đồ PNG (`reports/RQ2/figures/`) và chạy 11/11 kiểm thử toàn vẹn tự động trong vài giây mà không cần bộ dữ liệu thô bị giới hạn.

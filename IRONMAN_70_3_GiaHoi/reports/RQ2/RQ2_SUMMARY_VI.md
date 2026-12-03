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
- **Khoảng tin cậy 95% (CI):** Bootstrap cụm phân tầng `10.000` lần theo `raceid` trong từng `eventyear` (seed `42`, ghép cặp theo từng `resultid`, phân vị 2,5%–97,5%).

---

## 3. Kết Quả Chính (Trình Bày Trước Giảng Viên)

### Bảng tóm tắt phép so chính CatBoost (`CB_point` có `EventName` − `CB_F2` không có `EventName`, đơn vị: phút)

| Kỳ test | Checkpoint | Nhóm `EventName` | Số lượt / giải / tên duy nhất | MAE Có `EventName` | MAE Không `EventName` | $\Delta\text{MAE}$ (phút) | 95% CI (phút) | Đánh giá thống kê |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Eval I** | **C0** | Seen in Training | 77.565 / 72 / 62 | 35,832 | 36,289 | −0,457 | [−1,168; +0,253] | Quan sát giảm; CI chứa 0 |
| **Eval I** | **C0** | Calibration-only | 27.828 / 34 / 30 | 36,780 | 36,630 | +0,150 | [−0,919; +1,312] | Chưa đủ bằng chứng |
| **Eval I** | **C0** | **Unseen** | 20.519 / 21 / 18 | 36,908 | 34,807 | **+2,101** | **[+0,818; +3,565]** | **Tăng sai số (CI loại 0)** |
| **Eval I** | **C1** | Seen in Training | 77.565 / 72 / 62 | 28,327 | 28,822 | −0,495 | [−1,365; +0,406] | Quan sát giảm; CI chứa 0 |
| **Eval I** | **C1** | Calibration-only | 27.828 / 34 / 30 | 28,837 | 28,871 | −0,034 | [−0,797; +0,821] | Gần 0; CI chứa 0 |
| **Eval I** | **C1** | **Unseen** | 20.519 / 21 / 18 | 28,167 | 27,238 | **+0,929** | **[+0,014; +1,974]** | **Tăng sai số (CI loại 0)** |
| **Eval I** | **C2** | **Seen in Training** | 77.565 / 72 / 62 | 14,444 | 15,463 | **−1,019** | **[−1,709; −0,379]** | **Giảm sai số (CI loại 0)** |
| **Eval I** | **C2** | Calibration-only | 27.828 / 34 / 30 | 14,830 | 14,462 | +0,368 | [−0,482; +1,367] | Chưa đủ bằng chứng |
| **Eval I** | **C2** | Unseen | 20.519 / 21 / 18 | 13,248 | 13,532 | −0,284 | [−0,889; +0,368] | Chưa đủ bằng chứng |
| **Eval II** | **C0** | Seen / Cal-only | 0 / 0 / 0 | N/A | N/A | N/A | N/A | Không có tên khớp nguyên văn |
| **Eval II** | **C0** | **Unseen (100%)** | 329.366 / 258 / 128 | 42,132 | 41,303 | **+0,829** | **[+0,561; +1,088]** | **Tăng sai số (CI loại 0)** |
| **Eval II** | **C1** | **Unseen (100%)** | 329.366 / 258 / 128 | 33,825 | 32,952 | **+0,873** | **[+0,570; +1,179]** | **Tăng sai số (CI loại 0)** |
| **Eval II** | **C2** | Unseen (100%) | 329.366 / 258 / 128 | 15,720 | 15,584 | +0,136 | [−0,077; +0,355] | Chưa đủ bằng chứng (gần 0) |

*(Tổng hợp toàn tập Evaluation I — 125.912 lượt: C0 $\Delta\text{MAE} = +0,094$ phút, C1 $= -0,161$ phút, C2 $= -0,593$ phút; CI gộp toàn tập Eval I không có sẵn trong Git vì file Parquet dự báo từng lượt nằm ngoài kho mã.)*

---

## 4. Ba Phát Hiện Khoa Học Trọng Tâm

1. **Thêm `EventName` làm TĂNG sai số có hỗ trợ CI trên nhóm `Unseen` ở cả `C0` và `C1`, lặp lại ổn định ở cả hai kỳ test:**
   - Evaluation I (`Unseen`): `C0` tăng **+2,101 phút** (`[+0,818; +3,565]`), `C1` tăng **+0,929 phút** (`[+0,014; +1,974]`).
   - Evaluation II (`Unseen`): `C0` tăng **+0,829 phút** (`[+0,561; +1,088]`), `C1` tăng **+0,873 phút** (`[+0,570; +1,179]`).
   - Đối chứng tuyến tính (`Hier − OLS`) xác nhận cùng chiều tác hại ở Eval I `C0` (`+0,328` phút) và Eval II `C0` (`+0,194` phút), `C1` (`+0,305` phút).
   - **Lý do:** Khi có `EventName`, mô hình dồn một phần công suất học vào việc ghi nhớ đặc thù từng tên giải; khi gặp tên chưa từng thấy, mô hình mất lợi thế đó trong khi các hệ số/nhánh chia của biến nền lại bị dịch chuyển so với mô hình không dùng `EventName`.

2. **Lợi ích được CI hỗ trợ của `EventName` CHỈ xuất hiện ở nhóm `Seen in Training` tại mốc `C2` (sau đạp xe):**
   - Evaluation I (`Seen in Training`, `C2`): CatBoost giảm **−1,019 phút** (`[-1,709; -0,379]`), được xác nhận độc lập bởi `Hier − OLS` (**−0,946 phút**, `[-1,487; -0,430]`).
   - Ở `C0` và `C1`, nhóm `Seen in Training` có điểm ước lượng âm (`−0,457` và `−0,495` phút) nhưng **95% CI đều chứa 0**, chưa đủ cơ sở khẳng định ý nghĩa thống kê.
   - Ở `C2`, vì thời gian bơi và đạp đã quan sát trực tiếp, phần biến thiên còn lại chủ yếu là đặc thù cung đường chạy bộ/thời tiết của đúng giải đấu quen thuộc; đồng thời ở `Unseen` tại `C2`, hai chặng bơi + đạp chi phối mạnh khiến chênh lệch co về gần 0 (không khác biệt có ý nghĩa thống kê).

3. **Nhóm `Calibration-only` không hưởng lợi, và vì sao Evaluation II có 100% `Unseen`:**
   - Trong Evaluation I, nhóm `Calibration-only` (27.828 lượt / 34 giải) có $\Delta\text{MAE}$ gần 0 và mọi CI đều chứa 0 — hoàn toàn khớp lý thuyết vì tập calibration không được đưa vào huấn luyện mô hình điểm.
   - Trong Evaluation II, **100% lượt test (329.366 lượt / 258 giải)** rơi vào nhóm `Unseen` do quy ước viết hoa tiền tố khác nhau giữa hai nguồn dữ liệu: Kaggle (2004–2020) dùng `"IRONMAN 70.3 ..."` (chữ hoa), còn Endurance (2021–2023) dùng `"Ironman 70.3 ..."` (chữ thường). Nếu chỉ đổi về chữ thường (chẩn đoán mô tả, không dùng khi fit), **59,2% lượt test Eval II (154/258 giải)** trùng tên với fit/calibration.

---

## 5. Cảnh Báo Phạm Vi & Giới Hạn Cần Nhấn Mạnh Khi Báo Cáo

- **KHÔNG được kết luận về "thành phố mới" hay "địa điểm vật lý mới":** Tên cuộc thi chưa xuất hiện trong training (`Unseen`) **không đồng nghĩa** với thành phố/địa điểm chưa từng xuất hiện (ví dụ: ở Eval I có `"IRONMAN 70.3 Zell am See Kaprun"` thiếu dấu gạch ngang so với `"IRONMAN 70.3 Zell am See-Kaprun"` trong fit; ở Eval II 59,2% lệch chữ hoa/thường tiền tố). Mọi kết luận RQ2 chỉ áp dụng ở cấp **tên cuộc thi nguyên văn (`EventName`)**. Khả năng khái quát theo thành phố/khu vực vật lý cần bộ dữ liệu `location_id` được xác minh đầy đủ ở hướng nghiên cứu tiếp theo.
- **Không suy diễn ý nghĩa thống kê khi CI chứa 0** (như `Seen in Training` tại `C0`/`C1`, toàn bộ `Calibration-only`, và `Unseen` tại `C2`).
- **Phát hiện lỗi kiểm toán nhỏ ở file cũ:** File `final_numbers.json` gốc có lỗi ép kiểu `bool("False") == True` tại dòng 25 của `report_locked.py` làm sai 5 cờ `ci_contains_zero` của RQ2. Báo cáo này sử dụng đúng số liệu gốc từ `rq2_final.csv` / `final_rq2_numbers.csv`, và code `report_locked.py` đã được vá lỗi cho các lượt chạy sau.

---

## 6. Kết Luận Ngắn Gọn Trả Lời RQ2

- **Câu trả lời trực tiếp:** **KHÔNG.** Việc thêm `EventName` nguyên văn **không** cải thiện dự báo cho tên cuộc thi chưa gặp trong huấn luyện; trái lại, nó làm **tăng sai số có hỗ trợ thống kê (+0,83 đến +2,10 phút)** ở mốc trước đua (`C0`) và sau bơi (`C1`) trên cả hai kỳ đánh giá.
- **Khi nào nên dùng `EventName`?** Chỉ khi tên cuộc thi đã xuất hiện chính xác trong lịch sử huấn luyện, đặc biệt ở mốc sau đạp xe (`C2`, giảm ~1,02 phút MAE). Với giải mới, đổi tên hoặc chuyển nguồn dữ liệu, **bỏ `EventName` (dùng bộ biến F2)** cho dự báo an toàn và chính xác hơn ở `C0` và `C1`.

---

## 7. Hướng Dẫn Tái Lập Nhanh

Từ thư mục `IRONMAN_70_3_GiaHoi/`, chạy:

```powershell
python tools/run_rq2_eventname.py
```

Lệnh này tái tạo toàn bộ dữ liệu chuẩn hóa `EventName`, 7 bảng CSV, 4 biểu đồ PNG (`reports/RQ2/figures/`) và chạy 11/11 kiểm thử toàn vẹn tự động trong vài giây mà không cần bộ dữ liệu thô bị giới hạn.

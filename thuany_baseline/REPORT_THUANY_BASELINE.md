# Báo cáo Bàn giao Baseline Random Forest theo Thuany et al. (2025)

**Thư mục:** `thuany_baseline/`  
**Mục đích:** Tạo đối chứng độc lập từ bài báo đã công bố (Thuany et al., 2025, *Sports Medicine – Open*, DOI `10.1186/s40798-025-00948-0`) và hai phiên bản mở rộng sau chặng ($C_1, C_2$) trên **chính xác tập dữ liệu test và hai kỳ đánh giá của V2** để bàn giao cho người thực hiện **RQ1**.

---

## 1. Bảng cấu hình & Nguồn gốc quyết định

### 1.1. Phân tách giữa phần lấy từ Thuany (2025) và phần nhóm tự quyết định

| Hạng mục | Lấy từ Thuany et al. (2025) | Nhóm tự quyết định / Khác biệt với bài gốc |
| :--- | :--- | :--- |
| **Thuật toán** | `RandomForestRegressor` | Chạy qua `scikit-learn 1.9.0` (`Python 3.12.10`). |
| **Số cây (`n_estimators`)** | `400` (xác minh trực tiếp tại Table 1, trang 4 của PDF Thuany et al., 2025) | — |
| **Các siêu tham số RF khác** | Bài báo gốc không công bố `max_depth`, `min_samples_leaf`, `max_features`, `random_state` cho RF (chỉ ghi `max_depth=20` cho Decision Tree ở Table 1) | Để **mặc định `sklearn`** nhằm không tự giả định tham số: `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=1.0`, `random_state=42` (`1` seed). |
| **Biến trước đua ($C_0$)** | Đúng `4` biến (`Sex`: `0/1`, `Age group`: cận dưới `ageband`, `Country`, `Event Location` — xác minh ở trang 3 và Table 1 trang 4 với tổng importance `0.33+0.31+0.22+0.14=1.00`) | Không đưa `eventyear` vào mô hình (bài gốc chỉ lấy `event year` ở bước tải dữ liệu thô, trang 3 chốt loại khỏi 4 biến dự báo). |
| **Mã hóa `countryiso` & `eventlocation`** | Mã hóa thứ hạng theo tần suất giảm dần (rank encoding; trong Fig. 6–9 trang 6–8 bài gốc đánh số từ `0`) | Thuany gốc fit toàn tập `2004–2020` nên không có unseen test. Nhóm học thứ hạng `1..K` (`1` = nhiều lượt nhất, đồng hạng xếp theo chữ cái) **chỉ trên tập `fit`**, và gán nhãn mới ở test bằng **`0`** (tương đương phép tịnh tiến `+1` so với `0`-indexed của bài gốc, đặt `unseen` ở rìa đầu thay vì rìa cuối `max_rank + 1`). Giữ nguyên mã `"NA"` của Namibia. |
| **Trường địa điểm thực tế** | `183` địa điểm vật lý gộp từ `197` giải (trang 4–5 của bài gốc) | Dùng cột **`eventlocation` nguyên văn** từ bảng `Races` (là **nhãn tên giải đấu**, không gộp địa điểm vật lý; kiểm tra có `0` chuỗi rỗng và `0` khác biệt khoảng trắng đầu/cuối). |
| **Phân chia dữ liệu đánh giá** | Bài gốc fit toàn tập `2004–2020`, không tách tập test tương lai | Áp dụng đúng 2 kỳ đánh giá và QC của V2: **Phase I** (`fit 2004–2016`, `test 2019–2020`) và **Phase II** (`fit 2004–2018`, `test 2021–2023`). |
| **Đơn vị mục tiêu** | `FinishTime` | Train theo **giây**, chấm lỗi (`MAE, RMSE, Bias, P90`) theo **phút** (giống V2). |

### 1.2. Khác biệt đầu vào của bản trước đua ($C_0$) và hai bản mở rộng sau chặng ($C_1, C_2$)

* **$C_0$ (`RF_Thuany`, theo Thuany 2025):** `gender (0/1)`, `ageband`, `countryiso_rank`, `eventlocation_rank` (`4` biến).
* **$C_1$ (Phần mở rộng của nhóm):** `4` biến nền của $C_0$ + **`swimtime`** (`5` biến).
* **$C_2$ (Phần mở rộng của nhóm):** `4` biến nền của $C_0$ + **`swimtime` + `biketime`** (`6` biến).
* Hai bản $C_1, C_2$ giữ nguyên hoàn toàn cấu hình `RF 400 cây` (mặc định `sklearn`, `seed = 42`) và quy tắc mã hóa thứ hạng (`unseen = 0`) học trên tập `fit`.

### 1.3. Kiểm kê tỷ lệ nhãn `unseen` (`rank = 0`) trên tập test

| Kỳ đánh giá | Biến | Số nhãn duy nhất trong `fit` | Giá trị gán `unseen` | Lượt test bị `unseen` / Tổng lượt test | Tỷ lệ `unseen` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Phase I** (`2019–2020`) | `countryiso` | `228` | `0` | `51 / 125,912` | `0.04%` |
| **Phase I** (`2019–2020`) | `eventlocation` | `135` | `0` | `48,347 / 125,912` (`55 / 127` giải) | `38.40%` |
| **Phase II** (`2021–2023`) | `countryiso` | `235` | `0` | `892 / 329,366` | `0.27%` |
| **Phase II** (`2021–2023`) | `eventlocation` | `177` | `0` | `329,366 / 329,366` (`258 / 258` giải) | **`100.00%`** |

---

## 2. Kiểm tra khớp mẫu với V2

Tập dữ liệu dựng lại từ `IRONMAN_70_3_GiaHoi/data/dao/` khớp **100%** với tập test khóa của V2 (`tables_rq1_final.csv` và `ci_dmae_final.csv`) — không cần tính lại trên tập giao vì danh sách lượt thi đã trùng khớp tuyệt đối:
* **Phase I:** `n_fit = 495,489` (`440` giải), `n_test = 125,912` (`127` giải), `id_sha256 = 5fa6eecef84a25bcced78e5e99ac528ca45f3b4ea53047b5a28e517a43f8d56b`.
* **Phase II:** `n_fit = 697,267` (`643` giải), `n_test = 329,366` (`258` giải), `id_sha256 = 1768a6cff9155648d155f82e9ba0d67ec494e12c63e533fe8f5989fb97372893`.

---

## 3. Bảng MAE của `RF_Thuany` theo kỳ và mốc (`unseen = 0`)

### 3.1. Chỉ số sai số theo kỳ $\times$ mốc (`seed = 42`, đơn vị: phút)

| Kỳ | Mốc | $N_{\text{fit}}$ | $N_{\text{test}}$ (Giải) | MAE | RMSE | Bias ($\hat{Y}-Y$) | $P_{90}$ | Eq-Race MAE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Phase I** (`2019–2020`) | **$C_0$** (theo Thuany) | `495,489` | `125,912` (`127`) | **37.72** | 47.78 | $-0.44$ | 77.92 | 38.79 |
| **Phase I** (`2019–2020`) | **$C_1$** (mở rộng + Swim) | `495,489` | `125,912` (`127`) | **30.35** | 39.20 | $-2.12$ | 63.54 | 31.71 |
| **Phase I** (`2019–2020`) | **$C_2$** (mở rộng + Bike) | `495,489` | `125,912` (`127`) | **16.55** | 21.28 | $+4.26$ | 34.94 | 16.41 |
| **Phase II** (`2021–2023`) | **$C_0$** (theo Thuany) | `697,267` | `329,366` (`258`) | **44.42** | 55.86 | $-8.85$ | 91.58 | 45.01 |
| **Phase II** (`2021–2023`) | **$C_1$** (mở rộng + Swim) | `697,267` | `329,366` (`258`) | **49.11** | 59.63 | $+29.50$ | 94.82 | 49.05 |
| **Phase II** (`2021–2023`) | **$C_2$** (mở rộng + Bike) | `697,267` | `329,366` (`258`) | **18.87** | 23.75 | $+8.11$ | 38.32 | 19.03 |

### 3.2. Mức giảm sai số khi thêm từng chặng trên cùng `RF_Thuany`

| Kỳ | Bước chuyển mốc | MAE đầu $\to$ MAE sau (phút) | Thay đổi ($\Delta$ phút) | % thay đổi (dấu `-` là giảm lỗi) |
| :--- | :--- | :---: | ---: | ---: |
| **Phase I** | $C_0 \to C_1$ (thêm `SwimTime`) | `37.72` $\to$ `30.35` | **$-7.38$ phút** | $-19.56\%$ |
| **Phase I** | $C_1 \to C_2$ (thêm `BikeTime`) | `30.35` $\to$ `16.55` | **$-13.79$ phút** | $-45.46\%$ |
| **Phase I** | $C_0 \to C_2$ (cộng dồn cả 2 chặng) | `37.72` $\to$ `16.55` | **$-21.17$ phút** | $-56.12\%$ |
| **Phase II** | $C_0 \to C_1$ (thêm `SwimTime`) | `44.42` $\to$ `49.11` | **$+4.70$ phút** *(tăng lỗi)* | $+10.57\%$ |
| **Phase II** | $C_1 \to C_2$ (thêm `BikeTime`) | `49.11` $\to$ `18.87` | **$-30.24$ phút** | $-61.57\%$ |
| **Phase II** | $C_0 \to C_2$ (cộng dồn cả 2 chặng) | `44.42` $\to$ `18.87` | **$-25.54$ phút** | $-57.51\%$ |

---

## 4. Bảng đối chiếu cùng mốc với các mô hình V2

*(Nguồn V2: `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/tables_rq1_final.csv`. Dấu $\Delta = \text{V2} - \text{Thuany}$ âm nghĩa là mô hình V2 có MAE thấp hơn / tốt hơn `RF_Thuany`; tất cả chênh lệch trong bảng được tính trên giá trị đầy đủ trước khi làm tròn 2 chữ số thập phân. Lưu ý: `RF_Thuany` chạy `1` seed (`42`), trong khi `RF_fixed`, `RF_tuned`, `CB_point`, `q50` của V2 là điểm tổng hợp `3` seeds (`42, 2026, 31415`). Chưa kèm 95% CI ghép cặp vì file dự báo từng lượt V2 không có trong Git — file `predictions_thuany.parquet` đã sẵn sàng để người làm RQ1 ghép tính 95% CI.)*

| Kỳ | Mốc | `RF_Thuany` MAE | `B2` MAE ($\Delta$) | `LR` MAE ($\Delta$) | `RF_fixed` MAE ($\Delta$) | `RF_tuned` MAE ($\Delta$) | `CB_point` MAE ($\Delta$) | `q50` MAE ($\Delta$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **I** | **$C_0$** | **37.72** | 38.03 (`+0.31`) | 36.73 (`-0.99`) | 37.06 (`-0.66`) | **36.06** (`-1.66`) | 36.22 (`-1.51`) | 36.17 (`-1.55`) |
| **I** | **$C_1$** | **30.35** | 34.55 (`+4.20`) | 30.77 (`+0.42`) | 28.66 (`-1.69`) | 28.42 (`-1.92`) | 28.41 (`-1.93`) | **27.96** (`-2.38`) |
| **I** | **$C_2$** | **16.55** | 21.23 (`+4.68`) | 14.89 (`-1.66`) | 15.19 (`-1.36`) | 15.00 (`-1.55`) | 14.33 (`-2.22`) | **14.15** (`-2.40`) |
| **II** | **$C_0$** | **44.42** | 43.06 (`-1.36`) | 41.70 (`-2.72`) | 42.06 (`-2.35`) | **41.67** (`-2.75`) | 42.13 (`-2.28`) | 42.58 (`-1.83`) |
| **II** | **$C_1$** | **49.11** | 39.55 (`-9.56`) | 34.43 (`-14.68`) | 33.65 (`-15.46`) | **33.40** (`-15.72`) | 33.82 (`-15.29`) | 33.96 (`-15.15`) |
| **II** | **$C_2$** | **18.87** | 23.15 (`+4.28`) | 16.55 (`-2.33`) | 15.81 (`-3.06`) | **15.69** (`-3.18`) | 15.72 (`-3.15`) | 15.89 (`-2.98`) |

---

## 5. Kiểm chứng cơ chế sai số tại $C_0$ & hiện tượng gãy chuỗi ở Phase II $C_1$

### 5.1. Đối chiếu các cấu hình kiểm chứng tại $C_0$ (`c0_diagnostics.csv`)

| Biến thể tại $C_0$ | Phase I MAE (Bias) | Phase II MAE (Bias) | Phase II $\overline{\hat{Y}}$ (min) |
| :--- | ---: | ---: | ---: |
| **1. `RF_Thuany` chính (`unseen = 0`, `depth=None, leaf=1`)** | **37.72** (`-0.44`) | **44.42** (`-8.85`) | `352.18` |
| **2. `unseen = max_rank+1`** (`depth=None, leaf=1`) | **39.23** (`+3.04`) | **48.62** (`+11.41`) | `372.43` |
| **3. Thêm `eventyear`** (`unseen=max_rank+1`, `depth=None, leaf=1`) | **38.20** (`+1.54`) | **47.78** (`+7.91`) | `368.93` |
| **4. Ràng buộc `depth=12, leaf=50` + `unseen = 0`** | **36.86** (`-0.36`) | **42.48** (`-8.83`) | `352.19` |
| **5. Ràng buộc `depth=12, leaf=50` + `unseen = max_rank+1`** | **36.80** (`+0.17`) | **42.27** (`-5.42`) | `355.60` |

*(Giá trị trung bình thực tế: Phase I `fit = 354.56`, `test = 351.57` phút; Phase II `fit = 354.36`, `test = 361.02` phút.)*

### 5.2. Bằng chứng thực nghiệm giải thích hai hiện tượng rìa của mã hóa `rank`

* **Vì sao dùng `unseen = 0` cho `C0` lại sạch hơn `max_rank + 1`, nhưng lại khiến `Phase II C1` tăng vọt lên `49.11` phút (`Bias = +29.50` phút)?**
  Kiểm tra trực tiếp trên tập `fit` Phase II (`2004–2018`):
  * **`rank = 1` ở Phase II là `IRONMAN 70.3 Augusta`** (`21,576` lượt): trung bình thời gian hoàn thành là `358.10` phút (gần trung bình chung `354.36` phút), **nhưng thời gian bơi trung bình chỉ là `30.70` phút** (bơi xuôi dòng sông Savannah), nhanh hơn tới **`8.56` phút** so với trung bình bơi toàn tập `fit` Phase II (`39.26` phút).
  * Kiểm chứng trực tiếp trên nhóm VĐV có `SwimTime` từ **`38–42` phút** (mức bơi trung bình của tập test Phase II là `39.59` phút): trên toàn tập `fit` (`N = 143,195`), thời gian về đích trung bình là **`358.73` phút**; nhưng riêng tại **`Augusta` (`rank = 1`, `N = 954`)**, thời gian về đích trung bình vọt lên tới **`415.44` phút** (`+56.7` phút chậm hơn ở cùng giờ bơi!).
  * Vì `unseen = 0` đẩy **100% lượt test Phase II (`329,366` lượt)** vào cùng nhánh `rank <= 1.5` (**Augusta**), một VĐV năm 2021–2023 bơi bình thường ~39–40 phút bị mô hình ở $C_1$ dự báo như nhóm bơi rất chậm tại Augusta (`PredMean = 390.52` phút so với thực tế `361.02` phút, tức **`Bias = +29.50` phút**, kéo MAE tăng ngược từ `44.42` lên `49.11` phút).
  * Ngược lại, ở **Phase I**, `rank = 1` là `IRONMAN 70.3 Florida` (`mean_swim = 42.80`, `mean_bike = 173.42`, `mean_finish = 361.90` phút so với `fit` `39.25 / 179.00 / 354.56` và nhóm unseen Phase I `39.51 / 176.89 / 351.04` phút). Do đó Phase I $C_1$ không bị vọt dương (`30.35`, `Bias = -2.12`), còn $C_2$ tăng nhẹ lên `16.55` (`Bias = +4.26`, `PredMean = 355.83`).
* **Trong khi đó, nếu dùng `max_rank + 1 = 178`:** Giải cuối bảng `rank = 177` ở Phase II là `IRONMAN 70.3 Jeju` (`5` lượt, trung bình `431.1` phút) nên $C_0$ lại bị vọt lên `48.62` phút (`Bias = +11.41`).
* **Cơ chế toán học khác biệt với V2:** Khi mã hóa thành **thang số thứ hạng 1 chiều (`frequency rank`)**, bất kỳ ngưỡng cắt `rank <= threshold` nào ở hai đầu rìa đều gộp toàn bộ nhãn `unseen` (`0` hoặc `max_rank + 1`) vào chung với **chỉ giải đứng đầu bảng (`Augusta` / `Florida`) hoặc giải cuối bảng (`Jeju`)**. Ngược lại, V2 dùng **`OneHotEncoder(handle_unknown="ignore")`** (biểu diễn unseen thành vector toàn số `0`, nghĩa là *"không phải bất kỳ giải nào đã gặp"* chứ không ép giống riêng `Augusta` hay `Jeju`) và **thống kê hạng mục gốc** của `CatBoost`, nên không gặp sự cố sập biên kiểu này ở $C_1$.

---

## 6. Tóm tắt bàn giao cho người làm RQ1

1. **Ở Phase I (`2019–2020`, cùng nguồn Kaggle):** `RF_Thuany` (`unseen = 0`) giảm lỗi đều qua các mốc (`37.72 -> 30.35 -> 16.55` phút), vượt được `B2` ở cả 3 mốc (`0.31`, `4.20`, `4.68` phút) và thậm chí nhỉnh hơn `LR`/`Hier` ở $C_1$ (`30.35` vs `30.77`/`30.62`), nhưng thua các mô hình cây có regularization và đầy đủ biến của V2 (`RF_tuned` / `CB_point` / `q50`) từ **`1.51–1.66` phút** ($C_0$), **`1.92–2.38` phút** ($C_1$), và **`1.55–2.40` phút** ($C_2$).
2. **Ở Phase II (`2021–2023`, đổi nguồn Endurance-Data, `100%` tên giải mới):**
   * Tại mốc chuẩn của Thuany (**$C_0$**), `RF_Thuany` đạt `44.42` phút (`Bias = -8.85`), kém `B2` `1.36` phút và kém các mô hình ML của V2 `1.83–2.75` phút (nếu thêm `depth=12, leaf=50`, `c0_diagnostics.csv` cho thấy MAE giảm còn `42.48` phút — chỉ kém `RF_tuned` `0.81` phút).
   * Khi mở rộng lên **$C_1$** (`+ SwimTime`), việc gán `unseen = 0` đẩy toàn bộ test vào ngưỡng bơi xuôi dòng `30.70` phút của `Augusta` làm lỗi tăng vọt lên `49.11` phút (`Bias = +29.50`), kém V2 tới `14.68–15.72` phút; đến **$C_2$** (`+ BikeTime`), MAE rút về `18.87` phút (vượt `B2` `4.28` phút, kém V2 `2.33–3.18` phút).
3. **Điểm lưu ý bắt buộc khi viết phần diễn giải RQ1:** Sự khác biệt giữa `RF_Thuany` và V2 phản ánh đồng thời 3 khác biệt thiết kế: **(i) không có `eventyear`**, **(ii) `frequency rank` với ngưỡng `unseen = 0` vs `OneHot/CatBoost`** (đây là nguyên nhân trực tiếp gây ra hiệu ứng `Augusta` ở Phase II $C_1$), và **(iii) cấu hình mặc định `sklearn` (`max_depth=None, min_samples_leaf=1`) vs cấu hình có regularization/tuning của V2**.

---

## 7. Giới hạn diễn giải & Cảnh báo cho người viết RQ1 (Bắt buộc lưu ý)

1. **Không lấy con số `49.11` phút ở Phase II $C_1$ để kết luận V2 vượt baseline y văn `15.72` phút:** Con số `15.72` phút đó chủ yếu phát sinh từ tương tác rìa của sentinel `unseen = 0` với giải bơi xuôi dòng *Augusta* (`rank = 1`) khi mở rộng sang $C_1$; trên cùng tập dữ liệu nếu đổi `unseen = max_rank + 1`, `RF_Thuany` ở Phase II $C_1$ đạt `36.97` phút (chỉ kém `RF_tuned` `3.58` phút).
2. **Chưa có thực nghiệm tách biến tại $C_1$ và $C_2$:** Thử nghiệm cô lập từng yếu tố (`c0_diagnostics.csv`) mới thực hiện tại $C_0$. Tại $C_1$ và $C_2$, chưa tách định lượng riêng xem bao nhiêu phút chênh lệch với V2 đến từ `unseen = 0`, bao nhiêu từ thiếu `eventyear`, và bao nhiêu từ `max_depth=None / min_samples_leaf=1`.
3. **Chưa đủ cơ sở kết luận ý nghĩa thống kê ở các cặp chênh nhỏ ($\le 1$ phút):** Các cặp sát nút như Phase I $C_0$ (`RF_Thuany` `37.72` vs `B2` `38.03`, $\Delta = +0.31$ phút) và Phase I $C_1$ (`30.35` vs `LR` `30.77`, $\Delta = +0.42$ phút; vs `Hier` `30.62`, $\Delta = +0.27$ phút) chưa có 95% CI từ 10.000 cluster bootstraps theo `raceid` (và đang so `1` seed của `RF_Thuany` với `3` seeds của `RF_fixed`/`RF_tuned`/`CB_point`/`q50`), nên chưa được kết luận hơn/thua có ý nghĩa thống kê trước khi ghép `predictions_thuany.parquet` tính CI.
4. **Ranh giới trích dẫn Thuany (2025):** Chỉ bản **$C_0$** bám sát 4 biến của Thuany et al. (2025); hai bản **$C_1, C_2$** và quy tắc mã hóa nhãn **`unseen`** (do Thuany fit toàn tập `2004–2020`) đều là **phần mở rộng và giả định triển khai của nhóm**.

### Danh sách tệp bàn giao trong `thuany_baseline/`
* `run_thuany_baseline.py`: Script chạy chính (`RF_Thuany`, `unseen = 0`, $C_0, C_1, C_2$).
* `run_c0_diagnostics.py` & `c0_diagnostics.csv`: Script và bảng đối chứng `0` vs `max_rank + 1`, `depth=None/leaf=1` vs `depth=12/leaf=50`, và `+ eventyear` tại $C_0$.
* `config_thuany.json`: Toàn bộ cấu hình và phân tách nguồn gốc tham số.
* `metrics_thuany.csv` & `checkpoint_deltas_thuany.csv`: Bảng điểm theo kỳ/mốc và mức giảm qua các mốc.
* `comparison_vs_v2.csv`: Bảng đối chiếu cùng mốc với các mô hình V2.
* `rank_audit.csv`: Tỷ lệ nhãn `seen` vs `unseen` (`rank = 0`).
* `predictions_thuany.parquet`: `1,365,834` dòng dự báo từng lượt (`resultid, raceid, eventyear, split, checkpoint, model, seed, pred_finish_seconds, actual_finish_seconds`) để người làm RQ1 ghép tính 95% CI với file dự báo V2.

# Báo cáo Bàn giao Baseline Random Forest theo Thuany et al. (2025)

**Thư mục:** `thuany_baseline/`  
**Mục đích:** Tạo đối chứng độc lập từ bài báo đã công bố (Thuany et al., 2025, *Sports Medicine – Open*, DOI `10.1186/s40798-025-00948-0`) tại $C_0$ và hai phiên bản mở rộng sau chặng ($C_1, C_2$) trên **chính xác cohort khóa của V2 (`Phase I` & `Phase II`)** với bộ **`location_id` chuẩn hóa đã xác minh** (`race_location_map_verified.csv`, lock `codex-v13-20261202.2`), sẵn sàng đối chiếu **RQ1** và **RQ2** khi V2 chạy lại trên `location_id`.

---

## 1. Bảng cấu hình & Nguồn gốc quyết định

### 1.1. Phân tách giữa phần lấy từ Thuany (2025) và phần nhóm tự quyết định

| Hạng mục | Lấy từ Thuany et al. (2025) | Nhóm tự quyết định / Khác biệt với bài gốc |
| :--- | :--- | :--- |
| **Thuật toán** | `RandomForestRegressor` | Chạy qua `scikit-learn 1.9.0`, `pandas 3.0.3`, `Python 3.12.10` (khớp môi trường `IRONMAN_70_3_GiaHoi/requirements.txt`). |
| **Số cây (`n_estimators`)** | `400` (xác minh trực tiếp tại Table 1, trang 4 của PDF Thuany et al., 2025) | — |
| **Số seed (`random_state`)** | Bài báo gốc không công bố `random_state` | Chạy đủ **protocol 3 seeds của V2 (`42, 2026, 31415`)** và tổng hợp đúng công thức [score_locked.py](../IRONMAN_70_3_GiaHoi/pipeline/V24_V40/scripts/score_locked.py) (`mean \|err_seed\|` theo từng VĐV, RMSE pooled, `seed_sd_mae_minutes` với `ddof=1`). |
| **Các siêu tham số RF khác** | Bài báo gốc không công bố `max_depth`, `min_samples_leaf`, `max_features` cho RF (chỉ ghi `max_depth=20` cho Decision Tree ở Table 1) | Giữ **mặc định `sklearn`**: `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=1.0`, `--n-jobs` qua CLI (mặc định `min(8, os.cpu_count())`). |
| **Biến trước đua ($C_0$)** | Đúng `4` biến (`Sex`: `0/1`, `Age group`: cận dưới `ageband`, `Country`, `Event Location` — tổng importance `0.33+0.31+0.22+0.14=1.00`, Table 1 tr. 4) | Loại `eventyear` khỏi mô hình (tr. 3 của bài báo gốc chỉ lấy `event year` ở bước tải dữ liệu, không đưa vào 4 biến dự báo). |
| **Trường địa điểm (`location_id`)** | `183` địa điểm vật lý gộp từ `197` giải (trang 4–5 của bài gốc) | Dùng **`location_id` chuẩn hóa** từ `race_location_map_verified.csv` (lock SHA-256 `a85c678efddb...`, `1,038 / 1,040` giải `verified` gồm `233` `location_id` duy nhất). Tập `fit` lọc `status == "verified"` (loại `raceid=91` Port Macquarie 2011 có `871` dòng thiếu `location_id`). Giữ nguyên mã `"NA"` của Namibia. |
| **Mã hóa thứ hạng & quy tắc `unseen`** | Mã hóa thứ hạng theo tần suất giảm dần (`0`-indexed ở Fig. 6–9 tr. 6–8; bài gốc fit toàn tập `2004–2020` nên không có `unseen` test) | Học thứ hạng `1..K` (`1` = nhiều lượt nhất, đồng hạng theo chữ cái) **chỉ trên tập `fit` đã xác minh**; gán nhãn chưa gặp ở `test` bằng **`max_rank + 1`** (đầu rìa ít gặp, tránh lỗi sập biên `unseen = 0` va chạm với `rank = 1` đã phân tích ở Mục 6). Giữ nguyên mã `"NA"` của Namibia. |
| **Phân chia dữ liệu đánh giá** | Bài gốc fit toàn tập `2004–2020`, không tách tập test tương lai | Áp dụng đúng 2 kỳ đánh giá và QC113 của V2: **Phase I** (`fit 2004–2016`, `test 2019–2020`) và **Phase II** (`fit 2004–2018`, `test 2021–2023`). |
| **Đơn vị mục tiêu** | `FinishTime` | Train theo **giây**, chấm lỗi (`MAE, RMSE, Bias, P90, Eq-Race MAE, seed_sd`) theo **phút**. |

### 1.2. Khác biệt đầu vào giữa $C_0$, $C_1$ và $C_2$

* **$C_0$ (`RF_Thuany`, theo Thuany 2025):** `gender (0/1)`, `ageband`, `countryiso_rank`, `location_id_rank` (`4` biến).
* **$C_1$ (Phần mở rộng của nhóm):** `4` biến nền của $C_0$ + **`swimtime`** (`5` biến).
* **$C_2$ (Phần mở rộng của nhóm):** `4` biến nền của $C_0$ + **`swimtime` + `biketime`** (`6` biến).
* $C_1, C_2$ dùng cùng cấu hình RF 400 cây (3 seeds) và quy tắc `max_rank + 1` học trên tập `fit`.

### 1.3. Kiểm kê tỷ lệ nhãn `unseen` (`rank_audit.csv`)

| Kỳ đánh giá | Biến | Nhãn duy nhất (`fit`) | Giá trị `unseen` | Lượt `unseen` / Tổng lượt test (`%`) | Số giải chứa `unseen` / Tổng giải |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Phase I** (`2019–2020`) | `countryiso` | `228` | `229` | `51 / 125,912` (`0.04%`) | `19 / 127` |
| **Phase I** (`2019–2020`) | `location_id` | `134` | `135` | `46,168 / 125,912` (`36.67%`) | `48 / 127` |
| **Phase II** (`2021–2023`) | `countryiso` | `235` | `236` | `892 / 329,366` (`0.27%`) | `61 / 258` |
| **Phase II** (`2021–2023`) | `location_id` | `173` | `174` | `117,120 / 329,366` (`35.56%`) | `103 / 258` |

*(So với dùng `eventlocation` nguyên văn trước đây — `38.40%` ở Phase I và **`100.00%`** ở Phase II do đổi viết hoa/thường `IRONMAN` $\to$ `Ironman` — việc chuẩn hóa `location_id` giúp kéo tỷ lệ unseen Phase II từ `100.00%` xuống `35.56%` và gộp `IRONMAN 70.3 Augusta` + `Ironman 70.3 Augusta` về đúng `us-ga-augusta`.)*

---

## 2. Kiểm tra khớp mẫu với V2

Tập `test` của hai kỳ giữ **100% nguyên vẹn danh sách `resultid` và SHA-256 khóa của V2** (`tables_rq1_final.csv`, `ci_dmae_final.csv`), trong khi tập `fit` lọc `status == "verified"` (loại duy nhất `raceid=91` Port Macquarie 2011 có `871` dòng rỗng `location_id`, tương đương `0.12%–0.18%` tập fit):
* **Phase I:** `n_fit = 494,618` (`439` giải `verified`), `n_test = 125,912` (`127` giải), `id_sha256 = 5fa6eecef84a25bcced78e5e99ac528ca45f3b4ea53047b5a28e517a43f8d56b`.
* **Phase II:** `n_fit = 696,396` (`642` giải `verified`), `n_test = 329,366` (`258` giải), `id_sha256 = 1768a6cff9155648d155f82e9ba0d67ec494e12c63e533fe8f5989fb97372893`.

---

## 3. Kết quả 3-seed `RF_Thuany` (`location_id`, `max_rank + 1`) — RQ1

### 3.1. Bảng chỉ số tổng hợp 3 seeds (`42, 2026, 31415`, đơn vị: phút — `metrics_thuany.csv`)

| Kỳ | Mốc | $N_{\text{fit}}$ (Giải) | $N_{\text{test}}$ (Giải) | MAE | `seed_sd` | RMSE | Bias ($\hat{Y}-Y$) | $P_{90}$ | Eq-Race MAE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Phase I** (`2019–2020`) | **$C_0$** | `494,618` (`439`) | `125,912` (`127`) | **40.96** | `0.080` | 51.44 | $+6.40$ | 85.15 | 41.59 |
| **Phase I** (`2019–2020`) | **$C_1$** | `494,618` (`439`) | `125,912` (`127`) | **32.67** | `0.056` | 41.39 | $+6.58$ | 68.01 | 33.59 |
| **Phase I** (`2019–2020`) | **$C_2$** | `494,618` (`439`) | `125,912` (`127`) | **15.86** | `0.004` | 20.69 | $+2.03$ | 34.23 | 15.53 |
| **Phase II** (`2021–2023`) | **$C_0$** | `696,396` (`642`) | `329,366` (`258`) | **45.79** | `0.040` | 57.37 | $+2.30$ | 94.56 | 45.71 |
| **Phase II** (`2021–2023`) | **$C_1$** | `696,396` (`642`) | `329,366` (`258`) | **36.89** | `0.013` | 46.92 | $+4.34$ | 75.80 | 37.20 |
| **Phase II** (`2021–2023`) | **$C_2$** | `696,396` (`642`) | `329,366` (`258`) | **16.04** | `0.010` | 21.30 | $-0.82$ | 33.94 | 16.32 |

*(Chi tiết từng seed riêng biệt được lưu trong `metrics_by_seed_thuany.csv`.)*

### 3.2. Mức giảm sai số qua các mốc (`checkpoint_deltas_thuany.csv`)

| Kỳ | Bước chuyển mốc | MAE đầu $\to$ MAE sau (phút) | Thay đổi ($\Delta$ phút) | % giảm lỗi |
| :--- | :--- | :---: | ---: | ---: |
| **Phase I** | $C_0 \to C_1$ (thêm `SwimTime`) | `40.96` $\to$ `32.67` | **$-8.28$ phút** | $-20.22\%$ |
| **Phase I** | $C_1 \to C_2$ (thêm `BikeTime`) | `32.67` $\to$ `15.86` | **$-16.82$ phút** | $-51.46\%$ |
| **Phase I** | $C_0 \to C_2$ (cộng dồn cả 2 chặng) | `40.96` $\to$ `15.86` | **$-25.10$ phút** | $-61.28\%$ |
| **Phase II** | $C_0 \to C_1$ (thêm `SwimTime`) | `45.79` $\to$ `36.89` | **$-8.90$ phút** | $-19.44\%$ |
| **Phase II** | $C_1 \to C_2$ (thêm `BikeTime`) | `36.89` $\to$ `16.04` | **$-20.86$ phút** | $-56.53\%$ |
| **Phase II** | $C_0 \to C_2$ (cộng dồn cả 2 chặng) | `45.79` $\to$ `16.04` | **$-29.76$ phút** | $-64.98\%$ |

---

## 4. Kết quả phân tầng theo địa điểm — RQ2 (`rq2_tiers_thuany.csv`)

Phân tầng theo đúng bảng `location_tiers.csv` (`location_map_lock codex-v13-20261202.2`). Riêng giải `raceid=980` (*2023 Ironman 70.3 Lahti*, `6,047` lượt, `status = chưa xác minh`) được tách riêng vào `unverified` và loại khỏi `verified_overall` của RQ2 đúng theo hướng dẫn nhóm:

| Kỳ | Mốc | `seen_fit` MAE (`N`, Giải) | `calibration_only` MAE (`N`, Giải) | `new` MAE (`N`, Giải) | `verified_overall` MAE (`N`, Giải) | `unverified` MAE (`N`, Giải) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **I** | **$C_0$** | **37.05** (`79,744`, `79`) | **46.88** (`30,071`, `31`) | **49.24** (`16,097`, `17`) | **40.96** (`125,912`, `127`) | — |
| **I** | **$C_1$** | **30.87** (`79,744`, `79`) | **35.66** (`30,071`, `31`) | **36.05** (`16,097`, `17`) | **32.67** (`125,912`, `127`) | — |
| **I** | **$C_2$** | **14.34** (`79,744`, `79`) | **20.21** (`30,071`, `31`) | **15.26** (`16,097`, `17`) | **15.86** (`125,912`, `127`) | — |
| **II** | **$C_0$** | **42.94** (`206,199`, `154`) | **52.02** (`24,154`, `18`) | **50.39** (`92,966`, `85`) | **45.76** (`323,319`, `257`) | `47.57` (`6,047`, `1`) |
| **II** | **$C_1$** | **34.17** (`206,199`, `154`) | **36.93** (`24,154`, `18`) | **43.20** (`92,966`, `85`) | **36.98** (`323,319`, `257`) | `32.46` (`6,047`, `1`) |
| **II** | **$C_2$** | **15.89** (`206,199`, `154`) | **15.38** (`24,154`, `18`) | **16.84** (`92,966`, `85`) | **16.12** (`323,319`, `257`) | `11.36` (`6,047`, `1`) |

**Nhận xét RQ2:** Ở $C_0$ và $C_1$, hai nhóm địa điểm mới (`calibration_only` và `new`) bị thiên lệch dương rất rõ (`Bias` $+13.12$ đến $+26.68$ phút, MAE cao hơn `seen_fit` từ `+5` đến `+12` phút) do quy tắc `max_rank + 1` với cây chưa ràng buộc độ sâu dồn địa điểm chưa gặp về rìa giải hiếm nhất; nhưng ngay khi có đủ thông tin hai chặng ở $C_2$, chênh lệch giữa `new` và `seen_fit` thu hẹp còn chưa tới **`1.0` phút** (`14.34` vs `15.26` ở Phase I; `15.89` vs `16.84` ở Phase II). Riêng ở Phase I $C_2$, nhóm `calibration_only` cao hơn `new` (`20.21` vs `15.26`) là do chứa giải `raceid=752 IRONMAN 70.3 World Championship` (`fr-nice`, `4,762` lượt, trung bình thực tế nhanh `338.17` phút) nằm ở `unseen` (`max_rank + 1 = 135`) nên bị dự báo chậm hơn `+35.99` phút (`MAE = 36.23` ở `seed=42`).

---

## 5. Đối chiếu tham chiếu tạm thời với V2 cũ trong repo (`comparison_vs_v2.csv`)

> **Cảnh báo điều kiện so sánh (bắt buộc lưu ý):** Các con số V2 trong [tables_rq1_final.csv](../IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/tables_rq1_final.csv) hiện là bản khóa cũ khác `RF_Thuany` ở **hai điều kiện cùng lúc**: (1) V2 cũ dùng **`eventlocation` nguyên văn** (`v2_location_feature = eventlocation_verbatim_locked`) thay vì `location_id`, và (2) tập `fit` của V2 cũ giữ cả `871` dòng chưa xác minh của `raceid=91` (`495,489` / `697,267`) thay vì lọc `verified` (`494,618` / `696,396`). Vì vậy, bảng dưới đây **chỉ dùng để tham chiếu tạm thời**, **không đủ căn cứ kết luận hơn/thua giữa các mô hình** (kể cả cặp Phase II $C_2$ `16.04` vs `LR 16.55` / `Hier 16.54`) cho tới khi V2 rerun trên `location_id` và tính 95% CI ghép cặp từ `predictions_thuany.parquet`.

| Kỳ | Mốc | `RF_Thuany` (`location_id`) | `B2` ($\Delta$) | `LR` ($\Delta$) | `RF_fixed` ($\Delta$) | `RF_tuned` ($\Delta$) | `CB_point` ($\Delta$) | `q50` ($\Delta$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **I** | **$C_0$** | **40.96** | 38.03 (`-2.93`) | 36.73 (`-4.23`) | 37.06 (`-3.89`) | **36.06** (`-4.89`) | 36.22 (`-4.74`) | 36.17 (`-4.79`) |
| **I** | **$C_1$** | **32.67** | 34.55 (`+1.87`) | 30.77 (`-1.91`) | 28.66 (`-4.02`) | 28.42 (`-4.25`) | 28.41 (`-4.26`) | **27.96** (`-4.71`) |
| **I** | **$C_2$** | **15.86** | 21.23 (`+5.37`) | 14.89 (`-0.97`) | 15.19 (`-0.67`) | 15.00 (`-0.86`) | 14.33 (`-1.52`) | **14.15** (`-1.71`) |
| **II** | **$C_0$** | **45.79** | 43.06 (`-2.74`) | 41.70 (`-4.10`) | 42.06 (`-3.73`) | **41.67** (`-4.13`) | 42.13 (`-3.66`) | 42.58 (`-3.21`) |
| **II** | **$C_1$** | **36.89** | 39.55 (`+2.66`) | 34.43 (`-2.47`) | 33.65 (`-3.25`) | **33.40** (`-3.50`) | 33.82 (`-3.07`) | 33.96 (`-2.94`) |
| **II** | **$C_2$** | **16.04** | 23.15 (`+7.11`) | 16.55 (`+0.51`) | 15.81 (`-0.22`) | **15.69** (`-0.34`) | 15.72 (`-0.32`) | 15.89 (`-0.15`) |

---

## 6. Kiểm chứng thực nghiệm tại $C_0$ (`c0_diagnostics.csv`) và $C_1$ (`c1_unseen_diagnostics.csv`)

### 6.1. Ablation tách biến tại $C_0$ trên cả `eventlocation` và `location_id` (`c0_diagnostics.csv`, `seed = 42`)

| Trường địa điểm | Biến thể tại $C_0$ | Phase I MAE (Bias) | Phase II MAE (Bias) |
| :--- | :--- | ---: | ---: |
| `eventlocation` | `max_rank + 1`, `depth=None, leaf=1` | 39.23 (`+3.04`) | 48.62 (`+11.41`) |
| `eventlocation` | `unseen = 0`, `depth=None, leaf=1` | 37.72 (`-0.44`) | 44.42 (`-8.85`) |
| `eventlocation` | `max_rank + 1`, **`depth=12, leaf=50`** | **36.80** (`+0.17`) | **42.27** (`-5.42`) |
| `eventlocation` | `unseen = 0`, `depth=12, leaf=50` | 36.86 (`-0.36`) | 42.48 (`-8.83`) |
| `eventlocation` | `max_rank + 1` + `eventyear`, mặc định | 38.20 (`+1.53`) | 47.78 (`+7.91`) |
| **`location_id`** | **`max_rank + 1`, `depth=None, leaf=1` (chính)** | **40.93** (`+6.42`) | **45.84** (`+2.36`) |
| `location_id` | `unseen = 0`, `depth=None, leaf=1` | 37.67 (`-2.13`) | 43.32 (`-8.56`) |
| `location_id` | `max_rank + 1`, **`depth=12, leaf=50`** | **36.81** (`+1.12`) | **42.11** (`-3.97`) |
| `location_id` | `unseen = 0`, `depth=12, leaf=50` | 36.85 (`-1.25`) | 42.19 (`-7.55`) |
| `location_id` | `max_rank + 1` + `eventyear`, mặc định | 41.24 (`+8.29`) | 45.21 (`-1.71`) |

### 6.2. Tái lập độ nhạy `unseen = 0` vs `max_rank + 1` tại $C_1$ (`c1_unseen_diagnostics.csv`, `seed = 42`)

| Trường địa điểm | Kỳ ($C_1$) | Quy tắc `unseen` | Tổng MAE (Bias) | `seen` MAE (Bias) | `unseen` MAE (Bias) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `eventlocation` (nguyên văn) | Phase I | `zero` (`0`) | **30.35** (`-2.12`) | `30.68` (`+0.50`) | `29.80` (`-6.34`) |
| `eventlocation` (nguyên văn) | Phase I | `max_rank_plus_1` (`136`) | **32.17** (`+4.84`) | `30.68` (`+0.50`) | `34.56` (`+11.79`) |
| `eventlocation` (nguyên văn) | **Phase II** | `zero` (`0`) | **49.11** (`+29.50`) | — (`0` dòng) | `49.11` (`+29.50`) |
| `eventlocation` (nguyên văn) | **Phase II** | `max_rank_plus_1` (`178`) | **36.97** (`+5.60`) | — (`0` dòng) | `36.97` (`+5.60`) |
| `location_id` (chuẩn hóa) | Phase I | `zero` (`0`) | **30.61** (`+1.57`) | `30.87` (`+1.37`) | `30.16` (`+1.92`) |
| `location_id` (chuẩn hóa) | Phase I | `max_rank_plus_1` (`135`) | **32.69** (`+6.61`) | `30.87` (`+1.37`) | `35.83` (`+15.66`) |
| `location_id` (chuẩn hóa) | **Phase II** | `zero` (`0`) | **40.00** (`+8.61`) | `34.14` (`-2.45`) | **`50.62`** (`+28.65`) |
| `location_id` (chuẩn hóa) | **Phase II** | `max_rank_plus_1` (`174`) | **36.91** (`+4.35`) | `34.12` (`-2.49`) | **`41.96`** (`+16.73`) |

### 6.3. Kết luận kỹ thuật khách quan rút ra từ hai bảng đối chứng
1. **Không có giá trị sentinel nào của `1D frequency rank` là tối ưu trên mọi kỳ — cả `0` lẫn `max_rank + 1` đều mang lỗi cấu trúc ở hai đầu rìa:**
   - Khi gán `unseen = 0`, cây buộc toàn bộ giải chưa gặp dùng chung nhánh với **`rank = 1`**. Ở Phase II `location_id`, `rank = 1` là `us-ga-augusta` (`N = 21,576`, bơi xuôi dòng trung bình chỉ `30.70` phút nhưng nhóm bơi `38–42` phút lại về đích `415.44` phút so với mức chung `358.72`), nên Phase II $C_1$ sập biên nặng (`unseen_MAE = 50.62`, `Bias = +28.65`, tổng `40.00` vs `36.91`). Ngược lại ở Phase I `location_id`, `rank = 1` là `us-ca-oceanside` (`N = 17,863`, `Swim = 38.47`, `Finish = 353.88`), vô tình rất gần trung bình tập unseen Phase I (`39.49 / 351.84`), nên `unseen = 0` lại có MAE thấp hơn `max_rank + 1` ở cả Phase I $C_0$ (`37.67` vs `40.93`) lẫn Phase I $C_1$ (`30.61` vs `32.69`).
   - Khi gán `max_rank + 1`, cây đẩy giải chưa gặp sang nhánh các giải **ít lượt nhất** (như `rank = 132 us-st-croix` `397.45` phút, `rank = 134 ae-dubai` `376.28` phút ở Phase I; `rank = 171 mp-saipan` `395.61`, `rank = 172 kr-jeju` `431.09` ở Phase II), tránh được thảm họa `Augusta` tại Phase II $C_1$ nhưng tạo bias dương ở Phase I $C_0/C_1$ (`+15.66` đến `+19.17` phút ở nhóm unseen). Vì vậy, dùng `max_rank + 1` là **quy ước bảo thủ ở rìa ít gặp** để không ghép giải mới vào top-1 địa điểm lớn nhất, không phải giải pháp loại bỏ được lỗi cơ bản của `1D frequency rank` khi tỷ lệ OOD unseen ~`36%`.
2. **Overfitting của RF mặc định (`max_depth=None, min_samples_leaf=1`) khuếch đại mạnh sai số rìa ở $C_0$:** Trên chính `location_id`, chỉ riêng việc giới hạn độ sâu (`depth=12, leaf=50`) giúp giảm MAE $C_0$ từ `40.93 -> 36.81` (`-4.12` phút) ở Phase I và `45.84 -> 42.11` (`-3.73` phút) ở Phase II, đồng thời làm `max_rank + 1` và `unseen = 0` hội tụ sát nhau (`36.81` vs `36.85`; `42.11` vs `42.19`) do lá cây không còn ghi nhớ riêng các giải nhỏ 1–41 dòng ở đuôi rank.
3. **Tái lập chính xác con số `36.97` phút:** `c1_unseen_diagnostics.csv` tái lập `36.9710` phút (`Bias = +5.60`) ở Phase II $C_1$ (`eventlocation`, `max_rank + 1`) so với `49.1112` phút (`Bias = +29.50`) khi `unseen = 0`.
4. **Phạm vi thực nghiệm tách biến:** Ablation đơn biến đầy đủ được thực hiện tại $C_0$ (`20` tổ hợp) và $C_1$ (`8` tổ hợp) trên `seed = 42`; tại $C_2$ chưa chạy lại ablation riêng vì sai số `3-seed` (`15.86` và `16.04` phút) đã hội tụ ổn định giữa `seen` và `new`.

---

## 7. Danh sách tệp bàn giao & Kiểm tra không cần dữ liệu ngoài

* `thuany_baseline/run_thuany_baseline.py`: Script chạy chính (`--location-col location_id`, `--unseen-mode max_rank_plus_1`, 3 seeds `42, 2026, 31415`), hỗ trợ `--n-jobs`, `--reuse-existing`, `--refresh-comparison` (cập nhật nhanh `comparison_vs_v2.csv` khi V2 cập nhật kết quả mới, không cần train lại hay `data/dao/`), và `--validate-only` (xác minh toàn bộ CSV và `config_thuany.json` mà không cần `data/dao/`).
* `thuany_baseline/run_c0_diagnostics.py` & `c0_diagnostics.csv`: Ablation tại $C_0$ trên cả `eventlocation` nguyên văn và `location_id` (`unseen=0` vs `max_rank+1`, `depth=12/leaf=50`, `+ eventyear`).
* `thuany_baseline/run_c1_diagnostics.py` & `c1_unseen_diagnostics.csv`: Ablation tại $C_1$ trên cả `eventlocation` nguyên văn và `location_id`.
* `thuany_baseline/config_thuany.json`: Cấu hình đầy đủ và lock version `codex-v13-20261202.2`.
* `thuany_baseline/metrics_thuany.csv` & `metrics_by_seed_thuany.csv`: Điểm 3-seed tổng hợp và chi tiết 18 tổ hợp từng seed.
* `thuany_baseline/rq2_tiers_thuany.csv`: Điểm 3-seed theo tầng `seen_fit`, `calibration_only`, `new`, `verified_overall`, và tách riêng `unverified`.
* `thuany_baseline/checkpoint_deltas_thuany.csv`, `comparison_vs_v2.csv`, `rank_audit.csv`.
* `thuany_baseline/predictions_thuany.parquet` *(`4,097,502` dòng, `20.61 MB` — đã commit kèm ngoại lệ `.gitignore`)*: Dự báo từng lượt cho đủ 3 seeds $\times$ 2 kỳ $\times$ 3 mốc để ghép tính 95% CI với V2 sau khi V2 chạy lại theo `location_id`.

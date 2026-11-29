# IRONMAN 70.3 · Nhánh 2 · Báo cáo v2

Bản cập nhật của `nhanh2_v1` (nhóm Khuê làm kết quả chính). Số tính bằng phút trừ khi ghi khác. Đường dẫn là đường dẫn tương đối trong gói: bảng ở `tables/`, hình ở `figs/`, code ở `code/`, hướng dẫn chạy ở `README_RUN.md`, thay đổi so với v1 ở `CHANGELOG.md`.

**Nhãn nguồn.** **[Khuê]** lấy nguyên từ gói Khuê. **[KT]** tôi tính lại hoặc đối chiếu độc lập. **[MỚI]** thí nghiệm bổ sung của nhánh 2, không thay bảng gốc của Khuê. Tập test của Khuê đã được xem trước đó nên kiểm tra lại chỉ xác nhận tái lập, không biến nó thành đánh giá độc lập.

## 0. Ba phạm vi số liệu và đối chiếu mẫu

| Con số | Phạm vi | Ý nghĩa và bằng chứng |
|---|---|---|
| **7.284.448** | Số **dòng dự báo** trong `predictions.parquet` | 32 tổ hợp kỳ × mốc × mô hình. Mỗi kỳ có 16 tổ hợp (B0 ×3 mốc, B1 ×1 mốc, B2, LR, RF, CatBoost_ref ×3 mốc), vậy 16 × (125.912 + 329.366) = 7.284.448. Một dòng là một lượt thi × một mô hình × một mốc, nên đây **không** phải số lượt thi (`tables/t00b_scope_numbers.csv`). |
| **1.152.658** | Số **ID** trong `cohort_manifest.parquet` | Toàn bộ cohort đủ điều kiện (Age-Group, M/F, nhóm tuổi 18–24 đến 70–74, SwimTime/BikeTime/FinishTime hữu hạn và dương), **mọi vai trò**. Kỳ I: fit 495.489, test 125.912, unused 531.257. Kỳ II: fit 697.267, test 329.366, unused 125.912 (năm 2019–2020, là calibration của kỳ II), `excluded_total` 113. Dựng lại từ `data_dao` ra đúng tập ID này [KT]. |
| **125.912 lượt / 127 giải** (kỳ I) và **329.366 lượt / 258 giải** (kỳ II) | **Mẫu test** | Đây là mẫu dùng cho mọi MAE/RMSE, ΔMAE và khoảng dự báo. 113 lượt `excluded_total` không nằm trong test kỳ II. |

Bảng kiểm theo kỳ × mốc × mô hình (`tables/t00_sample_reconciliation.csv`, [KT]): cả 32 tổ hợp có số dòng = số khóa lượt thi duy nhất = số lượt khớp manifest với vai trò test = số test kỳ vọng (125.912 hoặc 329.366), và số lượt chung giữa ba mốc cũng bằng đúng số đó. Vì vậy **mẫu giao ba mốc trùng mẫu test gốc của Khuê**; không có phân tích nào trong báo cáo này dùng mẫu nhỏ hơn. Một vận động viên có thể thi nhiều giải, nên khóa là cấp lượt thi (`resultid`); `athleteid` chưa được xác nhận là khóa cá nhân [báo], do đó bootstrap lấy lại nguyên giải chứ không theo cá nhân.

Tính lại MAE, RMSE, bias và P90 của cả 32 tổ hợp khớp `all_models.csv`: lệch tối đa khoảng 7×10⁻¹⁵ phút (`t01`). Dự báo và nhãn trong parquet tính bằng **giây**; mọi chỉ số chia cho 60 đúng một lần để ra phút (`code/s01_verify.py`). Nguồn kết quả: dự báo điểm = file gốc của Khuê [Khuê]; CatBoost_ref nạp lại từ sáu file `.cbm` khớp đến 5×10⁻⁹ giây (`t02`) [KT]; B2 dựng lại từ tập fit theo quy tắc của Khuê khớp (`t02b`) [KT]; khoảng dự báo và q50 là chạy mới [MỚI].

## 1. M-RQ1: thêm thông tin bơi và đạp

**Quy ước.** ΔMAE = MAE(mới) − MAE(cũ), ghép cặp theo từng lượt thi (cùng `resultid`), âm nghĩa là sai số giảm. **CI 95% áp dụng cho ΔMAE** (chênh lệch MAE ghép cặp), tính bằng bootstrap 10.000 lần lấy lại nguyên giải trong từng năm. CI không áp dụng cho MAE hay RMSE riêng lẻ, không phản ánh dao động giữa các seed (chỉ có seed 42), và không phải khoảng dự báo của một lượt thi.

**B2 cùng mốc, sử dụng thông tin chặng đến mốc đó.** Đầu vào thực tế của B2: giới, nhóm tuổi và tổng thời gian chặng đã biết S_t (bằng 0 trước giải, SwimTime sau bơi, SwimTime + BikeTime sau đạp). Dự báo = S_t + trung vị lịch sử của (FinishTime − S_t) trong tập fit theo giới × nhóm tuổi; nhóm dưới 30 lượt lùi về giới, rồi về toàn tập fit. B2 không dùng quốc gia, địa điểm hay năm; trước giải B2 trùng B1. Đã dựng lại độc lập từ tập fit và khớp dự báo của Khuê (`t02b`) [KT].

**MAE / RMSE theo mốc (phút)**, mẫu test chung (kỳ I: 125.912 lượt, 127 giải; kỳ II: 329.366 lượt, 258 giải), `t03`:

| Kỳ | Mô hình | Trước giải (MAE / RMSE) | Sau bơi | Sau đạp |
|---|---|---|---|---|
| Kỳ I | B2 cùng mốc | 38,03 / 47,94 | 34,55 / 43,59 | 21,23 / 27,20 |
| Kỳ I | LR | 36,73 / 45,78 | 30,77 / 39,60 | 14,89 / 19,31 |
| Kỳ I | RF | 37,06 / 46,73 | 28,66 / 36,48 | 15,19 / 19,92 |
| Kỳ I | CatBoost_ref | 36,37 / 45,63 | 28,43 / 35,96 | 14,79 / 19,26 |
| Kỳ II | B2 cùng mốc | 43,06 / 54,31 | 39,55 / 50,14 | 23,15 / 30,03 |
| Kỳ II | LR | 41,70 / 51,86 | 34,43 / 44,12 | 16,55 / 22,53 |
| Kỳ II | RF | 42,06 / 52,70 | 33,65 / 43,50 | 15,81 / 21,04 |
| Kỳ II | CatBoost_ref | 41,72 / 52,24 | 33,45 / 43,17 | 15,79 / 21,02 |

Biểu đồ chính: `figs/fig1_mae_three_checkpoints.png` (mô hình và B2 qua ba mốc). Hai ý được tách riêng:

### 1a. Mức giảm khi thêm thông tin chặng (`t04`, `figs/fig2_reduction_by_step.png`)

| Kỳ | Mô hình | Bước | MAE trước | MAE sau | Giảm MAE (phút) | Giảm tương đối | CI 95% của ΔMAE (sau − trước) | Giảm RMSE (phút) |
|---|---|---|---|---|---|---|---|---|
| I | B2 cùng mốc | Trước giải → Sau bơi | 38,03 | 34,55 | 3,48 | 9,2% | [-3,83; -3,13] | 4,35 |
| I | B2 cùng mốc | Sau bơi → Sau đạp | 34,55 | 21,23 | 13,32 | 38,5% | [-14,21; -12,29] | 16,39 |
| I | B2 cùng mốc | Trước giải → Sau đạp | 38,03 | 21,23 | 16,80 | 44,2% | [-17,71; -15,73] | 20,74 |
| I | LR | Trước giải → Sau bơi | 36,73 | 30,77 | 5,96 | 16,2% | [-7,59; -3,72] | 6,18 |
| I | LR | Sau bơi → Sau đạp | 30,77 | 14,89 | 15,88 | 51,6% | [-19,05; -12,97] | 20,29 |
| I | LR | Trước giải → Sau đạp | 36,73 | 14,89 | 21,84 | 59,5% | [-23,65; -19,48] | 26,47 |
| I | RF | Trước giải → Sau bơi | 37,06 | 28,66 | 8,40 | 22,7% | [-9,45; -7,29] | 10,25 |
| I | RF | Sau bơi → Sau đạp | 28,66 | 15,19 | 13,47 | 47,0% | [-15,17; -11,32] | 16,56 |
| I | RF | Trước giải → Sau đạp | 37,06 | 15,19 | 21,87 | 59,0% | [-23,56; -19,69] | 26,81 |
| I | CatBoost_ref | Trước giải → Sau bơi | 36,37 | 28,43 | 7,94 | 21,8% | [-8,77; -7,06] | 9,67 |
| I | CatBoost_ref | Sau bơi → Sau đạp | 28,43 | 14,79 | 13,64 | 48,0% | [-15,18; -11,56] | 16,70 |
| I | CatBoost_ref | Trước giải → Sau đạp | 36,37 | 14,79 | 21,58 | 59,3% | [-23,20; -19,35] | 26,36 |
| II | B2 cùng mốc | Trước giải → Sau bơi | 43,06 | 39,55 | 3,50 | 8,1% | [-3,75; -3,25] | 4,17 |
| II | B2 cùng mốc | Sau bơi → Sau đạp | 39,55 | 23,15 | 16,40 | 41,5% | [-17,09; -15,77] | 20,12 |
| II | B2 cùng mốc | Trước giải → Sau đạp | 43,06 | 23,15 | 19,91 | 46,2% | [-20,55; -19,30] | 24,29 |
| II | LR | Trước giải → Sau bơi | 41,70 | 34,43 | 7,27 | 17,4% | [-8,30; -6,15] | 7,74 |
| II | LR | Sau bơi → Sau đạp | 34,43 | 16,55 | 17,88 | 51,9% | [-19,24; -16,69] | 21,60 |
| II | LR | Trước giải → Sau đạp | 41,70 | 16,55 | 25,15 | 60,3% | [-26,26; -24,12] | 29,34 |
| II | RF | Trước giải → Sau bơi | 42,06 | 33,65 | 8,42 | 20,0% | [-9,32; -7,46] | 9,20 |
| II | RF | Sau bơi → Sau đạp | 33,65 | 15,81 | 17,83 | 53,0% | [-19,00; -16,77] | 22,46 |
| II | RF | Trước giải → Sau đạp | 42,06 | 15,81 | 26,25 | 62,4% | [-27,10; -25,45] | 31,66 |
| II | CatBoost_ref | Trước giải → Sau bơi | 41,72 | 33,45 | 8,27 | 19,8% | [-9,13; -7,34] | 9,07 |
| II | CatBoost_ref | Sau bơi → Sau đạp | 33,45 | 15,79 | 17,67 | 52,8% | [-18,76; -16,66] | 22,15 |
| II | CatBoost_ref | Trước giải → Sau đạp | 41,72 | 15,79 | 25,93 | 62,2% | [-26,75; -25,16] | 31,22 |

Cả 24 CI của ΔMAE ở bảng này loại trừ 0. Với RF, thêm bơi giảm MAE 8,40 (kỳ I) và 8,42 (kỳ II); thêm đạp giảm tiếp 13,47 và 17,83; tổng trước giải → sau đạp giảm 21,87 (59,0%) và 26,25 (62,4%). Các số RF này trùng số "thăm dò" ghi trong kế hoạch V01–V40, nay được xác nhận [KT] trên chính dự báo của Khuê. Giảm RMSE cùng hướng.

### 1b. Mức mô hình hơn B2 tại cùng mốc (`t05`, `figs/fig2b_model_vs_B2_same_checkpoint.png`)

| Kỳ | Mốc | Mô hình | MAE mô hình | MAE B2 cùng mốc | ΔMAE (mô hình − B2) | CI 95% | Hơn B2 (% MAE của B2) | ΔRMSE |
|---|---|---|---|---|---|---|---|---|
| I | Trước giải | LR | 36,73 | 38,03 | -1,30 | [-2,25; -0,36] | 3,4% | -2,16 |
| I | Sau bơi | LR | 30,77 | 34,55 | -3,78 | [-5,70; -1,16] | 10,9% | -3,99 |
| I | Sau đạp | LR | 14,89 | 21,23 | -6,34 | [-7,45; -5,12] | 29,9% | -7,89 |
| I | Trước giải | RF | 37,06 | 38,03 | -0,97 | [-1,50; -0,45] | 2,5% | -1,20 |
| I | Sau bơi | RF | 28,66 | 34,55 | -5,89 | [-6,72; -5,02] | 17,0% | -7,11 |
| I | Sau đạp | RF | 15,19 | 21,23 | -6,04 | [-6,96; -5,00] | 28,4% | -7,28 |
| I | Trước giải | CatBoost_ref | 36,37 | 38,03 | -1,66 | [-2,35; -1,00] | 4,4% | -2,31 |
| I | Sau bơi | CatBoost_ref | 28,43 | 34,55 | -6,11 | [-6,97; -5,24] | 17,7% | -7,63 |
| I | Sau đạp | CatBoost_ref | 14,79 | 21,23 | -6,44 | [-7,42; -5,39] | 30,3% | -7,94 |
| II | Trước giải | LR | 41,70 | 43,06 | -1,36 | [-1,95; -0,76] | 3,2% | -2,45 |
| II | Sau bơi | LR | 34,43 | 39,55 | -5,13 | [-6,21; -3,93] | 13,0% | -6,02 |
| II | Sau đạp | LR | 16,55 | 23,15 | -6,60 | [-7,56; -5,39] | 28,5% | -7,50 |
| II | Trước giải | RF | 42,06 | 43,06 | -1,00 | [-1,39; -0,59] | 2,3% | -1,61 |
| II | Sau bơi | RF | 33,65 | 39,55 | -5,91 | [-6,74; -5,01] | 14,9% | -6,64 |
| II | Sau đạp | RF | 15,81 | 23,15 | -7,34 | [-7,84; -6,82] | 31,7% | -8,98 |
| II | Trước giải | CatBoost_ref | 41,72 | 43,06 | -1,34 | [-1,71; -0,96] | 3,1% | -2,07 |
| II | Sau bơi | CatBoost_ref | 33,45 | 39,55 | -6,10 | [-6,91; -5,23] | 15,4% | -6,97 |
| II | Sau đạp | CatBoost_ref | 15,79 | 23,15 | -7,36 | [-7,87; -6,84] | 31,8% | -9,00 |

**18/18 CI của chênh lệch MAE giữa LR, RF, CatBoost_ref và B2 cùng mốc loại trừ 0** (cột `ci_excludes_0` trong `t05`). Bản v1 viết "hầu hết ô" và coi LR sau bơi kỳ I là ngoại lệ về CI; cả hai câu đó sai với số liệu và đã bỏ. Khi cùng biết thông tin chặng, mô hình hơn B2: trước giải 0,97–1,66 (kỳ I) và 1,00–1,36 (kỳ II); sau bơi 3,78–6,11 và 5,13–6,10; sau đạp 6,04–6,44 và 6,60–7,36, tức 28,5–31,8% MAE của B2. LR sau bơi kỳ I có CI rộng ([−5,70; −1,16] theo bản v1) nhưng vẫn loại trừ 0; điểm đáng chú ý của ô này là mức chênh giữa các thuật toán, xem mục 2.

### 1c. Theo năm, giới và nhóm tuổi (`t07`, `t09`; cỡ mẫu từng nhóm trong bảng)

- **Theo năm.** Hướng giảm nhất quán: RF trước giải → sau đạp ở kỳ II giảm 26,24 (2021; 93.835 lượt, 77 giải), 26,23 (2022; 121.147 lượt, 94 giải), 26,28 (2023; 114.384 lượt, 87 giải). Ở kỳ I, 114.369/125.912 lượt (90,8%) thuộc năm 2019; năm 2020 chỉ có 11.543 lượt, 19 giải.
- **Theo giới.** Cùng hướng ở cả hai giới (RF kỳ II giảm 26,44 ở nam, n = 251.835; 25,64 ở nữ, n = 77.531).
- **Theo nhóm tuổi.** Mức giảm khi thêm bơi nhỏ dần theo tuổi (RF kỳ II, trước giải → sau bơi: 10,29 ở nhóm 18-24, n = 13.399; 2,64 ở nhóm 65-69, n = 3.914) rồi đổi dấu ở nhóm 70-74.

### 1d. Phát hiện ở nhóm tuổi mã `70` (nhóm tuổi 70-74, AgeBand = 70), kỳ II

Ánh xạ mã sang nhãn: `70` ↔ `70-74` (`tables/ageband_label_map.csv`). Ở kỳ II, MAE của RF **tăng** từ 39,66 lên 44,31 khi thêm thời gian bơi (ΔMAE +4,64; n = 1.115 lượt, 218 giải). Kiểm tra bổ sung (`t20`, `t20b`, `t20c`, `t20d`) [MỚI]:

| Mô hình | Bước | n lượt | n giải | MAE trước | MAE sau | ΔMAE (sau − trước) | CI 95% | Bias trước | Bias sau |
|---|---|---|---|---|---|---|---|---|---|
| B2 | Trước giải → Sau bơi | 1.115 | 218 | 40,04 | 37,67 | -2,37 | [-2,90; -1,80] | -8,0 | -10,1 |
| B2 | Sau bơi → Sau đạp | 1.115 | 218 | 37,67 | 23,76 | -13,92 | [-15,13; -12,73] | -10,1 | -8,6 |
| B2 | Trước giải → Sau đạp | 1.115 | 218 | 40,04 | 23,76 | -16,29 | [-17,62; -15,02] | -8,0 | -8,6 |
| LR | Trước giải → Sau bơi | 1.115 | 218 | 49,68 | 45,51 | -4,17 | [-8,00; 0,17] | -38,4 | -35,8 |
| LR | Sau bơi → Sau đạp | 1.115 | 218 | 45,51 | 21,22 | -24,29 | [-27,72; -21,00] | -35,8 | -10,3 |
| LR | Trước giải → Sau đạp | 1.115 | 218 | 49,68 | 21,22 | -28,46 | [-31,15; -25,68] | -38,4 | -10,3 |
| RF | Trước giải → Sau bơi | 1.115 | 218 | 39,66 | 44,31 | 4,64 | [2,31; 7,04] | -6,5 | -34,2 |
| RF | Sau bơi → Sau đạp | 1.115 | 218 | 44,31 | 22,61 | -21,69 | [-24,06; -19,26] | -34,2 | -16,6 |
| RF | Trước giải → Sau đạp | 1.115 | 218 | 39,66 | 22,61 | -17,05 | [-18,86; -15,17] | -6,5 | -16,6 |
| CatBoost_ref | Trước giải → Sau bơi | 1.115 | 218 | 41,50 | 40,77 | -0,73 | [-3,07; 1,84] | -19,6 | -28,2 |
| CatBoost_ref | Sau bơi → Sau đạp | 1.115 | 218 | 40,77 | 22,37 | -18,40 | [-20,67; -16,16] | -28,2 | -15,9 |
| CatBoost_ref | Trước giải → Sau đạp | 1.115 | 218 | 41,50 | 22,37 | -19,14 | [-21,17; -17,07] | -19,6 | -15,9 |

- **Không tập trung ở vài giải.** 218 giải có nhóm này, trung vị 4 lượt/giải, chỉ 6 giải có từ 20 lượt. Có 122 giải sai số tăng và 96 giải giảm; 57,2% số lượt xấu đi; 5 giải đóng góp nhiều nhất chiếm 21,9% phần sai số tăng, 10 giải chiếm 35,0%.
- **Xuất hiện ở cả ba năm** (+3,57 năm 2021; +6,60 năm 2022; +3,50 năm 2023) và **ở cả hai giới** (nữ +10,27; nam +3,42).
- **Xuất hiện ở LR, RF và CatBoost_ref** (bảng trên): cả ba dự báo thấp hơn thực tế rất nhiều khi biết thời gian bơi (bias RF −34,2 phút sau bơi so với −6,5 trước giải).
- **Là một xu hướng liên tục theo tuổi** chứ không chỉ riêng nhóm này: mức giảm MAE khi thêm bơi nhỏ dần từ 10,29 (nhóm 18) xuống 2,64 (nhóm 65) rồi thành −4,64 (nhóm 70) (`t20d`). Ở kỳ I nhóm 70-74 vẫn giảm (3,11; n = 227).
- Dữ kiện mô tả: nhóm này chỉ có 1.084 lượt trong tập fit kỳ II (`t20e_*`). **Nguyên nhân chưa xác định**; chưa kiểm cỡ mẫu fit, ngoại suy theo tuổi hay khác biệt hành vi giữa các nguồn. Giữ ở mức phát hiện phân nhóm.

## 2. Bảng 2 cũ (LR, RF) và 2 mới (CatBoost điểm, CatBoost Quantile q50)

**Bảng kiểm đầu vào** (`t21_model_audit.csv`, `t21b_model_audit_checks.csv`, đều đạt):

| Hạng mục | LR [Khuê] | RF [Khuê] | CatBoost điểm [Khuê] | CatBoost Quantile q50 [MỚI] |
|---|---|---|---|---|
| Tập fit | manifest `fit`: kỳ I 495.489 (2004–2016); kỳ II 697.267 (2004–2018), cùng ở cả bốn mô hình | giống | giống | giống |
| Tập test | manifest `test`: 125.912 / 329.366; **tập ID test trùng nhau ở cả bốn mô hình và manifest** (6/6 tổ hợp kỳ × mốc) | giống | giống | giống |
| Đầu vào | giới, AgeBand, quốc gia, địa điểm (**tên thô**), năm; sau bơi thêm SwimTime; sau đạp thêm BikeTime | giống | giống (danh sách đặc trưng của `.cbm` trùng đặc tả q50) | giống |
| Target | FinishTime tổng (giây), chấm theo phút | giống | giống | giống |
| Tiền xử lý | one-hot + chuẩn hóa số | giống LR | danh mục xử lý trực tiếp (one-hot vì ≤ 255 mức), số giữ nguyên | như CatBoost điểm |
| Thuật toán | hồi quy tuyến tính | 200 cây, độ sâu 12, lá ≥ 50, seed 42 | 120 vòng, độ sâu 6, lr 0,08, L2 3, loss RMSE | cùng tham số, loss Quantile α = 0,5, seed 42 |

**Khác biệt thực tế:** (i) loss: q50 học trung vị có điều kiện, CatBoost điểm học trung bình; (ii) q50 chạy `thread_count` = 1, Khuê dùng 6 luồng; (iii) phiên bản thư viện khác bản Khuê khai báo (pandas 3.0.6 so với 2.2.3; scikit-learn 1.9.1 so với 1.8.0; numpy 2.5.4 so với 2.3.5), nhưng refit LR và CatBoost F3 tái tạo đúng dự báo của Khuê ở cả 6 tổ hợp kỳ × mốc (`t10`); **RF không được refit**, chỉ dùng dự báo gốc. Mọi cặp được ghép theo khóa `resultid` và kiểm bằng `assert` trước khi tính chênh lệch (`code/s08_intervals.py`).

**Phạm vi:** CatBoost của nhánh Khuê dùng cấu hình **cố định, chưa tuning** và **một seed (42)**. Kết quả q50 ở đây là **đánh giá dự báo điểm** của q50; chất lượng khoảng q10–q90 và q05–q95 được đánh giá riêng ở mục 4.

**MAE / RMSE / bias / P90 (phút)** (`t17`):

| Kỳ | Mốc | LR (MAE / RMSE / bias / P90) | RF (MAE / RMSE / bias / P90) | CatBoost điểm (MAE / RMSE / bias / P90) | CatBoost Quantile q50 (MAE / RMSE / bias / P90) |
|---|---|---|---|---|---|
| I | Trước giải | 36,73 / 45,78 / 5,5 / 74,5 | 37,06 / 46,73 / -0,4 / 75,1 | 36,37 / 45,63 / 1,3 / 73,7 | 36,15 / 45,75 / -2,9 / 73,6 |
| I | Sau bơi | 30,77 / 39,60 / 7,2 / 61,7 | 28,66 / 36,48 / 0,9 / 57,5 | 28,43 / 35,96 / 2,1 / 56,9 | 27,97 / 36,01 / -2,0 / 57,0 |
| I | Sau đạp | 14,89 / 19,31 / 2,7 / 31,2 | 15,19 / 19,92 / 0,1 / 32,2 | 14,79 / 19,26 / 0,9 / 31,2 | 14,62 / 19,38 / -1,7 / 31,3 |
| II | Trước giải | 41,70 / 51,86 / -0,5 / 83,9 | 42,06 / 52,70 / -4,8 / 85,3 | 41,72 / 52,24 / -5,1 / 84,6 | 41,87 / 52,81 / -9,2 / 85,9 |
| II | Sau bơi | 34,43 / 44,12 / -0,5 / 68,9 | 33,65 / 43,50 / -4,7 / 68,8 | 33,45 / 43,17 / -4,4 / 68,1 | 33,56 / 43,84 / -8,6 / 70,3 |
| II | Sau đạp | 16,55 / 22,53 / -0,8 / 34,6 | 15,81 / 21,04 / -1,7 / 33,6 | 15,79 / 21,02 / -1,7 / 33,3 | 15,81 / 21,34 / -3,9 / 34,2 |

**ΔMAE theo cặp, CI 95% theo giải** (`t18`; A − B, âm nghĩa là A tốt hơn):

| Kỳ | Mốc | Cặp (A − B) | ΔMAE | CI 95% | CI loại trừ 0 | ΔRMSE |
|---|---|---|---|---|---|---|
| I | Trước giải | q50 - CB điểm | -0,22 | [-0,50; 0,10] | không | 0,12 |
| I | Trước giải | q50 - RF | -0,91 | [-1,28; -0,59] | có | -0,99 |
| I | Trước giải | q50 - LR | -0,58 | [-1,21; 0,03] | không | -0,03 |
| I | Trước giải | CB điểm - RF | -0,69 | [-1,13; -0,32] | có | -1,11 |
| I | Trước giải | CB điểm - LR | -0,36 | [-0,88; 0,13] | không | -0,15 |
| I | Trước giải | RF - LR | 0,33 | [-0,41; 1,12] | không | 0,96 |
| I | Sau bơi | q50 - CB điểm | -0,46 | [-0,73; -0,19] | có | 0,05 |
| I | Sau bơi | q50 - RF | -0,69 | [-1,05; -0,33] | có | -0,47 |
| I | Sau bơi | q50 - LR | -2,79 | [-5,30; -1,15] | có | -3,59 |
| I | Sau bơi | CB điểm - RF | -0,23 | [-0,60; 0,11] | không | -0,52 |
| I | Sau bơi | CB điểm - LR | -2,33 | [-4,76; -0,78] | có | -3,64 |
| I | Sau bơi | RF - LR | -2,11 | [-4,60; -0,42] | có | -3,12 |
| I | Sau đạp | q50 - CB điểm | -0,17 | [-0,46; 0,08] | không | 0,12 |
| I | Sau đạp | q50 - RF | -0,57 | [-0,90; -0,30] | có | -0,54 |
| I | Sau đạp | q50 - LR | -0,27 | [-0,78; 0,19] | không | 0,08 |
| I | Sau đạp | CB điểm - RF | -0,40 | [-0,59; -0,22] | có | -0,66 |
| I | Sau đạp | CB điểm - LR | -0,10 | [-0,40; 0,20] | không | -0,04 |
| I | Sau đạp | RF - LR | 0,30 | [-0,08; 0,68] | không | 0,62 |
| II | Trước giải | q50 - CB điểm | 0,14 | [-0,06; 0,34] | không | 0,56 |
| II | Trước giải | q50 - RF | -0,20 | [-0,45; 0,05] | không | 0,11 |
| II | Trước giải | q50 - LR | 0,17 | [-0,28; 0,61] | không | 0,94 |
| II | Trước giải | CB điểm - RF | -0,34 | [-0,50; -0,20] | có | -0,46 |
| II | Trước giải | CB điểm - LR | 0,02 | [-0,25; 0,29] | không | 0,38 |
| II | Trước giải | RF - LR | 0,36 | [0,03; 0,70] | có | 0,84 |
| II | Sau bơi | q50 - CB điểm | 0,11 | [-0,15; 0,36] | không | 0,67 |
| II | Sau bơi | q50 - RF | -0,09 | [-0,34; 0,17] | không | 0,34 |
| II | Sau bơi | q50 - LR | -0,87 | [-1,54; -0,26] | có | -0,28 |
| II | Sau bơi | CB điểm - RF | -0,19 | [-0,28; -0,11] | có | -0,33 |
| II | Sau bơi | CB điểm - LR | -0,97 | [-1,55; -0,48] | có | -0,96 |
| II | Sau bơi | RF - LR | -0,78 | [-1,39; -0,25] | có | -0,63 |
| II | Sau đạp | q50 - CB điểm | 0,02 | [-0,11; 0,14] | không | 0,32 |
| II | Sau đạp | q50 - RF | -0,01 | [-0,16; 0,15] | không | 0,30 |
| II | Sau đạp | q50 - LR | -0,74 | [-1,73; -0,01] | có | -1,19 |
| II | Sau đạp | CB điểm - RF | -0,02 | [-0,10; 0,06] | không | -0,02 |
| II | Sau đạp | CB điểm - LR | -0,76 | [-1,74; -0,04] | có | -1,50 |
| II | Sau đạp | RF - LR | -0,73 | [-1,73; 0,01] | không | -1,48 |

**Kết luận theo kỳ, mốc và chỉ số** (các nhận định cần đối chiếu đều khớp):

- **MAE, kỳ I:** CatBoost q50 thấp nhất ở cả ba mốc (36,15; 27,97; 14,62). Nhưng so với CatBoost điểm, CI của chênh lệch chỉ loại trừ 0 ở mốc sau bơi (−0,46 [−0,73; −0,19]); trước giải và sau đạp CI chứa 0.
- **MAE, kỳ II:** LR thấp nhất trước giải (41,70, hơn CatBoost điểm 0,02 phút, chênh lệch này không đáng kể); CatBoost điểm thấp nhất sau bơi (33,45) và sau đạp (15,79).
- **Sau đạp kỳ II:** CatBoost điểm 15,79 và RF 15,81; ΔMAE = −0,02, CI [−0,10; 0,06] chứa 0, nên hai mô hình không phân biệt được. CatBoost q50 cũng 15,81.
- **RMSE:** CatBoost điểm thấp hơn q50 ở **cả 6 ô** kỳ × mốc (chênh +0,05 đến +0,67 phút). RMSE thấp nhất: CatBoost điểm ở cả ba mốc kỳ I và ở sau bơi, sau đạp kỳ II; LR ở trước giải kỳ II.
- **Bias:** q50 lệch âm hơn CatBoost điểm ở mọi ô (kỳ II: −9,18 đến −3,91 so với −5,12 đến −1,67), phù hợp với việc q50 là trung vị chứ không phải trung bình.
- **Chênh dưới 1 phút:** mọi cặp đều dưới 1 phút (lớn nhất 0,97, CatBoost điểm − LR ở sau bơi kỳ II) **ngoại trừ các cặp có LR ở sau bơi kỳ I**: CatBoost điểm − LR −2,33; RF − LR −2,11; q50 − LR −2,79 (CI đều loại trừ 0). LR ở ô này có bias +7,25 phút.
- **Không được kết luận** CatBoost hơn RF hay hơn LR nói chung: cấu hình chưa tuning, một seed, và chênh lệch giữa các thuật toán nhỏ so với mức thêm thông tin chặng (mục 1a).

## 3. M-RQ2: thông tin địa điểm

### 3.1 Metadata địa điểm và bảng ánh xạ

Kiểm tra các nguồn có sẵn (`data_dao/races_rows.csv`, `Races.csv` trong ZIP dự án): mỗi giải chỉ có `raceid`, `eventyear` và `eventlocation` (tên chuỗi). **Không có thành phố, quốc gia, ngày hay mã đường đua**, nên không có căn cứ độc lập để xác minh `location_id`. Vì vậy `tables/location_map.csv` là ánh xạ **theo tên chuẩn hóa** (Unicode NFKC, chữ thường, gộp khoảng trắng) và **mọi dòng đều mang trạng thái chưa xác minh độc lập** (`independent_metadata_available = False`):

- 325 tên thô thành 253 khóa chuẩn hóa; 72 khóa có mặt ở cả hai nguồn (Kaggle viết `IRONMAN`, Endurance viết `Ironman`).
- 14 khóa là giải luân phiên địa điểm (tên chứa championship, world, european, ...): đánh dấu `venue_may_vary`, cùng tên chưa chắc cùng nơi.
- 18 khóa có tên gần giống khóa khác (ví dụ khác dấu hoặc khác một ký tự): đánh dấu `has_near_candidate`.
- Hai nhóm trên được xếp vào trạng thái `unverified_ambiguous` và vào tầng **"chưa xác minh"**. Danh sách cần người xác minh: `tables/location_pairs_to_verify.csv`.

Vì không xác minh được, **không chạy lại đối chứng với "location_id đã xác minh"**. Thay vào đó giữ ba cách phân tầng, gắn nhãn rõ từng bảng; đối chứng có/bỏ địa điểm luôn dùng cùng tập lượt ở hai phía (kiểm bằng `assert`):

| Cách | Cách định nghĩa | Nhãn |
|---|---|---|
| `raw` | Tên thô như Khuê chạy (F3). | Kế thừa cách chạy của Khuê |
| `normalized` | Chữ thường + gộp khoảng trắng (F3n). | Thăm dò, chưa xác minh |
| `conservative` | Như `normalized`, nhưng giải luân phiên địa điểm hoặc có tên gần giống đưa vào "chưa xác minh". Chỉ gọi "mới" khi không có tên trùng và không có tên gần giống trong fit hoặc calibration. | Thăm dò, chưa xác minh; "mới" nghĩa là mới **theo tên** |

### 3.2 Số lượt và số giải theo tầng (`t11b`)

| Kỳ | Cách phân tầng | Tầng | n lượt | n giải |
|---|---|---|---|---|
| I | raw | new | 20.519 | 21 |
| I | raw | only_in_calibration | 27.828 | 34 |
| I | raw | seen_in_fit | 77.565 | 72 |
| I | normalized | new | 20.519 | 21 |
| I | normalized | only_in_calibration | 27.828 | 34 |
| I | normalized | seen_in_fit | 77.565 | 72 |
| I | conservative | new | 17.912 | 19 |
| I | conservative | only_in_calibration | 24.226 | 31 |
| I | conservative | seen_in_fit | 70.216 | 69 |
| I | conservative | unverified | 13.558 | 8 |
| II | raw | new | 329.366 | 258 |
| II | normalized | new | 134.281 | 104 |
| II | normalized | only_in_calibration | 16.141 | 18 |
| II | normalized | seen_in_fit | 178.944 | 136 |
| II | conservative | new | 118.177 | 95 |
| II | conservative | only_in_calibration | 14.677 | 17 |
| II | conservative | seen_in_fit | 169.359 | 131 |
| II | conservative | unverified | 27.153 | 15 |

Nơi "chỉ gặp ở calibration" vẫn là nơi mới với mô hình đã fit. Theo tên thô, kỳ II không có địa điểm nào trùng tập fit (do khác kiểu chữ giữa hai nguồn); hạ chữ thường làm 178.944 lượt (136 giải) trở thành "đã gặp".

### 3.3 Giá trị của địa điểm: đối chứng có/bỏ địa điểm [MỚI] (`t11`, bảng bổ sung)

Cùng mẫu, split, mốc, cấu hình CatBoost của Khuê và seed 42; chỉ bỏ cột địa điểm (F2). ΔMAE = MAE(có địa điểm) − MAE(bỏ địa điểm); âm nghĩa là địa điểm giúp. CI 95% bootstrap theo giải (4.000 lần). Kiểm tra quy trình `t10`: refit LR và CatBoost F3 khớp dự báo của Khuê ở **cả 6 tổ hợp kỳ × mốc** (v1 chỉ kiểm kỳ I, mốc trước giải) [KT].

**Toàn mẫu (CatBoost):** kỳ I −0,04 / −0,25 / −0,25 (CI đều chứa 0, riêng sau đạp [−0,53; 0,02]); kỳ II, tên thô: +0,26 / +0,48 / +0,15 (CI loại trừ 0, địa điểm làm sai số tăng nhẹ); kỳ II, tên chuẩn hóa: +0,22 / +0,01 / −0,08. LR cho kết quả cùng cỡ (`t11`).

**Theo tầng thận trọng (CatBoost):**

| Kỳ | Mốc | Mô hình | n lượt | n giải | Tầng (thận trọng) | ΔMAE = F3n − F2 | CI 95% |
|---|---|---|---|---|---|---|---|
| I | Trước giải | CatBoost | 125.912 | 127 | ALL | -0,04 | [-0,59; 0,35] |
| I | Trước giải | CatBoost | 17.912 | 19 | new | 0,99 | [0,50; 1,56] |
| I | Trước giải | CatBoost | 24.226 | 31 | only_in_calibration | 0,19 | [-0,04; 0,52] |
| I | Trước giải | CatBoost | 70.216 | 69 | seen_in_fit | -0,06 | [-0,35; 0,17] |
| I | Trước giải | CatBoost | 13.558 | 8 | unverified | -1,71 | [-4,15; 1,54] |
| I | Sau bơi | CatBoost | 125.912 | 127 | ALL | -0,25 | [-0,75; 0,18] |
| I | Sau bơi | CatBoost | 17.912 | 19 | new | 0,38 | [-0,06; 0,87] |
| I | Sau bơi | CatBoost | 24.226 | 31 | only_in_calibration | -0,02 | [-0,30; 0,27] |
| I | Sau bơi | CatBoost | 70.216 | 69 | seen_in_fit | -0,48 | [-1,27; 0,22] |
| I | Sau bơi | CatBoost | 13.558 | 8 | unverified | -0,36 | [-1,05; 0,94] |
| I | Sau đạp | CatBoost | 125.912 | 127 | ALL | -0,25 | [-0,53; 0,02] |
| I | Sau đạp | CatBoost | 17.912 | 19 | new | 0,19 | [-0,21; 0,72] |
| I | Sau đạp | CatBoost | 24.226 | 31 | only_in_calibration | 0,15 | [-0,30; 0,67] |
| I | Sau đạp | CatBoost | 70.216 | 69 | seen_in_fit | -0,46 | [-0,91; -0,10] |
| I | Sau đạp | CatBoost | 13.558 | 8 | unverified | -0,39 | [-0,62; 0,04] |
| II | Trước giải | CatBoost | 329.366 | 258 | ALL | 0,22 | [0,05; 0,38] |
| II | Trước giải | CatBoost | 118.177 | 95 | new | 0,51 | [0,33; 0,68] |
| II | Trước giải | CatBoost | 14.677 | 17 | only_in_calibration | 0,29 | [0,04; 0,74] |
| II | Trước giải | CatBoost | 169.359 | 131 | seen_in_fit | 0,02 | [-0,25; 0,29] |
| II | Trước giải | CatBoost | 27.153 | 15 | unverified | 0,18 | [-0,05; 0,37] |
| II | Sau bơi | CatBoost | 329.366 | 258 | ALL | 0,01 | [-0,35; 0,35] |
| II | Sau bơi | CatBoost | 118.177 | 95 | new | 0,77 | [0,41; 1,17] |
| II | Sau bơi | CatBoost | 14.677 | 17 | only_in_calibration | 0,63 | [0,15; 1,27] |
| II | Sau bơi | CatBoost | 169.359 | 131 | seen_in_fit | -0,55 | [-1,17; -0,01] |
| II | Sau bơi | CatBoost | 27.153 | 15 | unverified | -0,07 | [-0,30; 0,27] |
| II | Sau đạp | CatBoost | 329.366 | 258 | ALL | -0,08 | [-0,22; 0,07] |
| II | Sau đạp | CatBoost | 118.177 | 95 | new | -0,04 | [-0,21; 0,14] |
| II | Sau đạp | CatBoost | 14.677 | 17 | only_in_calibration | -0,14 | [-0,55; 0,30] |
| II | Sau đạp | CatBoost | 169.359 | 131 | seen_in_fit | -0,06 | [-0,29; 0,19] |
| II | Sau đạp | CatBoost | 27.153 | 15 | unverified | -0,38 | [-0,75; 0,05] |

- **Kỳ I, nơi đã gặp trong fit:** địa điểm giúp 0,48 ở sau bơi và 0,46 ở sau đạp (CI chỉ loại trừ 0 ở sau đạp), và gần như không giúp trước giải (−0,06). Theo tên thô (tầng gồm cả giải luân phiên) con số trước giải là −0,43 [−1,21; 0,10]; chênh lệch này đến từ nhóm "chưa xác minh" (8 giải, 13.558 lượt, ΔMAE −1,71, CI rất rộng [−4,15; 1,54]). Nghĩa là kết luận ở nơi đã gặp phụ thuộc cách xác định "đã gặp".
- **Nơi mới theo tên:** địa điểm làm sai số tăng (kỳ I trước giải +0,99; kỳ II trước giải +0,51 và sau bơi +0,77, CI loại trừ 0).
- **Kỳ II đổi cả năm lẫn nguồn**, và tên giữa hai nguồn khác kiểu chữ; không tách được tác động của địa điểm khỏi tác động của nguồn.
- **Kết luận:** giá trị của `eventlocation` nhỏ (dưới khoảng 1 phút), dấu không nhất quán và phụ thuộc cách phân tầng; chưa đủ cơ sở nói địa điểm giúp ở giải mới. So sánh giữa các tầng là chênh lệch hiệu năng, không suy ra nhân quả của địa điểm.
- **Còn mở:** xác minh `location_id` cần metadata ngoài (thành phố, quốc gia, ngày, đường đua) hoặc duyệt tay `location_pairs_to_verify.csv`; hồi quy phân cấp và RF F2 chưa làm.

## 4. M-RQ3: khoảng dự báo (80% chính, 90% bổ sung)

**Thiết kế** [MỚI]. Mô hình điểm là CatBoost_ref của Khuê; CatBoost Quantile cùng tập fit, đặc trưng, cấu hình và seed 42 cho q05, q10, q50, q90, q95. Calibration tách theo thời gian và **nằm ngoài tập fit** của Khuê, nên không đổi split: kỳ I dùng 2017–2018 (201.778 lượt, fit 2004–2016, test 2019–2020), kỳ II dùng 2019–2020 (125.912 lượt, fit 2004–2018, test 2021–2023). Bảng MAE/RMSE gốc của Khuê không đổi. Ba phương pháp:

1. **Sai số lịch sử:** `[dự báo + q(α/2) của residual, dự báo + q(1−α/2) của residual]`, residual = thực tế − dự báo của CatBoost_ref trên calibration (phân vị có dấu).
2. **CatBoost Quantile:** cận dưới/trên là q10/q90 (mức 80%) hoặc q05/q95 (mức 90%). Bốn cận q05, q10, q90, q95 được **sắp lại theo từng dòng trong cùng seed** trước khi dùng (q50 không tham gia). Tỷ lệ cận giao nhau: 0 đến 1,52% dòng test, q10 > q90 là 0% (`t14`).
3. **CQR:** điểm không phù hợp trên calibration E = max(cận dưới − y, y − cận trên) với cận đã sắp lại; c = max(0, điểm ở hạng ⌈(n+1)(1−α)⌉); khoảng = [cận dưới − c, cận trên + c]. **Giới hạn max(0, ·) không kích hoạt ở cả 12 tổ hợp** (c thô đều dương), nên không có trường hợp co khoảng (`t13`).

Interval score = độ rộng + (2/α) × phần thực tế dưới cận dưới + (2/α) × phần thực tế trên cận trên; so sánh interval score chỉ trong cùng mức mục tiêu. **CI của coverage** là bootstrap 2.000 lần lấy lại nguyên giải trong từng năm: chỉ phản ánh biến thiên giữa các giải test trong thiết kế này, không gồm dao động của tập calibration hay của seed.

### 4.1 Kết quả chính ở mức 80% (`t12`, `figs/fig3_interval_80_coverage_width.png`)

| Kỳ | Mốc | Phương pháp | Coverage % [CI 95%] | Cận trên CI < mục tiêu | Rộng TB (phút) | Rộng trung vị | Interval score TB | % dưới cận dưới | % trên cận trên | n lượt | n giải |
|---|---|---|---|---|---|---|---|---|---|---|---|
| I | Trước giải | Sai số lịch sử | 79,4 [77,94; 80,95] | không | 116,3 | 116,3 | 159,1 | 10,8 | 9,8 | 125.912 | 127 |
| I | Trước giải | Quantile | 76,3 [75,32; 77,30] | có | 109,6 | 107,7 | 158,3 | 12,6 | 11,1 | 125.912 | 127 |
| I | Trước giải | CQR | 78,8 [77,85; 79,80] | có | 115,1 | 113,2 | 157,6 | 10,9 | 10,2 | 125.912 | 127 |
| I | Sau bơi | Sai số lịch sử | 79,2 [77,43; 80,95] | không | 88,8 | 88,8 | 125,4 | 11,1 | 9,8 | 125.912 | 127 |
| I | Sau bơi | Quantile | 77,0 [75,68; 78,29] | có | 85,9 | 85,3 | 123,9 | 13,0 | 10,0 | 125.912 | 127 |
| I | Sau bơi | CQR | 78,5 [77,15; 79,76] | có | 88,4 | 87,7 | 123,6 | 12,0 | 9,6 | 125.912 | 127 |
| I | Sau đạp | Sai số lịch sử | 78,2 [72,97; 81,84] | không | 45,4 | 45,4 | 68,9 | 11,9 | 9,9 | 125.912 | 127 |
| I | Sau đạp | Quantile | 75,9 [70,87; 79,32] | có | 43,7 | 43,2 | 66,4 | 13,8 | 10,3 | 125.912 | 127 |
| I | Sau đạp | CQR | 77,5 [72,47; 80,87] | không | 45,0 | 44,6 | 66,1 | 12,7 | 9,8 | 125.912 | 127 |
| II | Trước giải | Sai số lịch sử | 73,2 [72,00; 74,34] | có | 115,6 | 115,6 | 184,0 | 11,4 | 15,4 | 329.366 | 258 |
| II | Trước giải | Quantile | 72,9 [71,79; 73,96] | có | 115,8 | 113,1 | 182,8 | 11,8 | 15,3 | 329.366 | 258 |
| II | Trước giải | CQR | 74,0 [72,87; 75,02] | có | 118,2 | 115,5 | 182,1 | 11,2 | 14,8 | 329.366 | 258 |
| II | Sau bơi | Sai số lịch sử | 72,3 [70,67; 73,93] | có | 88,2 | 88,2 | 153,9 | 11,4 | 16,3 | 329.366 | 258 |
| II | Sau bơi | Quantile | 71,5 [69,91; 72,98] | có | 87,9 | 87,8 | 152,3 | 12,8 | 15,7 | 329.366 | 258 |
| II | Sau bơi | CQR | 73,2 [71,59; 74,68] | có | 90,9 | 90,7 | 151,2 | 11,8 | 15,0 | 329.366 | 258 |
| II | Sau đạp | Sai số lịch sử | 77,2 [75,70; 78,64] | có | 45,8 | 45,8 | 75,0 | 9,3 | 13,5 | 329.366 | 258 |
| II | Sau đạp | Quantile | 76,3 [75,16; 77,39] | có | 45,5 | 45,8 | 72,1 | 10,6 | 13,1 | 329.366 | 258 |
| II | Sau đạp | CQR | 78,8 [77,65; 79,88] | có | 47,8 | 48,1 | 71,9 | 9,0 | 12,2 | 329.366 | 258 |

### 4.2 Kết quả bổ sung ở mức 90% (`figs/fig4_interval_90_coverage_width.png`)

| Kỳ | Mốc | Phương pháp | Coverage % [CI 95%] | Cận trên CI < mục tiêu | Rộng TB (phút) | Rộng trung vị | Interval score TB | % dưới cận dưới | % trên cận trên | n lượt | n giải |
|---|---|---|---|---|---|---|---|---|---|---|---|
| I | Trước giải | Sai số lịch sử | 89,5 [88,54; 90,62] | không | 149,5 | 149,5 | 185,8 | 5,5 | 4,9 | 125.912 | 127 |
| I | Trước giải | Quantile | 87,2 [86,35; 87,96] | có | 140,4 | 137,8 | 184,1 | 6,9 | 5,9 | 125.912 | 127 |
| I | Trước giải | CQR | 89,2 [88,41; 89,90] | có | 146,7 | 144,0 | 183,0 | 5,6 | 5,3 | 125.912 | 127 |
| I | Sau bơi | Sai số lịch sử | 89,3 [88,04; 90,52] | không | 115,1 | 115,1 | 148,8 | 5,7 | 5,1 | 125.912 | 127 |
| I | Sau bơi | Quantile | 87,5 [86,47; 88,55] | có | 110,4 | 109,7 | 146,5 | 7,1 | 5,4 | 125.912 | 127 |
| I | Sau bơi | CQR | 88,8 [87,88; 89,81] | có | 113,8 | 113,0 | 145,9 | 6,1 | 5,0 | 125.912 | 127 |
| I | Sau đạp | Sai số lịch sử | 88,4 [84,17; 91,17] | không | 60,6 | 60,6 | 83,6 | 6,6 | 5,0 | 125.912 | 127 |
| I | Sau đạp | Quantile | 86,6 [81,88; 89,64] | có | 57,4 | 57,0 | 79,9 | 8,2 | 5,2 | 125.912 | 127 |
| I | Sau đạp | CQR | 87,8 [83,19; 90,68] | không | 58,9 | 58,4 | 79,5 | 7,3 | 4,9 | 125.912 | 127 |
| II | Trước giải | Sai số lịch sử | 84,9 [83,72; 85,86] | có | 148,4 | 148,4 | 214,5 | 6,5 | 8,7 | 329.366 | 258 |
| II | Trước giải | Quantile | 84,5 [83,40; 85,39] | có | 147,6 | 143,8 | 212,7 | 7,0 | 8,6 | 329.366 | 258 |
| II | Trước giải | CQR | 85,4 [84,38; 86,29] | có | 150,6 | 146,8 | 211,2 | 6,4 | 8,2 | 329.366 | 258 |
| II | Sau bơi | Sai số lịch sử | 84,3 [82,72; 85,75] | có | 115,1 | 115,1 | 185,8 | 6,4 | 9,2 | 329.366 | 258 |
| II | Sau bơi | Quantile | 83,1 [81,51; 84,44] | có | 113,1 | 113,1 | 183,5 | 7,7 | 9,2 | 329.366 | 258 |
| II | Sau bơi | CQR | 84,6 [82,99; 85,91] | có | 116,6 | 116,6 | 181,3 | 6,8 | 8,6 | 329.366 | 258 |
| II | Sau đạp | Sai số lịch sử | 87,7 [86,55; 88,84] | có | 61,1 | 61,1 | 92,0 | 4,9 | 7,4 | 329.366 | 258 |
| II | Sau đạp | Quantile | 87,2 [86,24; 88,17] | có | 59,6 | 60,0 | 87,3 | 5,7 | 7,1 | 329.366 | 258 |
| II | Sau đạp | CQR | 89,2 [88,21; 90,11] | không | 62,6 | 63,0 | 86,8 | 4,4 | 6,4 | 329.366 | 258 |

**Coverage quan sát dưới mục tiêu và cận trên CI dưới mục tiêu là hai việc khác nhau** (`t22`):

| Kỳ | Mức | Số ô (3 phương pháp × 3 mốc) | Coverage quan sát < mục tiêu | Cận trên CI < mục tiêu (có thể kết luận phủ thiếu) | CI chứa mục tiêu |
|---|---|---|---|---|---|
| I | 80% | 9 | 9 | **5** | 4 |
| I | 90% | 9 | 9 | **5** | 4 |
| II | 80% | 9 | 9 | **9** | 0 |
| II | 90% | 9 | 9 | **8** | 1 |

Cả 36 ô đều có coverage quan sát thấp hơn mục tiêu; nhưng ở kỳ I một nửa số ô có CI còn chứa mục tiêu (nhiều ô thuộc mốc sau đạp, CI rộng vì chỉ có 127 giải), còn ở kỳ II hầu như mọi ô đều phủ thiếu có ý nghĩa.

### 4.3 Mức đánh đổi (đã kiểm lại từng số, `t16`)

- **CQR so với Quantile chưa hiệu chỉnh (80%):** tăng coverage 1,07 đến 2,51 điểm % (cả 6 ô) với giá là mở rộng đúng 2c = 1,38 đến 5,51 phút; interval score thấp hơn ở cả 6 ô, CI loại trừ 0 ở 5/6 (ngoại lệ: kỳ I sau đạp).
- **CQR so với sai số lịch sử (80%):** interval score thấp hơn ở **cả 6 ô kỳ × mốc, CI loại trừ 0** (và cũng ở cả 6 ô ở mức 90%). Về độ rộng **trung bình**: kỳ I hẹp hơn nhẹ (−1,21 đến −0,38 phút, CI chứa 0); **kỳ II rộng hơn +2,04 đến +2,66 phút** (CI loại trừ 0). Về độ rộng **trung vị**, kỳ II trước giải gần như bằng nhau (−0,08 phút), sau bơi và sau đạp rộng hơn khoảng 2,3–2,4 phút. Câu "rộng hơn 2,0–2,7 phút" đúng cho độ rộng trung bình.
- **Quantile chưa hiệu chỉnh cũng có interval score thấp hơn khoảng sai số lịch sử** ở cả 6 ô (−0,78 đến −2,90 ở mức 80%, CI loại trừ 0 ở 5/6), vì khoảng của nó hẹp hơn; vậy lợi thế của CQR so với sai số lịch sử về interval score một phần đến từ việc dùng cận quantile theo từng lượt, không chỉ từ bước hiệu chỉnh.
- **Quantile chưa hiệu chỉnh** phủ thấp nhất ở kỳ I (thấp hơn khoảng sai số lịch sử 2,1–3,1 điểm %, CI loại trừ 0). Ở kỳ II chênh lệch nhỏ hơn (0,25–0,86 điểm %).
- **Không phương pháp nào đạt mức danh nghĩa.** Ở 80%: kỳ I phủ 75,9–79,4%, kỳ II 71,5–78,8%. Ở 90%: kỳ I 86,7–89,6%, kỳ II 83,1–89,2%.

### 4.4 Kiểm tra dưới cận dưới và trên cận trên, kỳ II (`t12`, `t13`, `t15`, `t23`, `t24b`)

- **Phần phủ thiếu nằm chủ yếu ở phía trên.** Ở 80%, trước giải và sau bơi, tỷ lệ FinishTime thật **vượt cận trên** là 14,8–16,3% (mục tiêu mỗi phía 10%) trong khi tỷ lệ **thấp hơn cận dưới** là 11,2–12,8% (khoảng giá trị qua ba phương pháp); sau đạp hai phía gần cân bằng hơn (9,0–10,6% dưới, 12,2–13,5% trên).
- **Dịch chuyển phân bố sai số:** trung vị residual của test kỳ II cao hơn calibration khoảng +5,6 phút (trước giải), +5,1 phút (sau bơi) và +1,9 phút (sau đạp); kỳ I dịch chuyển −0,4 đến −1,3 phút (`t13`). Calibration kỳ II là Kaggle 2019–2020, test là Endurance 2021–2023.
- **Phép kiểm này cho thấy gì và không cho thấy gì.** Cho thấy: khoảng học trên calibration không còn đúng ở test kỳ II vì thang sai số đã dịch chuyển theo hướng thời gian về đích dài hơn dự báo. **Không cho thấy** nguyên nhân: năm và nguồn thay đổi đồng thời nên không tách được ảnh hưởng của từng yếu tố, và chưa có bằng chứng riêng về cơ chế.
- **Rộng khắp, không tập trung** (CQR 80%, kỳ II trước giải): coverage 73,8–74,3% ở cả ba năm; 76,1% (nữ) và 73,4% (nam); 72,6–77,2% ở mọi nhóm tuổi (n từng nhóm trong `t23`); 88% số giải có coverage dưới 80% (`t24b`; trung vị coverage theo giải 74,9%).
- **Ngoại lệ liên hệ với mục 1d:** nhóm 70-74, sau bơi, coverage CQR chỉ 68,3% với 29,2% lượt vượt cận trên (n = 1.115), cùng hướng với việc mô hình dự báo thấp ở nhóm này.

### 4.5 Bảng tham số hiệu chỉnh và dịch chuyển (`t13`)

| Kỳ | Mốc | Mức % | c của CQR (phút) | Trung vị residual calibration | Trung vị residual test | Dịch chuyển (test − calibration) |
|---|---|---|---|---|---|---|
| I | Trước giải | 80 | 2,76 | -4,3 | -5,6 | -1,3 |
| I | Trước giải | 90 | 3,13 | -4,3 | -5,6 | -1,3 |
| I | Sau bơi | 80 | 1,23 | -5,8 | -6,7 | -0,8 |
| I | Sau bơi | 90 | 1,67 | -5,8 | -6,7 | -0,8 |
| I | Sau đạp | 80 | 0,69 | -2,6 | -2,9 | -0,4 |
| I | Sau đạp | 90 | 0,72 | -2,6 | -2,9 | -0,4 |
| II | Trước giải | 80 | 1,19 | -5,2 | 0,4 | 5,6 |
| II | Trước giải | 90 | 1,50 | -5,2 | 0,4 | 5,6 |
| II | Sau bơi | 80 | 1,46 | -5,7 | -0,6 | 5,1 |
| II | Sau bơi | 90 | 1,75 | -5,7 | -0,6 | 5,1 |
| II | Sau đạp | 80 | 1,14 | -2,8 | -1,0 | 1,8 |
| II | Sau đạp | 90 | 1,49 | -2,8 | -1,0 | 1,8 |

## 5. Kiểm tra dữ liệu, ca demo và đầu vào V1

### 5.1 Hai nhóm lượt khác nhau (`t25`, `flagged_ids_test_II.csv`) [KT]

| Nhóm | Định nghĩa | Lượt | Giải | Trạng thái |
|---|---|---|---|---|
| **113 lượt đã loại** | FinishTime ≤ Swim + Bike | 113 | 62 | `excluded_total` trong manifest, **không** nằm trong test kỳ II (2021: 58; 2022: 46; 2023: 9) |
| **144 lượt còn trong test II** | FinishTime < Swim + Bike + Run (không thuộc nhóm 113) | 144 | 56 | nằm trong 329.366 lượt test (2021: 32; 2022: 72; 2023: 40); T1 = T2 = 0 ở cả 144 lượt |

T1 = T2 = 0 ở toàn bộ 329.479 lượt Endurance của cohort và ở 0 lượt Kaggle (`t19c`). `athleteid` chưa kiểm trong lượt này: giữ [báo].

### 5.2 Độ nhạy khi bỏ 144 lượt khỏi test II (mô hình và calibration giữ nguyên)

- **Dự báo điểm (`t19`):** MAE đổi tối đa 0,0254 phút (LR sau đạp), RMSE tối đa 0,083 phút. Bản v1 ghi RMSE 0,09; số đúng là 0,083.
- **Khoảng dự báo (`t19b`, [MỚI]):** cả ba phương pháp, hai mức, ba mốc: coverage đổi tối đa 0,023 điểm %, độ rộng trung bình đổi tối đa 0,006 phút, interval score trung bình đổi tối đa 0,22. Không đổi kết luận nào.

### 5.3 Ca demo (`demo_cases_II.csv`, `demo_cases_II_check.csv`)

Đây là **bảng ca mẫu** (3 lượt test kỳ II), chọn theo vị trí `resultid` (phân vị 10%, 50%, 90%), không chọn theo sai số. Mỗi dự báo khớp dự báo từng lượt của Khuê (sai khác 0 giây) và `actual` khớp FinishTime của cohort. Đầu ra mô hình là **tổng FinishTime** (dự báo sau đạp luôn lớn hơn SwimTime + BikeTime), nên SwimTime và BikeTime đã được mô hình dùng làm đầu vào và **không cộng thêm lần nữa** khi hiển thị. Khoảng trong bảng là CQR 80% và 90%; dự báo từng lượt đầy đủ ở `tables/rowlevel_predictions_and_intervals.parquet`. App demo chưa xây.

### 5.4 Đầu vào V1 (`t26_v1_input_check.csv`) [KT]

`ironman_cleaned_final.csv` **có mặt** trong ZIP dự án (`Raw Dataset Final/ironman_cleaned_final.csv`, 1.186.229 dòng × 15 cột) và notebook `Paper/Model/ML model.ipynb` đọc đúng tên file này. Số dòng sau từng bước lọc tính lại từ file khớp output lưu trong notebook (1.186.229 → 1.182.774 → 1.182.774 → 1.173.112 → 1.149.658 → 1.138.682); train 814.715; test 323.967 (92.233 / 119.016 / 112.718). File cũng khớp bảng `data_dao` ở 9 cột (tổng chênh lệch số đếm = 0 trên 1.186.229 dòng). **Phạm vi:** chỉ kiểm đầu vào và số dòng; **chưa tái lập bốn MAE V1** (cũng chưa kiểm bảng châu lục, cần `pycountry_convert`). Hai mẫu V1 (test 323.967, có cắt P1/P99) và V2 kỳ II (test 329.366) khác nhau, nên không tuyên bố V2 vượt V1.

### 5.5 Trạng thái các lượt riêng (ngoài phạm vi chỉnh sửa này)

| Việc | Trạng thái |
|---|---|
| Tái lập bốn MAE V1 | **Mở.** Đầu vào đã có và khớp ở mức số dòng (5.4); chưa chạy notebook |
| D1/D2 (chọn cấu hình) | **Mở.** CatBoost và RF dùng cấu hình cố định |
| Thêm seed 2026 và 31415 | **Mở.** Chỉ có seed 42 |
| Mô hình RunTime sau đạp | **Mở** |
| So sánh target trực tiếp với target phần còn lại | **Mở** |
| Hồi quy phân cấp, RF F2, `location_id` xác minh | **Mở** (cần metadata ngoài hoặc duyệt tay) |
| App demo | **Mở** (chỉ có bảng ca mẫu) |
| Kiểm độ vững (random split) | **Mở** |

## 6. Giới hạn

Một seed; cấu hình CatBoost cố định chưa tuning; tập test đã xem trước; kỳ II đổi cả năm lẫn nguồn; địa điểm chỉ ở mức tên chuẩn hóa chưa xác minh; CI chỉ phản ánh biến thiên giữa các giải test; `athleteid` chưa xác nhận là khóa cá nhân; RF chưa refit trong môi trường này (thư viện khác bản Khuê); không tuyên bố V2 vượt V1.

## 7. Đoạn dùng cho poster

Trên 125.912 lượt (2019–2020) và 329.366 lượt (2021–2023) nằm ngoài giai đoạn huấn luyện, biết thêm kết quả bơi rồi kết quả đạp giảm sai số dự báo thời gian về đích của Random Forest từ 37,1 xuống 28,7 rồi 15,2 phút ở giai đoạn đầu, và từ 42,1 xuống 33,6 rồi 15,8 phút ở giai đoạn sau. Cùng biết các chặng đã hoàn thành, mô hình hơn quy tắc đơn giản B2 khoảng 6–7 phút sau đạp (khoảng 29–32% sai số của B2), trong khi chênh lệch giữa LR, RF và CatBoost cấu hình cố định hầu hết dưới 1 phút; riêng LR sau bơi ở giai đoạn đầu kém khoảng 2–3 phút. Thông tin địa điểm giải chỉ làm đổi sai số dưới khoảng 1 phút và không nhất quán. Khoảng dự báo 80% phủ thực tế khoảng 72–79%, 90% phủ khoảng 83–90%, đều thấp hơn mục tiêu; hiệu chỉnh CQR cải thiện độ phủ và interval score nhưng chưa đạt mức danh nghĩa, kém nhất ở giai đoạn sau, khi cả năm lẫn nguồn dữ liệu đều thay đổi. Kết quả dựa trên một seed và cấu hình CatBoost cố định.

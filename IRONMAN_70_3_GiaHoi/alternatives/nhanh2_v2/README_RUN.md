# Hướng dẫn chạy lại nhánh 2 (v2)

## Đầu vào phải cung cấp riêng (không nằm trong gói này)

| Biến môi trường | Nội dung | Bắt buộc |
|---|---|---|
| `KHUE_DIR` | Thư mục giải nén `2_IRONMAN_Khue_Modeling.zip` (chứa `predictions.parquet`, `cohort_manifest.parquet`, `metrics/all_models.csv`, `config/run.json`, `models/*.cbm`, `scripts/run.py`). Có thể trỏ vào thư mục cha, `s00` tự tìm. | Có |
| `DAO_DIR` | Thư mục `data_dao` (`results.csv`, `athletes_rows.csv`, `races_rows.csv`, `countries_rows.csv`). | Có |
| `OUT_DIR` | Thư mục kết quả (mặc định `./out`). Tự tạo `tables/`, `figs/`, `work/`. | Không |
| `PROJ_DIR` | Thư mục chứa `ironman_cleaned_final.csv` và `ML model.ipynb` (từ ZIP `DBI202_...`), dùng cho kiểm tra đầu vào V1 (`s12`). Bỏ trống thì `s12` bị bỏ qua. | Không |
| `THREADS` | Số luồng CatBoost (mặc định 1). | Không |
| `BUDGET_SEC` | Giới hạn thời gian của `s07` mỗi lần chạy (giây). Hết ngân sách mà chưa đủ file thì `s07` thoát mã 2 và runner dừng. | Không |
| `FORCE=1` | Chạy lại mọi bước, bỏ qua dấu mốc `.done_*`. | Không |

Không có đường dẫn cứng trong code: mọi đường dẫn đi qua `code/config.py`. Thiếu biến hoặc thiếu file thì `config.py`/`s00_check_inputs.py` báo lỗi nêu đúng tên file.

## Lệnh chạy

```sh
export KHUE_DIR=/duong/dan/2_IRONMAN_Khue_Modeling
export DAO_DIR=/duong/dan/data_dao
export PROJ_DIR=/duong/dan/DBI202_project      # tuỳ chọn
export OUT_DIR=./out
sh run_all.sh
```

Runner chạy theo thứ tự `s00 → s01 → s02 → s03 → s04 → s05a → s05 → s06 → s07 → s08 → s09 → s10 → s11 → s12 → s13`. Mỗi bước thành công tạo `OUT_DIR/work/.done_<bước>`; lần chạy sau bỏ qua bước đã xong. Nếu một bước lỗi hoặc chưa xong, runner **dừng ngay** (không chạy bước sau). Riêng `s07`: khi `PAUSE` (mã 2), chạy lại `sh run_all.sh` để tiếp tục đúng phần còn thiếu; `s08` chỉ chạy khi cả 36 file quantile/calibration đã có và qua kiểm tra số dòng, ID và NaN.

Nhật ký: `OUT_DIR/run_log.txt`. Phiên bản thư viện đã dùng: `OUT_DIR/versions_used.txt`; bản đã dùng khi tạo gói này ở `requirements_used.txt`. Khuê khai báo `numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0` (khác bản tôi dùng); LR và CatBoost vẫn tái tạo khớp dự báo của Khuê (xem `t10`, `t02`).

## Các bước

| Bước | Việc | Bảng/hình chính |
|---|---|---|
| s00 | Kiểm tra đầu vào, ghi hash | `t00_input_manifest` |
| s01 | Tính lại MAE/RMSE theo phút; bảng đối chiếu mẫu; ba phạm vi số | `t00_sample_reconciliation`, `t00b_scope_numbers`, `t01` |
| s02 | Dựng lại cohort từ `data_dao`; nạp lại `.cbm`; kiểm B2 theo quy tắc | `t02`, `t02b` |
| s03 | M-RQ1: ba mốc, chuyển mốc, mô hình so với B2, bootstrap theo giải | `t03`–`t06` |
| s04 | Theo năm/giới/tuổi; nhóm tuổi 70-74 kỳ II; hình 1, 2, 2b | `t07`–`t09`, `t20*`, `fig1`, `fig2`, `fig2b` |
| s05a | Bảng ánh xạ địa điểm (tên chuẩn hóa, chưa xác minh độc lập) | `location_map`, `location_pairs_to_verify` |
| s05, s06 | M-RQ2: đối chứng có/bỏ địa điểm (CatBoost, LR), ba cách phân tầng | `t10`, `t11`, `t11b` |
| s07 | CatBoost Quantile q05/10/50/90/95 (resume được) | `work/quant/*` |
| s08 | Khoảng 80%/90% (sai số lịch sử, Quantile, CQR); bảng 2 cũ vs 2 mới | `t12`–`t18`, `t22`–`t24b` |
| s09 | Hình 3 (80%), 4 (90%); ca demo có kiểm tra | `fig3`, `fig4`, `demo_cases_II*` |
| s10 | 113 vs 144 lượt; độ nhạy điểm và khoảng | `t19*`, `t25` |
| s11 | Bảng kiểm 4 mô hình | `t21`, `t21b` |
| s12 | Kiểm đầu vào V1 (không tái lập MAE) | `t26` |
| s13 | Kiểm cuối + manifest | `t27_run_manifest` |

Thời gian tham khảo trên máy 1 lõi: khoảng 25–30 phút (s05 ≈ 3 phút, s06 ≈ 2 phút, s07 ≈ 6 phút, s08 ≈ 3 phút).

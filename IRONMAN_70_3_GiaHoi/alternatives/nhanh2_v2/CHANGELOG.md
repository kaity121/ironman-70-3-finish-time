# Thay đổi từ nhanh2_v1 sang nhanh2_v2

Bản v1 (`IRONMAN_nhanh2.zip`) được giữ nguyên, v2 là bản riêng. Số liệu gốc của Khuê không bị sửa.

## A. Sai lệch phát hiện và đã sửa tại nguồn

| # | v1 viết / làm | Phát hiện khi kiểm lại | Sửa |
|---|---|---|---|
| 1 | "CI loại trừ 0 ở hầu hết ô"; LR sau bơi kỳ I là ngoại lệ về CI | 18/18 CI của chênh lệch MAE (LR, RF, CatBoost) so với B2 loại trừ 0 (`t05`, cột `ci_excludes_0`; `s03`, `s13` kiểm bất biến) | Bỏ cả hai câu; báo cáo mục 1b |
| 2 | Độ nhạy 144 lượt: "RMSE tối đa 0,09" | 0,083 phút (LR sau đạp); MAE tối đa 0,0254 (`t19`) | Sửa số; mục 5.2 |
| 3 | "CQR rộng hơn khoảng sai số lịch sử 2,0–2,7 phút ở kỳ II" | Đúng với độ rộng **trung bình**; độ rộng **trung vị** trước giải gần bằng nhau (−0,08) | Ghi rõ "trung bình" và thêm số trung vị; mục 4.3 |
| 4 | "Địa điểm đã gặp ở kỳ I giúp 0,4–0,5 phút" | Phụ thuộc cách phân tầng: tên thô −0,43/−0,54/−0,47; tầng thận trọng −0,06/−0,48/−0,46; chênh lệch ở mốc trước giải đến từ nhóm giải luân phiên địa điểm (chưa xác minh) | Thêm tầng thận trọng; mục 3.3 |
| 5 | "Nhóm tuổi 70", chưa kiểm nguyên nhân hay độ tập trung | Mã `70` = nhóm tuổi 70-74. Phát hiện rộng: 218 giải, 3 năm, 2 giới, cả LR/RF/CatBoost; xu hướng liên tục theo tuổi. Nguyên nhân chưa xác định | `t20*`; mục 1d |
| 6 | Mô tả `t10` như kiểm refit nói chung | v1 chỉ kiểm LR và CatBoost F3 ở kỳ I, mốc trước giải | Mở rộng sang cả 6 tổ hợp kỳ × mốc × 2 mô hình, đều khớp (`t10`) |
| 7 | "Mọi chênh giữa các thuật toán dưới 1 phút ngoại trừ cặp có LR ở sau bơi" | Đúng nhưng chưa định lượng: các cặp còn lại tối đa 0,97; các cặp có LR ở sau bơi kỳ I là 2,11–2,79 | Định lượng; mục 2 |
| 8 | Báo cáo chưa phân biệt 7.284.448, 1.152.658 và 125.912/329.366 | Ba phạm vi khác nhau | Mục 0; `t00`, `t00b` |
| 9 | "B2" | Gọi lại "B2 cùng mốc, sử dụng thông tin chặng đến mốc đó", mô tả đầu vào thực tế; quy tắc B2 dựng lại khớp (`t02b`) | Mục 1 |
| 10 | Tên bảng tham chiếu t17/t18 không khớp: `s08` ghi CI vào cột `rmse`/`bias`, tách tay ngoài code | `s08` tự xuất `t17` (chỉ số) và `t18` (cặp, đúng cột) | Sửa trong code |
| 11 | Đường dẫn cứng `đường dẫn máy của lượt gốc` | Mọi đường dẫn qua `code/config.py` (biến môi trường), có kiểm đầu vào | `config.py`, `s00` |
| 12 | `s07` in PAUSE nhưng runner vẫn có thể chạy tiếp | `s07` thoát mã 2, `run_all.sh` dừng, `s08` tự kiểm đủ 36 file | `s07`, `s08`, `run_all.sh` |

## B. Bổ sung

- **Đối chiếu mẫu** `t00_sample_reconciliation`, `t00b_scope_numbers`; `t01` giữ nguyên.
- **Kiểm B2** `t02b`.
- **Mô hình vs B2:** `fig2b_model_vs_B2_same_checkpoint`.
- **Bảng kiểm 4 mô hình** `t21`, `t21b` (tập fit, test, đầu vào, target, tiền xử lý, khác biệt).
- **Địa điểm:** `location_map`, `location_pairs_to_verify`, ba cách phân tầng (`t11`, `t11b`), LR với địa điểm chuẩn hóa (`LR_F3n`).
- **Khoảng dự báo:** CI coverage trong `t12`, số ô CI dưới mục tiêu `t22`, tham số hiệu chỉnh và dịch chuyển `t13` (kèm c thô và trung vị residual calibration/test), theo nhóm tuổi `t23`, theo giải `t24`/`t24b`, hình độ phủ + độ rộng cho 80% (`fig3`) và 90% (`fig4`).
- **Dữ liệu:** `t25` (113 vs 144), độ nhạy khoảng dự báo `t19b`, T1/T2 theo nguồn `t19c`.
- **Ca demo:** thêm kiểm đối chiếu `demo_cases_II_check`.
- **Đầu vào V1:** `t26_v1_input_check` (không tái lập MAE).
- **Runner:** `run_all.sh`, `README_RUN.md`, `s13_final_check.py`.

## C. Thay đổi lược đồ bảng (so với v1)

`t11` có thêm cột `tier_scheme` (thay cột `location_key`) và `ci_excludes_0`; `t12` thêm `target`, CI coverage, cờ so với mục tiêu, `boot_B`; `t13` thêm `c_raw_minutes`, `c_clipped_at_0`, trung vị residual và dịch chuyển; `t16` thêm `boot_B`; `t17`/`t18` tách đúng cột; hình khoảng dự báo đổi tên `fig3_interval_80_coverage_width`, `fig4_interval_90_coverage_width` (thay `fig3_interval_coverage_80`).

## D. Chưa làm (ngoài phạm vi lượt này)

Tái lập bốn MAE V1; D1/D2; seed 2026 và 31415; mô hình RunTime; so sánh target trực tiếp/phần còn lại; hồi quy phân cấp; RF F2; `location_id` xác minh bằng metadata ngoài; kiểm độ vững; app demo.

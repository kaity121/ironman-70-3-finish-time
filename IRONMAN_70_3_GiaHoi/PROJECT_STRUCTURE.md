## Cấu trúc kho mã

Kho mã lưu quy trình thực nghiệm V01–V40 của dự án IRONMAN 70.3 V2. Mục tiêu là dự báo tổng thời gian hoàn thành ở ba mốc C0 trước đua, C1 sau bơi và C2 sau đạp. Bước V37 mới đối chiếu V1 và V2 trên cùng mẫu đánh giá. Sai số tuyệt đối trung bình (MAE) được báo theo phút.

### 1. Tệp ở thư mục gốc

| Tệp | Vai trò |
|---|---|
| `README.md` | Hướng dẫn chuẩn bị dữ liệu, chạy từng giai đoạn và dựng lại báo cáo. |
| [`run_all.ps1`](run_all.ps1) | Điểm khởi chạy PowerShell cho quy trình V01–V40, gồm V37 mới. |
| [`requirements.txt`](requirements.txt) | Danh sách thư viện Python và phiên bản dùng cho quy trình chính. |
| [`manifest.csv`](manifest.csv) | Danh mục lệnh chạy, đầu vào, đầu ra và quan hệ phụ thuộc giữa các bước. |
| [`.gitignore`](.gitignore) | Quy tắc bỏ qua dữ liệu cục bộ, môi trường Python, log, cache và đầu ra có thể tạo lại. |
| [`.gitattributes`](.gitattributes) | Quy tắc định dạng tệp và bảo toàn nội dung của tệp được kiểm bằng SHA-256. |

### 2. Mã thực nghiệm trong `pipeline/`

| Giai đoạn | Tệp và chức năng |
|---|---|
| [V01–V06](pipeline/V01_V06/) | `run_v01_v06.py` kiểm kê đầu vào, đối chiếu nguồn, thống kê mẫu và gắn cờ thời gian. `v05_write_convention.py` xuất quy ước thời gian. Hồ sơ kiểm gồm `Triathlon_Schema.sql`, `v03_schema_audit.json` và `v05_site_vs_data.csv`. |
| [V06–V15](pipeline/V06_V15/) | `run_v06_v15.py` kiểm lại cờ, đo độ nhạy, tạo mẫu, chia tập và phân nhóm tên giải. `v08_v09.py` tái lập số dòng và MAE của V1. `verify_delivery.py` kiểm đầu ra. `location_review.csv` và `web_sources.md` lưu hồ sơ xác minh địa điểm. |
| [V16–V23](pipeline/V16_V23/) | `run_development.py` huấn luyện và chọn cấu hình trên D1/D2. `test_intervals.py` kiểm cách dựng khoảng dự báo. `verify_development.py` kiểm đầu ra Development. |
| [V24–V40](pipeline/V24_V40/scripts/) | `locked_eval.py` khóa thiết kế và kiểm tổ hợp test đầu tiên. `run_stage.py` điều phối Evaluation. `score_locked.py` chấm RQ1–RQ3 và các phép đối chiếu. `extra_locked.py` chạy V34–V36. `report_locked.py` tổng hợp số liệu và vẽ poster. `report_doc.py` dựng báo cáo Word. |
| [V37 mới](pipeline/V24_V40/V37_moi/scripts/) | `run_v37.py` huấn luyện lại V1 và chấm V1–V2 trên cùng điều kiện ở C0 và C2. `publish_v37.py` cập nhật kết quả vào báo cáo Word, kết luận V38 và poster. |

### 3. Báo cáo trong `reports/`

- [Báo cáo tổng hợp V24–V40](reports/Bao_cao_Codex_V24_V40.docx) trình bày kết quả RQ1–RQ3, các kiểm tra độ vững và kết quả V37 mới.
- [Báo cáo riêng V37](reports/Bao_cao_V37.docx) gồm mốc V1 lịch sử, 24 phép so V1–V2 trên cùng mẫu và kết quả V2 ở C1.
- [Poster V40](reports/poster_V40.pdf) tóm tắt RQ1–RQ3 và phép so V37 ở C2 trên một trang.

### 4. Nguồn tham chiếu và bảng kết quả trong `reference/`

[`PROVENANCE.md`](reference/PROVENANCE.md) và [`source_provenance.csv`](reference/source_provenance.csv) ghi xuất xứ của các tệp. [`original_v24.sha256`](reference/original_v24.sha256) lưu mã kiểm tra của bản khóa V24 gốc.

#### Gói tham chiếu Khuê và notebook V1

| Vị trí trong [`reference/khue/`](reference/khue/) | Nội dung |
|---|---|
| `README.md`, `requirements.txt` | Hướng dẫn và môi trường chạy lại lượt dự báo Khuê. |
| `config/` | `run.json` ghi cấu hình chạy. `sources.json` ghi nguồn dữ liệu. `input_sha256.json` lưu mã kiểm tra các CSV nguồn. |
| `metrics/` | `all_models.csv` ghi điểm mô hình. `before_consistency_check.csv` ghi kết quả trước khi loại 113 lượt. `cohort.csv`, `snapshot_comparison.json` và `split_consistency.csv` lưu kết quả kiểm mẫu và cách chia. |
| `scripts/` | `run.py`, `manifest.py` và `export.py` chạy mô hình, lập mẫu và xuất kết quả của lượt Khuê. |
| `v1/` | `ML_model.ipynb` là notebook V1 dùng hồi quy tuyến tính và Random Forest. `config_reported.json` ghi tham số gốc. `metrics_reported.csv` ghi MAE lịch sử. |

#### Bảng chuẩn bị dữ liệu và Development

- [V01–V06](reference/results/V01_V06/) có `sample_waterfall.csv` để tra số lượt qua từng bộ lọc. `source_equivalence.csv`, `reference_check_v04.csv` và `dao_snapshot_check_v04.csv` ghi các phép đối chiếu nguồn và cỡ mẫu.
- [V06–V15](reference/results/V06_V15/) có `v06_flag_summary.csv`, `qc_sensitivity_legacy.csv` và `qc113_aggregate_reference.csv` để kiểm tra chất lượng dữ liệu. `v1_count_reproduction.csv` và `v1_mae_reproduction.csv` lưu kết quả tái lập V1. `sample_checkpoint_summary.csv`, `split_role_summary.csv`, `location_map.csv`, `location_tiers.csv` và `location_tier_summary.csv` mô tả mẫu, cách chia tập và nhóm tên giải.
- [V16–V23](reference/results/V16_V23/) có `V17_selected.csv`, `V18_selected.csv`, `V19_selected.csv` và `V22_selected.csv` ghi cấu hình đã chọn. `dev_baselines_rules.csv`, `dev_geo_deltas.csv`, `dev_quantile_pinball.csv` và `hierarchical_convergence.csv` ghi số liệu Development. `interval_code_test.csv`, `interval_diagnostics_development.csv` và `delivery_status.csv` ghi kết quả kiểm và trạng thái.

#### Bảng Evaluation

| Nội dung trong [`reference/results/evaluation/out/`](reference/results/evaluation/out/) | Các tệp |
|---|---|
| Kiểm dự báo và tiến độ | `b2_check.csv`, `first_combination_gate.json`, `v28_prediction_checks.csv`, `check_completeness.txt`, `delivery_status.csv` |
| RQ1 · Sai số và so sánh mô hình | `tables_rq1_final.csv`, `rq1_old_new.csv`, `final_rq1_numbers.csv`, `ci_dmae_final.csv` |
| RQ2 · Giá trị tên giải | `rq2_final.csv`, `final_rq2_numbers.csv` |
| RQ3 · Chất lượng khoảng dự báo | `rq3_final.csv`, `final_rq3_numbers.csv`, `rq3_crossing_by_seed.csv`, `rq3_seed_sensitivity.csv`, `rq3_method_deltas.csv` |
| Độ nhạy khi bỏ 144 lượt | `qc_sensitivity_final.csv`, `qc_sensitivity_pairs.csv`, `qc_sensitivity_intervals.csv`, `qc_sensitivity_decision.json` |
| Đối chiếu CatBoost tham chiếu của Khuê | `legacy_vs_locked.csv` |
| V34 · Kiểm tra độ vững | `name_holdout_groups.csv`, `robustness_random_summary.csv`, `robustness.csv` |
| V35–V36 · Thời gian còn lại và thời gian chạy bộ | `rq_e3_rt.csv`, `rq_runtime.csv`, `runtime_label_coverage.csv`, `v36_branch_lock.json` |
| Số liệu và kết luận cơ sở | `final_numbers.json`, `v38_conclusions.md` |

#### Bảng V37 mới

Trong [`reference/results/evaluation/V37_moi/out/`](reference/results/evaluation/V37_moi/out/), `v1_historical.csv` lưu kết quả V1 lịch sử, [`v1_vs_v2_same_ids.csv`](reference/results/evaluation/V37_moi/out/v1_vs_v2_same_ids.csv) lưu 24 phép so trên cùng mẫu và `v37_v2_c1.csv` ghi kết quả V2 sau bơi. `v37_protocol.json`, `v37_run_conditions.csv` và `v37_verification.json` ghi giao thức, điều kiện chạy và kết quả kiểm. Các tệp `delivery_status.csv`, `final_numbers.json` và `v38_conclusions.md` trong thư mục này là bản đã tích hợp V37 mới.

### 5. Cấu hình, dữ liệu và công cụ hỗ trợ

| Thư mục | Nội dung |
|---|---|
| [`config/`](config/) | `design_lock_reference.json` giữ thiết kế V24 để đối chiếu cấu hình khi chạy lại. |
| [`data/`](data/) | `README.md` hướng dẫn đặt đầu vào. `inputs.csv` liệt kê nguồn, vị trí và SHA-256. `inputs.json` cung cấp cùng danh mục cho trình kiểm tự động. |
| [`docs/`](docs/) | `De_cuong_thuc_nghiem_IRONMAN_70_3.docx`, `Ke_hoach_thuc_nghiem_01-17_V2.txt` và `Checklist_V01-V40_V2.txt` lưu thiết kế nghiên cứu. `MANIFEST.md` giải thích luồng chạy. `VERIFICATION.md` ghi phạm vi kiểm thử. |
| [`tools/`](tools/) | `prepare_data.py` chép và kiểm đầu vào. `reproduce.py` điều phối quy trình. `verify_package.py` kiểm danh mục và các bảng đã đóng gói. `demo_khue.py` chạy ví dụ bằng CatBoost tham chiếu ở ba mốc. |

Chạy lại toàn bộ cần chuẩn bị riêng 17 tệp đầu vào bắt buộc, gồm các CSV nguồn của Đào và V1, hai Parquet của Khuê và sáu mô hình `.cbm`. Sáu CSV bổ sung dùng cho kiểm kê V01. Để dựng lại Word và poster từ các bảng đã lưu, dùng `run_all.ps1 -Stage Reports`. Xem [danh mục đầu vào và SHA-256](data/inputs.csv) và [phạm vi kiểm thử](docs/VERIFICATION.md).

# Dữ liệu chạy lại

[inputs.csv](inputs.csv) và [inputs.json](inputs.json) chứa cùng 23 mục, mỗi mục có tên đích, định dạng, dung lượng, SHA-256, nguồn thực tế và bước chịu ảnh hưởng. Mục `required` là đầu vào bắt buộc cho lượt đầy đủ. Mục `inventory_only` cần để tái lập nguyên danh mục kiểm kê V01.

| Nguồn đã đối chiếu trong hồ sơ | Đặt tại | Cần cung cấp |
|---|---|---|
| Gói Đào `1.Dao/data_dao.zip` | `data/dao/` | `results.csv`, `athletes_rows.csv`, `races_rows.csv`, `countries_rows.csv`, `dao_snapshot_by_year_rows.csv`. Sáu CSV kiểm kê bổ sung có tên riêng trong danh sách. |
| Bản DBI202 đã giải nén, `Week 3/File csv/cleaned_data/` | `data/legacy_cleaned/` | `Athletes.csv`, `Races.csv`, `Results.csv`. SHA-256 khớp cấu hình snapshot Khuê. |
| Bản DBI202 đã giải nén, `Week 3/File csv/Raw Dataset Final/` | `data/v1/` | `ironman_cleaned_final.csv`. V08/V09 cần đúng CSV mà V1 đọc, V37 dùng các bảng V09 từ dữ liệu này. |
| `2.IRONMAN_Khue_Modeling.zip` sau QC113 | `reference/khue/` | `predictions.parquet`, `cohort_manifest.parquet`. V07 và V33 chấm dự báo gốc; V25a kiểm dự báo B2 gốc; V10 cần manifest. |
| Thư mục `models/` trong cùng gói Khuê | `reference/khue/models/` | `I_C0.cbm`, `I_C1.cbm`, `I_C2.cbm`, `II_C0.cbm`, `II_C1.cbm`, `II_C2.cbm`. V23 dùng để kiểm khoảng Residual. |

Các ZIP và bản đã giải nén của dự án là nguồn có thể kiểm bằng hash. Hồ sơ có tham chiếu Drive cho ba CSV cleaned_data, nhưng quyền tải công khai chưa được xác nhận. Người dùng cần có quyền lấy các gói nội bộ hoặc bản sao đúng hash từ nhóm. File gốc không nằm trong repo. Nếu chỉ cần mở báo cáo hoặc dựng lại bảng/hình, dùng `-Stage Reports` mà không cần các file trong bảng này.

Chạy `tools/prepare_data.py` sau khi đặt file để so SHA-256. Hoặc truyền `--archive-root` trỏ vào thư mục dự án **đã giải nén** có cấu trúc nguồn ghi trong cột `archive_root_path`. Trình kiểm bỏ qua sáu file kiểm kê chưa có nếu dùng chế độ mặc định và in danh sách đã bỏ qua. Với cache hoặc model khác, đối chiếu phiên bản gói trước khi dùng.

Parquet từng lượt do Codex tạo, các model hiệu chỉnh, cache fit, log và các ZIP đầu ra cũ có thể dựng lại từ các nguồn trên hoặc là hồ sơ nội bộ. Các tệp lớn đó nằm ngoài Git; bảng tổng hợp nhỏ nằm ở `reference/results/`. Hồ sơ V05 giữ các giá trị số đã đối chiếu và đổi tên các ca thành nhãn minh họa. Bảng V13 giữ 20 kỳ xác minh và các URL đã dùng, còn RQ2 dùng `raw_tier`. Quyền công bố dữ liệu và artefact nguồn tách khỏi phần code và bảng tổng hợp.

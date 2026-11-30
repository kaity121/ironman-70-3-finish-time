# Cách đọc manifest

Mỗi hàng nêu chương trình chạy, các tệp chính nó đọc và tạo, cùng điều kiện chạy trước. Dấu ngoặc nhọn liệt kê các tên. Các mã thư mục trong manifest tính từ thư mục repo.

| Mã | Thư mục |
|---|---|
| A | pipeline/V01_V06/out |
| B | pipeline/V06_V15/out |
| D | pipeline/V16_V23/out |
| E | pipeline/V24_V40/out |
| N | pipeline/V24_V40/V37_moi/out |
| K | reference/khue |

[manifest.csv](../manifest.csv) mô tả luồng thực thi. [data/inputs.csv](../data/inputs.csv) định danh từng file cần chuẩn bị riêng. [source_provenance.csv](../reference/source_provenance.csv) ghi đường dẫn trong hồ sơ gốc và SHA-256 trước khi đóng gói. Nguồn có thay đổi đường dẫn, dữ liệu minh họa hoặc format truy vết sẽ có byte khác bản gốc.

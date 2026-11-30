# IRONMAN 70.3 V2

Dự báo tổng FinishTime trước đua, sau bơi và sau đạp. Repo theo quy trình Codex V01–V40, gồm đối chiếu V1–V2 trên cùng mẫu ở **V37 mới**. Hai kỳ test có lần lượt 125.912 và 329.366 lượt. Mô hình dùng tên `eventlocation` trong F3, còn RQ2 phân nhóm theo `raw_tier` của V14.

- [Báo cáo V24–V40 có V37 mới](reports/Bao_cao_Codex_V24_V40.docx) · [Báo cáo riêng V37](reports/Bao_cao_V37.docx) · [Poster](reports/poster_V40.pdf)
- [Bảng T](reference/results/evaluation/out/rq1_old_new.csv) · [MAE theo mô hình](reference/results/evaluation/out/tables_rq1_final.csv) · [CI bộ T/P](reference/results/evaluation/out/ci_dmae_final.csv) · [Tên giải, RQ2](reference/results/evaluation/out/final_rq2_numbers.csv) · [Khoảng, RQ3](reference/results/evaluation/out/final_rq3_numbers.csv) · [24 so sánh V37](reference/results/evaluation/V37_moi/out/v1_vs_v2_same_ids.csv)
- [Manifest toàn quy trình](manifest.csv) · [Chú giải thư mục trong manifest](docs/MANIFEST.md) · [Điều kiện và kết quả kiểm thử](docs/VERIFICATION.md)

## Thiết lập

Dùng Windows x64, PowerShell 7 và Python 3.13 x64. Lượt gốc dùng Python 3.13.14. Các phiên bản thư viện được ghim trong [requirements.txt](requirements.txt). Mở PowerShell ở thư mục repo. Các lệnh chạy từ thư mục có khoảng trắng, và có thể truyền một đường dẫn Python khác qua `-Python`.

~~~powershell
python -m venv '.venv'
& '.\.venv\Scripts\python.exe' -m pip install -r '.\requirements.txt'
~~~

Nếu vừa tải ZIP, chạy lệnh dưới đây cho **phiên PowerShell đang mở** nếu chính sách thực thi của máy chặn script.

~~~powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
~~~

## Chuẩn bị dữ liệu và chạy từ đầu

Lấy đúng các file của Đào, gói dự báo Khuê và bản dữ liệu V1 theo [hướng dẫn dữ liệu](data/README.md). [Danh sách file và SHA-256](data/inputs.csv) ghi cả vị trí trên máy mới. Có 17 file bắt buộc và 6 CSV kiểm kê bổ sung của V01. Khi đã có bản dự án cũ giải nén theo cấu trúc bàn giao, có thể chép và kiểm các file bằng một lệnh.

~~~powershell
& '.\.venv\Scripts\python.exe' -X utf8 -B '.\tools\prepare_data.py' --archive-root 'E:\Du lieu\IRONMAN goc'
& '.\run_all.ps1' -Stage Check
& '.\run_all.ps1' -Threads 4
~~~

`prepare_data.py` đọc vùng lưu trữ và chép vào bản repo hiện tại. Nó kiểm byte và SHA-256 trước khi chép. Dùng `--require-inventory` để kiểm đủ cả 23 file như lượt gốc. Nếu chuẩn bị thủ công, bỏ lệnh có `--archive-root` và dùng danh sách đích.

Lệnh đầy đủ tạo mẫu, chạy Development, kiểm V24 và tổ hợp test I/C0/F3 đầu tiên, rồi mới mở rộng các fit Evaluation. V38 cơ sở cung cấp số V2 cho phép kiểm V37. Bản cuối được xuất sau V37 mới. Lưới đầy đủ và các phép kiểm độ vững có thể chạy nhiều giờ; để tiếp tục sau khi bị ngắt, chạy lại **cùng lệnh trong cùng bản repo** để dùng trạng thái và cache đã lưu.

## Chạy riêng từng giai đoạn

| Lệnh PowerShell | Công việc |
|---|---|
| `& '.\run_all.ps1' -Stage Data` | V01–V15 và tái lập bốn MAE V1 ở V09 |
| `& '.\run_all.ps1' -Stage Development -Threads 4` | V16–V23, chọn trên D1/D2 và xác minh |
| `& '.\run_all.ps1' -Stage FirstGate -Threads 4` | V24 và duy nhất tổ hợp I/C0/F3/seed 42 để kiểm đầu tiên |
| `& '.\run_all.ps1' -Stage Evaluation -Threads 4` | Kiểm gate, chạy V25a–V36 và chốt bảng cơ sở V38 |
| `& '.\run_all.ps1' -Stage V37 -Threads 4` | Refit V1 trên điều kiện chung và ghép dự báo V2 đã xác minh |
| `& '.\run_all.ps1' -Stage Publish` | Dựng Word, kết luận V38 cập nhật và poster từ lượt chạy hiện tại |

Thứ tự là thứ tự trong bảng. Xem `work/logs/`, `pipeline/V24_V40/logs/steps/` và `pipeline/V24_V40/V37_moi/logs/` để theo dõi. Mỗi nhánh giữ cache dưới `cache/` hoặc `logs/Vxx/` và xuất bảng chính ở `out/`. Trình chạy dừng khi kiểm tra thất bại, ghi đường dẫn log và giữ các fit đã kiểm được. Khi dữ liệu, code hoặc phiên bản tính toán thay đổi, dùng bản repo sạch để chạy mới. Repo không đóng gói cache của các lượt gốc.

Sau `Full` hoặc `Publish`, mở `pipeline/V24_V40/V37_moi/Bao_cao_Codex_V24_V40.docx`, `Bao_cao_V37.docx`, `out/poster_V40.pdf` và `out/delivery_status.csv` trong cùng nhánh V37 mới.

## Dựng lại Word và poster từ bảng có sẵn

~~~powershell
& '.\run_all.ps1' -Stage Reports
~~~

Chế độ này kiểm các bảng V28–V37 và dựng tài liệu dưới `work/reports_snapshot/V37_moi/` từ các bảng nhỏ đã chốt. Dùng Python để dựng Word và PDF, không cần cài Word, Codex hoặc Poppler để tạo tệp. [Báo cáo đã công bố](reports/) lấy từ bản V37 mới trong hồ sơ và có sẵn để đọc ngay.

## Demo và các nhánh nguồn

~~~powershell
& '.\run_all.ps1' -Stage Demo
~~~

Demo gọi ba model **CatBoost_ref** của Evaluation II trên một lượt giả định, in tổng số giây và phút ở C0/C1/C2. Đặt trước ba file `II_C0.cbm`, `II_C1.cbm`, `II_C2.cbm` tại `reference/khue/models/`. Đây là demo mô hình bàn giao của Khuê. Phép so chính dùng hệ mô hình V2 đã khóa.

[Khue](reference/khue/README.md) lưu cấu hình, bảng nhỏ và code nguồn của các artefact tham chiếu. [nhanh2_v2](alternatives/nhanh2_v2/README.md) là lượt đối chiếu độc lập, có lệnh riêng và giữ nguồn xuất xứ riêng.

```text
IRONMAN_70_3_GitHub/
├── run_all.ps1, requirements.txt, manifest.csv
├── config/       Thiết kế V24 để đối chiếu
├── data/         Hướng dẫn và checksum đầu vào đặt riêng
├── pipeline/     Code Codex V01–V40, gồm V37_moi
├── reference/    Metadata nguồn, notebook V1 và bảng đã chốt
├── reports/      Word và poster cuối đã cập nhật V37
├── alternatives/nhanh2_v2/
├── tools/
└── docs/
```

# Gói tham chiếu Khuê và notebook V1

Cấu hình `config/run.json`, các bảng `metrics/`, mã tái lập `scripts/` và cấu hình V1 được lấy từ gói bàn giao dự báo. Đặt đúng `predictions.parquet`, `cohort_manifest.parquet` và sáu `.cbm` từ gói Khuê theo [danh sách dữ liệu](../../data/inputs.csv). Các dự báo dự kiến được ghép theo resultid, kỳ, checkpoint, phương pháp và seed. Dự báo và nhãn theo giây.

Lượt tái lập được tác giả bàn giao chạy trên Python 3.12 với [requirements.txt](requirements.txt) trong thư mục này. Đây là **quy trình upstream tùy chọn**, dùng ba CSV cleaned_data. Chạy ở một bản sao riêng của thư mục Khuê nếu cần tái huấn luyện upstream, vì bước xuất ghi file dự báo và bảng kết quả. Các lệnh gốc theo thứ tự dưới đây, trong PowerShell ở bản sao đó.

~~~powershell
$csv = 'E:\Du lieu\cleaned_data'
python -X utf8 '.\scripts\run.py' $csv basic
python -X utf8 '.\scripts\run.py' $csv catboost
python -X utf8 '.\scripts\run.py' $csv rf
python -X utf8 '.\scripts\manifest.py' $csv
python -X utf8 '.\scripts\export.py' $csv
~~~

Khớp SHA-256 các dự báo và manifest với danh sách trước khi dùng thay gói gốc. `before_consistency_check.csv` là bảng lịch sử trong bàn giao dùng đối chiếu QC113. V08/V09 đọc code từ `v1/ML_model.ipynb`; V1 lịch sử có C0 và C2. Notebook chạy độc lập cần Jupyter, seaborn và CSV `ironman_cleaned_final.csv` trong thư mục làm việc. Chạy V08/V09 trong repo không cần Jupyter.

# Baseline Nikolaidis cho IRONMAN 70.3 V2

Đã fit bốn mô hình hồi quy tuyến tính đơn biến có hệ số chặn. Cấu trúc phương trình bơi và đạp xe dựa trên [Nikolaidis et al. (2023)](https://doi.org/10.1038/s41598-023-38181-y). Hệ số được ước lượng lại trên tập fit V2 của từng kỳ và từng mốc. Biến duy nhất tại post-swim là `SwimTime`, tại post-bike là `BikeTime`. Đầu ra là tổng thời gian về đích theo giây. Hệ số chặn có đơn vị giây và hệ số góc có đơn vị giây/giây.

## Dữ liệu và căn cứ nhận diện

Các đường dẫn dưới đây tính từ `D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung`.

| Tệp | Vai trò |
| --- | --- |
| `V24_V40/V29/tables_rq1_final.csv` và `V24_V40/scripts/score_locked.py` | Xác định LR chính thức của RQ1 là tổ hợp V25, F3, seed 42. |
| `V24_V40/scripts/locked_eval.py` và `V24_V40/out/design_lock_v2.json` | Xác định nguồn dữ liệu được khóa, khóa lượt, cửa sổ năm và SHA-256 của các ID từng tập. |
| `V06_V15/work_v2/out/split_roles.csv` | Manifest 1.152.658 dòng. Chọn fit và test theo vai trò của từng ID trong mỗi kỳ. |
| `V06_V15/work_v2/out/sample_master.csv` | 1.152.658 dòng. Ghép manifest theo `resultid`, `raceid`, `eventyear` để lấy nhãn và thời gian chặng theo giây. |
| `V24_V40/cache/V25/{I,II}_{C1,C2}_LR_F3_42.{json,parquet}` | Đối chiếu cấu hình và hash ID fit của từng lượt chạy LR, rồi đối chiếu từng khóa test với dự báo LR đã lưu. |
| `V24_V40/out/v28_prediction_checks.csv` và `V24_V40/out/locked_scoring_labels.parquet` | Đối chiếu bản ghi xác thực của dự báo LR và nhãn `FinishTime` từng lượt test. |

| Kỳ | Năm fit | Năm test | Lượt fit mỗi mốc | Lượt test mỗi mốc | Kỳ giải fit / test |
| --- | --- | --- | ---: | ---: | ---: |
| I | 2004–2016 | 2019–2020 | 495.489 | 125.912 | 440 / 127 |
| II | 2004–2018 | 2021–2023 | 697.267 | 329.366 | 643 / 258 |

Cả bốn tổ hợp khớp mẫu LR và nhãn chấm điểm RQ1. Hai mốc dùng cùng mẫu trong từng kỳ theo thiết kế V24. Bốn tệp Parquet chứa 910.556 dự báo test. Mỗi tệp có `period`, `checkpoint`, `resultid`, `raceid`, `eventyear`, `actual_finish_seconds`, `input_variable`, `split_seconds` và `predicted_finish_seconds`. Không có ID trùng, lượt bị mất hoặc dự báo thiếu trong mỗi tổ hợp. Sai khác lớn nhất khi tính lại dự báo từ hệ số là 0 giây.

## Chạy lại

Cần Python 3.11 trở lên và các gói `numpy`, `pandas`, `pyarrow`, `scikit-learn`. Từ thư mục chứa script, chạy lệnh PowerShell dưới đây. Script ghi tệp vào cùng thư mục theo mặc định. Dùng `--output-dir` để chỉ định một thư mục có quyền ghi.

```powershell
python -X utf8 -B .\run_nikolaidis.py --project-root 'D:\2.IT\2.prj_school\1.Ironman'
```

`coefficients.csv` chứa hệ số và số lượt. `config_and_checks.json` chứa cấu hình, đường dẫn nguồn, SHA-256 của dữ liệu và kết quả kiểm tra theo từng tổ hợp.

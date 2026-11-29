# nhanh2_v2 · nhánh đối chiếu độc lập

Nguồn là `nhanh2/nhanh2_V2.zip` trong dự án, gói lồng `nhanh2_v2.zip`. Source, mô tả chạy và các phiên bản của lượt đó giữ riêng ở đây. Các kết quả nhánh này không phải số V24–V40 của Codex. Lượt nhánh 2 dùng thiết kế, bộ tên và cấu hình riêng ghi trong [README_RUN.md](README_RUN.md).

Trình chạy PowerShell dùng thư mục dữ liệu của repo. Khi muốn khớp môi trường ban đầu, tạo môi trường riêng từ [requirements_used.txt](requirements_used.txt) và truyền qua `-Python`. Từ gốc repo:

~~~powershell
& '.\alternatives\nhanh2_v2\run_all.ps1' -Python 'E:\Moi truong\nhanh2\Scripts\python.exe' -Threads 4
~~~

Chạy thử kiểm nguồn và MAE từ dự báo hiện có bằng `-Until s01_verify`. Mỗi lần chạy ghi `out/run_log.txt` và giữ dấu mốc theo bước. Chỉ dùng lại dấu mốc với cùng dữ liệu và môi trường.

Demo gốc của nhánh là `s09_figs_demo.py`. Dùng `-Until s09_figs_demo` để chạy đến demo sau các bước cần thiết. Bảng demo sinh ở `out/tables/demo_cases_II*` từ dữ liệu từng lượt được cấp quyền. Demo ba mốc của Khuê tại `run_all.ps1 -Stage Demo` là phép kiểm riêng nhanh hơn.

Bước s12 là tùy chọn. Muốn chạy, truyền `-ProjectV1` trỏ tới thư mục có `ironman_cleaned_final.csv` và notebook DBI202 nguyên gốc `ML model.ipynb` có output đếm. Notebook trong `reference/khue/v1/` giữ code dùng cho chuỗi chính. Kết quả s12 không thay V09.

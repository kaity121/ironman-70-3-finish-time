# Kiểm thử bàn giao

Kiểm trên Windows 11, PowerShell 7 và Python 3.13.14 x64 tại bản sao ở đường dẫn có khoảng trắng và dấu tiếng Việt. Môi trường kiểm thử riêng cài từ `requirements.txt`; `pip check` đạt. Kiểm cú pháp các script Python và PowerShell, các đường dẫn đầu vào và các tệp trong manifest. Trình kiểm báo đúng 17 tệp bắt buộc khi chưa đặt dữ liệu và xác nhận đủ 23 mã SHA-256 khi nhập cả nhóm kiểm kê.

| Phạm vi | Cách kiểm và kết quả |
|---|---|
| V01–V15 | Chạy từ `-Stage Data` với dữ liệu thật. V02 khớp ba bảng nguồn theo khóa và 160/160 ô đối chiếu snapshot ở V04. V06 khớp từng khóa và trường cờ, giữ 113 lượt loại và 144 lượt để kiểm độ nhạy. V08 khớp số đếm notebook, V09 refit LR/RF khớp cả bốn MAE trong 0,01 phút. V10 khớp 1.152.658 khóa mẫu và V14 có 329.366 lượt thuộc nhóm tên chưa gặp ở kỳ II. V03 dùng số đếm từ đúng bộ schema/ETL DBI202 đã đối chiếu, gồm bảy dòng SQL và không có dòng Python/notebook chứa khóa. |
| V16, V23 | Chạy lại đối chứng Development V16, kiểm 2.262.078 dự báo theo mốc. V23 có 34 phép kiểm và 24 nhóm chẩn đoán, dùng sáu model điểm gốc Khuê và dự báo Quantile Development đã lưu từ V22. |
| V24 và gate | Khóa so từng trường khoa học với thiết kế V24 phát hành. Gate chạy lại CatBoost điểm kỳ I/C0/F3/seed 42 trên mẫu test 125.912 lượt / 127 giải, sau khi nạp ba bảng tham số đã chọn và trạng thái kiểm chứng Development của lượt gốc. MAE seed 42 là 36,148127 phút và tệp Parquet gate trùng SHA-256 với gốc. |
| V25a | Kiểm lại dự báo B2 trong gói Khuê trên sáu tổ hợp kỳ/mốc, khớp ID fit/test và nhãn. Sai khác dự báo lớn nhất là 0 giây. |
| V28–V31 | Kiểm bảng kiểm V28 có 304 tổ hợp và 59.505.568 dòng dự báo. Tính lại 42 điểm MAE từ dự báo gốc đã kiểm hash và 36 nhóm khoảng Residual, Quantile, CQR từ cận đã lưu cùng nhãn V28. Kiểm bảng T/P, raw_tier, chiều chênh và số lượt/giải. |
| V37 mới | Tính lại MAE hai bên, tỷ lệ giảm và CI bootstrap của 24 cặp từ 910.556 dòng ghép đã lưu, đối chiếu hash, ID, nhãn và bảng phát hành. |
| V38–V40 từ bảng | `-Stage Reports` dựng được hai Word và poster trong bản sao không có dữ liệu thô. Cả 19 bảng của Word tổng hợp và 6 bảng của Word V37 khớp bản phát hành. Poster một trang, có chú thích V37. Word và poster đóng gói trùng byte với bản cuối nguồn. |
| Demo và nhánh độc lập | Demo Khuê nạp đúng ba model ở kỳ II và dự báo ở C0/C1/C2. Chạy s00–s01 của nhanh2_v2, xác nhận đủ đầu vào và 32 tổ hợp điểm tham chiếu. |

Việc kiểm chuyển thư mục phát hiện một đường dẫn còn trỏ tới cấu trúc thư mục Development cũ và một import còn thiếu ở công cụ xuất Word/PDF. Code bàn giao đã sửa hai điểm này. Tệp gốc của dự án được giữ tại chỗ. Repo không chứa dữ liệu theo lượt, Parquet, mô hình, bộ môi trường, log hoặc cache cũ. Rà nội dung dạng văn bản và metadata tài liệu để tìm đường dẫn cá nhân và mẫu thông tin đăng nhập.

Lượt kiểm không refit toàn bộ các lưới V17–V22, V25–V27 và V31, hay chạy lại toàn bộ V32–V37 từ đầu. V34–V36 đã đối chiếu theo code, log nguồn và bảng kết quả. Kết quả chấm lại ở RQ1, RQ3 và V37 sử dụng dự báo/cận/nhãn đã lưu. Muốn tạo mới toàn chuỗi, cần chuẩn bị các tệp nguồn đúng [SHA-256](../data/inputs.csv) rồi chạy chế độ `Full`.

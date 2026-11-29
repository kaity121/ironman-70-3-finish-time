# Nguồn web V06–V15

Các URL dưới đây ghi theo cách đã tiếp cận trong lượt này. Cột `web_source_url` của `location_map.csv` trỏ tới URL dùng cho từng lần tổ chức. Tên giải trong phép ghép lấy nguyên văn từ dữ liệu Đào. Địa điểm được định danh ở cấp thành phố tổ chức.

## Đã dùng làm căn cứ

| Tên trang | URL đầy đủ | Bước và giải/năm | Thông tin lấy từ trang | Quyết định |
|---|---|---|---|---|
| UNSD M49 | https://unstats.un.org/unsd/methodology/m49/ | V11 · EH, TF, VA | Western Sahara và French Southern Territories thuộc vùng Africa theo M49, Holy See thuộc Europe | Bổ sung Africa cho EH và TF, Europe cho VA |
| Augusta Sports Council · 30th Anniversary | https://www.augustasportscouncil.org/30th-anniversary-landing-page | V13 · Augusta, 2009–2018 | Tổng kết chuỗi kỳ tổ chức ở Augusta và mô tả đích ở trung tâm Augusta | Kết hợp với hồ sơ chuỗi giải của Hội đồng và năm trong CSV để gán các kỳ Augusta cũ vào `us-ga-augusta`. Đây là bằng chứng cấp chuỗi giải |
| Augusta Sports Council · IRONMAN 70.3 Augusta | https://www.augustasportscouncil.org/ironman-703-augusta | V13 · Augusta, lịch sử từ 2009 | Hội đồng ghi năm khởi đầu 2009 và địa điểm đích ở trung tâm Augusta | Hỗ trợ nhận dạng chuỗi giải Augusta ở Georgia, Hoa Kỳ |
| Augusta Sports Council · Annual Report 2019 | https://static1.squarespace.com/static/5e9478363c65c92cd8eb22c0/t/5e95f6195c98dd67e4d346ff/1586886191992/2019%2BAugusta%2BSports%2BCouncil%2BAnnual%2BReport.pdf | V13 · Augusta 2019, raceid 651 | Báo cáo năm xác nhận IRONMAN 70.3 Augusta 2019 và đường bơi từ Augusta Riverwalk Marina | Gán tên `IRONMAN 70.3 Augusta` của Kaggle vào `us-ga-augusta` |
| Endurance Data · Ironman 70.3 Augusta 2021 | https://www.endurance-data.com/en/statistics/589-ironman-703-augusta/ | V06, V13 · Augusta 2021, raceid 780 | Trang ghi Augusta, Georgia, USA, ngày 26/09/2021. Bàn giao V05 đã dùng cùng mã sự kiện 589 để đối chiếu các bộ thời gian | Gán `Ironman 70.3 Augusta` của Endurance vào cùng `us-ga-augusta` với tên Kaggle, giữ các cờ thời gian theo phép kiểm ID |
| Endurance Data · Ironman 70.3 Augusta 2022 | https://www.endurance-data.com/en/statistics/750-ironman-703-augusta/ | V13 · Augusta 2022, raceid 858 | Augusta, Georgia, USA, ngày 25/09/2022 | Gán `us-ga-augusta` |
| Endurance Data · Ironman 70.3 Augusta 2023 | https://www.endurance-data.com/en/statistics/928-ironman-703-augusta/ | V13 · Augusta 2023, raceid 956 | Augusta, Georgia, USA, ngày 24/09/2023 | Gán `us-ga-augusta` |
| PTO · Ironman 70.3 Oceanside | https://stats.protriathletes.org/race/im-703-california | V13 · Oceanside, 2017–2019 và 2021–2023 | Hồ sơ giải có đường dẫn `im-703-california`, tiêu đề Ironman 70.3 Oceanside và địa điểm Oceanside, California, USA. Lịch sử liệt kê đủ sáu kỳ | Ghép `IRONMAN 70.3 Oceanside California`, `IRONMAN 70.3 Oceanside` và `Ironman 70.3 Oceanside` thành `us-ca-oceanside` |
| TriFind · IronMan 70.3 Oceanside 2017 | https://www.trifind.com/re_343387/IronMan703Oceanside | V13 · Oceanside 2017, raceid 502 | Trang ghi IronMan 70.3 Oceanside, ngày 01/04/2017, Oceanside, California | Đối chiếu tên Kaggle có hậu tố California với cùng thành phố |

## Đã thử mở nhưng chưa đủ bằng chứng

| Tên trang | URL đầy đủ | Bước và giải/năm | Thông tin lấy từ trang | Quyết định |
|---|---|---|---|---|
| Augusta Sports Council · Annual Report 2022 | https://www.augustasportscouncil.org/s/2022-Annual-Report.pdf | V13 · Augusta 2022 | Lần mở gặp lỗi chuyển hướng | Dùng trang thống kê đúng kỳ 2022 của Endurance Data |
| IRONMAN · Oceanside Athlete Guide 2024 | https://www.ironman.com/sites/default/files/2024-10/im_70.3_oceanside_athlete_guide_english_2024.pdf | V13 · Oceanside | Lần mở trả lỗi 402. Kết quả tìm kiếm nói về kỳ 2024 | Dùng lịch sử đúng năm của PTO và đối chiếu 2017 bằng TriFind |

## Kết quả chỉ xuất hiện khi tìm kiếm

| Tên trang | URL đầy đủ | Bước và giải/năm | Thông tin hiển thị trong tìm kiếm | Quyết định |
|---|---|---|---|---|
| Augusta CEO · Augusta Returns for Next Three Years | https://augustaceo.com/news/2017/09/ironman-703-augusta-returns-next-three-years/ | V13 · Augusta 2017–2020 | Công bố lịch dự kiến, có năm 2020 | Lịch dự kiến chưa xác nhận một kỳ đã diễn ra |
| AI TRI+ · IRONMAN 70.3 Augusta race archive | https://ai-triathlon-result.teraren.com/en/archive/im703_augusta | V13 · Augusta 2009–2023 | Kết quả tìm kiếm hiện danh sách kỳ tổ chức | Chỉ dùng để nhận diện ứng viên nguồn |
| Endurance Data · Oceanside 2021 | https://www.endurance-data.com/de/statistiken/611-ironman-703-oceanside/ | V13 · Oceanside 2021 | Trích đoạn ghi Oceanside, California, USA | Căn cứ dùng trong bản đồ là hồ sơ PTO |
| Endurance Data · Oceanside 2022 | https://www.endurance-data.com/en/results/638-ironman-703-oceanside/all/32/ | V13 · Oceanside 2022 | Trích đoạn hiển thị tiêu đề và bảng kết quả | Căn cứ dùng trong bản đồ là hồ sơ PTO |
| Endurance Data · Oceanside 2023 | https://www.endurance-data.com/en/results/818-ironman-703-oceanside/all/39/ | V13 · Oceanside 2023 | Trích đoạn hiển thị tiêu đề và bảng kết quả | Căn cứ dùng trong bản đồ là hồ sơ PTO |
| IRONMAN · 2025 IRONMAN 70.3 Texas | https://regus.ironman.com/event/2025-ironman-703-texas | V13 · Texas | Trích đoạn ghi Galveston, Texas năm 2025 | Các kỳ 2004–2023 của Texas vẫn chưa xác minh |
| TriTimes · Oceanside All Editions | https://www.tritimes.org/courses/im703-oceanside | V13 · Oceanside 2005 | Trích đoạn liệt kê năm 2005 | `IRONMAN Oceanside` 2005 giữ trạng thái chưa xác minh, cần hồ sơ kỳ tổ chức và cự ly |

Các raceid chưa có căn cứ xác minh mang trạng thái `unverified` và có ô URL trống trong bảng bản đồ. Các tên chứa Championship, World, Virtual hoặc TBD được đánh dấu để rà riêng thành phố và kỳ tổ chức.


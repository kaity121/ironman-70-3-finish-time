# RQ3 – ĐỘ BẤT ĐỊNH CỦA DỰ BÁO THỜI GIAN HOÀN THÀNH IRONMAN 70.3

**Phụ trách:** Đào  
**Phạm vi dữ liệu:** Quy trình đánh giá đã khóa cấu hình V24–V40 (mã thiết kế `IRONMAN-70.3-V2-V24-1`, nhánh `IRONMAN_70_3_GiaHoi`)  
**Câu hỏi nghiên cứu (RQ3):**  
> *Ở từng mốc tiến trình cuộc đua — Trước giải ($C_0$), Sau bơi ($C_1$), Sau đạp xe ($C_2$) — và qua hai kỳ đánh giá tương lai (Evaluation I và II), ba phương pháp tạo khoảng dự báo — Sai số lịch sử (Residual), CatBoost Quantile (Quantile) và Conformalized Quantile Regression (CQR) — đạt độ phủ thực tế (Empirical Coverage), độ rộng trung vị (Median Width) và điểm số khoảng dự báo (Interval Score) như thế nào so với hai mức độ phủ danh nghĩa $80\%$ và $90\%$?*

---

## 1. Lý do đặt câu hỏi và giải thích bài toán bằng ví dụ

### 1.1. Dự báo điểm khác gì với khoảng dự báo đối với người dùng?
Một mô hình **dự báo điểm** (như Random Forest, CatBoost điểm ở RQ1 hay mô hình trong nghiên cứu của Thuany et al., 2025) chỉ trả về một con số duy nhất — ví dụ: *"Vận động viên A dự kiến hoàn thành trong 330 phút (5 giờ 30 phút)"*. Con số này cho biết mức trung tâm kỳ vọng, nhưng **không cho biết ước lượng đó có thể dao động ± bao nhiêu phút**, khiến vận động viên, huấn luyện viên hoặc ban tổ chức khó đánh giá rủi ro khi lập kế hoạch dinh dưỡng, cắt giờ (*cutoff*) hay điều phối về đích.

Ngược lại, một **khoảng dự báo** $[l_i, u_i]$ trả về một vùng giá trị đi kèm **mức độ phủ danh nghĩa** $(1 - \alpha)$, thường chọn là **$80\%$** ($\alpha = 0,20$) hoặc **$90\%$** ($\alpha = 0,10$). Các chỉ số đánh giá và đơn vị sử dụng xuyên suốt báo cáo được quy ước như sau:

- **Mức độ phủ danh nghĩa $80\%$ (hoặc $90\%$):** Là mục tiêu độ phủ theo thiết kế phương pháp (kỳ vọng khoảng $80\%$ hoặc $90\%$ lượt thi có thời gian về đích thực tế $y_i$ nằm trong $[l_i, u_i]$). Mức $90\%$ đặt mục tiêu bao phủ cao hơn mức $80\%$ nên khoảng thường rộng hơn. **Lưu ý:** mức độ phủ danh nghĩa không bảo đảm tỷ lệ rơi ngoài khoảng luôn bị chặn cứng ở $20\%$ hay $10\%$ trên mọi tập dữ liệu mới; **độ phủ thực tế trên tập kiểm tra (Test) có thể khác** do quy mô mẫu hữu hạn và sự khác biệt giữa phân phối dữ liệu Calibration và Test.
- **Độ phủ thực tế (*Empirical Coverage*, đơn vị: $\%$):** Tỷ lệ phần trăm các lượt thi trong tập kiểm tra (Test) thực sự thỏa $l_i \le y_i \le u_i$. Nếu độ phủ thực tế gần mức độ phủ danh nghĩa, phương pháp có khả năng hiệu chỉnh phù hợp hơn với mục tiêu đặt ra. Tuy nhiên, không nên xem độ phủ vượt mức danh nghĩa lúc nào cũng tốt hơn (một khoảng quá rộng có thể phủ cao nhưng kém hữu ích), mà **cần xem xét đồng thời độ rộng khoảng và Interval Score để đánh giá chất lượng tổng thể**.
- **Độ lệch độ phủ (*Coverage gap*, đơn vị: điểm phần trăm — $pp$):** Hiệu số $(\text{Coverage} - \text{Nominal}) \times 100$, trong đó `Coverage` và `Nominal` được tính dưới dạng tỷ lệ từ `0` đến `1` trước khi nhân `100`. Ví dụ $(0,784 - 0,800) \times 100 = -1,6\text{ pp}$ (dùng $pp$ để không nhầm với thay đổi phần trăm tương đối).
- **Độ rộng trung vị (*Median Width*, đơn vị: phút):** Trung vị của độ rộng $w_i = u_i - l_i$ trên toàn tập kiểm tra (Test). Khoảng càng hẹp thì dự báo càng có giá trị thực tiễn, nhưng hẹp quá mức có thể làm giảm độ phủ. Báo cáo dùng **trung vị** thay cho trung bình để tránh bị kéo lệch bởi một số ít ngoại lệ cực đoan.
- **Điểm số khoảng dự báo (*Interval Score — IS*, đơn vị: phút):** Thước đo tổng hợp đánh giá đồng thời độ rộng và hình phạt khi quan sát rơi ngoài khoảng. Trên từng lượt thi $i$:
  $$\text{IS}_i = (u_i - l_i) + \frac{2}{\alpha}\Big(\max(l_i - y_i, 0) + \max(y_i - u_i, 0)\Big)$$
  Chỉ số báo cáo trong các bảng là **Interval Score trung bình** trên toàn bộ $n$ lượt thi của tập kiểm tra (Test):
  $$\overline{\text{IS}} = \frac{1}{n}\sum_{i=1}^{n}\text{IS}_i$$
  Trong đó $\frac{2}{\alpha} = 10$ ở mức $80\%$ ($\alpha = 0,20$) và $\frac{2}{\alpha} = 20$ ở mức $90\%$ ($\alpha = 0,10$). **$\overline{\text{IS}}$ càng thấp càng tốt**: khoảng vừa hẹp vừa bao phủ đúng thì $\overline{\text{IS}}$ thấp; khoảng hẹp nhưng để lọt nhiều VĐV ra ngoài sẽ bị phạt gấp 10–20 lần số phút bị hụt.
- **Hệ số hiệu chỉnh ($R$ của Residual, $c$ của CQR — đơn vị: phút):** Bán kính hoặc lượng mở rộng mỗi phía của khoảng dự báo được tính từ tập Calibration.

### 1.2. Ví dụ minh họa cách hiểu khoảng dự báo
Giả sử ở tình huống giả định, mô hình dự báo điểm thời gian hoàn thành của một VĐV là **330 phút**. Khác với dự báo điểm chỉ cung cấp một con số duy nhất, khoảng dự báo ở mức danh nghĩa $80\%$ còn cho người dùng một vùng tham chiếu (ví dụ $[290; 370]$ phút) để lượng hóa độ bất định thay vì chỉ nhìn vào mốc 330 phút. **Đây là khoảng minh họa giả định để giải thích khái niệm, không phải kết quả dự báo thực tế của mô hình và không hàm ý rằng khoảng $[290; 370]$ đã được kiểm chứng có độ phủ $80\%$.**

Đối chiếu trên **dữ liệu thực tế toàn tập kiểm tra (Test) của Evaluation I** (2019–2020, seed 42, nguồn `final_rq3_numbers.csv`), tại mức danh nghĩa **$80\%$**:
- Ở mốc **Trước giải ($C_0$)**, phương pháp **CQR** đạt **độ rộng trung vị là `113,9 phút`** và **độ phủ thực tế là `78,4%`**.
- Khi có thêm thông tin chặng bơi và chặng đạp xe (**Sau đạp xe, $C_2$**), **độ rộng trung vị của CQR giảm còn `45,1 phút`**, trong khi **độ phủ thực tế vẫn là `78,4%`**.

Trong ví dụ **CQR** tại **Evaluation I**, mức danh nghĩa **$80\%$**, việc bổ sung thông tin bơi và đạp xe giúp độ rộng trung vị giảm khoảng **`60,5%`** từ $C_0$ đến $C_2$, trong khi độ phủ quan sát được giữ ở mức **`78,4%`**. *(Lưu ý: `113,9 phút` và `45,1 phút` là độ rộng trung vị thống kê trên toàn tập kiểm tra, không phải độ rộng riêng của một VĐV cụ thể có thời gian 330 phút).*

---

## 2. Thiết kế phép so và ba phương pháp tạo khoảng

### 2.1. Phân chia dữ liệu và tóm tắt thiết kế thực nghiệm
Cả ba phương pháp đều được xây dựng và đánh giá trên **cùng thiết kế dữ liệu chuẩn hóa theo thời gian** tại ba mốc độc lập:
- **Trước giải ($C_0$):** biến nền (giới tính, nhóm tuổi `AgeBand`, năm thi đấu, quốc gia `countryiso`, tên cuộc thi `eventlocation`).
- **Sau bơi ($C_1$):** biến $C_0 + \text{SwimTime}$.
- **Sau đạp xe ($C_2$):** biến $C_0 + \text{SwimTime} + \text{BikeTime}$.

| Thành phần | Evaluation I | Evaluation II |
| :--- | :--- | :--- |
| **Giai đoạn Fit / Calibration / Test** | `2004–2016` / `2017–2018` / `2019–2020` | `2004–2018` / `2019–2020` / `2021–2023` |
| **Số lượt Fit** | `495.489` (`440` giải) | `697.267` (`643` giải) |
| **Số lượt Calibration** | `201.778` (`203` giải) | `125.912` (`127` giải) |
| **Số lượt Test** | `125.912` | `329.366` |
| **Số giải trong Test** | `127` | `258` |
| **Chuyển dịch dữ liệu** | Cùng nguồn **Kaggle** qua thời gian | Đổi đồng thời **thời gian** và **nguồn** (Kaggle $\to$ Endurance-Data) |
| **Seed chính (và seed kiểm nhạy)** | `42` (kiểm nhạy: `2026`, `31415`) | `42` (kiểm nhạy: `2026`, `31415`) |
| **Mức danh nghĩa** | `80%`, `90%` | `80%`, `90%` |

- **Chọn siêu tham số & số vòng dừng sớm:** Thực hiện trước trên hai fold phát triển (`D1`: Fit 2004–2012, Val 2013–2014; `D2`: Fit 2004–2014, Val 2015–2016) rồi khóa cứng (`V19_selected.csv` cho CatBoost điểm; `V22_selected.csv` tối ưu mean pinball loss cho CatBoost Quantile). **Tập kiểm tra (Test) tuyệt đối không tham gia vào việc chọn siêu tham số hay ngưỡng hiệu chỉnh.**
- **Kiểm tra độ nhạy dữ liệu (`QC144`):** Tại Evaluation II, kiểm tra lại toàn bộ chỉ số khoảng khi loại bỏ đúng 144 dòng dữ liệu nghi vấn bất nhất (`qc_sensitivity_intervals.csv`).

### 2.2. Mô tả ba phương pháp tạo khoảng
1. **Residual (Khoảng sai số lịch sử — Đối chứng đồng nhất):**
   - Dùng mô hình dự báo điểm **CatBoost điểm (`CB_point`, bộ biến F3)** huấn luyện trên tập *Fit*.
   - Trên tập *Calibration*, tính sai số tuyệt đối $r_i = |y_i - \hat{p}_i|$ (phút), sau đó lấy phân vị hữu hạn tại hạng $k = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$ làm bán kính cố định $R$ (code đánh giá kiểm tra điều kiện biên $1 \le k \le n_{\text{cal}}$; với $n_{\text{cal}} \ge 125.912$ và mức $80\%/90\%$, điều kiện này luôn thỏa mãn).
   - Với mọi VĐV trong tập *Test*, tạo khoảng đối xứng $[\hat{p}_{\text{test}} - R,\; \hat{p}_{\text{test}} + R]$.
   - *Đặc điểm:* Độ rộng của mọi VĐV tại cùng một mốc là **như nhau** ($2R$), không thích nghi theo đặc điểm cá nhân hay độ khó từng giải.

2. **Quantile (CatBoost Quantile — Khoảng thích nghi theo cá nhân):**
   - Huấn luyện các mô hình **CatBoost Quantile** với hàm mất mát *pinball loss* trên tập *Fit* (lưới siêu tham số ở `V22_selected.csv` chọn theo pinball loss trung bình của 5 phân vị `q05, q10, q50, q90, q95`), trong đó dùng 4 cận `q05, q10, q90, q95` để dựng khoảng (cặp `[q10, q90]` cho mức $80\%$ và `[q05, q95]` cho mức $90\%$).
   - Do các mô hình phân vị huấn luyện độc lập, một tỷ lệ nhỏ lượt thi có hiện tượng **giao cắt cận (*quantile crossing*)** (tỷ lệ cao nhất ghi nhận qua mọi seed/vai trò là `1,21%` tại Eval I / $C_2$ / seed 31415 Test và `0,83%` tại Eval I / $C_0$ / seed 42 Test). Trước khi dựng khoảng, 4 cận `[q05, q10, q90, q95]` được sắp xếp theo thứ tự không giảm trên từng lượt thi (`np.sort`), bảo đảm $l_i \le u_i$ và khoảng $80\%$ lồng trong khoảng $90\%$ mà không làm thay đổi `q50` gốc ở RQ1.
   - **Không dùng tập Calibration** để hiệu chỉnh thêm (hệ số hiệu chỉnh = `0,0` phút).

3. **CQR (Conformalized Quantile Regression — Romano et al., 2019):**
   - Khởi đầu từ cặp cận $[l_i, u_i]$ đã sắp thứ tự của **CatBoost Quantile**.
   - Trên tập *Calibration*, tính điểm bất tương hợp hai phía $E_i = \max(l_i - y_i,\; y_i - u_i)$, lấy phân vị hữu hạn tại hạng $k = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$ và chặn dưới tại $0$: $c = \max\big(0,\; q_k(\{E_i\})\big)$.
   - Trên tập *Test*, hiệu chỉnh cặp cận thành $[l_{\text{test}} - c,\; u_{\text{test}} + c]$. Khi $c > 0$, khoảng mở rộng đối xứng thêm $2c$ phút, vừa giữ nguyên cấu trúc thích nghi theo từng cá nhân của Quantile vừa điều chỉnh mức phủ dựa trên Calibration.

---

## 3. Kết quả chính theo mốc và kỳ đánh giá

### Bảng 3.1. Kết quả toàn diện của ba phương pháp tạo khoảng (Seed 42 — Bảng chính)

*Quy ước đọc:* **Phủ [lệch]** = Empirical Coverage ($\%$) và độ lệch so với danh nghĩa ($pp$); **Rộng TV** = Median Width (phút); **IS** = Interval Score trung bình $\overline{\text{IS}}$ (phút, càng nhỏ càng tốt); **Hiệu chỉnh** = $R$ với Residual hoặc $c$ với CQR (phút).

| Kỳ | Mốc | Mức | Residual (Phủ [lệch] / Rộng TV / IS / $R$) | Quantile (Phủ [lệch] / Rộng TV / IS) | CQR (Phủ [lệch] / Rộng TV / IS / $c$) |
| :---: | :---: | :---: | :--- | :--- | :--- |
| **I** | **$C_0$** | **80%** | **79,7%** (`-0,3 pp`) / 114,3 / 160,2 / *57,2* | 75,3% (`-4,7 pp`) / **107,3** / 158,5 | 78,4% (`-1,6 pp`) / 113,9 / **157,5** / *3,3* |
| **I** | **$C_0$** | **90%** | **89,8%** (`-0,2 pp`) / 146,9 / 190,7 / *73,5* | 86,5% (`-3,5 pp`) / **137,7** / 184,4 | 89,0% (`-1,0 pp`) / 145,6 / **182,7** / *4,0* |
| **I** | **$C_1$** | **80%** | 78,8% (`-1,2 pp`) / **87,5** / 126,2 / *43,7* | 77,7% (`-2,3 pp`) / 91,5 / 124,9 | **79,0%** (`-1,0 pp`) / 93,6 / **124,7** / *1,1* |
| **I** | **$C_1$** | **90%** | **89,3%** (`-0,7 pp`) / **112,8** / 151,2 / *56,4* | 87,8% (`-2,2 pp`) / 114,8 / 146,7 | 89,0% (`-1,0 pp`) / 118,0 / **146,2** / *1,6* |
| **I** | **$C_2$** | **80%** | **79,0%** (`-1,0 pp`) / 44,5 / 66,7 / *22,3* | 76,6% (`-3,4 pp`) / **43,4** / 65,1 | 78,4% (`-1,6 pp`) / 45,1 / **64,9** / *0,8* |
| **I** | **$C_2$** | **90%** | **89,8%** (`-0,2 pp`) / 60,1 / 80,9 / *30,0* | 86,1% (`-3,9 pp`) / **54,1** / 77,9 | 88,3% (`-1,7 pp`) / 57,1 / **77,1** / *1,5* |
| **II** | **$C_0$** | **80%** | 71,8% (`-8,2 pp`) / **112,0** / 190,3 / *56,0* | 74,9% (`-5,1 pp`) / 120,5 / 183,1 | **76,2%** (`-3,8 pp`) / 123,5 / **182,4** / *1,5* |
| **II** | **$C_0$** | **90%** | 83,6% (`-6,4 pp`) / **143,7** / 230,9 / *71,8* | 85,9% (`-4,1 pp`) / 152,2 / 212,6 | **86,7%** (`-3,3 pp`) / 154,9 / **211,5** / *1,4* |
| **II** | **$C_1$** | **80%** | 70,3% (`-9,7 pp`) / **85,2** / 158,8 / *42,6* | 74,2% (`-5,8 pp`) / 93,4 / 151,5 | **75,6%** (`-4,4 pp`) / 96,0 / **150,9** / *1,3* |
| **II** | **$C_1$** | **90%** | 82,6% (`-7,4 pp`) / **110,8** / 198,8 / *55,4* | 85,3% (`-4,7 pp`) / 120,2 / 181,2 | **86,4%** (`-3,6 pp`) / 122,9 / **180,1** / *1,4* |
| **II** | **$C_2$** | **80%** | 73,8% (`-6,2 pp`) / **42,0** / 76,2 / *21,0* | **81,7%** (`+1,7 pp`) / 51,4 / **71,5** | 82,7% (`+2,7 pp`) / 52,5 / 71,6 / *0,6* |
| **II** | **$C_2$** | **90%** | 84,8% (`-5,2 pp`) / **56,1** / 96,0 / *28,0* | **89,9%** (`-0,1 pp`) / 65,5 / **85,7** | 90,9% (`+0,9 pp`) / 67,5 / 85,8 / *1,0* |

*Nguồn:* `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/final_rq3_numbers.csv`. Giá trị in đậm đánh dấu độ phủ gần mức danh nghĩa nhất, độ rộng trung vị hẹp nhất, và $\overline{\text{IS}}$ thấp nhất trong từng dòng.

### Hình 3.1. Độ phủ thực tế theo checkpoint so với mức độ phủ danh nghĩa 80% và 90% (Seed 42)
![Độ phủ thực tế theo checkpoint](fig_rq3_coverage_by_checkpoint.png)

*Nguồn:* Tổng hợp từ `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/final_rq3_numbers.csv`; hình lưu tại `IRONMAN_70_3_GiaHoi/reports/RQ3/fig_rq3_coverage_by_checkpoint.png`. *(Các bảng và hình bổ sung về chênh lệch phương pháp, độ nhạy 3 seed và so sánh độ rộng / Interval Score được đặt ở Mục 9 – Phụ lục).*

---

## 4. Diễn giải các kết quả và sự đánh đổi

### 4.1. Tác động của thông tin chặng ($C_0 \to C_1 \to C_2$): Độ rộng giảm khoảng 56%–63%
Khi biết thêm thời gian bơi ($C_1$) và đặc biệt là thời gian đạp xe ($C_2$), độ rộng khoảng dự báo giảm mạnh trên **cả ba phương pháp và cả hai kỳ**:
- Ở **Evaluation I** (mức $80\%$, CQR): độ rộng trung vị giảm từ **`113,9 phút`** ($C_0$) xuống **`93,6 phút`** ($C_1$, giảm `20,3 phút` hay **`-17,9%`**) và xuống còn **`45,1 phút`** ($C_2$, giảm tiếp `48,5 phút` hay **`-51,9%`**; tổng giảm từ $C_0 \to C_2$ là **`-60,5%`**). Ở mức $90\%$, độ rộng CQR cũng giảm **`-60,8%`** (từ `145,6` xuống `57,1 phút`), và $\overline{\text{IS}}$ cũng giảm đáng kể (`157,5` $\to$ `64,9 phút` ở mức $80\%$, giảm `58,8%`).
- Tính trên tất cả 12 tổ hợp phương pháp × mức danh nghĩa × kỳ, mức giảm độ rộng trung vị từ $C_0 \to C_2$ nằm trong khoảng **`56,4%–62,5%`** (`59,1%–61,1%` ở Evaluation I; `56,4%–62,5%` ở Evaluation II).
- Quan trọng hơn: ở Evaluation I, dù độ rộng trung vị giảm khoảng $60\%$, **độ phủ thực tế của CQR và Residual vẫn giữ ổn định** quanh `78,4%–79,7%` (mục tiêu $80\%$) và `88,3%–89,8%` (mục tiêu $90\%$). Điều này cho thấy việc bổ sung thông tin hai chặng đầu giúp giảm đáng kể độ bất định còn lại của thời gian hoàn thành (`FinishTime`).

### 4.2. Sự đánh đổi giữa "khoảng hẹp", "độ phủ" và tại sao Median Width khác hướng với Interval Score
1. **Ví dụ 1 — Khoảng hẹp nhưng thiếu phủ (`Evaluation I, C0, mức 80%`):**  
   **Quantile** cho độ rộng trung vị hẹp nhất (`107,3 phút`, hẹp hơn CQR `6,6 phút` và Residual `7,0 phút`), nhưng độ phủ thực tế tụt xuống chỉ còn **`75,3%`** (thiếu `-4,7 pp` so với $80\%$, tức gần $1/4$ VĐV bị trượt ngoài khoảng). Hệ quả là **$\overline{\text{IS}}$ của Quantile (`158,5 phút`) tệ hơn CQR (`157,5 phút`)**. Khi **CQR** nới thêm `6,6 phút` lên `113,9 phút`, độ phủ bật tăng `+3,1 pp` lên **`78,4%`** và đạt $\overline{\text{IS}}$ tốt nhất.
2. **Ví dụ 2 — Khoảng hẹp nhưng mất phủ nặng khi chuyển kỳ/nguồn (`Evaluation II, C1 và C2, mức 80%`):**  
   Tại **$C_1$**, **Residual** có độ rộng trung vị hẹp nhất (`85,2 phút`, hẹp hơn CQR `10,8 phút`), nhưng độ phủ thực tế rơi xuống chỉ còn **`70,3%`** (thiếu **`9,7 pp`**, tức gần $30\%$ VĐV nằm ngoài khoảng!) và đẩy $\overline{\text{IS}}$ lên tới **`158,8 phút`**, kém xa Quantile (`151,5`) và CQR (`150,9`). Tương tự tại **$C_2$**, Residual hẹp hơn CQR `10,5 phút` (`42,0` so với `52,5 phút`), nhưng độ phủ chỉ đạt `73,8%` (thiếu `-6,2 pp`), khiến $\overline{\text{IS}}$ của Residual (`76,2`) vẫn kém CQR (`71,6`) và Quantile (`71,5`).
3. **Tại sao `Median Width` và `Interval Score` có thể cho kết quả khác nhau?**  
   Lấy ví dụ **Evaluation II, $C_2$, mức $80\%$**:
   - **Quantile:** Median Width = `51,4 phút`; $\overline{\text{IS}}$ = `71,5 phút`; Coverage = `81,7%`.
   - **CQR:** Median Width = `52,5 phút`; $\overline{\text{IS}}$ = `71,6 phút`; Coverage = `82,7%`.
   - *Giải thích:* **Median Width** chỉ phản ánh độ rộng tại phân vị 50% (lượt thi điển hình ở giữa phân phối), hoàn toàn không nhìn thấy phần đuôi hay mức độ trượt ngoài khoảng. Ngược lại, **$\overline{\text{IS}}$** là trung bình cộng trên toàn bộ $n$ lượt thi gồm **cả độ rộng lẫn hình phạt $\frac{2}{\alpha} = 10$ lần cho mỗi phút trượt ngoài khoảng**. Ở $C_2$ Evaluation II, Quantile vốn đã vượt nhẹ ngưỡng $80\%$ (`81,7%`). Khi áp dụng CQR, khoảng dự báo được mở rộng thêm khoảng `1,12 phút` theo hệ số $2c$ từ dữ liệu gốc chưa làm tròn (`c ≈ 0,56 phút`, làm tròn trong bảng là `0,6 phút` nên $2c \approx 1,2$ phút; độ rộng trung vị trong bảng tăng `52,5 − 51,4 = 1,1 phút`). Phần mở rộng này làm tăng thành phần độ rộng trên toàn bộ tập Test. Trong khi đó, độ phủ chỉ tăng thêm `0,96 pp`; mức giảm hình phạt do các lượt thi được bao phủ thêm chưa đủ bù phần tăng độ rộng, khiến $\overline{\text{IS}}$ tăng nhẹ `+0,12 phút`.

### 4.3. Giá trị của bước hiệu chỉnh CQR và giới hạn khi chuyển nguồn (Evaluation I $\to$ II)
- **Khi tập Calibration và tập Test cùng nguồn Kaggle, không có sự thay đổi nguồn dữ liệu (Evaluation I):** CQR phát huy tác dụng rõ rệt. Ở cả 6 tổ hợp của Evaluation I, CQR tăng độ phủ thêm **`+1,24` đến `+3,10 pp`** so với Quantile, đưa độ phủ thực tế tiến gần hơn đến mức danh nghĩa (`78,4%–79,0%` cho $80\%$ và `88,3%–89,0%` cho $90\%$), chỉ tăng độ rộng trung vị thêm `1,6–7,9 phút` và **đều cải thiện (làm giảm) $\overline{\text{IS}}$**. Đồng thời, xét trong cả ba phương pháp, CQR đạt $\overline{\text{IS}}$ thấp nhất ở **10/12 tổ hợp** (toàn bộ 6 tổ hợp Eval I và 4 tổ hợp $C_0, C_1$ của Eval II) nhờ thích nghi độ rộng theo từng cá nhân thay vì dùng chung một bán kính $R$ (độ rộng toàn khoảng $2R$); còn khi chỉ so với Residual, CQR có $\overline{\text{IS}}$ thấp hơn ở cả **12/12 tổ hợp**. Dù vậy, khác biệt theo thời gian giữa hai giai đoạn 2017–2018 (Calibration) và 2019–2020 (Test) vẫn có thể tồn tại.
- **Khi tập Calibration và tập Test khác đồng thời cả thời gian lẫn nguồn (Evaluation II):**
  - Tại **Trước giải ($C_0$) và Sau bơi ($C_1$)**, cả 3 phương pháp đều thiếu phủ so với mục tiêu: Residual thiếu nặng nhất (`-6,4` đến `-9,7 pp`), Quantile thiếu `4,1–5,8 pp`, còn CQR dù cải thiện thêm `+0,8` đến `+1,4 pp` so với Quantile nhưng **vẫn chỉ đạt `75,6%–76,2%` (mục tiêu $80\%$) và `86,4%–86,7%` (mục tiêu $90\%$)**. Tình trạng thiếu phủ này **có thể liên quan đến sự khác biệt giữa tập Calibration 2019–2020 (Kaggle) và tập Test 2021–2023 (Endurance)**. Do hai yếu tố thời gian và nguồn dữ liệu thay đổi đồng thời, **thí nghiệm hiện tại chưa thể xác định riêng mức độ đóng góp của từng yếu tố**. Lưu ý thêm rằng **CQR có $\overline{\text{IS}}$ thấp nhất ở Eval II $C_0, C_1$ không đồng nghĩa với việc đã đạt đủ độ phủ mục tiêu** (`v38_conclusions.md`).
  - Riêng tại **Sau đạp xe ($C_2$) của Evaluation II** (seed 42), khi đã biết cả `SwimTime` và `BikeTime`, ở mức danh nghĩa $80\%$ **Quantile đạt `81,7%`** và **CQR đạt `82,7%`** (đều vượt mục tiêu); còn ở mức danh nghĩa $90\%$, **Quantile đạt `89,9%`** (sát mục tiêu) và **CQR đạt `90,9%`** (vượt mục tiêu). Ở hai tổ hợp sau đạp xe kỳ II này, Quantile có $\overline{\text{IS}}$ thấp hơn CQR khoảng **`0,08–0,12 phút`** (khi cộng thêm hiệu chỉnh CQR `+0,6` và `+1,0 phút`), tuy nhiên chênh lệch này rất nhỏ và **chưa có khoảng tin cậy thống kê cho hiệu số này nên chưa đủ cơ sở kết luận sự khác biệt có ý nghĩa**; trong khi đó CQR vẫn thấp hơn Residual ở cả hai mức (`71,6` vs `76,2` và `85,8` vs `96,0 phút`).
- **Tính ổn định trước seed và làm sạch dữ liệu (`QC144`):**
  - Qua 3 seed (`42, 2026, 31415`), thứ tự đánh giá ổn định ở Evaluation I; tại Evaluation II $C_2$, CQR luôn đạt `81,9%–82,7%` (mục tiêu $80\%$) và `90,9%–92,6%` (mục tiêu $90\%$).
  - Khi loại 144 dòng bất nhất ở Evaluation II (`qc_sensitivity_intervals.csv`), chênh lệch độ phủ lớn nhất chỉ **`0,024 pp`**, chênh lệch độ rộng trung vị tối đa **`0,004 phút`** và chênh $\overline{\text{IS}}$ tối đa **`0,23 phút`** — cho thấy kết quả RQ3 ít nhạy với 144 dòng dữ liệu nghi vấn được kiểm tra.

---

## 5. Kết luận RQ3, ranh giới diễn giải và giới hạn

### 5.1. Kết luận chính (4 điểm trọng tâm)
1. **Evaluation I (cùng nguồn Kaggle): CQR đưa độ phủ tiến sát mức danh nghĩa và đạt Interval Score thấp nhất.**  
   Xét qua ba mốc dự báo tại Evaluation I, độ phủ của CQR và Residual (xét chung cả hai phương pháp) dao động trong khoảng `78,4%–79,7%` ở mức độ phủ danh nghĩa $80\%$ và `88,3%–89,8%` ở mức độ phủ danh nghĩa $90\%$ (cụ thể: Residual `78,8%–79,7%` và `89,3%–89,8%`; CQR `78,4%–79,0%` và `88,3%–89,0%`), nhìn chung gần mục tiêu hơn so với Quantile thô. So với Quantile thô, CQR cải thiện tình trạng thiếu phủ (`+1,24` đến `+3,10 pp`) và đạt $\overline{\text{IS}}$ thấp nhất ở cả ba mốc và cả hai mức danh nghĩa tại Evaluation I, nhờ thích nghi độ rộng theo từng VĐV và hiệu chỉnh thêm trên tập Calibration (chỉ tăng độ rộng trung vị thêm `1,6–7,9 phút`, dù độ phủ vẫn còn hụt nhẹ `1,0–1,7 pp` dưới mức danh nghĩa ở một số tổ hợp như $C_0$ 80%).
2. **Evaluation II tại $C_0$ và $C_1$: Độ phủ suy giảm khi đánh giá trên giai đoạn và nguồn dữ liệu mới.**  
   Kết quả cho thấy cả ba phương pháp đều thiếu phủ tại hai mốc sớm này (`70,3%–76,2%` cho mục tiêu $80\%$). Xét trên toàn bộ Evaluation II, **Residual thiếu phủ từ `5,2` đến `9,7` điểm phần trăm** so với mức danh nghĩa; mức thiếu phủ lớn nhất xuất hiện tại $C_1$ (`-9,7 pp` ở mức $80\%$, bên cạnh `-8,2 pp` và `-6,4 pp` ở $C_0$, `-7,4 pp` ở $C_1$ $90\%$ và `-6,2 pp` / `-5,2 pp` ở $C_2$). Tuy nhiên, do thời gian và nguồn dữ liệu thay đổi đồng thời, **thí nghiệm chưa thể xác định riêng mức độ ảnh hưởng của từng yếu tố**. Vì vậy, về mặt triển khai, nhóm đề xuất thu thập một mẫu Calibration đại diện cho nguồn/giai đoạn mới để thực hiện *re-calibration* trước khi sử dụng khoảng dự báo tại $C_0$ và $C_1$. Đây là khuyến nghị dựa trên kết quả quan sát, chưa phải một quy trình triển khai đã được kiểm chứng trong thí nghiệm này.
3. **Evaluation II tại $C_2$: Khi đã có thông tin bơi và đạp xe, CQR vượt mục tiêu phủ và Quantile vượt/tiến sát mục tiêu.**  
   Khi có thêm `SwimTime` và `BikeTime`, độ rộng trung vị giảm khoảng **`56%–63%`** từ $C_0 \to C_2$ trên các phương pháp và mức danh nghĩa (`56,4%–62,5%` trong Evaluation II). Tại mốc $C_2$ (seed 42), ở mức danh nghĩa $80\%$, **Quantile đạt `81,7%`** và **CQR đạt `82,7%`** (đều vượt mục tiêu); còn ở mức danh nghĩa $90\%$, **Quantile đạt `89,9%`** (sát mục tiêu) và **CQR đạt `90,9%`** (vượt mục tiêu).
4. **Ranh giới giữa dự báo điểm và khoảng dự báo (liên hệ Thuany et al., 2025):**  
   Các đối chiếu với Thuany et al. (2025) chỉ thực hiện trên **dự báo điểm** (MAE ở RQ1), vì nghiên cứu của Thuany không xây dựng khoảng dự báo. Mọi kết luận về độ phủ, độ rộng và Interval Score trong RQ3 chỉ áp dụng cho ba phương pháp của nhóm (Residual, Quantile, CQR) trên nền bộ biến F3 của CatBoost.

### 5.2. Giới hạn chính của RQ3
- **Độ phủ biên (*marginal coverage*) chứ chưa phải theo từng nhóm nhỏ:** CQR và Residual được thiết kế để đạt độ phủ biên trên toàn bộ tập kiểm tra (Test) dưới giả định các mẫu Calibration và Test có tính trao đổi được (*exchangeability*). Kết quả này chưa đồng nghĩa với việc bảo đảm độ phủ cho từng nhóm tuổi hoặc từng giải đấu riêng lẻ (`Mondrian / group-conditional conformal`).
- **Tác động lẫn giữa thời gian và nguồn ở Evaluation II:** Việc thiếu phủ ở $C_0, C_1$ của Evaluation II đi cùng với thay đổi đồng thời giữa mùa giải (2021–2023) và nguồn thu thập (Kaggle $\to$ Endurance), nên không tách riêng được phần đóng góp của *temporal drift* và *source shift*.
- **Chưa có khoảng tin cậy thống kê (cluster-bootstrap) cho độ phủ, độ rộng trung vị và Interval Score:** Bảng Phụ lục 2 mới báo cáo biên dao động qua 3 seed huấn luyện (`42, 2026, 31415`) trên cùng tập Test cố định, chưa tính khoảng tin cậy *cluster bootstrap* theo giải đấu cho tỷ lệ bao phủ, `median_width_minutes`, `interval_score_minutes` cũng như các mức chênh lệch giữa phương pháp. Do đó, các chênh lệch rất nhỏ về Interval Score — chẳng hạn **`71,5` vs `71,6 phút`** tại Evaluation II $C_2$ (80%), **`85,7` vs `85,8 phút`** tại Evaluation II $C_2$ (90%), hay **`124,7` vs `124,9 phút`** tại Evaluation I $C_1$ (80%) — cần được hiểu là xấp xỉ nhau về mặt thực nghiệm vì chưa đủ bằng chứng suy luận thống kê để khẳng định sự khác biệt có ý nghĩa.
- **Vẫn còn một khoảng hụt nhỏ `1,0–1,7 pp` ở Evaluation I của CQR:** Dù hiệu chỉnh hữu hạn trên toàn tập Calibration, do khác biệt có thể có giữa 2017–2018 (Calibration) và 2019–2020 (Test), độ phủ của CQR vẫn thấp hơn danh nghĩa khoảng `1,0–1,7 pp`.

---

## 6. Kiểm tra bàn giao, kiểm toán mã nguồn & Truy vết nguồn

### 6.1. Trả lời 4 câu hỏi chốt trước khi ghép báo cáo
- **Đã so gì với gì?** So sánh 3 phương pháp tạo khoảng dự báo (**Residual**, **CatBoost Quantile**, **CQR**) trên cùng tập kiểm tra (Test) khóa tại 3 mốc — Trước giải ($C_0$), Sau bơi ($C_1$), Sau đạp xe ($C_2$) — 2 mức danh nghĩa ($80\%, 90\%$) và 2 kỳ (Eval I: 2019–2020 Kaggle; Eval II: 2021–2023 Endurance), kèm kiểm tra độ nhạy qua 3 seed và QC144.
- **Kết quả nào đáng nói nhất?** (1) Độ rộng trung vị thu hẹp **`56%–63%`** từ $C_0 \to C_2$; (2) ở **Evaluation I**, **CQR** cải thiện tình trạng thiếu phủ của Quantile (`+1,2` đến `+3,1 pp`) và đạt $\overline{\text{IS}}$ thấp nhất ở mọi mốc (cũng như 10/12 tổ hợp toàn bài khi xét cả 3 phương pháp, và thấp hơn Residual ở cả 12/12 tổ hợp); (3) khi đánh giá trên giai đoạn và nguồn mới ở **Evaluation II**, độ phủ suy giảm ở $C_0, C_1$ (Residual thiếu `5,2–9,7 pp` trên toàn Evaluation II; ngay cả CQR cũng chỉ đạt `75,6%–76,2%` ở $C_0, C_1$), và đến **Sau đạp xe ($C_2$)** (seed 42), tại mức $80\%$ **Quantile đạt `81,7%`** và **CQR đạt `82,7%`**, còn tại mức $90\%$ **Quantile đạt `89,9%`** (sát mục tiêu) và **CQR đạt `90,9%`** (vượt mục tiêu).
- **Vì sao kết quả đó đáng nói?** Nó chứng minh trực tiếp rằng **không thể nhìn vào khoảng hẹp hoặc chỉ số Interval Score thấp nhất để kết luận khoảng đủ tin cậy**, đồng thời chỉ ra giới hạn thực tế của Conformal Prediction khi Calibration và Test khác giai đoạn/nguồn ở các mốc sớm.
- **Nhóm có thể kết luận đến đâu?** Kết luận chắc chắn được hiệu quả tương đối của 3 phương pháp và sự thu hẹp độ rộng theo chặng trên cùng cohort khóa (`125.912` lượt Eval I, `329.366` lượt Eval II); **không** suy diễn rằng CQR giữ nguyên độ phủ 80%/90% nếu áp trực tiếp sang nguồn/giai đoạn mới mà không hiệu chỉnh lại ở $C_0, C_1$, và **không** quy kết riêng rẽ nguyên nhân cho thời gian hay nguồn ở Evaluation II.

### 6.2. Xác nhận kiểm tra mã nguồn phương pháp (Code Audit V24–V40)
Đã đối chiếu trực tiếp mã nguồn trong `locked_eval.py`, `score_locked.py`, `run_development.py` và `test_intervals.py`:

| Nội dung kiểm tra | Kết quả xác nhận từ mã nguồn | Vị trí đối chiếu |
| :--- | :--- | :--- |
| **Data leakage** | `pick()` tách rời `fit`/`calibration`/`test` không trùng `raceid`; `eval_train()` chỉ truyền `fit` vào `est.fit()`; nhãn thật chỉ ghép sau khi lưu dự báo (`persist`); `V19`/`V22` chọn siêu tham số trên `D1/D2`; `intervals()` tính $R, c$ chỉ trên `calibration`. | `locked_eval.py` (dòng 127, 248–285, 359); `run_development.py` (dòng 67–75, 250–275); `score_locked.py` (dòng 184–191) |
| **Quantile crossing** | Gom `["q05","q10","q90","q95"]` thành ma trận 4 cột rồi `np.sort(raw, axis=1)`. Chỉ số `(1, 2)` luôn dùng cho mức $80\%$ và `(0, 3)` dùng cho mức $90\%$, giữ nguyên `q50` gốc ở RQ1; với `>98,79%` dòng không giao cắt, thứ tự gốc `[q10, q90]` và `[q05, q95]` không đổi, còn `<1,21%` dòng giao cắt được sắp lồng nhau bảo đảm $l_i \le u_i$. | `score_locked.py` (dòng 176–191); `test_intervals.py` (dòng 46–48, 61–62); `rq3_crossing_by_seed.csv` |
| **CQR** | Trong hàm `critical(scores, coverage)` của `score_locked.py` (chấm chính), hạng $k = \lceil (n_{\text{cal}}+1)(1-\alpha) \rceil$ được lấy bằng `np.partition` và bắt buộc thỏa `check(0 < k <= len(scores))` (dừng lỗi nếu Calibration quá nhỏ; điều kiện luôn thỏa trong thực nghiệm vì $n_{\text{cal}} \ge 125.912$), rồi tính `correction = max(0., critical(max(lo - y, y - hi), level))`. Ở file unit test tách biệt `test_intervals.py` (V23), tác giả kiểm tra thêm nhánh xử lý `k > len(values)` trên một bản cài đặt thử nghiệm riêng. Đây là kiểm tra bổ sung cho trường hợp biên mảng rất nhỏ (`[1., 2.]`), không phải kiểm thử trực tiếp nhánh xử lý của hàm `critical()` trong mã chấm chính V24–V40. | `score_locked.py` (dòng 154–157, 188–191); `test_intervals.py` (dòng 21–36, 50–60) |
| **Interval Score** | `score = (hi - lo) + 2/(1 - coverage) * (max(lo - y, 0) + max(y - hi, 0))` tính trên từng lượt thi $i$, sau đó mới lấy `float(score.mean())` trên toàn tập Test. | `score_locked.py` (dòng 159–164) |
| **Seed** | Chỉ thay `random_seed=seed` trong `CatBoostRegressor` qua `42, 2026, 31415`; mọi partition `fit/cal/test` bị khóa SHA-256 (`ids(d)`). | `locked_eval.py` (dòng 39, 269–271, 471–474); `score_locked.py` (dòng 171–211) |
| **QC144** | Loại đúng 144 dòng `flag_inconsistent144` khớp V06 ở Evaluation II Test (`329.366` $\to$ `329.222` lượt), số giải giữ nguyên **`258`** trước và sau khi loại. | `score_locked.py` (dòng 214–258); `qc_sensitivity_intervals.csv` |
| **Cohort** | `check(r[["valid_C0","valid_C1","valid_C2"]].all().all())` khóa cùng tập lượt thi cho cả 3 mốc (`125.912`/`127` ở Eval I; `329.366`/`258` ở Eval II). | `locked_eval.py` (dòng 122–126); `final_rq3_numbers.csv` |

*Phạm vi xác minh:* Các bảng CSV, công thức trong mã nguồn, giá trị trong bảng báo cáo và biểu đồ đã được kiểm tra chéo đầy đủ qua `tools/run_rq3_report.py`; việc tái huấn luyện toàn bộ chuỗi từ dữ liệu thô chưa thực hiện tại chỗ vì repo không đóng gói các tệp CSV thô ban đầu (theo `docs/VERIFICATION.md`).

### 6.3. Nguồn tệp truy vết trong repository (`IRONMAN_70_3_GiaHoi/`)
- Báo cáo và script tái lập/kiểm tra tự động RQ3: `IRONMAN_70_3_GiaHoi/reports/RQ3/RQ3_REPORT.md`, `IRONMAN_70_3_GiaHoi/tools/run_rq3_report.py` (hỗ trợ `--validate-only`), và `IRONMAN_70_3_GiaHoi/reports/RQ3/rq3_validation_checks.json`
- Số liệu bảng chính (seed 42): `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/final_rq3_numbers.csv` và `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/rq3_final.csv`
- Chênh lệch cặp phương pháp (`CQR − Quantile`, `Quantile − Residual`): `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/rq3_method_deltas.csv`
- Độ nhạy theo seed (`2026`, `31415`) và tỷ lệ giao cắt cận: `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/rq3_seed_sensitivity.csv`, `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/rq3_crossing_by_seed.csv`
- Độ nhạy QC144 cho khoảng dự báo: `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/qc_sensitivity_intervals.csv`
- Mã nguồn tính khoảng, chọn siêu tham số và quy chuẩn V38: `IRONMAN_70_3_GiaHoi/pipeline/V24_V40/scripts/score_locked.py`, `IRONMAN_70_3_GiaHoi/pipeline/V24_V40/scripts/locked_eval.py`, `IRONMAN_70_3_GiaHoi/pipeline/V16_V23/scripts/test_intervals.py`, `IRONMAN_70_3_GiaHoi/reference/results/V16_V23/V22_selected.csv`, `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/v38_conclusions.md`
- Biểu đồ đi kèm báo cáo RQ3: `IRONMAN_70_3_GiaHoi/reports/RQ3/fig_rq3_coverage_by_checkpoint.png` (3 mốc $C_0, C_1, C_2$, cả hai mức 80% và 90%), `IRONMAN_70_3_GiaHoi/reports/RQ3/fig_rq3_width_and_is.png` (độ rộng trung vị & $\overline{\text{IS}}$ ở cả hai mức danh nghĩa 80% và 90%), và `IRONMAN_70_3_GiaHoi/reports/poster_V40.pdf` (độ phủ tại $C_2$).

---

## 7. Đoạn trình bày ngắn với thầy (Speech ~1,5 phút)

> *"Thưa thầy, ở RQ3, thay vì chỉ đưa ra một con số dự báo điểm, nhóm lượng hóa độ bất định bằng khoảng dự báo ở hai mức độ phủ danh nghĩa 80% và 90% qua ba phương pháp: Residual từ sai số lịch sử, CatBoost Quantile thích nghi theo từng VĐV, và CQR hiệu chỉnh cặp cận Quantile trên tập Calibration độc lập.*
>
> *Kết quả nổi bật nhất gồm ba điểm. Thứ nhất, ở Evaluation I cùng nguồn Kaggle, khi VĐV hoàn thành thêm chặng bơi rồi chặng đạp xe, độ rộng trung vị của khoảng CQR giảm từ 113,9 phút trước giải xuống 45,1 phút sau đạp xe (giảm hơn 60%) mà độ phủ thực tế vẫn giữ ổn định ở 78,4%. Đồng thời, CQR cải thiện tình trạng thiếu phủ của Quantile thô thêm 1,2 đến 3,1 điểm phần trăm và đạt Interval Score thấp nhất ở mọi mốc. Thứ hai, khi đánh giá trên giai đoạn và nguồn Endurance 2021–2023 ở Evaluation II, độ phủ suy giảm rõ rệt tại C0 và C1: Residual thiếu phủ từ 5,2 đến 9,7 điểm phần trăm trên toàn kỳ, còn CQR ở C0 và C1 cũng chỉ đạt 75,6%–76,2% cho mục tiêu 80%. Kết quả này xuất hiện trong bối cảnh thời gian và nguồn dữ liệu giữa Calibration và Test thay đổi đồng thời, nên thí nghiệm chưa thể xác định riêng mức độ ảnh hưởng của từng yếu tố. Thứ ba, đến mốc sau đạp xe C2 ở Evaluation II — khi đã có thông tin bơi và đạp — tại mức 80%, Quantile đạt 81,7% và CQR đạt 82,7%; còn tại mức 90%, Quantile đạt 89,9% (sát mục tiêu) và CQR đạt 90,9% (vượt mục tiêu).*
>
> *Từ đó nhóm kết luận: CQR là lựa chọn phù hợp nhất khi tập Calibration đại diện cho điều kiện áp dụng, nhưng khi triển khai sang giai đoạn hoặc nguồn dữ liệu mới ở các mốc sớm C0, C1, cần hiệu chỉnh lại trên mẫu thuộc môi trường đích."*

---

## 8. Gợi ý trả lời 8 câu hỏi phản biện thường gặp

1. **Tại sao nhóm chọn hai mức danh nghĩa 80% và 90%, không chọn 95%?**  
   Nhóm lựa chọn hai mức danh nghĩa 80% và 90% để phân tích hai mức đánh đổi thực tiễn giữa độ phủ và độ rộng, đồng thời tập Calibration (`125.912–201.778` lượt) có đủ mật độ quan sát ở hai đuôi (nâng mục tiêu từ 80% lên 90% đã cho thấy khoảng rộng thêm ~25%–35%). Mức 95% không nằm trong phạm vi thực nghiệm hiện tại; vì vậy nhóm chưa đưa ra kết luận định lượng về hiệu quả của mức này.
2. **Tại sao cần cả Residual, Quantile và CQR? Ba phương pháp khác nhau ở điểm nào?**  
   *Residual* dùng bán kính $R$, độ rộng toàn khoảng $2R$ cố định cho mọi VĐV (đại diện cho mốc đối chứng đơn giản); *Quantile* cho độ rộng co giãn theo từng VĐV nhưng không có bước hiệu chỉnh trên Calibration nên dễ thiếu phủ; *CQR* kết hợp cả hai: giữ tính thích nghi cá nhân của Quantile nhưng dùng Calibration để hiệu chỉnh thêm lượng $c$.
3. **Vì sao CQR cải thiện độ phủ nhưng đôi khi làm Interval Score tăng (như ở Eval II, $C_2$)?**  
   Vì khi Quantile thô vốn đã đạt đủ hoặc vượt mục tiêu phủ (`81,7%` ở mức 80%), phần lớn VĐV đã nằm trong khoảng. Cộng thêm $2c$ phút sẽ cộng thẳng vào độ rộng của toàn bộ $100\%$ tập Test trong khi lượng phạt giảm được rất ít, nên $\overline{\text{IS}}$ tăng nhẹ (`+0,12 phút`).
4. **Vì sao Evaluation II tại $C_0$ và $C_1$ thiếu phủ nhiều hơn Evaluation I?**  
   Vì ở Evaluation II, tập Calibration thuộc Kaggle (2019–2020) còn tập Test thuộc Endurance (2021–2023) — thay đổi đồng thời cả **thời gian** lẫn **nguồn dữ liệu**, có thể làm suy giảm tính trao đổi được (*exchangeability*) giữa hai tập, trong khi ở $C_0, C_1$ mô hình chưa có đủ thông tin diễn biến trong cuộc đua của VĐV. (Thiết kế hiện tại chưa tách riêng được phần đóng góp của *temporal drift* và *source shift*).
5. **Tại sao sau khi có thông tin bơi và đạp xe, độ rộng khoảng giảm đáng kể?**  
   Vì `SwimTime` và `BikeTime` ghi nhận kết quả thực tế của VĐV ở hai chặng đã hoàn thành, cung cấp thêm thông tin về tiến trình cuộc đua so với thời điểm trước giải. Nhờ đó, mô hình có cơ sở cập nhật ước lượng thời gian hoàn thành và thu hẹp độ bất định của `FinishTime` khi phần cuộc đua còn lại ngày càng ít.
6. **Độ phủ $82,7\%$ ở mức danh nghĩa $80\%$ có nghĩa là mô hình tốt hơn $80\%$ không?**  
   **Không hẳn.** $80\%$ là mục tiêu hiệu chỉnh (*target coverage*), không phải điểm số "càng cao càng tốt". Phủ $82,7\%$ (vượt $+2,7\text{ pp}$) đồng nghĩa khoảng đang hơi rộng hơn cần thiết (thực tế CQR rộng hơn Quantile `1,1 phút` và có $\overline{\text{IS}}$ nhích cao hơn nhẹ `71,6` vs `71,5`). Đánh giá tốt hay không phải xét đồng thời *Coverage*, *Median Width* và *$\overline{\text{IS}}$*.
7. **Seed sensitivity có thể thay thế khoảng tin cậy thống kê không?**  
   **Không.** Biên dao động qua 3 seed (`42, 2026, 31415`) chỉ đo độ nhạy trước tính ngẫu nhiên của thuật toán CatBoost trên cùng một tập Test cố định, không đo bất định lấy mẫu của tập Test (khác với cluster bootstrap theo giải đấu).
8. **Nếu triển khai thực tế trên một giải mới, nhóm cần làm gì để cải thiện độ tin cậy của khoảng dự báo?**  
   Nếu giải mới có bối cảnh dữ liệu tương đồng với tập Calibration, nhóm có thể sử dụng CQR và tiếp tục theo dõi độ phủ thực tế. Nếu chuyển sang nguồn hoặc giai đoạn mới, cần thu thập một tập Calibration đại diện cho môi trường đích để tính lại phân vị hiệu chỉnh $c$ (*re-calibration*), sau đó đánh giá và theo dõi độ phủ trên dữ liệu mới. Bước này giúp thích nghi khoảng dự báo với môi trường áp dụng, nhưng không bảo đảm tuyệt đối độ phủ $80\%/90\%$ nếu giả định về tính trao đổi được giữa Calibration và Test không còn phù hợp.

---

## 9. Phụ lục: Bảng và hình bổ sung

### Bảng Phụ lục 1. Chênh lệch có hệ thống giữa các cặp phương pháp (`Quantile − Residual` và `CQR − Quantile`, Seed 42)

| Kỳ | Mốc | Mức | Phép so | $\Delta$ Phủ ($pp$) | $\Delta$ Rộng TV (phút) | $\Delta$ $\overline{\text{IS}}$ (phút) |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **I** | $C_0$ | 80% | `Quantile − Residual` | `-4,42 pp` | `-6,99` | `-1,71` |
| **I** | $C_0$ | 80% | `CQR − Quantile` | **`+3,10 pp`** | `+6,59` | **`-1,03`** |
| **I** | $C_0$ | 90% | `Quantile − Residual` | `-3,35 pp` | `-9,25` | `-6,31` |
| **I** | $C_0$ | 90% | `CQR − Quantile` | **`+2,52 pp`** | `+7,94` | **`-1,75`** |
| **I** | $C_1$ | 80% | `Quantile − Residual` | `-1,10 pp` | `+3,99` | `-1,29` |
| **I** | $C_1$ | 80% | `CQR − Quantile` | `+1,28 pp` | `+2,12` | `-0,18` |
| **I** | $C_1$ | 90% | `Quantile − Residual` | `-1,55 pp` | `+2,01` | `-4,42` |
| **I** | $C_1$ | 90% | `CQR − Quantile` | `+1,24 pp` | `+3,18` | `-0,50` |
| **I** | $C_2$ | 80% | `Quantile − Residual` | `-2,44 pp` | `-1,07` | `-1,58` |
| **I** | $C_2$ | 80% | `CQR − Quantile` | `+1,83 pp` | `+1,63` | `-0,20` |
| **I** | $C_2$ | 90% | `Quantile − Residual` | `-3,70 pp` | `-6,00` | `-3,03` |
| **I** | $C_2$ | 90% | `CQR − Quantile` | `+2,25 pp` | `+2,97` | `-0,83` |
| **II** | $C_0$ | 80% | `Quantile − Residual` | `+3,09 pp` | `+8,58` | `-7,20` |
| **II** | $C_0$ | 80% | `CQR − Quantile` | `+1,28 pp` | `+2,98` | `-0,67` |
| **II** | $C_0$ | 90% | `Quantile − Residual` | `+2,26 pp` | `+8,53` | `-18,31` |
| **II** | $C_0$ | 90% | `CQR − Quantile` | `+0,80 pp` | `+2,73` | `-1,02` |
| **II** | $C_1$ | 80% | `Quantile − Residual` | `+3,91 pp` | `+8,19` | `-7,26` |
| **II** | $C_1$ | 80% | `CQR − Quantile` | `+1,39 pp` | `+2,58` | `-0,66` |
| **II** | $C_1$ | 90% | `Quantile − Residual` | `+2,78 pp` | `+9,46` | `-17,56` |
| **II** | $C_1$ | 90% | `CQR − Quantile` | `+1,01 pp` | `+2,71` | `-1,12` |
| **II** | $C_2$ | 80% | `Quantile − Residual` | `+7,92 pp` | `+9,40` | `-4,71` |
| **II** | $C_2$ | 80% | `CQR − Quantile` | `+0,96 pp` | `+1,12` | `+0,12` |
| **II** | $C_2$ | 90% | `Quantile − Residual` | `+5,03 pp` | `+9,40` | `-10,28` |
| **II** | $C_2$ | 90% | `CQR − Quantile` | `+1,07 pp` | `+1,98` | `+0,08` |

*Nguồn:* `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/rq3_method_deltas.csv` (`seed == 42`). Dấu dương/âm tính theo chiều `Left − Right` (ví dụ `Quantile − Residual` âm nghĩa là `Quantile < Residual`).

### Bảng Phụ lục 2. Độ ổn định qua 3 seed huấn luyện (`42 / 2026 / 31415`) cho toàn bộ 36 tổ hợp

| Kỳ | Mốc | Mức | Phương pháp | Độ phủ (%) | Độ rộng TV (phút) | Interval Score (phút) |
| :---: | :---: | :---: | :--- | :--- | :--- | :--- |
| **I** | $C_0$ | 80% | Residual | `79,51% – 79,74%` | `114,33 – 114,68` | `159,74 – 160,20` |
| **I** | $C_0$ | 80% | Quantile | `74,60% – 77,10%` | `105,01 – 115,95` | `158,49 – 159,04` |
| **I** | $C_0$ | 80% | CQR | `78,17% – 78,98%` | `112,47 – 119,98` | `157,46 – 158,44` |
| **I** | $C_0$ | 90% | Residual | `89,76% – 89,85%` | `146,78 – 146,92` | `189,22 – 190,72` |
| **I** | $C_0$ | 90% | Quantile | `86,38% – 87,69%` | `136,74 – 146,45` | `184,26 – 184,78` |
| **I** | $C_0$ | 90% | CQR | `88,94% – 89,32%` | `144,77 – 151,70` | `182,40 – 184,00` |
| **I** | $C_1$ | 80% | Residual | `78,77% – 79,06%` | `86,80 – 87,49` | `126,17 – 126,63` |
| **I** | $C_1$ | 80% | Quantile | `76,31% – 77,70%` | `85,78 – 91,47` | `124,25 – 124,89` |
| **I** | $C_1$ | 80% | CQR | `78,41% – 78,98%` | `89,17 – 93,59` | `123,81 – 124,72` |
| **I** | $C_1$ | 90% | Residual | `89,34% – 89,40%` | `112,79 – 113,03` | `151,11 – 152,63` |
| **I** | $C_1$ | 90% | Quantile | `86,98% – 87,79%` | `109,66 – 114,80` | `146,38 – 146,73` |
| **I** | $C_1$ | 90% | CQR | `88,74% – 89,04%` | `113,89 – 117,98` | `145,49 – 146,24` |
| **I** | $C_2$ | 80% | Residual | `78,99% – 79,14%` | `43,83 – 44,51` | `66,06 – 66,67` |
| **I** | $C_2$ | 80% | Quantile | `76,55% – 78,13%` | `42,59 – 43,50` | `64,57 – 65,09` |
| **I** | $C_2$ | 80% | CQR | `78,38% – 79,06%` | `44,08 – 45,06` | `64,52 – 64,88` |
| **I** | $C_2$ | 90% | Residual | `89,72% – 89,78%` | `59,16 – 60,09` | `80,66 – 80,94` |
| **I** | $C_2$ | 90% | Quantile | `86,08% – 87,66%` | `54,09 – 56,79` | `77,91 – 78,02` |
| **I** | $C_2$ | 90% | CQR | `88,34% – 88,65%` | `57,06 – 58,13` | `77,09 – 77,76` |
| **II** | $C_0$ | 80% | Residual | `71,72% – 71,85%` | `111,96 – 112,19` | `189,84 – 192,41` |
| **II** | $C_0$ | 80% | Quantile | `72,57% – 74,94%` | `113,56 – 121,00` | `180,77 – 185,50` |
| **II** | $C_0$ | 80% | CQR | `74,01% – 76,16%` | `116,78 – 123,58` | `180,18 – 184,42` |
| **II** | $C_0$ | 90% | Residual | `83,40% – 83,60%` | `143,68 – 143,79` | `229,73 – 234,75` |
| **II** | $C_0$ | 90% | Quantile | `85,27% – 87,29%` | `150,52 – 158,20` | `210,26 – 212,82` |
| **II** | $C_0$ | 90% | CQR | `86,14% – 87,78%` | `153,44 – 159,92` | `209,83 – 211,56` |
| **II** | $C_1$ | 80% | Residual | `70,28% – 71,12%` | `84,85 – 85,30` | `158,77 – 162,49` |
| **II** | $C_1$ | 80% | Quantile | `74,19% – 76,22%` | `92,88 – 96,08` | `150,88 – 151,51` |
| **II** | $C_1$ | 80% | CQR | `75,59% – 77,07%` | `95,12 – 97,73` | `150,60 – 150,85` |
| **II** | $C_1$ | 90% | Residual | `82,26% – 82,72%` | `110,78 – 111,13` | `198,81 – 206,60` |
| **II** | $C_1$ | 90% | Quantile | `85,35% – 87,17%` | `120,24 – 123,69` | `178,72 – 181,25` |
| **II** | $C_1$ | 90% | CQR | `86,35% – 87,79%` | `122,95 – 125,58` | `178,25 – 180,13` |
| **II** | $C_2$ | 80% | Residual | `73,45% – 73,94%` | `42,03 – 42,13` | `75,94 – 76,66` |
| **II** | $C_2$ | 80% | Quantile | `80,84% – 81,69%` | `48,73 – 51,43` | `71,36 – 72,01` |
| **II** | $C_2$ | 80% | CQR | `81,94% – 82,66%` | `50,02 – 52,54` | `71,44 – 72,10` |
| **II** | $C_2$ | 90% | Residual | `84,84% – 84,94%` | `56,04 – 56,28` | `95,42 – 96,84` |
| **II** | $C_2$ | 90% | Quantile | `89,87% – 91,93%` | `64,42 – 68,14` | `85,64 – 86,86` |
| **II** | $C_2$ | 90% | CQR | `90,94% – 92,63%` | `66,30 – 69,85` | `85,76 – 87,24` |

*Nguồn:* Tổng hợp từ `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/rq3_final.csv` (`seed = 42`) và `rq3_seed_sensitivity.csv` (`seed = 2026, 31415`). *Lưu ý:* Khoảng `min – max` trên phản ánh **độ ổn định của mô hình qua 3 seed huấn luyện** (*seed sensitivity*), không phải khoảng tin cậy thống kê (*cluster bootstrap*) cho tỷ lệ bao phủ, độ rộng hay Interval Score.

### Hình Phụ lục 1. Độ rộng trung vị và Interval Score trung bình tại cả hai mức độ phủ danh nghĩa 80% và 90% (Seed 42)
![Độ rộng trung vị và Interval Score](fig_rq3_width_and_is.png)

*Nguồn:* Tổng hợp từ `IRONMAN_70_3_GiaHoi/reference/results/evaluation/out/final_rq3_numbers.csv`; hình lưu tại `IRONMAN_70_3_GiaHoi/reports/RQ3/fig_rq3_width_and_is.png`.

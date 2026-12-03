# Baseline Nikolaidis trong RQ1

**post-swim.** Mô hình đơn biến chỉ dùng thời gian bơi. Ở kỳ I, hồi quy đơn biến theo Nikolaidis, huấn luyện lại trên dữ liệu V2, đạt MAE 31,15 phút. LR V2 đạt 30,77 phút, thấp hơn 0,38 phút (ΔMAE −0,38 phút, KTC 95% [−2,27 đến 2,14] phút, chứa 0). Ở kỳ II, hồi quy đơn biến theo Nikolaidis, huấn luyện lại trên dữ liệu V2, đạt MAE 36,21 phút. LR V2 đạt 34,43 phút, thấp hơn 1,78 phút (ΔMAE −1,78 phút, KTC 95% [−2,28 đến −1,28] phút, loại trừ 0). Chênh lệch cùng chiều giữa hai kỳ. Ở kỳ II, độ lớn chênh lệch tăng 1,40 phút so với kỳ I.

**post-bike.** Mô hình đơn biến chỉ dùng thời gian đạp xe. Ở kỳ I, hồi quy đơn biến theo Nikolaidis, huấn luyện lại trên dữ liệu V2, đạt MAE 19,59 phút. LR V2 đạt 14,89 phút, thấp hơn 4,71 phút (ΔMAE −4,71 phút, KTC 95% [−5,65 đến −3,80] phút, loại trừ 0). Ở kỳ II, hồi quy đơn biến theo Nikolaidis, huấn luyện lại trên dữ liệu V2, đạt MAE 20,03 phút. LR V2 đạt 16,55 phút, thấp hơn 3,49 phút (ΔMAE −3,49 phút, KTC 95% [−4,00 đến −3,01] phút, loại trừ 0). Chênh lệch cùng chiều giữa hai kỳ. Ở kỳ II, độ lớn chênh lệch giảm 1,22 phút so với kỳ I.

Các chênh lệch phản ánh giá trị gộp của bộ biến bổ sung trong cùng họ hồi quy tuyến tính. Ở post-bike, LR V2 bổ sung cả thời gian bơi lẫn các biến nền, và phép so sánh đo hiệu quả của cả nhóm biến này.

## Quy trình và nguồn

ΔMAE = MAE(LR V2) − MAE(Nikolaidis). KTC percentile 95% dùng 10.000 mẫu bootstrap ghép cặp theo kỳ giải trong từng năm, seed 42. Mỗi mẫu lấy tổng chênh lệch sai số tuyệt đối chia cho tổng số lượt đã tái lấy mẫu.

- I post-swim · C:\Users\GIA HOI\Documents\Codex\2026-12-03\new-chat-3\outputs\RQ1_Nikolaidis\predictions_I_post-swim.parquet
- I post-swim · D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\V24_V40\cache\V25\I_C1_LR_F3_42.parquet
- I post-bike · C:\Users\GIA HOI\Documents\Codex\2026-12-03\new-chat-3\outputs\RQ1_Nikolaidis\predictions_I_post-bike.parquet
- I post-bike · D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\V24_V40\cache\V25\I_C2_LR_F3_42.parquet
- II post-swim · C:\Users\GIA HOI\Documents\Codex\2026-12-03\new-chat-3\outputs\RQ1_Nikolaidis\predictions_II_post-swim.parquet
- II post-swim · D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\V24_V40\cache\V25\II_C1_LR_F3_42.parquet
- II post-bike · C:\Users\GIA HOI\Documents\Codex\2026-12-03\new-chat-3\outputs\RQ1_Nikolaidis\predictions_II_post-bike.parquet
- II post-bike · D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\V24_V40\cache\V25\II_C2_LR_F3_42.parquet
- Khóa V24 · D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\V24_V40\out\design_lock_v2.json
- Nhãn FinishTime V28 · D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\V24_V40\out\locked_scoring_labels.parquet
- Kiểm tra dự báo V28 · D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\V24_V40\out\v28_prediction_checks.csv
- Bảng RQ1 V29 · D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\V24_V40\V29\tables_rq1_final.csv
- Code bootstrap V29 · D:\2.IT\2.prj_school\1.Ironman\4_Bổ sung\V24_V40\scripts\score_locked.py

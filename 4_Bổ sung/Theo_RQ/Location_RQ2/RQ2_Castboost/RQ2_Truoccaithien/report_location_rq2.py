import csv
import json
import sys
from collections import Counter
from pathlib import Path

out=Path(sys.argv[1])
with (out/'rq2_location_final.csv').open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
with (out/'rq2_location_controls.csv').open(encoding='utf-8-sig',newline='') as f:
    controls=list(csv.DictReader(f))
with (out/'failures.csv').open(encoding='utf-8-sig',newline='') as f:
    failures=list(csv.DictReader(f))
cfg=json.loads((out/'config_run.json').read_text(encoding='utf8'))
assert len(rows)==24 and len(controls)==48
labels={'seen_fit':'Đã gặp trong fit','calibration_only':'Chỉ gặp trong calibration',
        'new':'Mới hoàn toàn','unverified':'Chưa xác minh'}
formatnum=lambda x:f'{int(x):,}'.replace(',','.')
def num(x):
    return f'{float(x):.3f}'.replace('.',',') if x else '—'
def signed(x):
    return f'{float(x):+.3f}'.replace('.',',') if x else '—'
def direction(row):
    if row['status']=='blocked':
        return 'Bị chặn'
    if row['status']!='scored':
        return 'Chỉ báo số lượng'
    if float(row['hi95'])<0:
        return 'Giảm MAE'
    if float(row['lo95'])>0:
        return 'Tăng MAE'
    return 'Chưa rõ'
counts=Counter(direction(r) for r in rows)
for p,n in [('I',125912),('II',329366)]:
    for c in ('C0','C1','C2'):
        g=[r for r in rows if r['evaluation']==p and r['checkpoint']==c]
        assert len(g)==4 and sum(int(r['rows']) for r in g)==n
        for r in g:
            if r['status']=='scored':
                assert abs(float(r['mae_f3_minutes'])-float(r['mae_f2_minutes'])-float(r['delta_mae_minutes']))<1e-9
lines=['# M-RQ2 · Địa điểm tổ chức thực tế','',
       'CatBoost F3 thêm location_id vào F2. ΔMAE là F3 trừ F2, tính bằng phút. KTC bootstrap 95% theo cụm raceid trong năm, 10.000 lần. Một phép so được báo khi có ít nhất 20 kỳ và 200 lượt.',
       '',f"Trong {sum(r['status']=='scored' for r in rows)} phép so đạt ngưỡng đã chấm, {counts['Giảm MAE']} giảm MAE, {counts['Tăng MAE']} tăng MAE và {counts['Chưa rõ']} chưa rõ theo KTC.",'']
for kind in ('Giảm MAE','Tăng MAE','Chưa rõ'):
    subset=[r for r in rows if direction(r)==kind]
    if subset:
        lines.append('- '+kind+' ở '+ ' · '.join(f"{r['evaluation']} {r['forecast_stage']}, {labels[r['tier']]} ({signed(r['delta_mae_minutes'])} phút)" for r in subset)+'.')
lines+=['','## Bảng chính','',
        '| Kỳ | Mốc | Tầng | Kỳ giải | Lượt | MAE F2 | MAE F3 | ΔMAE | KTC 95% | Kết luận |',
        '|---|---|---|---:|---:|---:|---:|---:|---|---|']
for r in rows:
    ci=f"[{num(r['lo95'])} đến {num(r['hi95'])}]" if r['lo95'] else '—'
    lines.append('| '+' | '.join([r['evaluation'],r['forecast_stage'],labels[r['tier']],formatnum(r['races']),
         formatnum(r['rows']),num(r['mae_f2_minutes']),num(r['mae_f3_minutes']),signed(r['delta_mae_minutes']),ci,direction(r)])+' |')
lines+=['','## Tập dữ liệu và kiểm tra','',
        '- Ghép mẫu và vai trò theo resultid/raceid/năm, nối ánh xạ theo raceid. Đã kiểm toàn bộ ID và vai trò với manifest Khuê, số lượt sau nối là 1.152.658. Các tầng và số đếm khớp V14.',
        '- Giữ các kỳ đã xác minh cho cả F2 và F3. Loại 871 lượt Port Macquarie 2011 khỏi fit của mỗi kỳ. Giữ số đếm 6.047 lượt Lahti 2023 trong tầng chưa xác minh của II, ngoài phép chấm.',
        '- Fit/calibration/test thực dùng tương ứng 494.618/201.778/125.912 lượt ở I và 696.396/125.912/323.319 lượt ở II. Vì tập fit thay đổi, cả F2 và F3 đều được huấn luyện lại.',
        '- Dùng lại tham số CatBoost V30 theo mốc, ba seed 42, 2026 và 31415, nhãn FinishTime tính giây và loss RMSE. MAE lấy trung bình lỗi tuyệt đối qua các seed như V30.',
        '- Đã kiểm khóa lượt, kỳ, năm, nhãn thật, vai trò và hash ID fit trên từng tệp dự báo. Lưu cả dự báo calibration và test. Các đối chứng Hier, LR biến giả và OLS có bảng riêng.',
        '- V30 dùng EventLocation nguyên văn. Bảng này dùng địa điểm đã xác minh. Không suy ra mức lợi ích giữa hai tầng từ hai KTC riêng.',
        '',f'Số tổ hợp phương pháp bị chặn là {len(failures)}. Xem failures.csv nếu có.']
(out/'bao_cao_rq2_location.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(dict(counts))
print('Prediction files',len(list((out/'predictions').glob('*.parquet'))))

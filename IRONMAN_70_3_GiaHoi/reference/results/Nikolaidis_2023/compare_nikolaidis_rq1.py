import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


CASES = [(p, cp, stage, split) for p in ('I', 'II') for cp, stage, split in (
    ('C1', 'post-swim', 'SwimTime'), ('C2', 'post-bike', 'BikeTime'))]
KEY = ['resultid', 'raceid', 'eventyear']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compare(case, niko, v, config, lock, lock_hash, labels, audit, published, rq1):
    period, cp, stage, split = case
    nike_path = niko / f'predictions_{period}_{stage}.parquet'
    lr_path = v / 'cache/V25' / f'{period}_{cp}_LR_F3_42.parquet'
    meta = read_json(lr_path.with_suffix('.json'))
    verify = audit.loc[(period, cp)]
    prev = config[(period, stage)]
    require(file_hash(nike_path) == prev['prediction_sha256'], 'Sai SHA-256 của tệp Nikolaidis')
    require(file_hash(lr_path) == meta['file_sha256'] == verify.pred_sha256,
            'Sai SHA-256 của cache LR so với V28')
    require(meta['lock_sha256'] == lock_hash, 'Cache LR khác khóa V24')
    require(meta['fit_id_sha256'] == prev['fit_id_sha256'] == lock['sample_ids'][period]['fit']['sha256'],
            'Mẫu huấn luyện khác khóa V24')
    require((meta['period'], meta['checkpoint'], meta['model'], meta['family'], meta['seed'], meta['units'])
            == (period, cp, 'LR', 'F3', 42, 'seconds'), 'Sai cấu hình cache LR')
    require(meta['features'] == rq1.cols('F3', cp), 'Bộ biến LR khác thiết kế V24')
    actual = labels.loc[labels.evaluation.eq(period), KEY + ['actual_finish_seconds']]
    lr = pd.read_parquet(lr_path, filters=[('role', '=', 'test')])
    n = pd.read_parquet(nike_path)
    require(n.period.eq(period).all() and n.checkpoint.eq(stage).all() and n.input_variable.eq(split).all(),
            'Sai kỳ/mốc/biến của tệp Nikolaidis')
    require(lr.evaluation.eq(period).all() and lr.checkpoint.eq(cp).all(), 'Sai kỳ/mốc LR')
    for name, frame in [('V28 truth', actual), ('LR', lr), ('Nikolaidis', n)]:
        require(frame.resultid.is_unique and frame[KEY].notna().all().all(), f'Khóa trùng/thiếu: {name}')
    expected = lock['sample_ids'][period]['test']['sha256']
    for name, frame in [('LR', lr), ('Nikolaidis', n)]:
        check = frame.merge(actual, on='resultid', validate='one_to_one', suffixes=('', '_v28'))
        require(len(check) == len(frame), f'{name} có {len(frame) - len(check)} ID ngoài tập test V24')
        for key in ['raceid', 'eventyear']:
            require(check[key].eq(check[f'{key}_v28']).all(), f'{name} lệch {key} so với V28')
        if name == 'Nikolaidis':
            require(check.actual_finish_seconds.eq(check.actual_finish_seconds_v28).all(),
                    'FinishTime Nikolaidis lệch nhãn V28')
    expected_rows, expected_races = {'I': (125912, 127), 'II': (329366, 258)}[period]
    require((len(actual), actual.raceid.nunique()) == (expected_rows, expected_races)
            and rq1.ids(actual) == expected == verify.id_sha256, 'Nhãn V28 khác mẫu test V24')
    lr = lr[KEY + ['pred_finish_seconds']].merge(actual, on=KEY, validate='one_to_one')
    lr_full_mae = np.abs((lr.pred_finish_seconds - lr.actual_finish_seconds) / 60).mean()
    if len(lr) == expected_rows:
        require(np.isclose(lr_full_mae, verify.mae_minutes, atol=1e-10, rtol=0)
                and np.isclose(lr_full_mae, published.loc[(period, cp), 'mae_minutes'], atol=1e-10, rtol=0),
                'MAE cache LR lệch V28/V29')
    pair = lr.merge(n[KEY + ['predicted_finish_seconds']], on=KEY, validate='one_to_one').sort_values('resultid')
    print(f'{period} {stage}: V24={len(actual)}, LR={len(lr)}, Nikolaidis={len(n)}, '
          f'ghép={len(pair)}, chỉ LR={len(lr)-len(pair)}, chỉ Nikolaidis={len(n)-len(pair)}')
    require(len(pair) > 0, 'Không có lượt thi ghép được')
    truth = pair.actual_finish_seconds.to_numpy()
    err_niko = np.abs((pair.predicted_finish_seconds.to_numpy() - truth) / 60)
    err_lr = np.abs((pair.pred_finish_seconds.to_numpy() - truth) / 60)
    require(np.isfinite(err_niko).all() and np.isfinite(err_lr).all(), 'Có sai số không hữu hạn')
    ci = rq1.bootstrap(pair, err_lr - err_niko)
    require(np.isclose(err_lr.mean() - err_niko.mean(), ci['delta_mae_minutes'], atol=1e-12, rtol=0),
            'Chênh lệch MAE lệch trung bình chênh lệch sai số')
    return (len(pair), ci['races'], err_niko.mean(), err_lr.mean(), ci['delta_mae_minutes'],
            ci['lo95'], ci['hi95']), (nike_path, lr_path), (len(actual), len(lr), len(n))


def main():
    parser = argparse.ArgumentParser(description='Chấm dự báo Nikolaidis và LR đã lưu, dùng bootstrap V29.')
    for name in ('nikolaidis', 'v24-v40', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    niko, v, out = (p.resolve() for p in (args.nikolaidis, args.v24_v40, args.output))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(v / 'scripts'))
    import score_locked as rq1

    lock_path = v / 'out/design_lock_v2.json'
    lock = read_json(lock_path)
    lock_hash = file_hash(lock_path)
    meta = read_json(niko / 'config_and_checks.json')
    require(meta['prediction_unit'] == meta['target_unit'] == meta['input_unit'] == 'seconds'
            and meta['design_lock_sha256'] == lock_hash, 'Metadata Nikolaidis khác đơn vị hoặc khóa V24')
    config = {(c['period'], c['checkpoint']): c for c in meta['combinations']}
    labels = pd.read_parquet(v / 'out/locked_scoring_labels.parquet', filters=[('role', '=', 'test')])
    audit = pd.read_csv(v / 'out/v28_prediction_checks.csv').query("model == 'LR' and role == 'test'").set_index(['evaluation', 'checkpoint'])
    published = pd.read_csv(v / 'V29/tables_rq1_final.csv').query("model == 'LR' and role == 'test'").set_index(['evaluation', 'checkpoint'])
    rows, sources, notes = [], [], []
    for case in CASES:
        period, _, stage, _ = case
        try:
            result, paths, counts = compare(case, niko, v, config, lock, lock_hash, labels, audit, published, rq1)
            sources.extend(f'- {period} {stage} · {path}' for path in paths)
            expected, n_lr, n_niko = counts
            if result[0] != expected:
                notes.append(f'- Kỳ {period}, {stage} dùng tập giao {result[0]:,}/{expected:,} lượt '
                             f'(LR {n_lr:,}, Nikolaidis {n_niko:,}).')
        except (OSError, ValueError, KeyError) as exc:
            result = (None,) * 7
            notes.append(f'- Kỳ {period}, {stage} chưa chấm được. {exc}')
        rows.append((period, stage, *result))
    columns = ['period', 'checkpoint', 'rows', 'races', 'mae_nikolaidis_minutes', 'mae_lr_v2_minutes',
               'delta_mae_minutes', 'ci95_lower_minutes', 'ci95_upper_minutes']
    frame = pd.DataFrame(rows, columns=columns).astype({'rows': 'Int64', 'races': 'Int64'})
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'nikolaidis_rq1_comparison.csv'
    frame.to_csv(csv_path, index=False, encoding='utf-8-sig')
    write_results(pd.read_csv(csv_path), out, notes, sources, v)


def write_results(frame, out, notes, sources, v):
    def fmt(value):
        return f'{value:.2f}'.replace('-', '−').replace('.', ',')

    text = ['# Baseline Nikolaidis trong RQ1', '']
    for stage, segment in [('post-swim', 'bơi'), ('post-bike', 'đạp xe')]:
        stage_rows = frame[frame.checkpoint.eq(stage)].dropna(subset=['delta_mae_minutes'])
        if stage_rows.empty:
            continue
        parts = []
        for row in stage_rows.itertuples(index=False):
            delta = row.delta_mae_minutes
            direction = 'thấp hơn' if delta < 0 else 'cao hơn' if delta > 0 else 'bằng'
            interval = f'[{fmt(row.ci95_lower_minutes)} đến {fmt(row.ci95_upper_minutes)}]'
            zero = 'chứa 0' if row.ci95_lower_minutes <= 0 <= row.ci95_upper_minutes else 'loại trừ 0'
            parts.append(f'Ở kỳ {row.period}, hồi quy đơn biến theo Nikolaidis, huấn luyện lại trên dữ liệu V2, '
                         f'đạt MAE {fmt(row.mae_nikolaidis_minutes)} phút. LR V2 đạt '
                         f'{fmt(row.mae_lr_v2_minutes)} phút, {direction} {fmt(abs(delta))} phút '
                         f'(ΔMAE {fmt(delta)} phút, KTC 95% {interval} phút, {zero}).')
        if len(stage_rows) == 2:
            a, b = stage_rows.delta_mae_minutes
            consistency = 'cùng chiều' if np.sign(a) == np.sign(b) else 'đổi chiều'
            change = abs(b) - abs(a)
            parts.append(f'Chênh lệch {consistency} giữa hai kỳ. Ở kỳ II, độ lớn chênh lệch '
                         f'{"tăng" if change > 0 else "giảm"} {fmt(abs(change))} phút so với kỳ I.')
        text.extend([f'**{stage}.** Mô hình đơn biến chỉ dùng thời gian {segment}. ' + ' '.join(parts), ''])
    if not frame.delta_mae_minutes.isna().all():
        text.extend(['Các chênh lệch phản ánh giá trị gộp của bộ biến bổ sung trong cùng họ hồi quy tuyến tính. '
                     'Ở post-bike, LR V2 bổ sung cả thời gian bơi lẫn các biến nền, và phép so sánh đo hiệu quả '
                     'của cả nhóm biến này.', ''])
    if notes:
        text.extend(['## Độ phủ và kiểm tra', '', *notes, ''])
    text.extend(['## Quy trình và nguồn', '', 'ΔMAE = MAE(LR V2) − MAE(Nikolaidis). KTC percentile 95% '
                 'dùng 10.000 mẫu bootstrap ghép cặp theo kỳ giải trong từng năm, seed 42. '
                 'Mỗi mẫu lấy tổng chênh lệch sai số tuyệt đối chia cho tổng số lượt đã tái lấy mẫu.', '',
                 *sources, f'- Khóa V24 · {v / "out/design_lock_v2.json"}',
                 f'- Nhãn FinishTime V28 · {v / "out/locked_scoring_labels.parquet"}',
                 f'- Kiểm tra dự báo V28 · {v / "out/v28_prediction_checks.csv"}',
                 f'- Bảng RQ1 V29 · {v / "V29/tables_rq1_final.csv"}',
                 f'- Code bootstrap V29 · {v / "scripts/score_locked.py"}', ''])
    (out / 'nikolaidis_rq1_results.md').write_text('\n'.join(text), encoding='utf-8')


if __name__ == '__main__':
    main()

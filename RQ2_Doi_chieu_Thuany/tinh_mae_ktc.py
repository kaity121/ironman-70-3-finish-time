from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


out = Path(__file__).resolve().parent
cbroot = out.parent / 'RQ2_Dia_diem_ERA5_cung_mau'
keys = ['resultid', 'raceid', 'eventyear', 'checkpoint', 'seed']
fields = keys + ['pred_finish_seconds', 'actual_finish_seconds']
rf = pd.read_parquet(out / 'predictions_thuany.parquet', columns=fields,
                     filters=[('split', '=', 'II'), ('model', '=', 'RF_Thuany')])
cb = pd.read_parquet(cbroot / 'predictions.parquet', columns=fields,
                     filters=[('model', '=', 'F2+location_id+ERA5')])
assert len(cb) == 92966 * 9 and len(rf) == 329366 * 9
paired = cb.merge(rf, on=keys, how='left', suffixes=('_cb', '_rf'), validate='one_to_one')
assert len(paired) == len(cb)
assert np.isfinite(paired[['pred_finish_seconds_cb', 'pred_finish_seconds_rf']]).all().all()
assert paired.actual_finish_seconds_cb.eq(paired.actual_finish_seconds_rf).all()
expected_rf = {'C0': 50.389257543990134, 'C1': 43.20226285114956, 'C2': 16.840675109021408}
expected_cb = pd.read_csv(cbroot / 'mae.csv').query("model == 'F2+location_id+ERA5'").set_index('checkpoint').mae_minutes

rows = []
for checkpoint, block in paired.groupby('checkpoint', sort=True):
    assert sorted(block.seed.unique()) == [42, 2026, 31415]
    assert block.groupby('resultid').size().eq(3).all()
    ids = np.sort(block.resultid.unique()).astype('<i8')
    assert len(ids) == 92966
    assert sha256(ids.tobytes()).hexdigest() == 'f8152073cdf4b6b146456b24b62a672ab2365d7ef7f7aedc7ac0c2a50979f141'
    per_row = block.assign(
        rf=(block.pred_finish_seconds_rf - block.actual_finish_seconds_rf).abs() / 60,
        cb=(block.pred_finish_seconds_cb - block.actual_finish_seconds_cb).abs() / 60,
    ).groupby(['eventyear', 'raceid', 'resultid'], sort=True)[['rf', 'cb']].mean().reset_index()
    per_row['difference'] = per_row.rf - per_row.cb
    by_race = per_row.groupby(['eventyear', 'raceid'], sort=True).difference.agg(['sum', 'size'])
    assert len(by_race) == 85 and by_race['size'].sum() == 92966
    rng = np.random.default_rng(42)
    numerator, denominator = np.zeros(10000), np.zeros(10000)
    for _, races in by_race.groupby(level='eventyear', sort=True):
        k = len(races)
        weights = rng.multinomial(k, np.ones(k) / k, size=10000)
        numerator += weights @ races['sum'].to_numpy()
        denominator += weights @ races['size'].to_numpy()
    lower, upper = np.quantile(numerator / denominator, [.025, .975])
    assert np.isclose(per_row.rf.mean(), expected_rf[checkpoint], atol=1e-9, rtol=0)
    assert np.isclose(per_row.cb.mean(), expected_cb[checkpoint], atol=1e-9, rtol=0)
    rows.append(dict(checkpoint=checkpoint, test_editions=85, test_rows=92966,
                     mae_rf_thuany_minutes=per_row.rf.mean(), mae_cb_location_era5_minutes=per_row.cb.mean(),
                     improvement_rf_minus_cb_minutes=per_row.difference.mean(), lo95=lower, hi95=upper))

assert len(rows) == 3
result = pd.DataFrame(rows)
result.to_csv(out / 'mae_ktc_thuany_catboost.csv', index=False, encoding='utf-8-sig')
print(result.to_string(index=False, float_format=lambda value: f'{value:.6f}'))

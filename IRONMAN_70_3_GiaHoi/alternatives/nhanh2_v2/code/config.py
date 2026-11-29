"""Cau hinh chung nhanh 2 (v2). Duong dan lay tu bien moi truong hoac tham so, KHONG co duong dan cung.
  KHUE_DIR : thu muc giai nen goi Khue (chua predictions.parquet) - co the la thu muc cha, se tu tim.
  DAO_DIR  : thu muc data_dao (chua results.csv, athletes_rows.csv, races_rows.csv, countries_rows.csv).
  OUT_DIR  : thu muc ket qua (tu tao tables/ figs/ work/).
  PROJ_DIR : (tuy chon) thu muc chua ironman_cleaned_final.csv va 'ML model.ipynb' de kiem dau vao V1.
  THREADS  : so luong CatBoost (mac dinh 1)."""
import os, sys, pathlib

def _find(root, marker):
    root = pathlib.Path(root)
    if (root / marker).exists(): return root
    hits = sorted(root.rglob(marker))
    return hits[0].parent if hits else None

def _need(name, marker):
    v = os.environ.get(name)
    if not v: sys.exit(f"[config] Thieu bien moi truong {name} (xem README_RUN.md).")
    r = _find(v, marker)
    if r is None: sys.exit(f"[config] {name}={v}: khong thay '{marker}' ben trong.")
    return r

K = _need('KHUE_DIR', 'predictions.parquet')
D = _need('DAO_DIR', 'results.csv')
OUT = pathlib.Path(os.environ.get('OUT_DIR', './out')).resolve()
T, F, Q, X = OUT / 'tables', OUT / 'figs', OUT / 'work' / 'quant', OUT / 'work' / 'extra'
for p in (T, F, Q, X): p.mkdir(parents=True, exist_ok=True)
W = OUT / 'work'
THREADS = int(os.environ.get('THREADS', '1'))
_p = os.environ.get('PROJ_DIR'); PROJ = _find(_p, 'ironman_cleaned_final.csv') if _p else None

K, D = str(K) + os.sep, str(D) + os.sep
T, F, Q, X, W, OUT = (str(p) + os.sep for p in (T, F, Q, X, W, OUT))
SEEDS_NOTE = 'seed 42'

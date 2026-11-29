#!/bin/sh
# Chay lai nhanh 2 (v2). Cach dung:
#   KHUE_DIR=/duong/dan/2_IRONMAN_Khue_Modeling DAO_DIR=/duong/dan/data_dao OUT_DIR=./out [PROJ_DIR=/duong/dan/du_an] [THREADS=4] sh run_all.sh
# - Moi buoc ghi dau moc OUT_DIR/work/.done_<buoc>; chay lai se bo qua buoc da xong (FORCE=1 de chay lai het).
# - s07 (CatBoost Quantile) co the dung giua chung (BUDGET_SEC=<giay>, ma thoat 2): runner DUNG o do, chay lai de tiep tuc dung phan con thieu.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE/code"
: "${KHUE_DIR:?Thieu KHUE_DIR}"; : "${DAO_DIR:?Thieu DAO_DIR}"; : "${OUT_DIR:=./out}"; export KHUE_DIR DAO_DIR OUT_DIR
mkdir -p "$OUT_DIR/work"; LOG="$OUT_DIR/run_log.txt"; echo "== run_all $(date -u +%FT%TZ)" >> "$LOG"
for s in s00_check_inputs s01_verify s02_rebuild s03_mrq1 s04_groups_fig s05a_location_map s05_rq2_fit s06_rq2_analysis s07_quantile_fit s08_intervals s09_figs_demo s10_dataqc s11_audit_models s12_v1_input_check s13_final_check; do
  stamp="$OUT_DIR/work/.done_$s"
  if [ -f "$stamp" ] && [ "${FORCE:-0}" != "1" ]; then echo "[skip] $s"; continue; fi
  t0=$(date +%s); echo "[run ] $s" | tee -a "$LOG"
  if python3 "$s.py" >> "$LOG" 2>&1; then touch "$stamp"; echo "[ok  ] $s ($(( $(date +%s)-t0 ))s)" | tee -a "$LOG"
  else rc=$?; echo "[DUNG] $s that bai/chua xong (ma $rc). Xem $LOG. Neu la s07 voi ma 2: chay lai de tiep tuc; cac buoc sau KHONG duoc chay." | tee -a "$LOG"; exit $rc; fi
done
echo "[xong] tat ca buoc hoan tat. Ket qua: $OUT_DIR/tables, $OUT_DIR/figs" | tee -a "$LOG"

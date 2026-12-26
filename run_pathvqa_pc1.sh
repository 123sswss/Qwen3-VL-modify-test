#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT=pathvqa/outputs/阶段一/WG
PREV="$ROOT/w3_read_20261226_120915_483577"
OUT="$ROOT/pc1_after_483577"
PY=/root/miniconda3/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
mkdir "$OUT"
stage=waiting
finish() {
  local rc=$?
  trap - EXIT
  printf 'stage=%s\nexit_code=%s\nfinished=%s\n' "$stage" "$rc" "$(date -Is)" > "$OUT/exit_status.txt"
  exit "$rc"
}
trap finish EXIT
mark() {
  stage=$1
  echo "$stage" > "$OUT/current"
  echo "[PC1_QUEUE] $stage $(date -Is)"
}
printf 'pid=%s\ncommit=%s\nshutdown=0\n' "$$" "$(git rev-parse HEAD)" > "$OUT/config.txt"
mark waiting
grep -qx 'pid=483577' "$PREV/config.txt"
exec 9>>"$ROOT/.run.lock"
flock 9
for status in "$PREV/exit_status.txt" "$PREV/r2/exit_status.txt"; do
  grep -qx 'stage=completed' "$status"
  grep -qx 'exit_code=0' "$status"
done
mark verifying
for m in c_qmap r1 r2; do
  CUDA_VISIBLE_DEVICES='' "$PY" -B -m diagnostics.pathvqa_pc1 "$m" --check
done
for m in c_qmap r1 r2; do
  [[ ! -f "$OUT/STOP" ]] || exit 130
  mark "$m"
  "$PY" -B -m diagnostics.pathvqa_pc1 "$m" --out "$OUT" 2>&1 | tee "$OUT/$m.log"
done
mark completed

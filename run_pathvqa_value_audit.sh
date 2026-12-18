#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1
PY="${V1_PYTHON:-/root/miniconda3/bin/python}"
OUT=pathvqa/outputs/阶段一/value_audit_seed44_epoch5
mkdir -p "$OUT"
exec 9>"$OUT/.lock"
flock -n 9 || { echo "Value audit already running"; exit 1; }
stage=check
trap 'code=$?; printf "stage=%s\nexit_code=%s\n" "$stage" "$code" > "$OUT/status.txt"' EXIT
for stage in check v1 c1 d1 d2; do
  echo "[VALUE_AUDIT] $stage $(date -Is)" | tee -a "$OUT/run.log"
  echo "running=$stage" > "$OUT/status.txt"
  "$PY" -B -m diagnostics.pathvqa_value_audit "$stage" "$OUT" 2>&1 | tee -a "$OUT/run.log"
done
stage=completed
echo "[VALUE_AUDIT_DONE] $PWD/$OUT" | tee -a "$OUT/run.log"

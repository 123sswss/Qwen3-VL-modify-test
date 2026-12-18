#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT=pathvqa/outputs/阶段一/question_audit_v1_seed44_epoch5_96
mkdir -p "$OUT"
exec 9>"$OUT/.lock"
flock -n 9 || { echo 'Already running'; exit 1; }
trap 'echo "exit_code=$?" > "$OUT/status.txt"' EXIT
echo running > "$OUT/status.txt"
"${V1_PYTHON:-/root/miniconda3/bin/python}" -u -B -m diagnostics.pathvqa_question_audit 2>&1 | tee -a "$OUT/run.log"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
model=${1-v1}
[[ $# -le 1 && ( $model == v1 || $model == e4b ) ]] || exit 2
OUT=pathvqa/outputs/阶段一/question_audit_${model}_seed44_epoch5_96
mkdir -p "$OUT"
exec 9>"$OUT/.lock"
flock -n 9 || { echo 'Already running'; exit 1; }
trap 'echo "exit_code=$?" > "$OUT/status.txt"' EXIT
echo running > "$OUT/status.txt"
"${V1_PYTHON:-/root/miniconda3/bin/python}" -u -B -m diagnostics.pathvqa_question_audit --model "$model" 2>&1 | tee -a "$OUT/run.log"

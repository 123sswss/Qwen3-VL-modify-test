#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
out=pathvqa/outputs/阶段一/question_grad_seed44_train256_strict
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || exit 1
stage=start
trap 'printf "stage=%s\nexit_code=%s\n" "$stage" "$?" > "$out/status.txt"' EXIT
for stage in v1 d2 e4b; do
  echo "running=$stage" > "$out/status.txt"
  "${V1_PYTHON:-/root/miniconda3/bin/python}" -B -u -m diagnostics.pathvqa_question_grad "$stage" 2>&1 | tee -a "$out/run.log"
done
stage=completed

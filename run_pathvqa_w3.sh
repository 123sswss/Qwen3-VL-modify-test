#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
out=pathvqa/outputs/阶段一/w3_v1_seed44_epoch5
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || exit 1
trap 'echo "exit_code=$?" > "$out/status.txt"' EXIT
echo running > "$out/status.txt"
"${V1_PYTHON:-/root/miniconda3/bin/python}" -B -u -m diagnostics.pathvqa_w3 2>&1 | tee -a "$out/run.log"

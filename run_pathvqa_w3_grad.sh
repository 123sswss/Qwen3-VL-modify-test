#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
out=pathvqa/outputs/阶段一/w3_grad_seed44_epoch5_train256
mkdir "$out"
trap 'echo "exit_code=$?" > "$out/status.txt"' EXIT
/root/miniconda3/bin/python -B -u -m diagnostics.pathvqa_w3_grad 2>&1 | tee "$out/run.log"

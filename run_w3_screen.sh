#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root=pathvqa/outputs/阶段一/WG
prev="$root/w3_controls_20261225_093520_427819"
out="$root/s2_s1_s5_after_427819"
mkdir "$out"
exec >>"$out/run.log" 2>&1
export PYTHONUNBUFFERED=1
py=/root/miniconda3/bin/python
printf 'pid=%s\ncommit=%s\nshutdown=0\n' "$$" "$(git rev-parse HEAD)" > "$out/config.txt"
mark() {
  echo "$1" > "$out/current"
  echo "$1 $(date -Is)"
}
trap 'rc=$?; printf "exit_code=%s\nfinished=%s\n" "$rc" "$(date -Is)" > "$out/exit_status.txt"' EXIT
mark waiting
while [[ ! -f "$prev/exit_status.txt" ]]; do
  if grep -qx pathvqa_single17_seed44/eval_validation_no_instruction "$prev/current"; then
    touch "$prev/STOP"
  fi
  kill -0 427819 2>/dev/null || [[ -f "$prev/exit_status.txt" ]] || exit 1
  sleep 3
done
exec 9>>"$root/.run.lock"
flock -w 60 9
grep -qx exit_code=0 "$prev/pathvqa_single17_seed44/exit_status.txt"
grep -qx stage=stopped "$prev/exit_status.txt"
[[ ! -e "$prev/pathvqa_c_qmap_seed45/train.log" ]]
step() {
  [[ ! -f "$out/STOP" ]] || exit 130
  mark "$1"
  local log="$out/$1.log"
  shift
  "$py" -B -m "$@" >"$log" 2>&1
}
for seed in 44 45 46; do
  step "s2_$seed" diagnostics.pathvqa_w3_screen s2 "$out" "$seed"
done
step s2_summary diagnostics.pathvqa_w3_screen summarize "$out"
step s1_average diagnostics.pathvqa_w3_screen average "$out"
for name in avg45 avg345 late345; do
  step "s1_$name" pathvqa.pathvqa_official_eval --backend visual-selection-prefix \
    --base-model /root/autodl-tmp/model --checkpoint "$out/$name/checkpoint" \
    --no-instruction --temperature 0 --max-new-tokens 32 --answer-mode raw \
    --output-dir "$out/$name/validation" --data-root /root/autodl-tmp/dataset/pathVQA --split validation
  "$py" -c 'import json,sys
s=json.load(open(sys.argv[1]))
assert s["count"]==6259 and s["split"]=="validation" and s["instruction"] is None
print(sys.argv[1],s["overall_accuracy"])' "$out/$name/validation/pathvqa_summary.json"
done
step s5 diagnostics.pathvqa_w3_screen s5 "$out"
mark completed

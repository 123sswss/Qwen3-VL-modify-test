#!/usr/bin/env bash
# One serial W3 budget study after the deliberately shortened layers3 queue.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ $# == 1 && $1 =~ ^w3_controls_[0-9]{8}_[0-9]{6}_[0-9]+$ ]] || exit 2
root=pathvqa/outputs/阶段一/WG
prev="$root/$1"
suite="$root/short_after_$1"
[[ -f "$prev/config.txt" && -f "$root/.run.lock" ]]
mkdir "$suite"
stage=starting
out=
finish() {
  local rc=$?
  trap - EXIT
  printf 'stage=%s\nexit_code=%s\nfinished=%s\n' "$stage" "$rc" "$(date -Is)" > "$suite/exit_status.txt"
  if [[ -n $out && -d $out ]]; then cp "$suite/exit_status.txt" "$out/exit_status.txt"; fi
  exit "$rc"
}
trap finish EXIT
mark() {
  stage=$1
  echo "$stage" > "$suite/current"
  echo "[W3_SHORT] $stage $(date -Is)"
}
order=(T2-A T2-B T3-A T3-B)
printf '%s\n' "${order[@]}" > "$suite/order.txt"
printf 'pid=%s\ncommit=%s\nafter=%s\nshutdown=0\n' "$$" "$(git rev-parse HEAD)" "$prev" > "$suite/config.txt"
exec 9>>"$root/.run.lock"
mark waiting_for_layers
flock 9
mark checking_layers
last="$prev/pathvqa_read_11_11_11_seed44"
grep -Fxq 'stage=completed' "$last/exit_status.txt"
grep -Fxq 'exit_code=0' "$last/exit_status.txt"
grep -Fxq 'stage=stopped' "$prev/exit_status.txt"
grep -Fxq 'exit_code=130' "$prev/exit_status.txt"
[[ -s "$last/eval_validation_no_instruction/epoch_5/pathvqa_summary.json" ]]
[[ -f "$prev/STOP" && ! -e "$prev/pathvqa_read_5_5_5_seed44/train.log" ]]

export PYTHONUNBUFFERED=1
py="${V1_PYTHON:-/root/miniconda3/bin/python}"
model="${MMRL_MODEL_PATH:-/root/autodl-tmp/model}"
data="${PATHVQA_DATA_ROOT:-/root/autodl-tmp/dataset/pathVQA}"
step() {
  if [[ -e "$suite/STOP" ]]; then mark stopped; exit 130; fi
  mark "$run/$1"
  local log="$out/$1.log"
  shift
  "$py" "$@" 2>&1 | tee "$log"
}
for run in "${order[@]}"; do
  epochs=${run:1:1}
  variant=${run:3:1}
  save=(1 2)
  if [[ $epochs == 3 ]]; then save+=(3); fi
  out="$suite/$run"
  mkdir "$out"
  step train -m pathvqa.train_visual_selection_prefix --dataset pathvqa \
    --model-path "$model" --data-root "$data" --output-dir "$out" \
    --experiment-name "w3_pathvqa_${run}_seed44_answer90_stop10_lr3e4_${epochs}ep" \
    --model-seed 44 --read-write-learning-rate 3e-4 --wg-variant w3 --answer-90-10 \
    --epochs "$epochs" --save-epochs "${save[@]}" --w3-short-schedule "$variant" \
    --batch-size 2 --gradient-accumulation 16 --correct-loss-accumulation
  ev="$out/eval_validation_no_instruction/epoch_$epochs"
  step eval_validation_no_instruction -m pathvqa.pathvqa_official_eval \
    --backend visual-selection-prefix --base-model "$model" --checkpoint "$out/checkpoints/epoch_$epochs" \
    --no-instruction --temperature 0 --max-new-tokens 32 --answer-mode raw \
    --data-root "$data" --split validation --output-dir "$ev"
  "$py" -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    s = json.load(f)
if (s["count"] != 6259 or s["split"] != "validation" or s["instruction"] is not None
        or not 0 <= s["overall_accuracy"] <= 100):
    raise ValueError(sys.argv[1])
print("[VALIDATED]", sys.argv[1], s["overall_accuracy"])' "$ev/pathvqa_summary.json"
  printf 'stage=completed\nexit_code=0\nfinished=%s\n' "$(date -Is)" > "$out/exit_status.txt"
  out=
done
mark completed

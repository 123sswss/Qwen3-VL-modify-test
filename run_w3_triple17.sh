#!/usr/bin/env bash
# Queue exactly one matched W3 17/17/17 run after the Visual18 suite.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ $# == 1 && $1 =~ ^w3_controls_[0-9]{8}_[0-9]{6}_[0-9]+$ ]] || exit 2
root=pathvqa/outputs/阶段一/WG
prev="$root/$1"
out="$root/triple17_after_$1"
[[ -f "$prev/config.txt" && -f "$root/.run.lock" ]]
mkdir "$out"
stage=waiting_for_visual6
finish() {
  local rc=$?
  trap - EXIT
  printf 'stage=%s\nexit_code=%s\nfinished=%s\n' "$stage" "$rc" "$(date -Is)" > "$out/exit_status.txt"
  exit "$rc"
}
trap finish EXIT
mark() {
  stage=$1
  echo "$stage" > "$out/current"
  echo "[W3_TRIPLE17] $stage $(date -Is)"
}
printf 'pid=%s\ncommit=%s\nafter=%s\nshutdown=0\n' "$$" "$(git rev-parse HEAD)" "$prev" > "$out/config.txt"
exec 9>>"$root/.run.lock"
mark waiting_for_visual6
flock 9
mark checking_visual6
for dir in "$prev" "$prev"/pathvqa_c_no_visual_seed{44,45,46}; do
  grep -Fxq 'stage=completed' "$dir/exit_status.txt"
  grep -Fxq 'exit_code=0' "$dir/exit_status.txt"
done
[[ -s "$prev/pathvqa_c_no_visual_seed46/eval_validation_no_instruction/epoch_5/pathvqa_summary.json" ]]
[[ ! -e "$prev/STOP" && ! -e "$out/STOP" ]]
export PYTHONUNBUFFERED=1
py="${V1_PYTHON:-/root/miniconda3/bin/python}"
model="${MMRL_MODEL_PATH:-/root/autodl-tmp/model}"
data="${PATHVQA_DATA_ROOT:-/root/autodl-tmp/dataset/pathVQA}"
mark train
"$py" -m pathvqa.train_visual_selection_prefix --dataset pathvqa \
  --model-path "$model" --data-root "$data" --output-dir "$out" \
  --experiment-name w3_pathvqa_triple17_seed44_answer90_stop10_lr3e4_5ep \
  --triple17 --read-write-learning-rate 3e-4 --model-seed 44 \
  --epochs 5 --save-epochs 3 4 5 --wg-variant w3 --answer-90-10 \
  --batch-size 2 --gradient-accumulation 16 --correct-loss-accumulation 2>&1 | tee "$out/train.log"
[[ ! -e "$out/STOP" ]]
mark eval_validation_no_instruction
ev="$out/eval_validation_no_instruction/epoch_5"
"$py" -m pathvqa.pathvqa_official_eval --backend visual-selection-prefix \
  --base-model "$model" --checkpoint "$out/checkpoints/epoch_5" \
  --no-instruction --temperature 0 --max-new-tokens 32 --answer-mode raw \
  --output-dir "$ev" --data-root "$data" --split validation 2>&1 | tee "$out/eval_validation_no_instruction.log"
mark checking_summary
"$py" -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    s = json.load(f)
if not (s["count"] == 6259 and s["split"] == "validation" and s["instruction"] is None
        and s["temperature"] == 0 and s["max_new_tokens"] == 32 and s["answer_mode"] == "raw"
        and 0 <= s["overall_accuracy"] <= 100):
    raise ValueError(sys.argv[1])
print("[VALIDATED]", sys.argv[1], s["overall_accuracy"])' "$ev/pathvqa_summary.json"
mark completed

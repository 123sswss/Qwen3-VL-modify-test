#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ $# == 0 ]] || exit 2
export PYTHONUNBUFFERED=1
PY="${V1_PYTHON:-/root/miniconda3/bin/python}"
MODEL="${MMRL_MODEL_PATH:-/root/autodl-tmp/model}"
DATA="${PATHVQA_DATA_ROOT:-/root/autodl-tmp/dataset/pathVQA}"
ROOT=pathvqa/outputs/阶段一/WG
prior=20261223_111249_3868
previous="$ROOT/$prior/w3_90_seed46"
SUITE="$ROOT/after_${prior}_seed44"
[[ -d "$previous" && -f "$ROOT/.run.lock" ]]
mkdir "$SUITE"
stage=waiting_for_w3_90_seed46
out=
finish() {
  local code=$?
  trap - EXIT
  set +e
  printf 'stage=%s\nexit_code=%s\nfinished=%s\n' "$stage" "$code" "$(date -Is)" > "$SUITE/exit_status.txt"
  if [[ -n $out && -d $out ]]; then cp "$SUITE/exit_status.txt" "$out/exit_status.txt"; fi
  exit "$code"
}
trap finish EXIT
mark() {
  stage=$1
  echo "$stage" > "$SUITE/current"
  echo "[W3] $stage $(date -Is)"
}
modes=(c_qmap c_gate c_image_only)
printf '%s\n' "${modes[@]}" > "$SUITE/order.txt"
printf 'pid=%s\ncommit=%s\nshutdown=0\n' "$$" "$(git rev-parse HEAD)" > "$SUITE/config.txt"
mark "$stage"
exec 9>>"$ROOT/.run.lock"
flock 9
mark checking_w3_90_seed46
# The old suite ends at the cancelled fifth job. Only the fourth job must succeed.
grep -Fxq 'stage=completed' "$previous/exit_status.txt"
grep -Fxq 'exit_code=0' "$previous/exit_status.txt"
check_eval() {
  "$PY" -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    report = json.load(f)
if report["count"] != 6259 or not 0 <= report["overall_accuracy"] <= 100:
    raise ValueError(sys.argv[1])' "$1/epoch_5/pathvqa_summary.json"
}
check_eval "$previous/eval_validation"
check_eval "$previous/eval_validation_no_instruction"
step() {
  if [[ -f "$SUITE/STOP" ]]; then mark stopped; exit 130; fi
  mark "$mode/$1"
  local log="$out/$1.log"
  shift
  "$PY" "$@" 2>&1 | tee "$log"
}
for mode in "${modes[@]}"; do
  out="$SUITE/$mode"
  mkdir "$out"
  step train -m pathvqa.train_visual_selection_prefix --dataset pathvqa \
    --model-path "$MODEL" --data-root "$DATA" --output-dir "$out" \
    --experiment-name "pathvqa_w3_${mode}_answer90_stop10_lr3e4_5ep_seed44" \
    --visual-prompt-mode "$mode" --read-write-learning-rate 3e-4 \
    --model-seed 44 --epochs 5 --save-epochs 3 4 5 --wg-variant w3 --answer-90-10 \
    --batch-size 2 --gradient-accumulation 16 --correct-loss-accumulation
  step eval_validation -m pathvqa.pathvqa_official_eval --backend visual-selection-prefix \
    --base-model "$MODEL" --checkpoint "$out/checkpoints/epoch_5" --data-root "$DATA" \
    --split validation --temperature 0 --max-new-tokens 32 --answer-mode raw \
    --output-dir "$out/eval_validation/epoch_5"
  check_eval "$out/eval_validation"
  printf 'stage=completed\nexit_code=0\nfinished=%s\n' "$(date -Is)" > "$out/exit_status.txt"
  out=
done
mark completed

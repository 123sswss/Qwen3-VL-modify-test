#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ $# == 0 ]] || exit 2
modes=(gqa_base endovis_base endovis_w3 endovis_c_qmap gqa_w3 gqa_c_qmap)
export PYTHONUNBUFFERED=1
PY="${V1_PYTHON:-/root/miniconda3/bin/python}"
MODEL="${MMRL_MODEL_PATH:-/root/autodl-tmp/model}"

ROOT=pathvqa/outputs/阶段一/WG
mkdir -p "$ROOT"
exec 9>>"$ROOT/.run.lock"
flock -n 9 || { echo "WG suite already active"; exit 1; }
SUITE="$ROOT/cross6_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$SUITE"
echo "[CROSS6_SUITE] $SUITE"
stage=starting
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
printf '%s\n' "${modes[@]}" > "$SUITE/order.txt"
printf 'pid=%s\ncommit=%s\nshutdown=0\n' "$$" "$(git rev-parse HEAD)" > "$SUITE/config.txt"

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
  seed=44
  dataset="${mode%%_*}"
  case "$dataset" in
    gqa) data=/root/autodl-tmp/dataset/GQA-10K ;;
    endovis) data=/root/autodl-tmp/dataset/EndoVis-18-VQLA ;;
    *) exit 2 ;;
  esac
  checkpoint=()
  ev="$out/eval_validation_no_instruction/base"
  if [[ "$mode" != *_base ]]; then
    opts=()
    if [[ "$mode" == *_c_qmap ]]; then opts+=(--visual-prompt-mode c_qmap); fi
    step train -m pathvqa.train_visual_selection_prefix --dataset "$dataset" \
      --model-path "$MODEL" --data-root "$data" --output-dir "$out" \
      --experiment-name "w3_${mode}_seed44_answer90_stop10_lr3e4_5ep" \
      "${opts[@]}" --read-write-learning-rate 3e-4 --model-seed "$seed" \
      --epochs 5 --save-epochs 3 4 5 --wg-variant w3 --answer-90-10 \
      --batch-size 2 --gradient-accumulation 16 --correct-loss-accumulation
    ev="$out/eval_validation_no_instruction/epoch_5"
    checkpoint=(--checkpoint "$out/checkpoints/epoch_5")
  fi
  step eval_validation_no_instruction -m pathvqa.cross_domain --dataset "$dataset" \
    --base-model "$MODEL" --data-root "$data" --output-dir "$ev" "${checkpoint[@]}"
  printf 'stage=completed\nexit_code=0\nfinished=%s\n' "$(date -Is)" > "$out/exit_status.txt"
  out=
done
mark completed

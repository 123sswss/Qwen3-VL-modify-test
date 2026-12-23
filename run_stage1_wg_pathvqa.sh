#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1
PY="${V1_PYTHON:-/root/miniconda3/bin/python}"
MODEL="${MMRL_MODEL_PATH:-/root/autodl-tmp/model}"
DATA="${PATHVQA_DATA_ROOT:-/root/autodl-tmp/dataset/pathVQA}"
ROOT=pathvqa/outputs/阶段一/WG
SHUTDOWN=0
heads=(w3 g1 g2)
if [[ ${1:-} == --w3f-only ]]; then
  heads=(w3f)
  shift
elif [[ ${1:-} == --revision-batch1 ]]; then
  heads=(v1_90_seed45 w3_90_seed45 v1_90_seed46 w3_90_seed46 w3_native_seed44)
  shift
fi
if [[ $# == 1 && $1 == --shutdown ]]; then
  [[ -x /usr/bin/shutdown && -d /root/autodl-tmp ]] || exit 2
  SHUTDOWN=1
elif (( $# )); then
  exit 2
fi
mkdir -p "$ROOT"
exec 9>"$ROOT/.run.lock"
flock -n 9 || { echo "WG suite already active"; exit 1; }
SUITE="$ROOT/$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$SUITE"
echo "[WG_SUITE] $PWD/$SUITE"
printf 'pid=%s\ncommit=%s\nshutdown=%s\n' "$$" "$(git rev-parse HEAD)" "$SHUTDOWN" > "$SUITE/config.txt"
stage=starting
out=
finish() {
  local code=$?
  trap - EXIT
  set +e
  printf 'stage=%s\nexit_code=%s\nfinished=%s\n' "$stage" "$code" "$(date -Is)" > "$SUITE/exit_status.txt"
  if [[ -n $out && -d $out ]]; then cp "$SUITE/exit_status.txt" "$out/exit_status.txt"; fi
  sync
  if (( SHUTDOWN )) && [[ $stage != stopped && ! -f "$SUITE/STOP" ]]; then
    date -Is > "$SUITE/shutdown.log"
    sync
    /usr/bin/shutdown >> "$SUITE/shutdown.log" 2>&1
    shutdown_code=$?
    echo "shutdown_exit_code=$shutdown_code" >> "$SUITE/shutdown.log"
    sync
  fi
  exit "$code"
}
trap finish EXIT
printf '%s\n' "${heads[@]}" > "$SUITE/order.txt"
step() {
  stage="$head/$1"
  local log="$out/$1.log"
  shift
  if [[ -f "$SUITE/STOP" ]]; then stage=stopped; exit 130; fi
  echo "$stage" > "$SUITE/current"
  echo "[WG_STEP] $stage $(date -Is)"
  "$PY" "$@" 2>&1 | tee "$log"
}
for head in "${heads[@]}"; do
  out="$SUITE/$head"
  mkdir "$out"
  variant=${head%%_*}
  seed=44
  if [[ $head == *_seed* ]]; then seed=${head##*_seed}; fi
  options=()
  name=pathvqa_v1
  if [[ $variant != v1 ]]; then
    options+=(--wg-variant "$variant")
    name+="_$variant"
  fi
  if [[ $head == w3_native_seed44 ]]; then
    options+=(--w3-native-supervision)
    name+=_native
  else
    options+=(--answer-90-10)
    name+=_answer90_stop10
  fi
  step train -m pathvqa.train_visual_selection_prefix --dataset pathvqa \
    --model-path "$MODEL" --data-root "$DATA" --output-dir "$out" \
    --experiment-name "${name}_lr3e4_5ep_seed${seed}" \
    --visual-prompt-mode split18 --read-write-learning-rate 3e-4 \
    --model-seed "$seed" --epochs 5 --save-epochs 3 4 5 \
    --batch-size 2 --gradient-accumulation 16 --correct-loss-accumulation "${options[@]}"
  for protocol in eval_validation eval_validation_no_instruction; do
    extra=()
    if [[ $protocol == eval_validation_no_instruction ]]; then extra+=(--no-instruction); fi
    step "$protocol" -m pathvqa.pathvqa_official_eval --backend visual-selection-prefix \
      --base-model "$MODEL" --checkpoint "$out/checkpoints/epoch_5" --data-root "$DATA" \
      --split validation --temperature 0 --max-new-tokens 32 --answer-mode raw "${extra[@]}" \
      --output-dir "$out/$protocol/epoch_5"
  done
  printf 'stage=completed\nexit_code=0\nfinished=%s\n' "$(date -Is)" > "$out/exit_status.txt"
  echo "[WG_DONE] $head $out"
  out=
done
stage=completed
echo "$stage" > "$SUITE/current"

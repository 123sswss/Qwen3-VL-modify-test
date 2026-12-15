#!/usr/bin/env bash
# One seed, one training run, two validation prompts at the same epoch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1
PY="${V1_PYTHON:-/root/miniconda3/bin/python}"
MODEL="${MMRL_MODEL_PATH:-/root/autodl-tmp/model}"
DATA="${PATHVQA_DATA_ROOT:-/root/autodl-tmp/dataset/pathVQA}"
EXPERIMENT=pathvqa_v1_b2_answer90_stop10_read1e4_write3e4_5ep_seed44
ROOT=pathvqa/outputs/阶段二/B2
SHUTDOWN=0
if [[ $# == 1 && $1 == --shutdown ]]; then
  [[ -x /usr/bin/shutdown && -d /root/autodl-tmp ]] || { echo "AutoDL shutdown unavailable" >&2; exit 2; }
  SHUTDOWN=1
elif (( $# )); then
  echo "usage: bash run_stage2_b2_pathvqa.sh [--shutdown]" >&2
  exit 2
fi
mkdir -p "$ROOT"
exec 9>"$ROOT/.run.lock"
flock -n 9 || { echo "B2 already running" >&2; exit 1; }
OUT="$ROOT/${EXPERIMENT}_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$OUT"
STAGE=train
finish() {
  local code=$?
  trap - EXIT
  set +e
  printf 'stage=%s\nexit_code=%s\nfinished_at=%s\n' "$STAGE" "$code" "$(date -Is)" > "$OUT/exit_status.txt"
  if (( SHUTDOWN )); then
    printf 'requested_at=%s\n' "$(date -Is)" > "$OUT/shutdown.log"
    sync
    /usr/bin/shutdown >> "$OUT/shutdown.log" 2>&1
    local shutdown_code=$?
    printf 'shutdown_exit_code=%s\n' "$shutdown_code" >> "$OUT/shutdown.log"
    sync
    if (( shutdown_code != 0 && code == 0 )); then code=$shutdown_code; fi
  fi
  exit "$code"
}
trap finish EXIT
echo "[STAGE2_B2_OUTPUT] $PWD/$OUT"
printf 'shutdown_on_exit=%s\nexperiment=%s\ncommit=%s\nmodel=%s\ndata=%s\nvalue_projection_lr=1e-4\nprefix_output_lr=3e-4\n' \
  "$SHUTDOWN" "$EXPERIMENT" "$(git rev-parse HEAD)" "$MODEL" "$DATA" > "$OUT/config.txt"
"$PY" -m pathvqa.train_visual_selection_prefix --dataset pathvqa \
  --model-path "$MODEL" --data-root "$DATA" --output-dir "$OUT" --experiment-name "$EXPERIMENT" \
  --visual-prompt-mode split18 --head-learning-rates 1e-4 3e-4 \
  --model-seed 44 --epochs 5 --save-epochs 3 4 5 \
  --batch-size 2 --gradient-accumulation 16 --correct-loss-accumulation --answer-90-10 \
  2>&1 | tee "$OUT/train.log"

validate() {
  STAGE="$1"
  shift
  "$PY" -m pathvqa.pathvqa_official_eval --backend visual-selection-prefix --base-model "$MODEL" \
    --checkpoint "$OUT/checkpoints/epoch_5" --data-root "$DATA" --split validation \
    --temperature 0 --max-new-tokens 32 --answer-mode raw "$@" \
    --output-dir "$OUT/$STAGE/epoch_5" 2>&1 | tee "$OUT/$STAGE.log"
}
validate eval_validation
validate eval_validation_no_instruction --no-instruction
STAGE=completed
echo "[STAGE2_B2_DONE] $PWD/$OUT"

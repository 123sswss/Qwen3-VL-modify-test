#!/usr/bin/env bash
# One seed, one training run, two validation prompts at the same epoch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1
PY="${V1_PYTHON:-/root/miniconda3/bin/python}"
MODEL="${MMRL_MODEL_PATH:-/root/autodl-tmp/model}"
DATA="${PATHVQA_DATA_ROOT:-/root/autodl-tmp/dataset/pathVQA}"
EXPERIMENT=pathvqa_v1_b1_answer90_stop10_read3e4_write1e4_5ep_seed44
ROOT=pathvqa/outputs/阶段二/B1
mkdir -p "$ROOT"
OUT="$ROOT/${EXPERIMENT}_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$OUT"
STAGE=train
trap 'code=$?; printf "stage=%s\nexit_code=%s\n" "$STAGE" "$code" > "$OUT/exit_status.txt"' EXIT
echo "[STAGE2_B1_OUTPUT] $PWD/$OUT"
printf 'experiment=%s\ncommit=%s\nmodel=%s\ndata=%s\nvalue_projection_lr=3e-4\nprefix_output_lr=1e-4\n' \
  "$EXPERIMENT" "$(git rev-parse HEAD)" "$MODEL" "$DATA" > "$OUT/config.txt"
"$PY" -m pathvqa.train_visual_selection_prefix --dataset pathvqa \
  --model-path "$MODEL" --data-root "$DATA" --output-dir "$OUT" --experiment-name "$EXPERIMENT" \
  --visual-prompt-mode split18 --head-learning-rates 3e-4 1e-4 \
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
echo "[STAGE2_B1_DONE] $PWD/$OUT"

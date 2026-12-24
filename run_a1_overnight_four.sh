#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ $# == 0 ]] || exit 2
modes=(slake_en_a1_seed44 slake_en_c_qmap_seed44 pathvqa_a1_seed45 pathvqa_a1_single17_seed44)
export PYTHONUNBUFFERED=1
PY="${V1_PYTHON:-/root/miniconda3/bin/python}"
MODEL="${MMRL_MODEL_PATH:-/root/autodl-tmp/model}"

ROOT=pathvqa/outputs/阶段一/WG
mkdir -p "$ROOT"
exec 9>>"$ROOT/.run.lock"
flock -n 9 || { echo "WG suite already active"; exit 1; }
SUITE="$ROOT/overnight_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$SUITE"
echo "[OVERNIGHT_SUITE] $SUITE"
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
  dataset=pathvqa
  data="${PATHVQA_DATA_ROOT:-/root/autodl-tmp/dataset/pathVQA}"
  opts=()
  if [[ $mode == slake_en_* ]]; then
    dataset=slake
    data="${SLAKE_DATA_ROOT:-/root/autodl-tmp/dataset/slake}"
    opts+=(--slake-english)
  fi
  case "$mode" in
    slake_en_c_qmap_seed44) opts+=(--visual-prompt-mode c_qmap) ;;
    slake_en_a1_seed44) opts+=(--token-reading a1) ;;
    pathvqa_a1_seed45) opts+=(--token-reading a1); seed=45 ;;
    pathvqa_a1_single17_seed44) opts+=(--token-reading a1 --single17) ;;
    *) exit 2 ;;
  esac
  step train -m pathvqa.train_visual_selection_prefix --dataset "$dataset" \
    --model-path "$MODEL" --data-root "$data" --output-dir "$out" \
    --experiment-name "w3_${mode}_answer90_stop10_lr3e4_5ep" \
    "${opts[@]}" --read-write-learning-rate 3e-4 --model-seed "$seed" \
    --epochs 5 --save-epochs 3 4 5 --wg-variant w3 --answer-90-10 \
    --batch-size 2 --gradient-accumulation 16 --correct-loss-accumulation
  ev="$out/eval_validation_no_instruction/epoch_5"
  common=(--backend visual-selection-prefix --base-model "$MODEL" --checkpoint "$out/checkpoints/epoch_5"
          --no-instruction --temperature 0 --max-new-tokens 32 --answer-mode raw --output-dir "$ev")
  if [[ $dataset == slake ]]; then
    step eval_validation_no_instruction -m slake.slake_official_eval "${common[@]}" \
      --questions "$data/validation.json" --image-root "$data/imgs" --expected-split validation --language en
  else
    step eval_validation_no_instruction -m pathvqa.pathvqa_official_eval "${common[@]}" \
      --data-root "$data" --split validation
  fi
  "$PY" -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    s = json.load(f)
if sys.argv[2] == "slake":
    ok = (s["total"] == 1053 and s["language"] == "en" and s["expected_split"] == "validation"
          and s["missing_predictions"] == s["extra_predictions"] == 0)
else:
    ok = s["count"] == 6259 and s["split"] == "validation"
if not ok or s["instruction"] is not None or not 0 <= s["overall_accuracy"] <= 100:
    raise ValueError(sys.argv[1])
print("[VALIDATED]", sys.argv[1], s["overall_accuracy"])' "$ev/${dataset}_summary.json" "$dataset"
  printf 'stage=completed\nexit_code=0\nfinished=%s\n' "$(date -Is)" > "$out/exit_status.txt"
  out=
done
mark completed

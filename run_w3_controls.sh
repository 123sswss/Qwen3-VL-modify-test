#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ $# == 0 ]]; then
  modes=(pathvqa_single17_seed44 pathvqa_c_qmap_seed45 pathvqa_c_qmap_seed46)
elif [[ $# == 1 && $1 == gate4 ]]; then
  modes=(pathvqa_c_qmap_seed45 pathvqa_c_qmap_seed46 pathvqa_c_image_only_seed45 pathvqa_c_image_only_seed46)
elif [[ $# == 2 && $1 == cgate && $2 =~ ^w3_controls_[0-9]{8}_[0-9]{6}_[0-9]+$ ]]; then
  modes=(pathvqa_c_gate_seed45 pathvqa_c_gate_seed46)
else
  exit 2
fi
export PYTHONUNBUFFERED=1
PY="${V1_PYTHON:-/root/miniconda3/bin/python}"
MODEL="${MMRL_MODEL_PATH:-/root/autodl-tmp/model}"

ROOT=pathvqa/outputs/阶段一/WG
mkdir -p "$ROOT"
exec 9>>"$ROOT/.run.lock"
if [[ ${1:-} != cgate ]]; then
  flock -n 9 || { echo "WG suite already active"; exit 1; }
fi
SUITE="$ROOT/w3_controls_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$SUITE"
echo "[W3_CONTROL_SUITE] $SUITE"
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
if [[ ${1:-} == cgate ]]; then
  previous="$ROOT/$2"
  printf 'after=%s\n' "$previous" >> "$SUITE/config.txt"
  mark waiting_for_gate4
  flock 9
  mark checking_gate4
  grep -Fxq 'stage=completed' "$previous/exit_status.txt"
  grep -Fxq 'exit_code=0' "$previous/exit_status.txt"
  grep -Fxq 'exit_code=0' "$previous/pathvqa_c_image_only_seed46/exit_status.txt"
  [[ -s "$previous/paired_gate4.json" && ! -e "$previous/STOP" ]]
fi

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
  case "$mode" in
    pathvqa_single17_seed44) opts+=(--single17) ;;
    pathvqa_c_qmap_seed45) opts+=(--visual-prompt-mode c_qmap); seed=45 ;;
    pathvqa_c_qmap_seed46) opts+=(--visual-prompt-mode c_qmap); seed=46 ;;
    pathvqa_c_image_only_seed45) opts+=(--visual-prompt-mode c_image_only); seed=45 ;;
    pathvqa_c_image_only_seed46) opts+=(--visual-prompt-mode c_image_only); seed=46 ;;
    pathvqa_c_gate_seed45) opts+=(--visual-prompt-mode c_gate); seed=45 ;;
    pathvqa_c_gate_seed46) opts+=(--visual-prompt-mode c_gate); seed=46 ;;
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
    step eval_validation_no_instruction -m pathvqa.pathvqa_official_eval "${common[@]}" \
      --data-root "$data" --split validation
  "$PY" -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    s = json.load(f)
ok = s["count"] == 6259 and s["split"] == "validation"
if not ok or s["instruction"] is not None or not 0 <= s["overall_accuracy"] <= 100:
    raise ValueError(sys.argv[1])
print("[VALIDATED]", sys.argv[1], s["overall_accuracy"])' "$ev/${dataset}_summary.json" "$dataset"
  printf 'stage=completed\nexit_code=0\nfinished=%s\n' "$(date -Is)" > "$out/exit_status.txt"
  out=
done
if [[ ${1:-} == gate4 ]]; then
  mark cpu_analysis
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$PY" -B -m diagnostics.pathvqa_gate4 "$SUITE"
elif [[ ${1:-} == cgate ]]; then
  mark cpu_factorial
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$PY" -B -m diagnostics.pathvqa_gate4 "$previous" --cgate "$SUITE"
fi
mark completed

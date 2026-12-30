#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ $# == 0 ]]; then
  modes=(pathvqa_single17_seed44 pathvqa_c_qmap_seed45 pathvqa_c_qmap_seed46)
elif [[ $# == 1 && $1 == gate4 ]]; then
  modes=(pathvqa_c_qmap_seed45 pathvqa_c_qmap_seed46 pathvqa_c_image_only_seed45 pathvqa_c_image_only_seed46)
elif [[ $# == 1 && $1 == visual6 ]]; then
  modes=(pathvqa_v18_private_seed{44,45,46} pathvqa_c_no_visual_seed{44,45,46})
elif [[ $# == 1 && $1 == h5 ]]; then
  modes=(pathvqa_h5_128_seed44 pathvqa_h5_32_seed44)
elif [[ $# == 1 && $1 == h1 ]]; then
  modes=(pathvqa_h1_1e-4_seed44 pathvqa_h1_2e-4_seed44 pathvqa_h1_5e-4_seed44)
elif [[ $# == 1 && $1 == h4_h2 ]]; then
  modes=(pathvqa_h4_64_seed44 pathvqa_h4_256_seed44 pathvqa_h2_p10_seed44 pathvqa_h2_p30_seed44)
elif [[ $# == 1 && $1 == h2_long ]]; then
  modes=(pathvqa_h2_p40_seed44 pathvqa_h2_p50_seed44)
elif [[ $# == 1 && $1 == h3 ]]; then
  modes=(pathvqa_h3_v9_seed44 pathvqa_h3_v36_seed44)
elif [[ $# == 1 && $1 == p30_confirm ]]; then
  modes=(pathvqa_h2_p30_seed45 pathvqa_h2_p30_seed46 select_p30 select_p20 select_lora_r2)
elif [[ $# == 2 && $1 == h5_512 && $2 =~ ^w3_controls_[0-9]{8}_[0-9]{6}_[0-9]+$ ]]; then
  modes=(pathvqa_h5_512_seed44)
elif [[ $# == 1 && $1 == layers3 ]]; then
  modes=(pathvqa_read_7_15_23_seed44 pathvqa_read_11_11_11_seed44 pathvqa_read_5_5_5_seed44)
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
if [[ ${1:-} != cgate && ${1:-} != h5_512 ]]; then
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
if [[ ${1:-} == p30_confirm ]]; then
  mark checking_checkpoints
  "$PY" -B -m diagnostics.pathvqa_p30_selection "$SUITE" preflight
fi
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
elif [[ ${1:-} == h5_512 ]]; then
  previous="$ROOT/$2"
  printf 'after=%s\n' "$previous" >> "$SUITE/config.txt"
  mark waiting_for_h5
  flock 9
  mark checking_h5
  [[ ! -e "$previous/STOP" ]]
  for dir in "$previous" "$previous"/pathvqa_h5_{128,32}_seed44; do
    grep -Fxq 'stage=completed' "$dir/exit_status.txt"
    grep -Fxq 'exit_code=0' "$dir/exit_status.txt"
    if [[ "$dir" != "$previous" ]]; then
      [[ -s "$dir/eval_validation_no_instruction/epoch_5/pathvqa_summary.json" ]]
    fi
  done
fi

step() {
  if [[ -f "$SUITE/STOP" ]]; then mark stopped; exit 130; fi
  mark "$mode/$1"
  local log="$out/$1.log"
  shift
  "$PY" "$@" 2>&1 | tee "$log" || {
    local rc=$?
    if [[ $rc == 42 && $optional == 1 && -f "$SUITE/SKIP_2" ]] && grep -qF '[W3_SKIP_2]' "$log"; then
      interrupted=1
    else
      exit "$rc"
    fi
  }
}
skip_optional() {
  printf 'stage=skipped\nreason=SKIP_2\nfinished=%s\n' "$(date -Is)" > "$out/exit_status.txt"
  mark "$mode/skipped"
  out=
}
for mode in "${modes[@]}"; do
  out="$SUITE/$mode"
  mkdir "$out"
  seed=44
  dataset=pathvqa
  data="${PATHVQA_DATA_ROOT:-/root/autodl-tmp/dataset/pathVQA}"
  opts=()
  lr=3e-4
  lr_flag=--read-write-learning-rate
  optional=0
  interrupted=0
  case "$mode" in
    select_p30|select_p20|select_lora_r2)
      while IFS=$'\t' read -r seed backend source_dir; do
        for epoch in 3 4; do
          ev="$out/seed$seed/epoch_$epoch"
          step "seed${seed}_epoch_$epoch" -m pathvqa.pathvqa_official_eval \
            --backend "$backend" --base-model "$MODEL" --data-root "$data" \
            --checkpoint "$source_dir/checkpoints/epoch_$epoch" --output-dir "$ev" \
            --split validation --no-instruction --temperature 0 --max-new-tokens 32 --answer-mode raw < /dev/null
        done
      done < "$SUITE/$mode.tsv"
      "$PY" -B -m diagnostics.pathvqa_p30_selection "$SUITE" "$mode"
      printf 'stage=completed\nexit_code=0\nfinished=%s\n' "$(date -Is)" > "$out/exit_status.txt"
      out=
      continue ;;
    pathvqa_h2_p30_seed4[56])
      seed=${mode##*seed}
      opts+=(--w3-screen h2_p30) ;;
    pathvqa_h4_*_seed44|pathvqa_h2_*_seed44|pathvqa_h3_*_seed44)
      screen=${mode#pathvqa_}
      opts+=(--w3-screen "${screen%_seed44}") ;;
    pathvqa_h1_[125]e-4_seed44)
      rate=${mode#pathvqa_h1_}
      lr=${rate%_seed44}
      lr_flag=--w3-h1-lr ;;
    pathvqa_h5_128_seed44|pathvqa_h5_32_seed44|pathvqa_h5_512_seed44)
      width=${mode#pathvqa_h5_}
      opts+=(--w3-block-width "${width%_seed44}") ;;
    pathvqa_read_*_seed44)
      layout=${mode#pathvqa_read_}
      opts+=(--w3-read-layout "${layout%_seed44}") ;;
    pathvqa_v18_private_seed4[456]|pathvqa_c_no_visual_seed4[456])
      seed=${mode##*seed}
      layout=${mode#pathvqa_}
      opts+=(--visual-prompt-mode "${layout%_seed*}")
      if [[ $mode == pathvqa_v18_private_seed4[56] ]]; then optional=1; fi ;;
    pathvqa_single17_seed44) opts+=(--single17) ;;
    pathvqa_c_qmap_seed45) opts+=(--visual-prompt-mode c_qmap); seed=45 ;;
    pathvqa_c_qmap_seed46) opts+=(--visual-prompt-mode c_qmap); seed=46 ;;
    pathvqa_c_image_only_seed45) opts+=(--visual-prompt-mode c_image_only); seed=45 ;;
    pathvqa_c_image_only_seed46) opts+=(--visual-prompt-mode c_image_only); seed=46 ;;
    pathvqa_c_gate_seed45) opts+=(--visual-prompt-mode c_gate); seed=45 ;;
    pathvqa_c_gate_seed46) opts+=(--visual-prompt-mode c_gate); seed=46 ;;
    *) exit 2 ;;
  esac
  if [[ $optional == 1 && -f "$SUITE/SKIP_2" ]]; then skip_optional; continue; fi
  step train -m pathvqa.train_visual_selection_prefix --dataset "$dataset" \
    --model-path "$MODEL" --data-root "$data" --output-dir "$out" \
    --experiment-name "w3_${mode}_answer90_stop10_lr${lr/-/}_5ep" \
    "${opts[@]}" "$lr_flag" "$lr" --model-seed "$seed" \
    --epochs 5 --save-epochs 3 4 5 --wg-variant w3 --answer-90-10 \
    --batch-size 2 --gradient-accumulation 16 --correct-loss-accumulation
  if [[ $interrupted == 1 || ( $optional == 1 && -f "$SUITE/SKIP_2" ) ]]; then
    skip_optional
    continue
  fi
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

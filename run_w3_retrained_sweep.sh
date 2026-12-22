#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root=pathvqa/outputs/阶段一
source_run="$root/WG/20261221_115122_7160/w3"
ckpt="$source_run/checkpoints/epoch_5"
base="$root/W3_retrained_sweep"
mkdir -p "$base"
exec 9>"$base/.lock"
flock -n 9 || { echo "W3 sweep already running"; exit 1; }
out="$base/$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$out"
echo "[W3_SWEEP] $PWD/$out"
stage=preflight
trap 'rc=$?; printf "stage=%s\nexit_code=%s\n" "$stage" "$rc" > "$out/status.txt"' EXIT
git rev-parse HEAD > "$out/commit.txt"
sha256sum "$ckpt"/visual_selection_prefix{.pt,_config.json} > "$out/checkpoint.sha256"
for scale in 0.5 0 0.25 0.75 1; do
  for protocol in eval_validation eval_validation_no_instruction; do
    stage="lambda_$scale/$protocol"
    echo "[W3_START] $stage $(date -Is)"
    echo "$stage" > "$out/current"
    dest="$out/$stage"
    mkdir -p "$dest"
    extra=()
    if [[ $protocol == eval_validation_no_instruction ]]; then extra+=(--no-instruction); fi
    "${V1_PYTHON:-/root/miniconda3/bin/python}" -B -u -m pathvqa.pathvqa_official_eval \
      --backend visual-selection-prefix --checkpoint "$ckpt" --w3-eval-scale "$scale" \
      --base-model "${MMRL_MODEL_PATH:-/root/autodl-tmp/model}" \
      --data-root "${PATHVQA_DATA_ROOT:-/root/autodl-tmp/dataset/pathVQA}" \
      --split validation --temperature 0 --max-new-tokens 32 --answer-mode raw \
      "${extra[@]}" --output-dir "$dest" 2>&1 | tee "$dest/run.log"
    "${V1_PYTHON:-/root/miniconda3/bin/python}" -B - "$dest" "$scale" "$source_run/$protocol/epoch_5" "$out/lambda_0.5/$protocol" <<'PY'
import json, sys
from pathlib import Path
dest, scale, archive, reference = sys.argv[1:]
def read(folder, kind="comparisons"):
    return json.loads((Path(folder) / f"pathvqa_{kind}.json").read_text(encoding="utf-8"))
stats = read(dest, "summary")
if stats["count"] != 6259 or stats["w3_eval_scale"] != float(scale):
    raise ValueError("Wrong W3 scale or validation count")
rows = read(dest)
base = read(archive if scale == "0.5" else reference)
keys = ("question_id", "image_id", "reference", "question")
if len(rows) != 6259 or len(base) != len(rows) or any(
    x[k] != y[k] for x,y in zip(rows,base) for k in keys
):
    raise ValueError("Validation IDs or references differ")
changed = sum(x["prediction"] != y["prediction"] for x,y in zip(rows,base))
delta = sum(int(x["correct"])-int(y["correct"]) for x,y in zip(rows,base))
print(f"[W3_DONE] {dest} overall={stats['overall_accuracy']} vs={'archive' if scale=='0.5' else '0.5'} changed={changed} net={delta:+d}")
PY
  done
done
stage=completed
echo "$stage" > "$out/current"
echo "[W3_SWEEP_DONE] $out"

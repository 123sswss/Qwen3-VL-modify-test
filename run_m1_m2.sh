#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root=pathvqa/outputs/阶段一/WG
exec 9>>"$root/.run.lock"
flock -n 9 || exit 1
out="$root/m1_m2_seed44_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$out"
echo "$out"
exec >"$out/run.log" 2>&1
trap 'rc=$?; printf "exit_code=%s\nfinished=%s\n" "$rc" "$(date -Is)" > "$out/exit_status.txt"' EXIT
printf 'pid=%s\ncommit=%s\nshutdown=0\n' "$$" "$(git rev-parse HEAD)" > "$out/config.txt"
run() {
  [[ ! -e "$out/STOP" ]] || exit 130
  echo "$*" > "$out/current"
  echo "$* $(date -Is)"
  /root/miniconda3/bin/python -B -u -m diagnostics.pathvqa_m1_m2 "$1" "$out" "${@:2}" >"$out/${2:-$1}.log" 2>&1
}
CUDA_VISIBLE_DEVICES='' run m1
for name in w3 c_qmap image_only single17; do
  run m2 "$name"
done
CUDA_VISIBLE_DEVICES='' run summarize
echo completed >"$out/current"
date -Is

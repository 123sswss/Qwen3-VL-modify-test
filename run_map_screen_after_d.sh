#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
root=pathvqa/outputs/阶段一/WG
prior="$root/spatial_reading_20261224_164852_55778"
out="$root/map_screen_after_55778"
[[ $# == 0 && -d "$prior/d" && -f "$root/.run.lock" ]]
mkdir "$out"
stage=waiting_for_d
finish() {
  local code=$?
  trap - EXIT
  printf 'stage=%s\nexit_code=%s\nfinished=%s\n' "$stage" "$code" "$(date -Is)" > "$out/exit_status.txt"
  exit "$code"
}
trap finish EXIT
mark() {
  stage=$1
  echo "$stage" > "$out/current"
  echo "[MAP_STAGE] $stage $(date -Is)"
}
commit=$(git rev-parse HEAD)
printf 'pid=%s\ncommit=%s\nshutdown=0\n' "$$" "$commit" > "$out/config.txt"
mark waiting_for_d
exec 9>>"$root/.run.lock"
flock 9
mark checking_d
[[ $(git rev-parse HEAD) == "$commit" ]]
for status in "$prior/exit_status.txt" "$prior/d/exit_status.txt"; do
  grep -Fxq 'stage=completed' "$status"
  grep -Fxq 'exit_code=0' "$status"
done
for name in w3 a1; do
  if [[ -f "$out/STOP" ]]; then mark stopped; exit 130; fi
  mark "$name"
  "$PY" -B -m diagnostics.pathvqa_map_screen "$name" --out "$out" 2>&1 | tee "$out/$name.log"
  test -s "$out/$name/summary.json"
done
mark completed

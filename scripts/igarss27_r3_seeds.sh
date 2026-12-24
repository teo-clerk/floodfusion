#!/usr/bin/env bash
# IGARSS 2027: rung 3 for seeds 43 and 44, one fold at a time. EXPLORATORY; the ladder's verdicts stay on seed 42.
# Never reads data/prospective; never writes the ledger, the freeze or the v1.3 runs. Output: runs/igarss27/.
# Resumable: run it again after a stop. Before each job it waits until the laptop is quiet (see quiet), then takes the
# GPU lock shared with the blind-test runner.
#
#   scripts/igarss27_r3_seeds.sh 43 44
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || { echo "usage: $0 43 44" >&2; exit 2; }
for s in "$@"; do case "$s" in 43|44) ;; *) echo "seed must be 43 or 44" >&2; exit 2 ;; esac; done
if [ -n "$(git status --porcelain -- src configs scripts reports)" ]; then
  echo "refusing: uncommitted changes under src, configs, scripts or reports" >&2; exit 1
fi
PY="${PY:-../01_FLOOD_SAR_OPTICAL_FUSION/.venv/bin/python}"
export PYTHONPATH=src PYTHONUNBUFFERED=1
STATE="${STATE:-$HOME/.local/state/igarss27-r3}"
MAX_LOAD="${MAX_LOAD:-14}"
mkdir -p "$STATE"
say() { echo "$(date '+%F %T') $*" | tee -a "$STATE/status.log"; }
trap 'code=$?; [ $code -eq 0 ] || say "FAILED (exit $code)"' EXIT

# The laptop leaves on 28 December 2026, so the wait is short: a job needs a readable SSD, mains power, no browser tests
# running and a 1-minute load under MAX_LOAD (of 22 threads), three times in a row, 20 s apart. Training itself runs at
# low CPU and disk priority, so other work on the laptop goes first.
quiet() {
  [ -r data/pool_v13/chips/cv/folds.json ] || { why="SSD not readable"; return 1; }
  [ "$(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1)" != 0 ] || { why="on battery"; return 1; }
  ! pgrep -f '\.bin/playwright test' >/dev/null || { why="browser tests running"; return 1; }
  awk -v m="$MAX_LOAD" '{exit !($1 < m)}' /proc/loadavg || { why="load $(cut -d' ' -f1 /proc/loadavg)"; return 1; }
}
wait_quiet() {
  local ok=0 last="" why=""
  while [ $ok -lt 3 ]; do
    if quiet; then ok=$((ok + 1)); else
      ok=0; [ "${why%% *}" = "$last" ] || say "waiting: $why"; last="${why%% *}"
    fi
    [ $ok -ge 3 ] || sleep 20
  done
}
exec 9>/tmp/floodfusion-gpu.lock
job() {
  local name="$1"; shift
  wait_quiet; flock 9; say "start $name"
  nice -n 15 ionice -c 2 -n 7 "$PY" scripts/igarss27_r3.py "$@" 9>&-
  flock -u 9; say "done  $name"
}
for seed in "$@"; do
  for fold in fold0 fold1 fold2 fold3 fold4; do job "seed $seed $fold" train --seed "$seed" --fold "$fold"; done
  [ -f "runs/igarss27/r3_seed$seed/scores.json.gz" ] || job "seed $seed scoring" score --seed "$seed"
done
say "ALL DONE: seeds $*"

#!/usr/bin/env bash
# REBUTTAL-7536: read-only background status check for this project's jobs on gpuq-personal and gpuq-eal (WATCH_EAL='' to skip).
# It only runs `gpuq status` and looks for recovered frozen files on this computer. It changes nothing.
#   bash scripts/research/rebuttal_gpuq_watch.sh [interval_s=240] [max_min=120]
# Prints every status change of an aldm7536 job. Exits (which re-invokes the agent that started it in the background) when
#   * one of our jobs becomes done, failed, blocked or cancelled;
#   * a file appears in artifacts/icassp_gate0/_score_tmp/ or artifacts/icassp_gate0/frozen_drop/ (skip with SKIP_FROZEN=1);
#   * max_min minutes have passed (heartbeat: check the quota and restart it).
INT="${1:-240}"; MAXMIN="${2:-120}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
GPUQ_DIR="${GPUQ_DIR:-/c/VS/gpuq-personal}"
status() { ( cd "$GPUQ_DIR" && PYTHONPATH=. PYTHONIOENCODING=utf-8 python -m gpuq status 2>/dev/null );
           [ -n "${WATCH_EAL:-1}" ] && ( cd /c/VS/gpuq-eal && PYTHONPATH=. PYTHONIOENCODING=utf-8 timeout 120 python -m gpuq status 2>/dev/null | sed "s/^dispatcher/eal dispatcher/; s/^  /  eal-/" ); }
snap() { status | awk '/^aldm7536-/ && $2 != "cancelled" {print $1, $2, $3, $4, $5}'; }
prev="$(snap)"; cur="$prev"; start=$(date +%s); ev=""
echo "[$(date -u +%H:%MZ)] watching $(echo "$prev" | wc -l) jobs every ${INT}s, heartbeat ${MAXMIN} min"
while :; do
  sleep "$INT"
  if [ -z "${SKIP_FROZEN:-}" ]; then
    for d in artifacts/icassp_gate0/_score_tmp artifacts/icassp_gate0/frozen_drop; do
      [ -n "$(ls -A "$REPO/$d" 2>/dev/null)" ] && { echo "[$(date -u +%H:%MZ)] EVENT files present in $d"; ev=1; }
    done
  fi
  new="$(snap)"
  # a status read can fail or come back partial: only a job present in both snapshots with a changed status counts
  if [ -n "$new" ] && [ "$(echo "$new" | wc -l)" -ge "$(echo "$cur" | wc -l)" ] && [ "$new" != "$cur" ]; then
    ch="$(awk 'NR==FNR {old[$1]=$2; next} ($1 in old) && old[$1] != $2' <(echo "$cur") <(echo "$new"))"
    [ -n "$ch" ] && echo "[$(date -u +%H:%MZ)] $ch"
    echo "$ch" | grep -qE ' (done|failed|blocked|cancelled) ' && ev=1
    cur="$new"
  fi
  [ -n "$ev" ] && break
  [ $(( ($(date +%s) - start) / 60 )) -ge "$MAXMIN" ] && { echo "[$(date -u +%H:%MZ)] HEARTBEAT"; break; }
done
echo "--- lanes"; status | grep -E "dispatcher|^  "
echo "--- our jobs that are not pending"; echo "$cur" | grep -v ' pending '

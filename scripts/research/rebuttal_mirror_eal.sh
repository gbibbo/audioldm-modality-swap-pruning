#!/usr/bin/env bash
# REBUTTAL-7536: mirror the shards and smoke results that gpuq-eal jobs stored on ealdrive:gpuq/audioldm-7536 into the project
# remote erclm:gpuq-test/audioldm-7536 (Amendment 2: "the EAL remote is mirrored into the project remote by the workstation").
# Remote to remote, nothing kept on this computer. A shard pair (tar + json) is copied only when its json exists on the EAL side
# (json is written after the tar) and the project side has neither file, so the first complete copy wins and a pair is never
# mixed across backends. Smoke results are copied as they are. Idempotent: run it as often as needed.
#   bash scripts/research/rebuttal_mirror_eal.sh [--dry-run]
set -uo pipefail
SRC="ealdrive:gpuq/audioldm-7536"; DST="erclm:gpuq-test/audioldm-7536"; DRY=""; [ "${1:-}" = --dry-run ] && DRY=1
rclone copy "$SRC/smoke" "$DST/smoke_eal" --include "smoke_result_*.json" ${DRY:+--dry-run} 2>/dev/null
n=0
for cell in $(rclone lsf --dirs-only "$SRC/gen" 2>/dev/null | tr -d '/' | grep -v '^_'); do
  have_dst="$(rclone lsf "$DST/gen/$cell" 2>/dev/null)"
  for js in $(rclone lsf --include "shard_*.json" "$SRC/gen/$cell" 2>/dev/null); do
    k="${js%.json}"
    if echo "$have_dst" | grep -qE "^$k\.(json|tar)$"; then continue; fi
    echo "mirror $cell/$k"; n=$((n+1))
    [ -n "$DRY" ] && continue
    rclone copyto "$SRC/gen/$cell/$k.tar" "$DST/gen/$cell/$k.tar" && rclone copyto "$SRC/gen/$cell/$k.json" "$DST/gen/$cell/$k.json" \
      || echo "MIRROR FAIL $cell/$k"
  done
done
echo "mirrored $n shard(s)${DRY:+ (dry run)}"

#!/usr/bin/env bash
# REBUTTAL-7536: queue one stage on Gabriel's personal GPUQ (gbibbo/gpuq-personal), pinned to the pushed HEAD commit.
#   bash scripts/research/rebuttal_gpuq_submit.sh <prep|smoke|e1a|e1b|e2r1|e2r2|e0> [n] [depends-on-job ...]
# Refuses a dirty tree or a commit that is not on origin. Pins --platform kaggle: one platform for every clip (numerics), and
# Colab reclaims VMs that run rclone. CPU stage -> Kaggle CPU (no GPU quota). Prints the job id it queued.
set -euo pipefail
STAGE="$1"; N="${2:-1}"; shift || true; shift || true; DEPS=("$@")
GPUQ_DIR="${GPUQ_DIR:-/c/VS/gpuq-personal}"
REPO="gbibbo/audioldm-modality-swap-pruning"
cd "$(dirname "$0")/../.."
[ -z "$(git status --porcelain)" ] || { echo "REFUSED: working tree is dirty"; exit 1; }
git fetch -q origin
SHA="$(git rev-parse HEAD)"
git branch -r --contains "$SHA" | grep -q "origin/" || { echo "REFUSED: $SHA is not on origin (push first)"; exit 1; }
PY=".venv/bin/python -u"
FETCH="$PY scripts/research/rebuttal_fetch_inputs.py"
case "$STAGE" in
  prep)  GPU=CPU; TMO=4
         CMD="$FETCH --audit && for t in test_rebuttal_gen test_rebuttal_verdict test_random_masks test_scenario_b_seam_transfer test_prunable_layer_set test_conditioning_paths; do $PY tests/research/\$t.py > /tmp/\$t.log 2>&1 && echo \"TEST PASS \$t\" || { echo \"TEST FAIL \$t\"; tail -5 /tmp/\$t.log; }; done" ;;
  smoke) GPU=T4; TMO=2;  CMD="$FETCH && $PY scripts/research/rebuttal_gen.py --stage smoke" ;;
  e1a|e1b) GPU=T4; TMO=4; CMD="$FETCH && $PY scripts/research/rebuttal_gen.py --stage $STAGE" ;;
  e2r1|e2r2) GPU=T4; TMO=6; CMD="$FETCH && $PY scripts/research/rebuttal_gen.py --stage $STAGE" ;;
  e0)    GPU=T4; TMO=8;  CMD="$FETCH && $PY scripts/research/rebuttal_gen.py --stage e0" ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
JOB="aldm7536-$STAGE-$N"
DEPARGS=(); [ ${#DEPS[@]} -gt 0 ] && DEPARGS=(--depends-on "${DEPS[@]}")
( cd "$GPUQ_DIR" && PYTHONPATH=. python -m gpuq add "$JOB" --repo "$REPO" --ref "$SHA" --platform kaggle --gpu "$GPU" \
    --setup "bash scripts/research/rebuttal_setup_env.sh" --cmd "$CMD" --timeout-h "$TMO" --max-failures 1 "${DEPARGS[@]}" )
echo "QUEUED $JOB at $SHA ($GPU, timeout ${TMO} h)"

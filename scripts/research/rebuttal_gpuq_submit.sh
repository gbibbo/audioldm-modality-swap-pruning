#!/usr/bin/env bash
# REBUTTAL-7536: queue one stage on Gabriel's personal GPUQ (gbibbo/gpuq-personal), pinned to the pushed HEAD commit, then
# move this project's pending jobs ahead of other projects' pending jobs (order only: scripts/research/rebuttal_gpuq_order.py).
#   bash scripts/research/rebuttal_gpuq_submit.sh <stage> [n] [depends-on-job ...]
#   stages: prep smoke | e1a e1b e0 e0d e2r1 e2r2 (T4, generation) | score-<e1a|e1b|e0|e0d|e2r1|e2r2|frozen> (Kaggle CPU)
# Refuses a dirty tree or a commit that is not on origin. Pins --platform kaggle: one platform for every clip (numerics), and
# Colab reclaims VMs that run rclone. Generation stages also need SMOKED_SHA=<sha the smoke job passed at> and refuse if the
# generation path differs from it. Scoring stages build the frozen scorer env (rebuttal_setup_metrics_env.sh).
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
SETUP="bash scripts/research/rebuttal_setup_env.sh"
GENPATHS="scripts/research/rebuttal_gen.py scripts/research/rebuttal_smoke.py scripts/research/rebuttal_fetch_inputs.py
  scripts/research/rebuttal_setup_env.sh scripts/research/reversal_xsev_gen.py scripts/research/gate0_generator.py
  scripts/research/install_blas_fix.sh research_pruning audioldm audioldm_train pyproject.toml poetry.lock configs/research/xsev_audiocaps_manifest.json"
case "$STAGE" in e1a|e1b|e0|e0d|e2r1|e2r2)
  [ -n "${SMOKED_SHA:-}" ] || { echo "REFUSED: set SMOKED_SHA to the commit the smoke job passed at"; exit 1; }
  git diff --quiet "$SMOKED_SHA" "$SHA" -- $GENPATHS || { echo "REFUSED: generation path differs from the smoked commit $SMOKED_SHA"; exit 1; } ;;
esac
case "$STAGE" in
  prep)  GPU=CPU; TMO=4
         # the scorer-env check builds .venv-metrics and loads CLAP at the pinned revision (no audio scored); non-blocking
         ENVCHK="{ { bash scripts/research/rebuttal_setup_metrics_env.sh && .venv-metrics/bin/python -c \"import sys; sys.path.insert(0, 'scripts/research'); from gate0_clap_scorer import FusedClapScorer, _prov; s = FusedClapScorer(); print('SCORER ENV OK', s.text_embed(['a dog barks']).shape, _prov())\"; } || echo 'SCORER ENV FAIL'; }"
         CMD="$FETCH --audit && $ENVCHK && for t in test_rebuttal_gen test_rebuttal_verdict test_rebuttal_score_job test_rebuttal_gpuq_order test_random_masks test_scenario_b_seam_transfer test_prunable_layer_set test_conditioning_paths; do $PY tests/research/\$t.py > /tmp/\$t.log 2>&1 && echo \"TEST PASS \$t\" || { echo \"TEST FAIL \$t\"; tail -5 /tmp/\$t.log; }; done" ;;
  smoke) GPU=T4; TMO=2;  CMD="$FETCH && $PY scripts/research/rebuttal_gen.py --stage smoke" ;;
  e1a|e1b) GPU=T4; TMO=4; CMD="$FETCH && $PY scripts/research/rebuttal_gen.py --stage $STAGE" ;;
  e2r1|e2r2) GPU=T4; TMO=6; CMD="$FETCH && $PY scripts/research/rebuttal_gen.py --stage $STAGE" ;;
  e0)    GPU=T4; TMO=5;  CMD="$FETCH && $PY scripts/research/rebuttal_gen.py --stage e0" ;;
  e0d)   GPU=T4; TMO=3;  CMD="$FETCH && $PY scripts/research/rebuttal_gen.py --stage e0d" ;;
  score-e1a|score-e1b|score-e0|score-e0d|score-e2r1|score-e2r2|score-frozen)
         GPU=CPU; TMO=3; SETUP="bash scripts/research/rebuttal_setup_metrics_env.sh"
         CMD=".venv-metrics/bin/python -u scripts/research/rebuttal_score_job.py --stage ${STAGE#score-}" ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
JOB="aldm7536-$STAGE-$N"
DEPARGS=(); [ ${#DEPS[@]} -gt 0 ] && DEPARGS=(--depends-on "${DEPS[@]}")
( cd "$GPUQ_DIR" && PYTHONPATH=. python -m gpuq add "$JOB" --repo "$REPO" --ref "$SHA" --platform kaggle --gpu "$GPU" \
    --setup "$SETUP" --cmd "$CMD" --timeout-h "$TMO" --max-failures 1 "${DEPARGS[@]}" )
echo "QUEUED $JOB at $SHA ($GPU, timeout ${TMO} h)"
python scripts/research/rebuttal_gpuq_order.py

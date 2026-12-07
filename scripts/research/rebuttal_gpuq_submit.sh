#!/usr/bin/env bash
# REBUTTAL-7536: queue one job on Gabriel's personal GPUQ (gbibbo/gpuq-personal), pinned to the pushed HEAD commit, then move
# this project's pending jobs ahead of other projects' pending jobs (order only, gpuq-personal only: rebuttal_gpuq_order.py).
#   [PLATFORM=kaggle|colab] bash scripts/research/rebuttal_gpuq_submit.sh <stage> [n] [depends-on-job ...]
#   stages: prep | smoke | e1a e1b e0 e2r1 e2r2 e0d (T4 generation) | score-interim-e1a score-E1 score-E2 (CPU, frozen scorer)
# Job ids: aldm7536-<stage>-<n> on Kaggle, aldm7536-<stage>-colab-<n> on Colab. Each backend (queue x platform x T4) generates
# only after its own smoke job passed (Amendment 2, rule 1): generation stages need SMOKED_SHA=<sha the smoke passed at> and
# refuse if the generation path differs from it. On Colab a generation stage walks the shards in reverse (two backends, one
# stage, shared remote). REBUTTAL_BACKEND names the backend in every shard manifest.
# gpuq-eal: authorised by Gabriel 2026-12-04 15:1xZ (ledger DECISION-REBUTTAL-7536-EAL-GO). QUEUE=gpuq-eal queues smoke and
# generation stages on the EAL Kaggle lane only (Colab's 12.7 GB VM was killed by signal 9 during the personal Colab smoke), walks
# the shards in reverse (the personal Kaggle lane walks forward), and never reorders (Amendment 2, rule 3). Its shards land on
# ealdrive:gpuq/audioldm-7536 and are mirrored to the project remote by rebuttal_mirror_eal.sh. Scoring stays on gpuq-personal.
set -euo pipefail
STAGE="$1"; N="${2:-1}"; shift || true; shift || true; DEPS=("$@")
PLATFORM="${PLATFORM:-kaggle}"
QUEUE="${QUEUE:-gpuq-personal}"
case "$QUEUE" in
  gpuq-personal) GPUQ_DIR="/c/VS/gpuq-personal" ;;
  gpuq-eal) GPUQ_DIR="/c/VS/gpuq-eal"
            [ "$PLATFORM" = kaggle ] || { echo "REFUSED: gpuq-eal is used on its Kaggle lane only"; exit 1; }
            case "$STAGE" in smoke|e1a|e1b|e0|e0d|e2r1|e2r2) ;; *) echo "REFUSED: gpuq-eal runs smoke and generation only"; exit 1 ;; esac ;;
  *) echo "REFUSED: QUEUE must be gpuq-personal or gpuq-eal"; exit 1 ;;
esac
REPO="gbibbo/audioldm-modality-swap-pruning"
cd "$(dirname "$0")/../.."
case "$PLATFORM" in kaggle|colab) ;; *) echo "REFUSED: PLATFORM must be kaggle or colab"; exit 1 ;; esac
[ -z "$(git status --porcelain)" ] || { echo "REFUSED: working tree is dirty"; exit 1; }
git fetch -q origin
SHA="$(git rev-parse HEAD)"
git branch -r --contains "$SHA" | grep -q "origin/" || { echo "REFUSED: $SHA is not on origin (push first)"; exit 1; }
PY=".venv/bin/python -u"
ENVB="export REBUTTAL_BACKEND=$QUEUE/$PLATFORM &&"
FETCH="$PY scripts/research/rebuttal_fetch_inputs.py"
SETUP="bash scripts/research/rebuttal_setup_env.sh"
REV=""; { [ "$PLATFORM" = colab ] || [ "$QUEUE" = gpuq-eal ]; } && REV=" --reverse"
# WALK=forward|reverse overrides the default shard walk (2026-12-07: EAL joins E2 directly, forward, while Colab walks reverse)
case "${WALK:-}" in forward) REV="" ;; reverse) REV=" --reverse" ;; "") ;; *) echo "REFUSED: WALK must be forward or reverse"; exit 1 ;; esac
GENPATHS="scripts/research/rebuttal_gen.py scripts/research/rebuttal_dummy_check.py scripts/research/rebuttal_smoke.py scripts/research/rebuttal_fetch_inputs.py
  scripts/research/rebuttal_setup_env.sh scripts/research/reversal_xsev_gen.py scripts/research/gate0_generator.py
  scripts/research/install_blas_fix.sh research_pruning audioldm audioldm_train pyproject.toml poetry.lock configs/research/xsev_audiocaps_manifest.json"
case "$STAGE" in e1a|e1b|e0|e0d|e2r1|e2r2)
  [ -n "${SMOKED_SHA:-}" ] || { echo "REFUSED: set SMOKED_SHA to the commit this backend's smoke job passed at"; exit 1; }
  git diff --quiet "$SMOKED_SHA" "$SHA" -- $GENPATHS || { echo "REFUSED: generation path differs from the smoked commit $SMOKED_SHA"; exit 1; } ;;
esac
case "$STAGE" in
  prep)  GPU=CPU; TMO=4
         # the scorer-env check builds .venv-metrics and loads CLAP at the pinned revision (no audio scored); non-blocking
         ENVCHK="{ { bash scripts/research/rebuttal_setup_metrics_env.sh && .venv-metrics/bin/python -c \"import sys; sys.path.insert(0, 'scripts/research'); from gate0_clap_scorer import FusedClapScorer, _prov; s = FusedClapScorer(); print('SCORER ENV OK', s.text_embed(['a dog barks']).shape, _prov())\"; } || echo 'SCORER ENV FAIL'; }"
         CMD="$ENVB $FETCH --audit && $ENVCHK && for t in test_rebuttal_gen test_rebuttal_verdict test_rebuttal_score_job test_rebuttal_gpuq_order test_random_masks test_scenario_b_seam_transfer test_prunable_layer_set test_conditioning_paths; do $PY tests/research/\$t.py > /tmp/\$t.log 2>&1 && echo \"TEST PASS \$t\" || { echo \"TEST FAIL \$t\"; tail -5 /tmp/\$t.log; }; done" ;;
  smoke) GPU=T4; TMO=2;  CMD="$ENVB $FETCH && $PY scripts/research/rebuttal_gen.py --stage smoke" ;;
  e1a)   GPU=T4; TMO=4   # Amendment 3: the dummy-WAV check (smoke gate 2 as amended) runs before the first E1 clip
         CMD="$ENVB $FETCH && $PY scripts/research/rebuttal_dummy_check.py && $PY scripts/research/rebuttal_gen.py --stage e1a$REV" ;;
  e1b)   GPU=T4; TMO=4; CMD="$ENVB $FETCH && $PY scripts/research/rebuttal_gen.py --stage e1b$REV" ;;
  e2r1|e2r2) GPU=T4; TMO=6
         # DUMMY_CHECK=1: Amendment 3 §1.3 dummy-WAV check first, for a backend whose first generation job is not e1a
         DC=""; [ -n "${DUMMY_CHECK:-}" ] && DC="$PY scripts/research/rebuttal_dummy_check.py && "
         CMD="$ENVB $FETCH && $DC$PY scripts/research/rebuttal_gen.py --stage $STAGE$REV" ;;
  e0)    GPU=T4; TMO=5;  CMD="$ENVB $FETCH && $PY scripts/research/rebuttal_gen.py --stage e0$REV" ;;
  probe-det) GPU=T4; TMO=2   # diagnostic only (Gabriel 2026-12-04): run-to-run repeatability, baseline vs deterministic settings
         PR="$PY scripts/research/rebuttal_determinism_probe.py"
         CMD="$ENVB $FETCH && $PR --mode baseline && $PR --mode det && $PR --compare" ;;
  probe-cond) GPU=T4; TMO=2  # diagnostic only: trace the CLAP conditioner's text dropout; baseline vs unconditional_prob = 0
         PR="$PY scripts/research/rebuttal_determinism_probe.py"
         CMD="$ENVB $FETCH && $PR --mode baseline && $PR --mode cond0 && $PR --compare --modes baseline,cond0" ;;
  probe-drop) GPU=T4; TMO=2  # diagnostic only: caption always dropped; which frozen references are caption-less clips
         PR="$PY scripts/research/rebuttal_determinism_probe.py"
         CMD="$ENVB $FETCH && $PR --mode drop1 && $PR --compare --modes drop1" ;;
  e0d)   GPU=T4; TMO=3;  CMD="$ENVB $FETCH && $PY scripts/research/rebuttal_gen.py --stage e0d$REV" ;;
  score-interim-e1a|score-E1|score-E2)
         GPU=CPU; TMO=3; SETUP="bash scripts/research/rebuttal_setup_metrics_env.sh"
         CMD="$ENVB .venv-metrics/bin/python -u scripts/research/rebuttal_score_job.py --set ${STAGE#score-}" ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
JOB="aldm7536-$STAGE-$N"; [ "$PLATFORM" = colab ] && JOB="aldm7536-$STAGE-colab-$N"; [ "$QUEUE" = gpuq-eal ] && JOB="aldm7536-$STAGE-eal-$N"
DEPARGS=(); [ ${#DEPS[@]} -gt 0 ] && DEPARGS=(--depends-on "${DEPS[@]}")
# HIGH_MEM=1: Colab Pro high-RAM shape for a Colab GPU job (Gabriel 2026-12-04: Colab Pro bought for this work; the standard
# 12.7 GB Colab VM killed smoke-colab-1 with signal 9). gpuq-personal >= d9eb474 passes it to `colab new --high-mem`.
HM=(); if [ -n "${HIGH_MEM:-}" ] && [ "$PLATFORM" = colab ] && [ "$GPU" != CPU ]; then HM=(--high-mem); fi
( cd "$GPUQ_DIR" && PYTHONPATH=. python -m gpuq add "$JOB" --repo "$REPO" --ref "$SHA" --platform "$PLATFORM" --gpu "$GPU" \
    --setup "$SETUP" --cmd "$CMD" --timeout-h "$TMO" --max-failures 1 "${DEPARGS[@]}" "${HM[@]}" )
echo "QUEUED $JOB at $SHA ($QUEUE/$PLATFORM, $GPU${HM:+ high-mem}, timeout ${TMO} h)"
[ "$QUEUE" = gpuq-personal ] && python scripts/research/rebuttal_gpuq_order.py   # gpuq-personal only (rule 3)
exit 0

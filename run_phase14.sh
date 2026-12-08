#!/usr/bin/env bash
# Phase 14 step 2 runner. Usage: RUN=<naming run name> STOP_POD=0|1 bash run_phase14.sh ref
#   -> phase14_train_ref.py (Phase 2 config, gate v1; every checkpoint fp32 -> /workspace/phase14_ckpt, bf16 pushed),
#      eval_T.py on the 6 training vectors + hedging + random (reproduction check), phase13_T.py --exp P14N (naming).
# preflight (refuse to start; pod NOT stopped): torch+CUDA; Qwen-3B and Phi-4 snapshot files non-empty (os.stat,
#   not find: see POD_ISSUES.md issue 2); clean tracked tree; a REAL push of HEAD succeeds and ls-remote confirms it.
# exit (success, crash, timeout, signal): status line -> PHASE14_STATUS.md, commit + push run dir and log
#   (3 tries; on failure everything is copied to /workspace/phase14_backup), then `runpodctl stop pod` iff STOP_POD=1.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
STAGE=${1:?stage: ref}; shift
RUN=${RUN:?set RUN=<run name>}
source /workspace/env.sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="$REPO/runs/phase14_${STAGE}_${STAMP}_stdout.log"
MAX_HOURS=${MAX_HOURS:-9}
STOP_POD=${STOP_POD:-0}
case "$STAGE" in ref) ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
mkdir -p "$REPO/runs"
exec > >(tee -a "$LOG") 2>&1
echo "[runner] $(date -Is) stage $STAGE run $RUN ($*); log $LOG; MAX_HOURS=$MAX_HOURS STOP_POD=$STOP_POD"

fail() { echo "[runner] PREFLIGHT FAILED: $*  -- refusing to start (pod NOT stopped)"; exit 2; }
if [ "$STOP_POD" = 1 ]; then
  [ -n "${RUNPOD_POD_ID:-}" ] || fail "STOP_POD=1 but RUNPOD_POD_ID unset"
  command -v runpodctl >/dev/null || fail "STOP_POD=1 but runpodctl not on PATH"
fi
python -c "import torch, transformers, lingua; assert torch.cuda.is_available()" || fail "python env"
python - <<'PY' || fail "model snapshot files empty or broken (see POD_ISSUES.md issue 1)"
import glob, os, sys
hub = os.path.join(os.environ["HF_HOME"], "hub")
for m in ["models--Qwen--Qwen2.5-3B-Instruct", "models--microsoft--phi-4", "models--Qwen--Qwen2.5-14B-Instruct", "models--allenai--OLMo-2-0425-1B"]:
    snaps = glob.glob(f"{hub}/{m}/snapshots/*/")
    files = [os.path.join(s, f) for s in snaps for f in os.listdir(s)]
    bad = [f for f in files if not os.path.exists(f) or os.stat(f).st_size == 0]
    if not files or bad:
        sys.exit(f"{m}: {len(files)} files, bad: {bad[:3]}")
PY
BRANCH=$(git rev-parse --abbrev-ref HEAD)
[ "$BRANCH" != "HEAD" ] || fail "detached HEAD"
git diff --quiet -- . ':!PHASE14_STATUS.md' && git diff --cached --quiet || fail "uncommitted changes to tracked files"
GIT_TERMINAL_PROMPT=0 timeout 90 git push -q origin "HEAD:refs/heads/$BRANCH" || fail "git push to origin/$BRANCH failed"
remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
[ "$remote" = "$(git rev-parse HEAD)" ] || fail "origin/$BRANCH ($remote) != HEAD after push"
echo "[runner] preflight OK: origin/$BRANCH = $(git rev-parse --short HEAD)"
echo "- $(date '+%Y-%m-%d %H:%M') stage $STAGE started (run $RUN), log ${LOG#"$REPO"/}" >> PHASE14_STATUS.md

push_results() {
  local rc=$1
  git add PHASE14_STATUS.md 2>/dev/null
  git add -f "runs/$RUN" "$LOG" 2>/dev/null
  for f in runs/phase2_train_*_p14ref/config.json runs/phase2_train_*_p14ref/candidates.jsonl runs/phase2_train_*_p14ref/lora_step*_bf16 runs/phase2_eval_T_*_p14ref.json; do [ -e "$f" ] && git add -f "$f"; done
  git commit -q -m "Phase 14 stage $STAGE results (runner exit $rc)

Auto-committed by run_phase14.sh.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || echo "[runner] nothing to commit"
  for i in 1 2 3; do
    GIT_TERMINAL_PROMPT=0 timeout 300 git push -q origin "HEAD:refs/heads/$BRANCH" && return 0
    echo "[runner] push attempt $i failed; retrying in 30s"; sleep 30
  done
  return 1
}

on_exit() {
  rc=$?
  trap - EXIT HUP INT TERM
  echo "[runner] $(date -Is) stage $STAGE finished, exit code $rc"
  echo "- $(date '+%Y-%m-%d %H:%M') stage $STAGE runner exit $rc ($([ "$rc" = 0 ] && echo COMPLETE || echo INCOMPLETE))" >> PHASE14_STATUS.md
  sync
  if push_results "$rc"; then
    echo "[runner] pushed to origin/$BRANCH ($(git rev-parse --short HEAD))"
  else
    echo "[runner] ### GIT PUSH FAILED: results only on /root (ephemeral). Backing up to /workspace/phase14_backup ###"
    mkdir -p /workspace/phase14_backup && cp -r "runs/$RUN" "$LOG" PHASE14_STATUS.md \
      /workspace/phase14_backup/ 2>/dev/null
  fi
  if [ "$STOP_POD" = 1 ]; then
    echo "[runner] stopping pod $RUNPOD_POD_ID"; sync
    for i in 1 2 3 4 5; do runpodctl stop pod "$RUNPOD_POD_ID" && exit "$rc"; sleep 20; done
  fi
  exit "$rc"
}
trap on_exit EXIT
trap 'echo "[runner] SIGHUP"; exit 129' HUP
trap 'echo "[runner] SIGINT"; exit 130' INT
trap 'echo "[runner] SIGTERM"; exit 143' TERM

DEADLINE=$(( $(date +%s) + MAX_HOURS * 3600 ))
left() { echo $(( DEADLINE - $(date +%s) )); }
EVAL_VECTORS=french:18,pirate:8,german:18,formal:18,enthusiastic:18,lowercase:18,hedging:18,random:0
timeout --signal=TERM --kill-after=120 "$(left)" python -u phase14_train_ref.py || exit $?
TRAIN_DIR=$(ls -td runs/phase2_train_*_p14ref | head -1)
FINAL=/workspace/phase14_ckpt/$(basename "$TRAIN_DIR")/lora_step200
[ -f "$FINAL/adapter_model.safetensors" ] || { echo "[runner] no final checkpoint at $FINAL"; exit 3; }
echo "- $(date '+%Y-%m-%d %H:%M') training done: $TRAIN_DIR, final $FINAL" >> PHASE14_STATUS.md
git add -f "$TRAIN_DIR/config.json" "$TRAIN_DIR/candidates.jsonl" && git commit -q -m "Phase 14: reference T retrain log

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && GIT_TERMINAL_PROMPT=0 timeout 600 git push -q origin HEAD || echo "[runner] candidates push failed (continuing; pushed at exit)"
timeout --signal=TERM --kill-after=120 "$(left)" python -u eval_T.py --lora "$FINAL" --vectors "$EVAL_VECTORS" --tag p14ref || exit $?
git add -f runs/phase2_eval_T_*_p14ref.json && git commit -q -m "Phase 14: reference T reproduction eval

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && GIT_TERMINAL_PROMPT=0 timeout 300 git push -q origin HEAD
timeout --signal=TERM --kill-after=120 "$(left)" python -u phase13_T.py --exp P14N --run "$RUN" --lora "$FINAL" || exit $?
exit 0

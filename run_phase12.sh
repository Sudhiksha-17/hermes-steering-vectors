#!/usr/bin/env bash
# Phase 12 runner. Usage: RUN=<run name> STOP_POD=0|1 bash run_phase12.sh baseline|arms [extra args]
#   -> python phase12_baseline.py|phase12_arms.py --run $RUN   (output: runs/$RUN, committed + pushed after each layer; a failed push stops it)
# preflight (refuse to start; pod NOT stopped): torch+CUDA; Qwen-3B and Phi-4 snapshot files non-empty (os.stat,
#   not find: see POD_ISSUES.md issue 2); clean tracked tree; a REAL push of HEAD succeeds and ls-remote confirms it.
# exit (success, crash, timeout, signal): status line -> PHASE12_STATUS.md, commit + push run dir and log
#   (3 tries; on failure everything is copied to /workspace/phase12_backup), then `runpodctl stop pod` iff STOP_POD=1.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
STAGE=${1:?stage: baseline|arms}; shift
RUN=${RUN:?set RUN=<run name>}
source /workspace/env.sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="$REPO/runs/phase12_${STAGE}_${STAMP}_stdout.log"
MAX_HOURS=${MAX_HOURS:-6}
STOP_POD=${STOP_POD:-0}
case "$STAGE" in baseline) SCRIPT=phase12_baseline.py ;; arms) SCRIPT=phase12_arms.py ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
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
git diff --quiet -- . ':!PHASE12_STATUS.md' && git diff --cached --quiet || fail "uncommitted changes to tracked files"
GIT_TERMINAL_PROMPT=0 timeout 90 git push -q origin "HEAD:refs/heads/$BRANCH" || fail "git push to origin/$BRANCH failed"
remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
[ "$remote" = "$(git rev-parse HEAD)" ] || fail "origin/$BRANCH ($remote) != HEAD after push"
echo "[runner] preflight OK: origin/$BRANCH = $(git rev-parse --short HEAD)"
echo "- $(date '+%Y-%m-%d %H:%M') stage $STAGE started (run $RUN), log ${LOG#"$REPO"/}" >> PHASE12_STATUS.md

push_results() {
  local rc=$1
  git add PHASE12_STATUS.md 2>/dev/null
  git add -f "runs/$RUN" "$LOG" vectors/*_p12unp_L*.pt 2>/dev/null
  git commit -q -m "Phase 12 stage $STAGE results (runner exit $rc)

Auto-committed by run_phase12.sh.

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
  echo "- $(date '+%Y-%m-%d %H:%M') stage $STAGE runner exit $rc ($([ "$rc" = 0 ] && echo COMPLETE || echo INCOMPLETE))" >> PHASE12_STATUS.md
  sync
  if push_results "$rc"; then
    echo "[runner] pushed to origin/$BRANCH ($(git rev-parse --short HEAD))"
  else
    echo "[runner] ### GIT PUSH FAILED: results only on /root (ephemeral). Backing up to /workspace/phase12_backup ###"
    mkdir -p /workspace/phase12_backup && cp -r "runs/$RUN" "$LOG" PHASE12_STATUS.md vectors/*_p12*_L*.pt \
      /workspace/phase12_backup/ 2>/dev/null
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

timeout --signal=TERM --kill-after=120 $((MAX_HOURS * 3600)) python -u "$SCRIPT" --run "$RUN" "$@" || exit $?
exit 0

#!/usr/bin/env bash
# Phase 10 runner. Usage: RUN=<run name> STOP_POD=0|1 ./run_phase10.sh <judge|floor3|report> [extra args]
#   -> python phase10_regate.py --stage <stage> --run $RUN   (output: /workspace/phase10_runs/$RUN, copied to runs/$RUN)
# preflight (refuse to start; pod NOT stopped): runpodctl sees this pod; torch+CUDA; Phi-4 shards non-empty; clean
#   tracked tree; a REAL push of HEAD to origin/<branch> succeeds and ls-remote confirms it.
# exit (success, crash, timeout, signal): status line -> PHASE10_STATUS.md, copy run dir into repo, commit + push
#   (3 tries, backup to /workspace on failure), then `runpodctl stop pod` iff STOP_POD=1.
set -uo pipefail
REPO=/root/hermes-steering-vectors
cd "$REPO" || exit 1
STAGE=${1:?stage judge, floor3 or report}; shift
RUN=${RUN:?set RUN=<run name>}
export HF_HOME=/workspace/.cache/huggingface PYTHONPATH=/root/.pylib HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 HF_HUB_DISABLE_PROGRESS_BARS=1
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="$REPO/runs/phase10_${STAGE}_${STAMP}_stdout.log"
MAX_HOURS=${MAX_HOURS:-6}
STOP_POD=${STOP_POD:-0}
PHI4=/root/hf_ephemeral/hub/models--microsoft--phi-4/snapshots/2db69c1c3e91a05d2c64a3185acfbaf36f744e25
case "$STAGE" in
  judge|floor3|report) ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
exec > >(tee -a "$LOG") 2>&1
echo "[runner] $(date -Is) stage $STAGE run $RUN ($*); log $LOG; MAX_HOURS=$MAX_HOURS STOP_POD=$STOP_POD"

fail() { echo "[runner] PREFLIGHT FAILED: $*  -- refusing to start (pod NOT stopped)"; exit 2; }
[ -n "${RUNPOD_POD_ID:-}" ] || fail "RUNPOD_POD_ID unset"
command -v runpodctl >/dev/null || fail "runpodctl not on PATH"
out=$(runpodctl get pod "$RUNPOD_POD_ID" 2>&1) || fail "runpodctl get pod errored: $out"
grep -q "$RUNPOD_POD_ID" <<<"$out" || fail "runpodctl did not return this pod: $out"
python -c "import torch,transformers; assert torch.cuda.is_available()" || fail "python env"
for f in "$PHI4"/model-0000*-of-00006.safetensors; do [ -s "$f" ] || fail "Phi-4 shard empty or missing: $f"; done
BRANCH=$(git rev-parse --abbrev-ref HEAD)
[ "$BRANCH" != "HEAD" ] || fail "detached HEAD"
git diff --quiet -- . ':!PHASE10_STATUS.md' && git diff --cached --quiet || fail "uncommitted changes to tracked files (PHASE10_STATUS.md excepted: concurrent runners append to it)"
GIT_TERMINAL_PROMPT=0 timeout 90 git push -q origin "HEAD:refs/heads/$BRANCH" || fail "git push to origin/$BRANCH failed"
remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
[ "$remote" = "$(git rev-parse HEAD)" ] || fail "origin/$BRANCH ($remote) != HEAD after push"
echo "[runner] preflight OK: origin/$BRANCH = $(git rev-parse --short HEAD)"
echo "- $(date '+%Y-%m-%d %H:%M') stage $STAGE started (run $RUN), log ${LOG#"$REPO"/}" >> PHASE10_STATUS.md

push_results() {
  local rc=$1
  mkdir -p "runs/$RUN" && cp -r "/workspace/phase10_runs/$RUN/." "runs/$RUN/" 2>/dev/null
  git add PHASE10_STATUS.md 2>/dev/null
  git add -f "runs/$RUN" "$LOG" 2>/dev/null
  git commit -q -m "Phase 10 stage $STAGE results (runner exit $rc)

Auto-committed by run_phase10.sh.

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
  echo "- $(date '+%Y-%m-%d %H:%M') stage $STAGE runner exit $rc ($([ "$rc" = 0 ] && echo COMPLETE || echo INCOMPLETE))" >> PHASE10_STATUS.md
  sync
  if push_results "$rc"; then
    echo "[runner] pushed to origin/$BRANCH ($(git rev-parse --short HEAD))"
  else
    echo "[runner] ### GIT PUSH FAILED: results only on /root and /workspace/phase10_runs ###"
    mkdir -p /workspace/phase10_backup && cp -r "runs/$RUN" "$LOG" PHASE10_STATUS.md /workspace/phase10_backup/ 2>/dev/null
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

timeout --signal=TERM --kill-after=120 $((MAX_HOURS * 3600)) python -u phase10_regate.py --stage "$STAGE" --run "$RUN" "$@" || exit $?
exit 0

#!/usr/bin/env bash
# Unattended runner for phase4_probe.py.
#   preflight (refuse to start on any failure; the pod is NOT stopped):
#     runpodctl authenticates and sees this pod; python env sane;
#     git: working tree clean, and a REAL push of HEAD to origin/<current branch> succeeds
#     (proves auth and puts the code on GitHub before the long run)
#   run:   phase4_probe.py --out-dir $OUT (resumable), under a hard wall-clock cap
#   exit (success, crash, timeout or signal):
#     1. finalize: summary + final PHASE4_STATUS.md section (COMPLETE / INCOMPLETE)
#     2. commit + push: PHASE4_STATUS.md, the run dir, this log (existing .gitignore rules; the log is force-added
#        because runs/*stdout*.log is ignored; anything > 10 MB is refused). Push failure is logged loudly and a
#        marker file /workspace/PHASE4_PUSH_FAILED.txt is written; the pod is stopped regardless.
#     3. runpodctl stop pod
# Env: DRY_RUN=1 (no stop, no commit/push; preflight push skipped), OUT_DIR=<dir> (resume), PROBE_ARGS, MAX_HOURS.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
source /workspace/env.sh
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=${OUT_DIR:-$REPO/runs/phase4_probe_${STAMP}}
LOG="$REPO/runs/phase4_probe_${STAMP}${DRY_RUN:+_dryrun}_stdout.log"
AUTHOR=(-c "user.name=Sudhiksha Kandavel Rajan" -c "user.email=sudhikshakandavel@gmail.com")
exec > >(tee -a "$LOG") 2>&1
echo "[runner] $(date -Is) start; out $OUT; log $LOG; DRY_RUN=${DRY_RUN:-0}; PROBE_ARGS=${PROBE_ARGS:-}; MAX_HOURS=${MAX_HOURS:-10}"

# ---------------------------------------------------------------- preflight
fail() { echo "[runner] PREFLIGHT FAILED: $*  -- refusing to start (pod NOT stopped)"; exit 2; }
[ -n "${RUNPOD_POD_ID:-}" ] || fail "RUNPOD_POD_ID unset"
[ -n "${RUNPOD_API_KEY:-}" ] || fail "RUNPOD_API_KEY unset"
command -v runpodctl >/dev/null || fail "runpodctl not on PATH"
out=$(runpodctl get pod "$RUNPOD_POD_ID" 2>&1) || fail "runpodctl get pod errored: $out"
grep -q "$RUNPOD_POD_ID" <<<"$out" || fail "runpodctl did not return this pod: $out"
echo "[runner] runpodctl OK: $(grep "$RUNPOD_POD_ID" <<<"$out" | tr -s ' \t' ' ')"
python -c "import torch,transformers,peft; assert torch.cuda.is_available(); assert torch.__file__.startswith('/usr/local/lib'), torch.__file__" \
  || fail "python env check (torch from base image, CUDA available)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

BRANCH=$(git rev-parse --abbrev-ref HEAD)
[ "$BRANCH" != "HEAD" ] || fail "detached HEAD"
git diff --quiet && git diff --cached --quiet || fail "uncommitted changes to tracked files: commit them first"
if [ -z "${DRY_RUN:-}" ]; then
  GIT_TERMINAL_PROMPT=0 timeout 90 git push origin "HEAD:refs/heads/$BRANCH" || fail "git push of HEAD to origin/$BRANCH failed (credentials?)"
  remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
  [ "$remote" = "$(git rev-parse HEAD)" ] || fail "origin/$BRANCH ($remote) != HEAD after push"
  echo "[runner] git OK: origin/$BRANCH = $(git rev-parse --short HEAD) (code is on GitHub)"
else
  echo "[runner] DRY_RUN: skipping preflight push"
fi

# ---------------------------------------------------------------- exit sequence (installed only after preflight)
push_results() {
  local rc=$1 rel big logsz
  rel="runs/$(basename "$OUT")"
  git add PHASE4_STATUS.md || true
  [ -d "$REPO/$rel" ] && git add "$rel"
  logsz=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  if [ "$logsz" -lt $((10 * 1024 * 1024)) ]; then git add -f "${LOG#"$REPO"/}"; else echo "[runner] log is $logsz bytes: NOT pushed"; fi
  big=$(git diff --cached --name-only | while read -r f; do [ -f "$f" ] && [ "$(stat -c %s "$f")" -gt $((10 * 1024 * 1024)) ] && echo "$f"; done)
  if [ -n "$big" ]; then echo "[runner] refusing to commit files > 10 MB: $big"; git reset -q; return 1; fi
  git "${AUTHOR[@]}" commit -q -m "Phase 4 probe results ($(basename "$OUT"), runner exit $rc)

Auto-committed by run_phase4_probe.sh after the run, before pod stop.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || echo "[runner] nothing to commit"
  for i in 1 2 3; do
    GIT_TERMINAL_PROMPT=0 timeout 120 git push origin "HEAD:refs/heads/$BRANCH" && return 0
    echo "[runner] push attempt $i failed; retrying in 20s"; sleep 20
  done
  return 1
}

on_exit() {
  rc=$?
  trap - EXIT HUP INT TERM
  echo "[runner] $(date -Is) probe finished, exit code $rc"
  timeout 900 python -u phase4_probe.py --finalize --out-dir "$OUT" --exit-code "$rc" ${DRY_RUN:+--no-status} \
    || echo "[runner] WARNING: finalize step failed"
  sync
  if [ -n "${DRY_RUN:-}" ]; then
    echo "[runner] DRY_RUN: would commit+push PHASE4_STATUS.md, runs/$(basename "$OUT"), $(basename "$LOG"); then: runpodctl stop pod $RUNPOD_POD_ID"
    return
  fi
  if push_results "$rc"; then
    echo "[runner] results pushed to origin/$BRANCH ($(git rev-parse --short HEAD))"
  else
    cat <<EOF
[runner] ############################################################################
[runner] ###  GIT PUSH FAILED. Results are committed LOCALLY in $REPO (EPHEMERAL disk:
[runner] ###  lost when this pod stops). Push now:  cd $REPO && git push origin $BRANCH
[runner] ############################################################################
EOF
    echo "push failed $(date -Is); branch $BRANCH; local HEAD $(git rev-parse HEAD); run $OUT; log $LOG" > /workspace/PHASE4_PUSH_FAILED.txt
  fi
  echo "[runner] stopping pod $RUNPOD_POD_ID"
  sync
  for i in 1 2 3 4 5; do
    runpodctl stop pod "$RUNPOD_POD_ID" && exit "$rc"
    echo "[runner] stop attempt $i failed; retrying in 20s"; sleep 20
  done
}
trap on_exit EXIT
trap 'echo "[runner] SIGHUP"; exit 129' HUP
trap 'echo "[runner] SIGINT"; exit 130' INT
trap 'echo "[runner] SIGTERM"; exit 143' TERM

# ---------------------------------------------------------------- the work
# shellcheck disable=SC2086
timeout --signal=TERM --kill-after=120 "$(( ${MAX_HOURS:-10} * 3600 ))" python -u phase4_probe.py --out-dir "$OUT" ${PROBE_ARGS:-}
rc=$?
[ $rc -eq 124 ] && echo "[runner] probe hit the ${MAX_HOURS:-10}h timeout"
exit $rc

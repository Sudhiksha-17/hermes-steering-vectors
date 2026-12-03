#!/usr/bin/env bash
# Unattended Phase 5 (scoped) runner: varied-alpha training -> alpha diagnostic -> held-out table.
#   preflight (refuse to start on any failure; pod NOT stopped): runpodctl sees this pod; torch+CUDA;
#     clean tracked tree; a REAL push of HEAD to origin/<branch> succeeds.
#   work: phase5_train.py (windows + 200 steps; pushes after each vector window and each checkpoint),
#     phase5_alpha_diag.py (pushes after each vector), eval_T.py (held-out table, secondary).
#   exit (success, crash, timeout or signal): phase5_report.py -> PHASE5_RESULTS.md, status line, commit + push
#     (3 tries; marker file on failure), then runpodctl stop pod.
set -uo pipefail
REPO=/root/hermes-steering-vectors
cd "$REPO" || exit 1
export HF_HOME=/workspace/.cache/huggingface PYTHONPATH=/root/.pylib
STAMP=$(date +%Y%m%d_%H%M%S)
RUN="$REPO/runs/phase5_train_${STAMP}"
LOG="$REPO/runs/phase5_${STAMP}_stdout.log"
MAX_HOURS=${MAX_HOURS:-16}
EVAL_VECTORS="japanese:18,korean:12,uppercase:18,emoji:12,hedging:18,random:0,french:18,pirate:8,german:18,formal:18,enthusiastic:18,lowercase:18,casual:22,concise:22"
exec > >(tee -a "$LOG") 2>&1
echo "[runner] $(date -Is) start; run $RUN; log $LOG; MAX_HOURS=$MAX_HOURS"

fail() { echo "[runner] PREFLIGHT FAILED: $*  -- refusing to start (pod NOT stopped)"; exit 2; }
[ -n "${RUNPOD_POD_ID:-}" ] || fail "RUNPOD_POD_ID unset"
command -v runpodctl >/dev/null || fail "runpodctl not on PATH"
out=$(runpodctl get pod "$RUNPOD_POD_ID" 2>&1) || fail "runpodctl get pod errored: $out"
grep -q "$RUNPOD_POD_ID" <<<"$out" || fail "runpodctl did not return this pod: $out"
echo "[runner] runpodctl OK"
python -c "import torch,transformers,peft; assert torch.cuda.is_available()" || fail "python env"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
BRANCH=$(git rev-parse --abbrev-ref HEAD)
[ "$BRANCH" != "HEAD" ] || fail "detached HEAD"
git diff --quiet && git diff --cached --quiet || fail "uncommitted changes to tracked files"
GIT_TERMINAL_PROMPT=0 timeout 90 git push -q origin "HEAD:refs/heads/$BRANCH" || fail "git push to origin/$BRANCH failed"
remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
[ "$remote" = "$(git rev-parse HEAD)" ] || fail "origin/$BRANCH ($remote) != HEAD after push"
echo "[runner] git OK: origin/$BRANCH = $(git rev-parse --short HEAD)"

push_results() {
  local rc=$1 logsz
  git add PHASE5_STATUS.md PHASE5_RESULTS.md 2>/dev/null
  [ -d "$RUN" ] && git add -f "$RUN"
  git add -f runs/phase2_eval_T_*_phase5.json runs/phase2_heldout_floors.json 2>/dev/null
  logsz=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  [ "$logsz" -lt $((20 * 1024 * 1024)) ] && git add -f "${LOG#"$REPO"/}"
  git commit -q -m "Phase 5 results ($(basename "$RUN"), runner exit $rc)

Auto-committed by run_phase5.sh before pod stop.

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
  echo "[runner] $(date -Is) work finished, exit code $rc"
  python phase5_report.py "$RUN" "$rc" || echo "[runner] WARNING: report failed"
  echo "- $(date '+%Y-%m-%d %H:%M') runner exit $rc ($([ "$rc" = 0 ] && echo COMPLETE || echo INCOMPLETE)); results in PHASE5_RESULTS.md" >> PHASE5_STATUS.md
  sync
  if push_results "$rc"; then
    echo "[runner] results pushed to origin/$BRANCH ($(git rev-parse --short HEAD))"
  else
    echo "[runner] ### GIT PUSH FAILED: results committed locally on /root (ephemeral!) ###"
    echo "push failed $(date -Is); branch $BRANCH; HEAD $(git rev-parse HEAD); run $RUN" > /workspace/PHASE5_PUSH_FAILED.txt
    cp -r "$RUN" /workspace/phase5_run_backup 2>/dev/null; cp "$LOG" PHASE5_*.md /workspace/phase5_run_backup/ 2>/dev/null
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

DEADLINE=$(( $(date +%s) + MAX_HOURS * 3600 ))
left() { echo $(( DEADLINE - $(date +%s) )); }
timeout --signal=TERM --kill-after=120 "$(left)" python -u phase5_train.py --run-dir "$RUN" || exit $?
FINAL=$(python -c "import json;print(json.load(open('$RUN/final.json'))['final'])") || exit 3
timeout --signal=TERM --kill-after=120 "$(left)" python -u phase5_alpha_diag.py --lora "$FINAL" --run-dir "$RUN" --windows "$RUN/windows.json" || exit $?
timeout --signal=TERM --kill-after=120 "$(left)" python -u eval_T.py --lora "$FINAL" --vectors "$EVAL_VECTORS" --tag phase5 || exit $?
exit 0

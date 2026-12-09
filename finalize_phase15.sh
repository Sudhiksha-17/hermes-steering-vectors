#!/usr/bin/env bash
# Phase 15 close-out (requested 2026-12-09): commit results, push, verify the push with ls-remote, back up to
# /workspace/phase15_backup, stop the pod. If the push cannot be verified: PHASE15_BLOCKED.txt (repo + /workspace),
# backup, and stop the pod anyway. Does not start arm B.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
source /workspace/env.sh
POD=${RUNPOD_POD_ID:?RUNPOD_POD_ID unset}
BRANCH=$(git rev-parse --abbrev-ref HEAD)
say() { echo "[final] $(date -Is) $*"; }
echo "- $(date '+%Y-%m-%d %H:%M') ablation done; close-out: commit, push, backup, stop pod" >> PHASE15_STATUS.md
git add PHASE15_RESULTS.md PHASE15_STATUS.md phase15_report.py phase15_ablation.py finalize_phase15.sh 2>/dev/null
git add -f runs/phase15_ablation.json runs/phase15_ablation_stdout.log 2>/dev/null
git diff --cached --quiet || git commit -q -m "Phase 15: ablation results (disclaimer vs naming vs both, degradation test)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
OK=0
for i in 1 2 3; do
  GIT_TERMINAL_PROMPT=0 timeout 300 git push -q origin "HEAD:refs/heads/$BRANCH" > /tmp/p15push.log 2>&1
  prc=$?
  sed 's/ghp_[A-Za-z0-9]*/REDACTED/g' /tmp/p15push.log
  if [ "$prc" = 0 ]; then
    remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
    [ "$remote" = "$(git rev-parse HEAD)" ] && { OK=1; say "push verified: origin/$BRANCH = $(git rev-parse --short HEAD)"; break; }
  fi
  say "push attempt $i not verified; retrying in 30s"; sleep 30
done
if [ "$OK" != 1 ]; then
  { echo "Phase 15 close-out push FAILED $(date -Is)"; echo "branch $BRANCH, local HEAD $(git rev-parse HEAD)";
    echo "remote: $(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)";
    echo "unpushed results are on /root (ephemeral); copies in /workspace/phase15_backup"; } > PHASE15_BLOCKED.txt
  cp PHASE15_BLOCKED.txt /workspace/PHASE15_BLOCKED.txt
  say "BLOCKED: wrote PHASE15_BLOCKED.txt"
fi
mkdir -p /workspace/phase15_backup
cp -r PHASE15_*.md phase15_*.py run_phase15.sh finalize_phase15.sh runs/phase15_* runs/phase2_train_*_p15A \
  /workspace/phase15_backup/ 2>/dev/null
[ -f PHASE15_BLOCKED.txt ] && cp PHASE15_BLOCKED.txt /workspace/phase15_backup/
git bundle create /workspace/phase15_backup/phase15.bundle "$BRANCH" >/dev/null 2>&1 && say "git bundle written"
sync
say "backup: $(du -sh /workspace/phase15_backup | cut -f1) in /workspace/phase15_backup; stopping pod $POD"
sleep "${STOP_DELAY:-0}"
for i in 1 2 3 4 5; do runpodctl stop pod "$POD" && exit 0; sleep 20; done
say "runpodctl stop failed"; exit 1
# (STOP_DELAY seconds are waited before the stop above, so the session can report the verified push first)

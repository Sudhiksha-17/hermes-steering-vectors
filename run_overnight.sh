#!/bin/bash
# Overnight chain (post-pilot spec, 2026-12-19): the Phase 25a pilot, then Job 1 (phase18-control), then Job 2
# (distill-pilot), then the §4 finish (finish_all.py), which alone may stop the pod.
# Each job runs in its own git worktree (/root/wt/<branch>) once its pre-registration has been pushed, verified and
# smoke-tested (marked by a READY file). Before a job runs, the Phase 25a head is merged into its branch.
export PYTHONPATH=/root/.pylib HF_HOME=/workspace/.cache/huggingface HF_HUB_DISABLE_PROGRESS_BARS=1
unset GIT_CONFIG_GLOBAL
MAIN=/root/hermes-steering-vectors
block() { echo "chain: $1" | tee $MAIN/PHASE25_BLOCKED.txt; cp $MAIN/PHASE25_BLOCKED.txt /workspace/PHASE25_BLOCKED.txt;
          echo "- chain BLOCKED at $(date -u +%FT%T) UTC: $1" >> /workspace/OVERNIGHT_STATUS.md; exit 6; }
cd $MAIN || exit 1
echo "=== chain start $(date -u)"
./run_25a.sh
echo "=== 25a driver exit $? $(date -u)"
for spec in "phase18-control run_18c.sh" "distill-pilot run_distill.sh"; do
  set -- $spec; BR=$1; DRV=$2; WT=/root/wt/$BR
  waited=0
  until [ -f $WT/READY ]; do
    [ $waited -ge 28800 ] && block "$BR was not marked READY within 8 hours"
    sleep 300; waited=$((waited+300))
  done
  cd $WT || block "worktree $WT missing"
  if ! git merge-base --is-ancestor phase25a HEAD; then
    git merge -q --no-edit phase25a -m "Merge the Phase 25a head into $BR (post-pilot spec: branch from the Phase 25a head)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || { git merge --abort; block "merge of phase25a into $BR failed"; }
    GIT_TERMINAL_PROMPT=0 timeout 900 git push -q origin HEAD:refs/heads/$BR
  fi
  echo "- chain: $BR starts at $(date -u +%FT%T) UTC (contains phase25a $(git rev-parse --short phase25a))" >> /workspace/OVERNIGHT_STATUS.md
  ./$DRV
  echo "=== $BR driver exit $? $(date -u)"
  cd $MAIN
done
python finish_all.py
echo "=== chain end $(date -u)"

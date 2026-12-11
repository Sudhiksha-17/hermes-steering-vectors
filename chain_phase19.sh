#!/usr/bin/env bash
# Phase 19 pre-screen, unattended (PHASE19_PRESCREEN_SPEC.md section 7, with the user's amendments of 2026-12-11).
# Runs from the phase19 worktree, AFTER the Phase 18 chain has exited (phase19_launch.sh waits for it; the running
# Phase 18 chain is not edited). Own timeout: 10h from this chain's start (set by the launcher).
#  0. preflight: env; model snapshots (relinked from blobs if zero-byte); clean tree; a REAL push of HEAD confirmed by
#     ls-remote. Failure -> PHASE19_BLOCKED.txt (repo + /workspace), backup, stop the pod.
#  1. S1 (phase19_s1.py): nine W checkpoints, Controls A/B (+C, reported). Commit, push, verify.
#  2. S2 (phase19_s2.py): 392 cells, texts + every raw measure; coherence scored only if the anchor calibration
#     accepted an instrument (it did not: see data/phase19_coh_calib.json), so no cells are selected. Commit, push, verify.
#  3. S3/S4: run only if data/phase19_cells.json exists; it cannot tonight (no instrument), so they are skipped.
#  4. PHASE19_PRESCREEN_RESULTS.md; commit, push, verify.
# A stage that crashes is recorded and the next stage still runs (S1's row never halts the chain; S2 is needed on
# every branch). A push that cannot be verified stops everything: BLOCKED, backup, pod stop.
# EXIT trap (completion, crash, timeout, signal): report, status, commit, push, verify, back up to
# $WS/phase19_backup (+ git bundle), stop the pod with /usr/bin/runpodctl.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # NOT $REPO: /workspace/env.sh exports REPO (main checkout)
source /workspace/env.sh
cd "$HERE" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
POD=${RUNPOD_POD_ID:?RUNPOD_POD_ID unset}
BRANCH=$(git rev-parse --abbrev-ref HEAD)
WS=${PHASE19_WS:-/workspace}           # overridable only for testing the chain
RUNPODCTL=${PHASE19_RUNPODCTL:-/usr/bin/runpodctl}
CHAIN_LOG=$WS/phase19_chain.log
STAGE="preflight"
FAILED=""
say() { echo "[p19] $(date -Is) $*"; }
status() { echo "- $(date '+%Y-%m-%d %H:%M') $*" >> PHASE19_STATUS.md; }

push_verified() {
  for i in 1 2 3; do
    if GIT_TERMINAL_PROMPT=0 timeout 600 git push -q origin "HEAD:refs/heads/$BRANCH" 2>&1 | sed 's/ghp_[A-Za-z0-9]*/REDACTED/g'; then
      remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
      [ "$remote" = "$(git rev-parse HEAD)" ] && { say "push verified: origin/$BRANCH = $(git rev-parse --short HEAD)"; return 0; }
    fi
    say "push attempt $i not verified; retrying in 30s"; sleep 30
  done
  return 1
}

commit_paths() {     # commit_paths "<message>" path...   (missing paths are skipped one by one)
  local msg=$1; shift
  for f in "$@"; do [ -e "$f" ] && git add -f "$f"; done
  git diff --cached --quiet || git commit -q -m "Phase 19 pre-screen: $msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
}

backup() {
  mkdir -p "$WS/phase19_backup"
  cp -r PHASE19_* phase19_*.py chain_phase19.sh phase19_launch.sh data/phase19_* runs/phase19_* "$WS/phase19_backup/" 2>/dev/null
  # incremental: everything on phase19 since it branched from phase18 (that history is on GitHub and in the Phase 18
  # backup bundle); falls back to the full branch if the base cannot be found
  base=$(git merge-base HEAD refs/remotes/origin/phase18 2>/dev/null)
  git bundle create "$WS/phase19_backup/phase19.bundle" ${base:+$base..}"$BRANCH" >/dev/null 2>&1 \
    && say "git bundle written (${base:+since ${base:0:7}}${base:+}$([ -z "$base" ] && echo full))"
  sync
  say "backup: $(du -sh "$WS/phase19_backup" 2>/dev/null | cut -f1) in $WS/phase19_backup"
}

stop_pod() {
  say "stopping pod $POD"
  for i in 1 2 3 4 5; do "$RUNPODCTL" stop pod "$POD" && exit 0; sleep 20; done
  say "runpodctl stop failed"
}

blocked() {
  say "BLOCKED: $1"
  printf 'Phase 19 pre-screen BLOCKED at %s\nstage: %s\nreason: %s\nlocal HEAD: %s\n' "$(date -Is)" "$STAGE" "$1" \
    "$(git rev-parse --short HEAD)" | tee PHASE19_BLOCKED.txt > "$WS/PHASE19_BLOCKED.txt"
  status "BLOCKED at $STAGE: $1"
  commit_paths "BLOCKED ($1)" PHASE19_BLOCKED.txt PHASE19_STATUS.md
  push_verified || say "push of the BLOCKED marker also failed (expected if the remote is the problem)"
  BLOCKED=1
  exit 4
}
BLOCKED=0

finalize() {
  rc=$?
  trap - EXIT
  say "finalizing (exit $rc, stage $STAGE)"
  python -u phase19_report.py || say "report failed"
  status "chain finished: exit $rc, last stage $STAGE${FAILED:+, crashed stages:$FAILED}"
  cp "$CHAIN_LOG" runs/phase19_chain_stdout.log 2>/dev/null
  commit_paths "chain finished (exit $rc)" PHASE19_STATUS.md PHASE19_PRESCREEN_RESULTS.md runs/phase19_chain_stdout.log
  if [ "$BLOCKED" = 0 ] && ! push_verified; then
    say "final push NOT verified"
    printf 'Phase 19 pre-screen: final push not verified at %s (local HEAD %s)\n' "$(date -Is)" \
      "$(git rev-parse --short HEAD)" | tee PHASE19_BLOCKED.txt > "$WS/PHASE19_BLOCKED.txt"
  fi
  backup
  stop_pod
}
trap finalize EXIT
trap 'say SIGHUP; exit 129' HUP
trap 'say SIGINT; exit 130' INT
trap 'say "SIGTERM (timeout or kill)"; exit 143' TERM

stage() {   # stage <name> <command...>: run, record a crash, never halt on a crash
  STAGE=$1; shift
  say "stage $STAGE: $*"
  status "stage $STAGE started"
  "$@"; local rc=$?
  if [ $rc -ne 0 ]; then FAILED="$FAILED $STAGE"; say "stage $STAGE exit $rc (recorded; continuing)"; status "stage $STAGE CRASHED (exit $rc)"
  else say "stage $STAGE exit 0"; status "stage $STAGE done"; fi
  return 0
}

# ---- 0. preflight
say "preflight in $HERE on $BRANCH"
python -c "import torch, transformers, lingua, peft; assert torch.cuda.is_available()" || blocked "python env"
bash "$HERE/phase19_snapshots.sh" || blocked "model snapshots broken after relink"
[ "$BRANCH" = "phase19" ] || blocked "not on branch phase19 ($BRANCH)"
git ls-files --error-unmatch PHASE19_PRESCREEN_SPEC.md PHASE19_PRESCREEN_PREDICTION.md data/phase19_coh_calib.json \
  >/dev/null 2>&1 || blocked "pre-registration not committed"
git diff --quiet -- . ':!PHASE19_STATUS.md' && git diff --cached --quiet || blocked "uncommitted changes to tracked files"
for r in Wjas0 Wjas1 Wjas2 Wits0 Wits1 Wits2 Wess0 Wess1 Wess2; do
  ls -d /workspace/phase18_ckpt/phase2_train_*_p18$r/lora_step200 >/dev/null 2>&1 || say "WARNING: no step-200 checkpoint for $r (S1 will crash and be recorded)"
done
status "chain started (preflight)"
commit_paths "chain started" PHASE19_STATUS.md
push_verified || blocked "preflight push not verified"

# ---- 1. S1
stage S1 python -u phase19_s1.py
commit_paths "S1 (mapping or drag)" runs/phase19_s1.json runs/phase19_s1_W*.json PHASE19_STATUS.md
push_verified || blocked "push after S1 not verified"

# ---- 2. S2
stage S2 python -u phase19_s2.py
commit_paths "S2 (purity grid, all raw measures)" runs/phase19_s2_grid.json runs/phase19_s2 data/phase19_cells.json PHASE19_STATUS.md
push_verified || blocked "push after S2 not verified"

# ---- 3. S3/S4
if [ -e data/phase19_cells.json ]; then
  STAGE="S3/S4"; FAILED="$FAILED S3S4-not-implemented"
  say "cells exist but S3/S4 are not implemented in this chain (no instrument was expected); recorded"
else
  say "S3/S4 skipped: no frozen cell table (no coherence instrument separated the anchors)"
  status "S3/S4 skipped (no cells)"
fi

# ---- 4. report
STAGE="report"
python -u phase19_report.py || FAILED="$FAILED report"
commit_paths "results" PHASE19_PRESCREEN_RESULTS.md PHASE19_STATUS.md
push_verified || blocked "push of results not verified"
STAGE="complete"
say "COMPLETE"

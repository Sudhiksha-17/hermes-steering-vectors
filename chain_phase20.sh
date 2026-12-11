#!/usr/bin/env bash
# Phase 20, unattended (PHASE20_SPEC.md section 6; PHASE20_AMENDMENTS.md). Launch:
#   setsid timeout --signal=TERM --kill-after=600 8h bash chain_phase20.sh >> /workspace/phase20_chain.log 2>&1 < /dev/null &
#  0. preflight: env; model snapshots (relinked if zero-byte); on phase20; pre-registration committed; clean tree;
#     git push --dry-run succeeds on phase18 and phase19; a REAL push of phase20 confirmed by ls-remote.
#     Failure -> PHASE20_BLOCKED.txt (repo + /workspace), backup, stop the pod.
#  1. E1 (phase20_e1.py)  2. E2 (phase20_e2.py)  3. E3 (phase20_e3.py)  4. PHASE20_RESULTS.md
# A crashed stage is recorded and the chain continues. A push that cannot be verified stops everything: BLOCKED,
# backup, pod stop. EXIT trap: report, status, commit, push, verify, backup (+ incremental git bundle), stop the pod.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /workspace/env.sh
cd "$HERE" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
POD=${RUNPOD_POD_ID:?RUNPOD_POD_ID unset}
BRANCH=$(git rev-parse --abbrev-ref HEAD)
WS=${PHASE20_WS:-/workspace}           # overridable only for testing the chain
RUNPODCTL=${PHASE20_RUNPODCTL:-/usr/bin/runpodctl}
CHAIN_LOG=$WS/phase20_chain.log
STAGE="preflight"
FAILED=""
BLOCKED=0
say() { echo "[p20] $(date -Is) $*"; }
status() { echo "- $(date '+%Y-%m-%d %H:%M') $*" >> PHASE20_STATUS.md; }
redact() { sed 's/ghp_[A-Za-z0-9]*/REDACTED/g; s/github_pat_[A-Za-z0-9_]*/REDACTED/g'; }

push_verified() {
  for i in 1 2 3; do
    if GIT_TERMINAL_PROMPT=0 timeout 600 git push -q origin "HEAD:refs/heads/$BRANCH" 2>&1 | redact; then
      remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
      [ "$remote" = "$(git rev-parse HEAD)" ] && { say "push verified: origin/$BRANCH = $(git rev-parse --short HEAD)"; return 0; }
    fi
    say "push attempt $i not verified; retrying in 30s"; sleep 30
  done
  return 1
}

commit_paths() {     # commit_paths "<message>" path...   (missing paths skipped)
  local msg=$1; shift
  for f in "$@"; do [ -e "$f" ] && git add -f "$f"; done
  git diff --cached --quiet || git commit -q -m "Phase 20: $msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
}

backup() {
  mkdir -p "$WS/phase20_backup"
  cp -r PHASE20_* phase20_*.py chain_phase20.sh runs/phase20_* "$WS/phase20_backup/" 2>/dev/null
  base=$(git merge-base HEAD refs/remotes/origin/phase19 2>/dev/null)     # incremental since phase19
  git bundle create "$WS/phase20_backup/phase20.bundle" ${base:+$base..}"$BRANCH" >/dev/null 2>&1 \
    && say "git bundle written (${base:+since ${base:0:7}})"
  sync
  say "backup: $(du -sh "$WS/phase20_backup" 2>/dev/null | cut -f1) in $WS/phase20_backup"
}

stop_pod() {
  say "stopping pod $POD"
  for i in 1 2 3 4 5; do "$RUNPODCTL" stop pod "$POD" && exit 0; sleep 20; done
  say "runpodctl stop failed"
}

blocked() {
  say "BLOCKED: $1"
  printf 'Phase 20 BLOCKED at %s\nstage: %s\nreason: %s\nlocal HEAD: %s\n' "$(date -Is)" "$STAGE" "$1" \
    "$(git rev-parse --short HEAD)" | tee PHASE20_BLOCKED.txt > "$WS/PHASE20_BLOCKED.txt"
  status "BLOCKED at $STAGE: $1"
  commit_paths "BLOCKED ($1)" PHASE20_BLOCKED.txt PHASE20_STATUS.md
  push_verified || say "push of the BLOCKED marker also failed (expected if the remote is the problem)"
  BLOCKED=1
  exit 4
}

finalize() {
  rc=$?
  trap - EXIT
  say "finalizing (exit $rc, stage $STAGE)"
  python -u phase20_report.py || say "report failed"
  status "chain finished: exit $rc, last stage $STAGE${FAILED:+, crashed stages:$FAILED}"
  cp "$CHAIN_LOG" runs/phase20_chain_stdout.log 2>/dev/null
  redact < runs/phase20_chain_stdout.log > runs/phase20_chain_stdout.log.r 2>/dev/null && mv runs/phase20_chain_stdout.log.r runs/phase20_chain_stdout.log
  commit_paths "chain finished (exit $rc)" PHASE20_STATUS.md PHASE20_RESULTS.md runs/phase20_chain_stdout.log
  if [ "$BLOCKED" = 0 ] && ! push_verified; then
    say "final push NOT verified"
    printf 'Phase 20: final push not verified at %s (local HEAD %s)\n' "$(date -Is)" \
      "$(git rev-parse --short HEAD)" | tee PHASE20_BLOCKED.txt > "$WS/PHASE20_BLOCKED.txt"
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
[ "$BRANCH" = "phase20" ] || blocked "not on branch phase20 ($BRANCH)"
git ls-files --error-unmatch PHASE20_SPEC.md PHASE20_PREDICTION.md PHASE20_AMENDMENTS.md phase20_e1.py phase20_e2.py \
  phase20_e3.py >/dev/null 2>&1 || blocked "pre-registration or code not committed"
git diff --quiet -- . ':!PHASE20_STATUS.md' && git diff --cached --quiet || blocked "uncommitted changes to tracked files"
GIT_TERMINAL_PROMPT=0 git fetch -q origin phase18 phase19 2>&1 | redact
for b in phase18 phase19; do
  GIT_TERMINAL_PROMPT=0 timeout 120 git push --dry-run -q origin "refs/remotes/origin/$b:refs/heads/$b" 2>&1 | redact
  [ "${PIPESTATUS[0]}" = 0 ] || blocked "git push --dry-run failed on $b"
  say "push --dry-run OK on $b"
done
for r in Wjas0 Wjas1 Wjas2 Wits0 Wits1 Wits2 Wess0 Wess1 Wess2; do
  ls -d /workspace/phase18_ckpt/phase2_train_*_p18$r/lora_step200 >/dev/null 2>&1 || say "WARNING: no step-200 checkpoint for $r (E1 will crash and be recorded)"
done
status "chain started (preflight)"
commit_paths "chain started" PHASE20_STATUS.md
push_verified || blocked "preflight push not verified"

# ---- 1. E1
stage E1 python -u phase20_e1.py
commit_paths "E1 (cross-vector transfer)" runs/phase20_e1.json runs/phase20_e1_*.json PHASE20_STATUS.md
push_verified || blocked "push after E1 not verified"

# ---- 2. E2
stage E2 python -u phase20_e2.py
commit_paths "E2 (base control)" runs/phase20_e2.json PHASE20_STATUS.md
push_verified || blocked "push after E2 not verified"

# ---- 3. E3
stage E3 python -u phase20_e3.py
commit_paths "E3 (anchor rebuild, KL-matched tiers)" runs/phase20_e3_calib.json runs/phase20_e3_anchors PHASE20_STATUS.md
push_verified || blocked "push after E3 not verified"

# ---- 4. report
STAGE="report"
python -u phase20_report.py || FAILED="$FAILED report"
commit_paths "results" PHASE20_RESULTS.md PHASE20_STATUS.md
push_verified || blocked "push of results not verified"
STAGE="complete"
say "COMPLETE"

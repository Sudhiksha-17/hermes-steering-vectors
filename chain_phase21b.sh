#!/usr/bin/env bash
# Phase 21b POST-HOC DIAGNOSTIC, unattended. Rules: PHASE21B_PREDICTION.md. Launch:
#   setsid timeout --signal=TERM --kill-after=600 6h bash chain_phase21b.sh >> /workspace/phase21b_chain.log 2>&1 < /dev/null &
#  0. preflight: env; snapshots; on phase21b; predictions + code committed AND on the remote; clean tree.
#  1. cell check (Italian/Spanish vs Phase 13)   2. fresh searches, one stage and one verified push per language
#  3. closure (all 8 cells)   4. flag check: if the encoder beats the search by >= 2 paired SE (any language or pooled),
#     STOP before the write-up (user's instruction)   5. report (PHASE21B_DIAGNOSTIC.md)
# A push that does not verify: PHASE21B_BLOCKED.txt (repo and /workspace), and stop. The pod is NEVER stopped.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /workspace/env.sh
cd "$HERE" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
BRANCH=$(git rev-parse --abbrev-ref HEAD)
WS=/workspace
CHAIN_LOG=$WS/phase21b_chain.log
FRESH="japanese spanish french russian portuguese"
STAGE="preflight"
FAILED=""
BLOCKED=0
say() { echo "[p21b] $(date -Is) $*"; }
status() { echo "- $(date '+%Y-%m-%d %H:%M') $*" >> PHASE21B_STATUS.md; }
redact() { sed 's/ghp_[A-Za-z0-9]*/REDACTED/g; s/github_pat_[A-Za-z0-9_]*/REDACTED/g'; }

push_verified() {
  for i in 1 2 3; do
    if GIT_TERMINAL_PROMPT=0 timeout 900 git push -q origin "HEAD:refs/heads/$BRANCH" 2>&1 | redact; then
      remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
      [ "$remote" = "$(git rev-parse HEAD)" ] && { say "push verified: origin/$BRANCH = $(git rev-parse --short HEAD)"; return 0; }
    fi
    say "push attempt $i not verified; retrying in 30s"; sleep 30
  done
  return 1
}

commit_paths() {
  local msg=$1; shift
  for f in "$@"; do [ -e "$f" ] && git add -f "$f"; done
  git diff --cached --quiet || git commit -q -m "Phase 21b (post-hoc diagnostic): $msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
}

blocked() {
  say "BLOCKED: $1"
  printf 'Phase 21b BLOCKED at %s\nstage: %s\nreason: %s\nlocal HEAD: %s\n' "$(date -Is)" "$STAGE" "$1" \
    "$(git rev-parse --short HEAD)" | tee PHASE21B_BLOCKED.txt > "$WS/PHASE21B_BLOCKED.txt"
  status "BLOCKED at $STAGE: $1"
  commit_paths "BLOCKED ($1)" PHASE21B_BLOCKED.txt PHASE21B_STATUS.md
  push_verified || say "push of the BLOCKED marker also failed"
  BLOCKED=1
  exit 4
}

finalize() {
  rc=$?
  trap - EXIT
  say "finalizing (exit $rc, stage $STAGE); pod left running"
  status "chain finished: exit $rc, last stage $STAGE${FAILED:+, crashed stages:$FAILED}"
  redact < "$CHAIN_LOG" > runs/phase21b_chain_stdout.log 2>/dev/null
  if [ "$BLOCKED" = 0 ]; then
    commit_paths "chain finished (exit $rc)" PHASE21B_STATUS.md runs/phase21b_chain_stdout.log
    push_verified || { STAGE="final push"; blocked "final push not verified"; }
  fi
}
trap finalize EXIT
trap 'say SIGHUP; exit 129' HUP
trap 'say SIGINT; exit 130' INT
trap 'say "SIGTERM (timeout or kill)"; exit 143' TERM

stage() {
  STAGE=$1; shift
  say "stage $STAGE: $*"
  status "stage $STAGE started"
  "$@"; local rc=$?
  if [ $rc -ne 0 ]; then FAILED="$FAILED $STAGE"; say "stage $STAGE exit $rc"; status "stage $STAGE CRASHED (exit $rc)"
  else say "stage $STAGE exit 0"; status "stage $STAGE done"; fi
  return $rc
}

# ---- 0. preflight
say "preflight in $HERE on $BRANCH"
python -c "import torch, transformers, lingua; assert torch.cuda.is_available()" || blocked "python env"
bash "$HERE/phase19_snapshots.sh" || blocked "model snapshots broken"
[ "$BRANCH" = "phase21b" ] || blocked "not on branch phase21b ($BRANCH)"
git ls-files --error-unmatch PHASE21B_PREDICTION.md phase21b.py phase21b_report.py chain_phase21b.sh >/dev/null 2>&1 \
  || blocked "predictions or code not committed"
git diff --quiet -- . ':!PHASE21B_STATUS.md' && git diff --cached --quiet || blocked "uncommitted changes to tracked files"
GIT_TERMINAL_PROMPT=0 git fetch -q origin 2>&1 | redact
git merge-base --is-ancestor "$(git log -1 --format=%H -- PHASE21B_PREDICTION.md)" "refs/remotes/origin/$BRANCH" \
  || blocked "PHASE21B_PREDICTION.md is not on the remote"
status "chain started (preflight)"
commit_paths "chain started" PHASE21B_STATUS.md
push_verified || blocked "preflight push not verified"

# ---- 1. cell check
stage check python -u phase21b.py check || blocked "cell check crashed"
commit_paths "cell check (Italian/Spanish vs Phase 13)" runs/phase21b_cellcheck.json PHASE21B_STATUS.md
push_verified || blocked "push after cell check not verified"

# ---- 2. fresh searches: each pushed before any closure is computed against it
for L in $FRESH; do
  stage "search_$L" python -u phase21b.py search "$L" || blocked "search $L crashed"
  [ -s "runs/phase21b_search_$L.json" ] || blocked "search $L wrote no record"
  commit_paths "search $L (L12 a0.3)" "runs/phase21b_search_$L.json" "runs/phase21b_rung4_$L.json" \
    "vectors/${L}_p21_L12.pt" runs/phase2_heldout_floors.json PHASE21B_STATUS.md
  push_verified || blocked "push after search $L not verified"
done

# ---- 3. closure
stage closure python -u phase21b.py closure || blocked "closure crashed"
commit_paths "closure (8 cells)" runs/phase21b_closure_*.json runs/phase21b.json vectors/italian_p21_L12.pt \
  runs/phase2_heldout_floors.json PHASE21B_STATUS.md
push_verified || blocked "push after closure not verified"

# ---- 4. flag: the encoder beating the search goes to the user before any write-up
STAGE="flag"
if ! python -u phase21b.py flag; then
  say "FLAG: the encoder beats the search by >= 2 paired SE; stopping before the write-up (user's instruction)"
  status "FLAG: encoder beats the search; write-up withheld pending the user"
  STAGE="flagged"
  exit 0
fi

# ---- 5. report
STAGE="report"
python -u phase21b_report.py || { FAILED="$FAILED report"; blocked "report crashed"; }
commit_paths "diagnostic results" PHASE21B_DIAGNOSTIC.md PHASE21B_STATUS.md
push_verified || blocked "push of results not verified"
STAGE="complete"
say "COMPLETE"

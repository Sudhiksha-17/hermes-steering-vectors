#!/usr/bin/env bash
# Phase 22, one segment unattended (PHASE22_SPEC.md §13; PHASE22_AMENDMENTS.md §14). Launch:
#   setsid timeout --signal=TERM --kill-after=600 6h bash chain_phase22.sh segment1 >> /workspace/phase22_chain.log 2>&1 < /dev/null &
# Preflight: env; snapshots (relinked if zero-byte); on phase22; spec/amendments/predictions/code committed AND on the
# remote; leftover phase22 outputs committed and pushed (so a restart resumes from the remote state).
# phase22.py pushes and verifies every record itself; a push that does not verify -> PHASE22_BLOCKED.txt, exit 4.
# Every segment ends with an incremental bundle to /workspace/phase22_backup + git bundle verify. Pod never stopped.
set -uo pipefail
SEG=${1:?usage: chain_phase22.sh segment1|segment2|segment3}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /workspace/env.sh
cd "$HERE" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
BRANCH=$(git rev-parse --abbrev-ref HEAD)
WS=/workspace
say() { echo "[p22 $SEG] $(date -Is) $*"; }
status() { echo "- $(date '+%Y-%m-%d %H:%M') $SEG: $*" >> PHASE22_STATUS.md; }
redact() { sed 's/ghp_[A-Za-z0-9]*/REDACTED/g; s/github_pat_[A-Za-z0-9_]*/REDACTED/g'; }

push_verified() {
  for i in 1 2 3; do
    GIT_TERMINAL_PROMPT=0 timeout 900 git push -q origin "HEAD:refs/heads/$BRANCH" 2>&1 | redact
    remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
    [ "$remote" = "$(git rev-parse HEAD)" ] && { say "push verified: $(git rev-parse --short HEAD)"; return 0; }
    say "push attempt $i not verified"; sleep 30
  done
  return 1
}
commit() { git add -f "$@" 2>/dev/null; git diff --cached --quiet || git commit -q -m "Phase 22: $SEG $(date +%H:%M) status

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; }
blocked() {
  say "BLOCKED: $1"
  printf 'Phase 22 BLOCKED at %s\nsegment: %s\nreason: %s\nlocal HEAD: %s\n' "$(date -Is)" "$SEG" "$1" \
    "$(git rev-parse --short HEAD)" | tee PHASE22_BLOCKED.txt > "$WS/PHASE22_BLOCKED.txt"
  commit PHASE22_BLOCKED.txt PHASE22_STATUS.md; push_verified || true
  exit 4
}
bundle() {
  mkdir -p "$WS/phase22_backup"
  git bundle create "$WS/phase22_backup/phase22_$SEG.bundle" "refs/remotes/origin/phase21b..$BRANCH" >/dev/null 2>&1
  if git bundle verify "$WS/phase22_backup/phase22_$SEG.bundle" >/dev/null 2>&1; then say "bundle verified ($SEG)"
  else say "BUNDLE VERIFY FAILED ($SEG)"; status "bundle verify FAILED"; fi
}
finalize() {
  rc=$?; trap - EXIT
  say "finalizing (exit $rc); pod left running"
  status "finished: exit $rc"
  redact < "$WS/phase22_chain.log" > runs/phase22_chain_stdout.log 2>/dev/null
  commit PHASE22_STATUS.md runs/phase22_chain_stdout.log
  [ -e PHASE22_BLOCKED.txt ] || push_verified || blocked "final push not verified"
  bundle
}
trap finalize EXIT
trap 'say "SIGTERM (timeout or kill)"; exit 143' TERM

say "preflight on $BRANCH"
python -c "import torch, transformers, lingua; assert torch.cuda.is_available()" || blocked "python env"
bash "$HERE/phase19_snapshots.sh" || blocked "model snapshots broken"
[ "$BRANCH" = "phase22" ] || blocked "not on phase22 ($BRANCH)"
git ls-files --error-unmatch PHASE22_SPEC.md PHASE22_AMENDMENTS.md PHASE22_PREDICTION.md phase22.py \
  phase22_behaviors.py chain_phase22.sh >/dev/null 2>&1 || blocked "pre-registration or code not committed"
GIT_TERMINAL_PROMPT=0 git fetch -q origin 2>&1 | redact
git merge-base --is-ancestor "$(git log -1 --format=%H -- PHASE22_PREDICTION.md)" "refs/remotes/origin/$BRANCH" \
  || blocked "PHASE22_PREDICTION.md not on the remote"
git diff --quiet -- . ':!PHASE22_STATUS.md' || blocked "uncommitted changes to tracked files"
# leftovers from an interrupted segment: commit and push before resuming
for p in runs/phase22_* vectors/p22_*_L12.pt PHASE22_PILOT.md; do [ -e "$p" ] && git add -f "$p"; done
status "started"
commit PHASE22_STATUS.md
push_verified || blocked "preflight push not verified"

say "running phase22.py $SEG"
python -u phase22.py "$SEG"; rc=$?
say "phase22.py $SEG exit $rc"
[ $rc -eq 4 ] && exit 4
status "phase22.py exit $rc"
exit $rc

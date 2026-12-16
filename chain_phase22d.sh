#!/usr/bin/env bash
# Phase 22d diagnostic, unattended. Launch:
#   setsid timeout --signal=TERM --kill-after=600 6h bash chain_phase22d.sh >> /workspace/phase22d_chain.log 2>&1 < /dev/null &
# Preflight: env; snapshot relink for every hub model (incl. 32B, bge); on phase22d; predictions + code on the remote.
# phase22d.py pushes and verifies after every arm (PHASE22D_BLOCKED.txt on failure). End: report, bundle, verify.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /workspace/env.sh
cd "$HERE" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
WS=/workspace
say() { echo "[p22d] $(date -Is) $*"; }
blocked() {
  say "BLOCKED: $1"
  printf 'Phase 22d BLOCKED at %s\nreason: %s\nlocal HEAD: %s\n' "$(date -Is)" "$1" "$(git rev-parse --short HEAD)" \
    | tee PHASE22D_BLOCKED.txt > "$WS/PHASE22D_BLOCKED.txt"
  git add -f PHASE22D_BLOCKED.txt && git commit -qm "Phase 22d: BLOCKED ($1)" && \
    GIT_TERMINAL_PROMPT=0 git push -q origin HEAD:refs/heads/phase22d 2>/dev/null
  exit 4
}
finalize() {
  rc=$?; trap - EXIT
  sed 's/ghp_[A-Za-z0-9]*/REDACTED/g' "$WS/phase22d_chain.log" > runs/phase22d_chain_stdout.log 2>/dev/null
  git add -f runs/phase22d_chain_stdout.log; git diff --cached --quiet || git commit -qm "Phase 22d (diagnostic): chain log (exit $rc)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  if [ ! -e PHASE22D_BLOCKED.txt ]; then
    GIT_TERMINAL_PROMPT=0 timeout 900 git push -q origin HEAD:refs/heads/phase22d 2>/dev/null
    [ "$(GIT_TERMINAL_PROMPT=0 git ls-remote origin refs/heads/phase22d | cut -f1)" = "$(git rev-parse HEAD)" ] \
      || blocked "final push not verified"
  fi
  mkdir -p "$WS/phase22d_backup"
  git bundle create "$WS/phase22d_backup/phase22d.bundle" refs/remotes/origin/phase22..phase22d >/dev/null 2>&1
  git bundle verify "$WS/phase22d_backup/phase22d.bundle" >/dev/null 2>&1 && say "bundle verified" || say "BUNDLE VERIFY FAILED"
  say "finalizing (exit $rc); pod left running"
}
trap finalize EXIT
trap 'say "SIGTERM (timeout or kill)"; exit 143' TERM

say "preflight"
python -c "import torch, transformers, lingua; assert torch.cuda.is_available()" || blocked "python env"
bash "$HERE/phase19_snapshots.sh" || blocked "model snapshots broken"
[ "$(git rev-parse --abbrev-ref HEAD)" = "phase22d" ] || blocked "not on phase22d"
GIT_TERMINAL_PROMPT=0 git fetch -q origin 2>/dev/null
git merge-base --is-ancestor "$(git log -1 --format=%H -- PHASE22D_PREDICTION.md)" refs/remotes/origin/phase22d \
  || blocked "PHASE22D_PREDICTION.md not on the remote"
git diff --quiet || blocked "uncommitted changes to tracked files"
say "running phase22d.py"
python -u phase22d.py all || exit $?
say "report"
python -u phase22d_report.py || exit 6
git add -f PHASE22D_DIAGNOSTIC.md && git commit -qm "Phase 22d (diagnostic): PHASE22D_DIAGNOSTIC.md

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
say "COMPLETE"

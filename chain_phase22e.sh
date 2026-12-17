#!/usr/bin/env bash
# Phase 22e diagnostic, unattended, one stage per segment. Launch:
#   setsid timeout --signal=TERM --kill-after=600 6h bash chain_phase22e.sh stage1 >> /workspace/phase22e_chain.log 2>&1 < /dev/null &
# Preflight: env; (stage2: download Qwen2.5-7B-Instruct, record revision and size); snapshot relink over every hub
# model; on phase22e; predictions on the remote. phase22e.py pushes and verifies after each step (BLOCKED on failure).
# End: redacted log, push, incremental bundle, verify. The pod is left running.
set -uo pipefail
SEG="${1:?stage1|stage2}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /workspace/env.sh
cd "$HERE" || exit 1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
WS=/workspace
say() { echo "[p22e $SEG] $(date -Is) $*"; }
blocked() {
  say "BLOCKED: $1"
  printf 'Phase 22e BLOCKED at %s\nreason: %s\nlocal HEAD: %s\n' "$(date -Is)" "$1" "$(git rev-parse --short HEAD)" \
    | tee PHASE22E_BLOCKED.txt > "$WS/PHASE22E_BLOCKED.txt"
  git add -f PHASE22E_BLOCKED.txt && git commit -qm "Phase 22e: BLOCKED ($1)" && \
    GIT_TERMINAL_PROMPT=0 git push -q origin HEAD:refs/heads/phase22e 2>/dev/null
  exit 4
}
finalize() {
  rc=$?; trap - EXIT
  sed 's/ghp_[A-Za-z0-9]*/REDACTED/g' "$WS/phase22e_chain.log" > "runs/phase22e_chain_${SEG}.log" 2>/dev/null
  git add -f "runs/phase22e_chain_${SEG}.log"; git diff --cached --quiet || git commit -qm "Phase 22e (diagnostic): chain log $SEG (exit $rc)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  if [ ! -e PHASE22E_BLOCKED.txt ]; then
    GIT_TERMINAL_PROMPT=0 timeout 900 git push -q origin HEAD:refs/heads/phase22e 2>/dev/null
    [ "$(GIT_TERMINAL_PROMPT=0 git ls-remote origin refs/heads/phase22e | cut -f1)" = "$(git rev-parse HEAD)" ] \
      || blocked "final push not verified"
  fi
  mkdir -p "$WS/phase22e_backup"
  git bundle create "$WS/phase22e_backup/phase22e_${SEG}.bundle" refs/remotes/origin/phase22d..phase22e >/dev/null 2>&1
  git bundle verify "$WS/phase22e_backup/phase22e_${SEG}.bundle" >/dev/null 2>&1 && say "bundle verified" || say "BUNDLE VERIFY FAILED"
  say "finalizing (exit $rc); pod left running"
}
trap finalize EXIT
trap 'say "SIGTERM (timeout or kill)"; exit 143' TERM

say "preflight"
python -c "import torch, transformers, lingua; assert torch.cuda.is_available()" || blocked "python env"
if [ "$SEG" = stage2 ]; then
  say "downloading Qwen/Qwen2.5-7B-Instruct"
  timeout 3600 hf download Qwen/Qwen2.5-7B-Instruct >/dev/null 2>&1 || blocked "7B download failed"
  M="$HF_HOME/hub/models--Qwen--Qwen2.5-7B-Instruct"
  printf '{"model": "Qwen/Qwen2.5-7B-Instruct", "revision": "%s", "size": "%s"}\n' "$(ls "$M/snapshots" | head -1)" \
    "$(du -shL "$M/snapshots" | cut -f1)" > runs/phase22e_7b_model.json
  cat runs/phase22e_7b_model.json
fi
bash "$HERE/phase19_snapshots.sh" || blocked "model snapshots broken"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
[ "$(git rev-parse --abbrev-ref HEAD)" = "phase22e" ] || blocked "not on phase22e"
GIT_TERMINAL_PROMPT=0 git fetch -q origin 2>/dev/null
git merge-base --is-ancestor "$(git log -1 --format=%H -- PHASE22E_PREDICTION.md)" refs/remotes/origin/phase22e \
  || blocked "PHASE22E_PREDICTION.md not on the remote"
git diff --quiet || blocked "uncommitted changes to tracked files"
[ -e runs/phase22e_7b_model.json ] && git add -f runs/phase22e_7b_model.json && git commit -qm "Phase 22e: 7B model record

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" 2>/dev/null
say "running phase22e.py $SEG"
python -u phase22e.py "$SEG" || exit $?
say "COMPLETE"

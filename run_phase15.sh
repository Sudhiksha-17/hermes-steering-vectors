#!/usr/bin/env bash
# Phase 15 arm runner. Usage: bash run_phase15.sh A
#   1. preflight (refuse to start): torch+CUDA; Qwen-3B and Phi-4 snapshot files non-empty; PHASE15_PREDICTION.md
#      tracked; clean tracked tree; a REAL push of HEAD succeeds and ls-remote confirms it.
#   2. phase15_train.py --arm A (each checkpoint fp32 -> /workspace/phase15_ckpt, bf16 committed + pushed as written;
#      a failed push stops training)
#   3. per checkpoint 50/100/150/200: phase13_T.py --exp P15ck (alpha 0.2 and 0.3), phase15_report.py, commit, push,
#      verify. A failed push stops the chain (results backed up to /workspace/phase15_backup).
# Stops after the arm. Does not stop the pod.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
ARM=${1:?arm: A}
case "$ARM" in A) ;; *) echo "unknown arm $ARM"; exit 2 ;; esac
source /workspace/env.sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="$REPO/runs/phase15_${ARM}_${STAMP}_stdout.log"
mkdir -p "$REPO/runs"
exec > >(tee -a "$LOG") 2>&1
say() { echo "[p15] $(date -Is) $*"; }
status() { echo "- $(date '+%Y-%m-%d %H:%M') arm $ARM: $*" >> PHASE15_STATUS.md; }
BRANCH=$(git rev-parse --abbrev-ref HEAD)

fail() { say "PREFLIGHT FAILED: $*  -- refusing to start"; exit 2; }
python -c "import torch, transformers, lingua; assert torch.cuda.is_available()" || fail "python env"
python - <<'PY' || fail "model snapshot files empty or broken (rm -rf snapshots && hf download)"
import glob, os, sys
hub = os.path.join(os.environ["HF_HOME"], "hub")
models = sorted(os.path.basename(d) for d in glob.glob(f"{hub}/models--*"))   # every cached model: the gate also
for m in set(models) | {"models--Qwen--Qwen2.5-3B-Instruct", "models--microsoft--phi-4",  # loads OLMo-2 (smoke
                        "models--allenai--OLMo-2-0425-1B"}:                           # run failure, 2026-12-09)
    files = [os.path.join(s, f) for s in glob.glob(f"{hub}/{m}/snapshots/*/") for f in os.listdir(s)]
    bad = [f for f in files if not os.path.exists(f) or os.stat(f).st_size == 0]
    if not files or bad:
        sys.exit(f"{m}: {len(files)} files, bad: {bad[:3]}")
PY
[ "$BRANCH" != "HEAD" ] || fail "detached HEAD"
git ls-files --error-unmatch PHASE15_PREDICTION.md >/dev/null 2>&1 || fail "PHASE15_PREDICTION.md not committed"
git diff --quiet -- . ':!PHASE15_STATUS.md' && git diff --cached --quiet || fail "uncommitted changes to tracked files"

push_verified() {
  for i in 1 2 3; do
    if GIT_TERMINAL_PROMPT=0 timeout 600 git push -q origin "HEAD:refs/heads/$BRANCH"; then
      remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
      [ "$remote" = "$(git rev-parse HEAD)" ] && { say "push verified: origin/$BRANCH = $(git rev-parse --short HEAD)"; return 0; }
    fi
    say "push attempt $i failed; retrying in 30s"; sleep 30
  done
  return 1
}
push_verified || fail "git push to origin/$BRANCH failed or not confirmed by ls-remote"
say "preflight OK; arm $ARM; log $LOG"

commit_all() {
  git add PHASE15_STATUS.md PHASE15_RESULTS.md 2>/dev/null
  for f in "$LOG" runs/phase2_train_*_p15"$ARM"/config.json runs/phase2_train_*_p15"$ARM"/candidates.jsonl \
           runs/phase2_train_*_p15"$ARM"/lora_step*_bf16 runs/phase15_"$ARM"_ck* runs/phase15_reading.json; do
    [ -e "$f" ] && git add -f "$f"
  done
  git diff --cached --quiet || git commit -q -m "Phase 15: arm $ARM $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
}
backup() { mkdir -p /workspace/phase15_backup; cp -r runs/phase2_train_*_p15"$ARM" runs/phase15_"$ARM"_ck* \
  PHASE15_STATUS.md PHASE15_RESULTS.md "$LOG" /workspace/phase15_backup/ 2>/dev/null; }
checkpoint_push() {
  commit_all "$1"
  push_verified || { say "BLOCKED: push failed after $1"; status "BLOCKED: push failed after $1"; backup; exit 4; }
}
on_exit() {
  rc=$?; trap - EXIT HUP INT TERM
  say "finished, exit $rc"; status "runner exit $rc ($([ "$rc" = 0 ] && echo COMPLETE || echo INCOMPLETE))"
  python -u phase15_report.py > /dev/null 2>&1
  commit_all "runner exit $rc"; push_verified || say "final push FAILED"; backup
  exit "$rc"
}
trap on_exit EXIT
trap 'say SIGHUP; exit 129' HUP
trap 'say SIGINT; exit 130' INT
trap 'say SIGTERM; exit 143' TERM

run() { local h=$1; shift; say "run: $*"; timeout --signal=TERM --kill-after=120 $((h * 3600)) "$@"
  local rc=$?; [ $rc = 0 ] || { say "failed (exit $rc): $*"; status "failed (exit $rc): $*"; exit $rc; }; }

status "started (training)"
run 3 python -u phase15_train.py --arm "$ARM"
TR=$(ls -td runs/phase2_train_*_p15"$ARM" | head -1)
CK=/workspace/phase15_ckpt/$(basename "$TR")
status "training done: $TR"
python -u phase15_report.py > /dev/null
checkpoint_push "training done"
for c in 50 100 150 200; do
  [ -f "$CK/lora_step$c/adapter_model.safetensors" ] || { say "missing checkpoint $c"; exit 6; }
  run 2 python -u phase13_T.py --exp P15ck --run "phase15_${ARM}_ck$c" --lora "$CK/lora_step$c"
  python -u phase15_report.py > /dev/null
  status "checkpoint $c evaluated"
  checkpoint_push "checkpoint $c eval"
done
exit 0

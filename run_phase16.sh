#!/usr/bin/env bash
# Phase 16 arm runner. Usage: bash run_phase16.sh C3|base [runs/phase2_train_<stamp>_p16<arm>  (resume: evals only)]
#   1. preflight (refuse to start): torch+CUDA; every cached model snapshot non-empty; PHASE16_PREDICTION.md tracked;
#      clean tracked tree; a REAL push of HEAD succeeds and ls-remote confirms it.
#   2. phase16_train.py --arm <arm> (each checkpoint fp32 -> /workspace/phase16_ckpt, bf16 + logs committed + pushed
#      as written; a failed push stops training)
#   3. drift check (phase16_drift.py): prep constants equal Phase 14 step 3's; for base, every candidate and reward too.
#      A failure stops the arm before any eval.
#   4. per checkpoint 50/100/150/200: phase13_T.py --exp P16ck (alpha 0.2 and 0.3), commit, push, verify.
#   5. phase16_collapse.py (entropy probe on every run's checkpoints), phase16_report.py, commit, push.
# Stops after the arm. Does not stop the pod.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
ARM=${1:?arm: C3|base, optionally with a seed suffix: C3s1, bases2}
[[ "$ARM" =~ ^(C3|base|C2)(s[0-9]+)?$ ]] || { echo "unknown arm $ARM"; exit 2; }
CKPTS=${CKPTS:-"50 100 150 200"}      # seed replications: CKPTS=200 (PHASE16_SEEDS_PREDICTION.md)
SKIP_PROBE=${SKIP_PROBE:-0}
source /workspace/env.sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # snapshots are local; an open hub connection hung the probe (2026-12-09)
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="$REPO/runs/phase16_${ARM}_${STAMP}_stdout.log"
mkdir -p "$REPO/runs"
exec > >(tee -a "$LOG") 2>&1
say() { echo "[p16] $(date -Is) $*"; }
status() { echo "- $(date '+%Y-%m-%d %H:%M') arm $ARM: $*" >> PHASE16_STATUS.md; }
BRANCH=$(git rev-parse --abbrev-ref HEAD)

fail() { say "PREFLIGHT FAILED: $*  -- refusing to start"; exit 2; }
python -c "import torch, transformers, lingua; assert torch.cuda.is_available()" || fail "python env"
python - <<'PY' || fail "model snapshot files empty or broken (rm -rf snapshots && hf download)"
import glob, os, sys
hub = os.path.join(os.environ["HF_HOME"], "hub")
for m in sorted(os.path.basename(d) for d in glob.glob(f"{hub}/models--*")):
    files = [os.path.join(s, f) for s in glob.glob(f"{hub}/{m}/snapshots/*/") for f in os.listdir(s)]
    bad = [f for f in files if not os.path.exists(f) or os.stat(f).st_size == 0]
    if not files or bad:
        sys.exit(f"{m}: {len(files)} files, bad: {bad[:3]}")
PY
[ "$BRANCH" != "HEAD" ] || fail "detached HEAD"
git ls-files --error-unmatch PHASE16_PREDICTION.md >/dev/null 2>&1 || fail "PHASE16_PREDICTION.md not committed"
git diff --quiet -- . ':!PHASE16_STATUS.md' ':!runs/phase16_*_stdout.log' && git diff --cached --quiet || fail "uncommitted changes to tracked files"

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
  git add PHASE16_STATUS.md PHASE16_RESULTS.md PHASE16_COLLAPSE.md runs/phase16_collapse.json \
          runs/phase16_drift_*.json 2>/dev/null
  for f in "$LOG" runs/phase2_train_*_p16"$ARM"/config.json runs/phase2_train_*_p16"$ARM"/candidates.jsonl \
           runs/phase2_train_*_p16"$ARM"/collapse.jsonl runs/phase2_train_*_p16"$ARM"/lora_step*_bf16 \
           runs/phase16_"$ARM"_ck* runs/phase16_reading.json; do
    [ -e "$f" ] && git add -f "$f"
  done
  git diff --cached --quiet || git commit -q -m "Phase 16: arm $ARM $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
}
backup() { mkdir -p /workspace/phase16_backup; cp -r runs/phase2_train_*_p16"$ARM" runs/phase16_"$ARM"_ck* \
  PHASE16_STATUS.md PHASE16_RESULTS.md PHASE16_COLLAPSE.md runs/phase16_collapse.json "$LOG" \
  /workspace/phase16_backup/ 2>/dev/null; }
checkpoint_push() {
  commit_all "$1"
  push_verified || { say "BLOCKED: push failed after $1"; status "BLOCKED: push failed after $1"; backup; exit 4; }
}
on_exit() {
  rc=$?; trap - EXIT HUP INT TERM
  say "finished, exit $rc"; status "runner exit $rc ($([ "$rc" = 0 ] && echo COMPLETE || echo INCOMPLETE))"
  python -u phase16_report.py > /dev/null 2>&1
  commit_all "runner exit $rc"; push_verified || say "final push FAILED"; backup
  exit "$rc"
}
trap on_exit EXIT
trap 'say SIGHUP; exit 129' HUP
trap 'say SIGINT; exit 130' INT
trap 'say SIGTERM; exit 143' TERM

run() { local h=$1; shift; say "run: $*"; timeout --signal=TERM --kill-after=120 $((h * 3600)) "$@"
  local rc=$?; [ $rc = 0 ] || { say "failed (exit $rc): $*"; status "failed (exit $rc): $*"; exit $rc; }; }

RESUME=${2:-}                     # optional: an existing complete training run dir -> skip training (evals only)
if [ -n "$RESUME" ]; then
  [ -f "$RESUME/lora_step200_bf16/adapter_model.safetensors" ] || fail "resume: $RESUME has no step-200 checkpoint"
  TR=${RESUME%/}; status "resumed after training: $TR (evals only)"
else
  status "started (training)"
  run 4 python -u phase16_train.py --arm "$ARM"
  TR=$(ls -td runs/phase2_train_*_p16"$ARM" | head -1)
fi
CK=/workspace/phase16_ckpt/$(basename "$TR")
status "training done: $TR"
run 1 python -u phase16_drift.py "$TR"
status "drift check passed"
python -u phase16_report.py > /dev/null
checkpoint_push "training done, drift check passed"
for c in $CKPTS; do
  [ -f "$CK/lora_step$c/adapter_model.safetensors" ] || { say "missing checkpoint $c"; exit 6; }
  [ -f "runs/phase16_${ARM}_ck$c/japanese_L18_a0.3.json" ] && { say "checkpoint $c already evaluated"; continue; }
  run 2 python -u phase13_T.py --exp P16ck --run "phase16_${ARM}_ck$c" --lora "$CK/lora_step$c"
  python -u phase16_report.py > /dev/null
  status "checkpoint $c evaluated"
  checkpoint_push "checkpoint $c eval"
done
if [ "$SKIP_PROBE" = 0 ]; then
  run 1 python -u phase16_collapse.py
  status "collapse probe done"
  checkpoint_push "collapse probe"
fi
exit 0

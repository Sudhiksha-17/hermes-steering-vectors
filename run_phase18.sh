#!/usr/bin/env bash
# Phase 18 run. Usage: bash run_phase18.sh <arm><lang>s<seed>     e.g. Wjas0, C3its1, Wess2   (PHASE18_PREDICTION.md)
#   1. preflight (refuse to start): torch+CUDA; model snapshots non-empty (relinked from blobs/ if zero-byte, then
#      rechecked); clean tracked tree; a REAL push of HEAD succeeds and ls-remote confirms it.
#   2. arm W: warm-start SFT (phase18_sft.py). Exit 5 from it = row 4 for this seed: GRPO is skipped, runner exits 5.
#   3. phase18_train.py (each checkpoint fp32 -> /workspace/phase18_ckpt, bf16 + logs committed + pushed as written).
#   4. drift check (phase18_drift.py); a failure stops the run before any eval.
#   5. step-200 eval: phase13_T.py --exp P18<lang> (Japanese: both alpha, = P16ck; Italian / Spanish: L12 alpha 0.3
#      with a fresh rung-4 search). Commit, push, verify.
# Resumable: a finished SFT, training run or eval is detected and skipped. Does not stop the pod.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
RUN=${1:?run: <W|C3><ja|it|es>s<seed>}
[[ "$RUN" =~ ^(W|C3)(ja|it|es)s([0-9]+)$ ]] || { echo "unknown run $RUN"; exit 2; }
ARM=${BASH_REMATCH[1]}; LG=${BASH_REMATCH[2]}; SEED=${BASH_REMATCH[3]}
case $LG in ja) LANG_=japanese; CELLS="japanese_L18_a0.3";; it) LANG_=italian; CELLS="italian_L12_a0.3";;
            es) LANG_=spanish; CELLS="spanish_L12_a0.3";; esac
source /workspace/env.sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="$REPO/runs/phase18_${RUN}_${STAMP}_stdout.log"
mkdir -p "$REPO/runs"
exec > >(tee -a "$LOG") 2>&1
say() { echo "[p18] $(date -Is) $*"; }
status() { echo "- $(date '+%Y-%m-%d %H:%M') run $RUN: $*" >> PHASE18_STATUS.md; }
BRANCH=$(git rev-parse --abbrev-ref HEAD)
fail() { say "PREFLIGHT FAILED: $*  -- refusing to start"; exit 2; }

snapshot_report() {
python3 -I - "$HF_HOME/hub" <<'PY'
import glob, os, sys
for mdir in sorted(glob.glob(os.path.join(sys.argv[1], "models--*"))):
    files = [os.path.join(r, f) for s in glob.glob(os.path.join(mdir, "snapshots", "*")) for r, _, fs in os.walk(s) for f in fs]
    bad = 0
    for p in files:
        try:
            bad += os.stat(p).st_size == 0
        except OSError:
            bad += 1
    if bad or not files:
        print(os.path.basename(mdir)[len("models--"):].replace("--", "/", 1) + "\t" + mdir)
PY
}
python -c "import torch, transformers, lingua; assert torch.cuda.is_available()" || fail "python env"
bad="$(snapshot_report)"
if [ -n "$bad" ]; then                       # zero-byte snapshots (4 occurrences so far): rebuild snapshots/ from blobs/
  while IFS=$'\t' read -r repo mdir; do
    say "relinking $repo (zero-byte or broken snapshot files; blobs intact)"
    rm -rf "$mdir/snapshots" && HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 timeout 1800 hf download "$repo" >/dev/null 2>&1
  done <<<"$bad"
  bad="$(snapshot_report)"
  [ -z "$bad" ] || fail "model snapshots still broken after relink: $bad"
  say "snapshots relinked and verified"
fi
[ "$BRANCH" != "HEAD" ] || fail "detached HEAD"
git ls-files --error-unmatch PHASE18_PREDICTION.md data/phase18_sft_japanese.json >/dev/null 2>&1 || fail "pre-registration not committed"
git diff --quiet -- . ':!PHASE18_STATUS.md' ':!runs/phase18_*_stdout.log' && git diff --cached --quiet || fail "uncommitted changes to tracked files"

push_verified() {
  for i in 1 2 3; do
    if GIT_TERMINAL_PROMPT=0 timeout 600 git push -q origin "HEAD:refs/heads/$BRANCH" 2>&1 | sed 's/ghp_[A-Za-z0-9]*/REDACTED/g'; then
      remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
      [ "$remote" = "$(git rev-parse HEAD)" ] && { say "push verified: origin/$BRANCH = $(git rev-parse --short HEAD)"; return 0; }
    fi
    say "push attempt $i failed; retrying in 30s"; sleep 30
  done
  return 1
}
push_verified || fail "git push to origin/$BRANCH failed or not confirmed by ls-remote"
say "preflight OK; run $RUN (arm $ARM, $LANG_, seed $SEED); log $LOG"

SFT_RUN=phase18_sft_$RUN
commit_all() {
  for f in PHASE18_STATUS.md PHASE18_RESULTS.md; do [ -e "$f" ] && git add "$f"; done
  for f in "$LOG" runs/"$SFT_RUN"/sft.json runs/"$SFT_RUN"/sft_bf16 runs/phase2_train_*_p18"$RUN"/config.json \
           runs/phase2_train_*_p18"$RUN"/candidates.jsonl runs/phase2_train_*_p18"$RUN"/collapse.jsonl \
           runs/phase2_train_*_p18"$RUN"/lora_step*_bf16 runs/phase18_"$RUN"_ck* runs/phase18_drift_"$RUN".json; do
    [ -e "$f" ] && git add -f "$f"
  done
  git diff --cached --quiet || git commit -q -m "Phase 18: run $RUN $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
}
backup() { mkdir -p /workspace/phase18_backup; cp -r runs/"$SFT_RUN" runs/phase18_"$RUN"_ck* PHASE18_STATUS.md "$LOG" \
  /workspace/phase18_backup/ 2>/dev/null
  for d in runs/phase2_train_*_p18"$RUN"; do [ -d "$d" ] && mkdir -p "/workspace/phase18_backup/$(basename "$d")" && \
    cp -r "$d"/config.json "$d"/candidates.jsonl "$d"/collapse.jsonl "$d"/lora_step*_bf16 "/workspace/phase18_backup/$(basename "$d")/" 2>/dev/null; done; }
checkpoint_push() {
  commit_all "$1"
  push_verified || { say "BLOCKED: push failed after $1"; status "BLOCKED: push failed after $1"; backup; exit 4; }
}
on_exit() {
  rc=$?; trap - EXIT HUP INT TERM
  case $rc in 0) what=COMPLETE;; 5) what="SFT ROW 4, GRPO skipped";; *) what=INCOMPLETE;; esac
  say "finished, exit $rc"; status "runner exit $rc ($what)"
  python -u phase18_report.py > /dev/null 2>&1
  commit_all "runner exit $rc"; push_verified || say "final push FAILED"; backup
  exit "$rc"
}
trap on_exit EXIT
trap 'say SIGHUP; exit 129' HUP
trap 'say SIGINT; exit 130' INT
trap 'say SIGTERM; exit 143' TERM

run() { local h=$1; shift; say "run: $*"; timeout --signal=TERM --kill-after=120 $((h * 3600)) "$@"
  local rc=$?; [ $rc = 0 ] || { say "failed (exit $rc): $*"; status "failed (exit $rc): $*"; exit $rc; }; }

INIT=()
if [ "$ARM" = W ]; then
  SJ=runs/$SFT_RUN/sft.json
  if [ -f "$SJ" ] && [ -f "/workspace/phase18_ckpt/$SFT_RUN/sft/adapter_model.safetensors" ]; then
    say "SFT already done: $SJ"
  else
    status "started (SFT)"
    say "run: python -u phase18_sft.py --run $SFT_RUN --lang $LANG_ --seed $SEED"
    timeout --signal=TERM --kill-after=120 3600 python -u phase18_sft.py --run "$SFT_RUN" --lang "$LANG_" --seed "$SEED"
    rc=$?
    [ $rc = 5 ] && { status "SFT did not reach N0_MIN: row 4 for this seed, GRPO skipped"; exit 5; }
    [ $rc = 0 ] || { say "SFT failed (exit $rc)"; status "SFT failed (exit $rc)"; exit $rc; }
  fi
  python -c "import json,sys; sys.exit(0 if json.load(open('$SJ'))['sft_worked'] else 5)" || \
    { status "SFT recorded as not worked: row 4, GRPO skipped"; exit 5; }
  status "SFT done: $(python -c "import json; d=json.load(open('$SJ')); print(f\"{d['sft_steps']} steps, naming {d['naming_before']:.2f} -> {d['naming_step0']:.2f}\")")"
  checkpoint_push "SFT done"
  INIT=(--init "/workspace/phase18_ckpt/$SFT_RUN/sft")
fi

TR=$(ls -td runs/phase2_train_*_p18"$RUN" 2>/dev/null | head -1)
if [ -n "$TR" ] && [ -f "/workspace/phase18_ckpt/$(basename "$TR")/lora_step200/adapter_model.safetensors" ]; then
  say "training already complete: $TR"
else
  status "started (training)"
  run 4 python -u phase18_train.py --run "$RUN" "${INIT[@]}"
  TR=$(ls -td runs/phase2_train_*_p18"$RUN" | head -1)
fi
CK=/workspace/phase18_ckpt/$(basename "$TR")
status "training done: $TR"
run 1 python -u phase18_drift.py "$TR"
status "drift check passed"
checkpoint_push "training done, drift check passed"
[ -f "$CK/lora_step200/adapter_model.safetensors" ] || { say "missing checkpoint 200"; exit 6; }
if [ -f "runs/phase18_${RUN}_ck200/${CELLS}.json" ]; then
  say "checkpoint 200 already evaluated"
else
  run 2 python -u phase13_T.py --exp "P18$LG" --run "phase18_${RUN}_ck200" --lora "$CK/lora_step200"
  status "checkpoint 200 evaluated"
fi
python -u phase18_report.py > /dev/null 2>&1
checkpoint_push "checkpoint 200 eval"
exit 0

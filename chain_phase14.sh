#!/usr/bin/env bash
# Phase 14 unattended chain (requested 2026-12-08). Usage: RUNNER_PID=<pid of 'bash run_phase14.sh ref'> bash chain_phase14.sh
#  1. wait for the step 2 runner (training -> reproduction eval -> naming on French/German) to exit
#  2. phase14_report.py -> PHASE14_RESULTS.md; commit; push; verify with ls-remote
#  3. only if step 2's runner exited 0 AND that push verified: step 3, the Japanese-only T (L18 alpha 0.2 fixed, gate v1,
#     reference configuration; every checkpoint fp32 -> /workspace/phase14_ckpt, bf16 committed + pushed as written,
#     a failed push stops training), then per-checkpoint naming at alpha 0.2 and 0.3 (50/100/150: ladder + saved
#     records; 200: fresh rung-4 search); report, commit, push, verify
#  4. on completion, crash, timeout or signal: finalize PHASE14_STATUS.md, push everything, stop the pod.
# Any failed push: no further step; PHASE14_BLOCKED.txt (repo + /workspace), backup to /workspace/phase14_backup, stop pod.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
source /workspace/env.sh
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
POD=${RUNPOD_POD_ID:-oqvgfe5auvnwqq}
BRANCH=$(git rev-parse --abbrev-ref HEAD)
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="$REPO/runs/phase14_chain_${STAMP}_stdout.log"
exec > >(tee -a "$LOG") 2>&1
say() { echo "[chain] $(date -Is) $*"; }
status() { echo "- $(date '+%Y-%m-%d %H:%M') chain: $*" >> PHASE14_STATUS.md; }
BLOCKED=0
STOPPED=0

backup() {
  mkdir -p /workspace/phase14_backup
  cp -r runs/phase2_train_*_p14ref runs/phase2_train_*_p14jap runs/phase2_eval_T_*_p14ref.json runs/phase14_* \
    PHASE14_RESULTS.md PHASE14_STATUS.md PHASE14_BLOCKED.txt "$LOG" /workspace/phase14_backup/ 2>/dev/null
}

stop_pod() {
  [ "$STOPPED" = 1 ] && return
  STOPPED=1
  say "stopping pod $POD"; sync
  for i in 1 2 3 4 5; do runpodctl stop pod "$POD" && return; sleep 20; done
}

commit_all() {   # $1 message
  git add PHASE14_STATUS.md PHASE14_RESULTS.md runs/phase2_heldout_floors.json 2>/dev/null
  for f in "$LOG" runs/phase2_train_*_p14ref/config.json runs/phase2_train_*_p14ref/candidates.jsonl \
           runs/phase2_train_*_p14ref/lora_step*_bf16 runs/phase2_eval_T_*_p14ref.json runs/phase14_s2_naming_* \
           runs/phase2_train_*_p14jap/config.json runs/phase2_train_*_p14jap/candidates.jsonl \
           runs/phase2_train_*_p14jap/lora_step*_bf16 runs/phase14_s3_* runs/phase14_*_stdout.log; do
    [ -e "$f" ] && git add -f "$f"
  done
  git diff --cached --quiet || git commit -q -m "Phase 14: $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
}

push_verified() {  # push HEAD and confirm the remote has it
  for i in 1 2 3; do
    if GIT_TERMINAL_PROMPT=0 timeout 600 git push -q origin "HEAD:refs/heads/$BRANCH"; then
      remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
      [ "$remote" = "$(git rev-parse HEAD)" ] && { say "push verified: origin/$BRANCH = $(git rev-parse --short HEAD)"; return 0; }
    fi
    say "push attempt $i failed; retrying in 30s"; sleep 30
  done
  return 1
}

blocked() {  # $1 reason
  BLOCKED=1
  say "BLOCKED: $1"
  { echo "Phase 14 chain BLOCKED $(date -Is)"; echo "reason: $1"; echo "branch $BRANCH, local HEAD $(git rev-parse HEAD)";
    echo "unpushed results are on /root (ephemeral); copies in /workspace/phase14_backup"; } > PHASE14_BLOCKED.txt
  cp PHASE14_BLOCKED.txt /workspace/PHASE14_BLOCKED.txt
  status "BLOCKED: $1"
  backup
  stop_pod
  exit 4
}

on_exit() {
  rc=$?
  trap - EXIT HUP INT TERM
  if [ "$BLOCKED" = 0 ]; then
    say "finishing (exit $rc)"
    status "finished, exit $rc ($([ "$rc" = 0 ] && echo COMPLETE || echo INCOMPLETE))"
    python -u phase14_report.py > /dev/null 2>&1 || say "report failed"
    commit_all "chain finished (exit $rc)"
    if ! push_verified; then
      { echo "Phase 14 chain final push FAILED $(date -Is) (exit $rc)"; echo "local HEAD $(git rev-parse HEAD)"; } > PHASE14_BLOCKED.txt
      cp PHASE14_BLOCKED.txt /workspace/PHASE14_BLOCKED.txt
    fi
    backup
  fi
  stop_pod
  exit "$rc"
}
trap on_exit EXIT
trap 'say SIGHUP; exit 129' HUP
trap 'say SIGINT; exit 130' INT
trap 'say SIGTERM; exit 143' TERM

run() {  # $1 hours, rest: command. Nonzero exit ends the chain (on_exit pushes and stops the pod).
  local h=$1; shift
  say "run: $*"
  timeout --signal=TERM --kill-after=120 $((h * 3600)) "$@"
  local rc=$?
  [ $rc = 0 ] || { say "command failed (exit $rc): $*"; status "command failed (exit $rc): $*"; exit $rc; }
}

checkpoint_push() {  # $1 message: commit, push, verify; a failure blocks the chain
  commit_all "$1"
  push_verified || blocked "push failed after: $1"
}

# ---------------------------------------------------------------- 1. wait for step 2
RUNNER_PID=${RUNNER_PID:?set RUNNER_PID}
say "chain started; waiting for step 2 runner pid $RUNNER_PID; pod $POD"
status "started (waiting for step 2 runner pid $RUNNER_PID)"
while kill -0 "$RUNNER_PID" 2>/dev/null; do sleep 60; done
S2=$(grep -E "stage ref runner exit" PHASE14_STATUS.md | tail -1)
say "step 2 runner done: ${S2:-no status line}"

# ---------------------------------------------------------------- 2. step 2 report
python -u phase14_report.py > /dev/null || say "report generation failed"
checkpoint_push "step 2 results (reproduction check, naming on French/German)"
echo "$S2" | grep -q "runner exit 0" || { say "step 2 did not complete (status: ${S2:-none}); not starting step 3"; exit 5; }

# ---------------------------------------------------------------- 3. step 3
status "step 3 started (Japanese-only T, L18 alpha 0.2 fixed, gate v1)"
run 5 python -u phase14_train_ref.py --tag p14jap --alpha japanese=0.2 --vectors japanese:18
TR3=$(ls -td runs/phase2_train_*_p14jap | head -1)
CK=/workspace/phase14_ckpt/$(basename "$TR3")
checkpoint_push "step 3 training done ($TR3)"
for c in 50 100 150; do
  [ -f "$CK/lora_step$c/adapter_model.safetensors" ] || { say "missing checkpoint $c"; exit 6; }
  run 2 python -u phase13_T.py --exp P14Jck --run "phase14_s3_ck$c" --lora "$CK/lora_step$c"
  python -u phase14_report.py > /dev/null
  checkpoint_push "step 3 checkpoint $c naming"
done
run 3 python -u phase13_T.py --exp P14J --run phase14_s3_final --lora "$CK/lora_step200"
python -u phase14_report.py > /dev/null
checkpoint_push "step 3 results (step 200, fresh rung-4 search)"
say "all steps done"
exit 0

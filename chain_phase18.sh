#!/usr/bin/env bash
# Phase 18 unattended chain (PHASE18_PREDICTION.md §8). Launch (detached from the terminal and from tmux):
#   setsid timeout --signal=TERM --kill-after=1200 20h bash chain_phase18.sh > /workspace/phase18_chain.log 2>&1 < /dev/null &
#  0. preflight: a REAL push of HEAD, confirmed by ls-remote. If it fails: refuse to start (nothing run, pod NOT stopped).
#  1. W on Japanese, seeds 0 1 2 (run_phase18.sh: SFT, GRPO as C3, drift, step-200 eval at both alpha).
#  2. paired SEs for W; PHASE18_RESULTS.md (W section); decision W vs C3 by the pre-registered rule
#     (phase18_report.py --decide -> runs/phase18_decision.json); commit, push, verify.
#  3. L: the winning configuration on Italian and Spanish, seeds 0 1 2 each (L12 alpha 0.3, fresh rung-4 search).
#  4. paired SEs for L; PHASE18_RESULTS.md (L section); commit, push, verify.
# After every run and every stage, the push is verified (local HEAD = origin). If it cannot be: PHASE18_BLOCKED.txt
# (repo + /workspace), backup, stop the pod; no further stage starts.
# On completion, crash, timeout or signal (EXIT trap): finalize PHASE18_STATUS.md, commit, push, verify, back up to
# $WS/phase18_backup (+ git bundle), stop the pod.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1
source /workspace/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
POD=${RUNPOD_POD_ID:?RUNPOD_POD_ID unset}
BRANCH=$(git rev-parse --abbrev-ref HEAD)
WS=${PHASE18_WS:-/workspace}           # overridable only for testing the chain
CHAIN_LOG=$WS/phase18_chain.log
STARTED=0
STAGE="preflight"
say() { echo "[chain] $(date -Is) $*"; }
status() { echo "- $(date '+%Y-%m-%d %H:%M') chain: $*" >> PHASE18_STATUS.md; }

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

backup() {
  mkdir -p $WS/phase18_backup
  cp -r PHASE18_*.md PHASE18_BLOCKED.txt phase18_*.py run_phase18.sh chain_phase18.sh data/phase18_sft_*.json \
    runs/phase18_* $WS/phase18_backup/ 2>/dev/null
  for d in runs/phase2_train_*_p18*; do      # logs + bf16 only; fp32 checkpoints are already in /workspace/phase18_ckpt
    [ -d "$d" ] || continue
    mkdir -p "$WS/phase18_backup/$(basename "$d")"
    cp -r "$d"/config.json "$d"/candidates.jsonl "$d"/collapse.jsonl "$d"/lora_step*_bf16 \
      "$WS/phase18_backup/$(basename "$d")/" 2>/dev/null
  done
  git bundle create $WS/phase18_backup/phase18.bundle "$BRANCH" >/dev/null 2>&1 && say "git bundle written"
  sync
  say "backup: $(du -sh $WS/phase18_backup 2>/dev/null | cut -f1) in $WS/phase18_backup"
}

stop_pod() {
  say "stopping pod $POD"
  for i in 1 2 3 4 5; do runpodctl stop pod "$POD" && exit 0; sleep 20; done
  say "runpodctl stop failed"
}

write_blocked() {
  { echo "Phase 18 BLOCKED $(date -Is): $1"; echo "stage: $STAGE"; echo "branch $BRANCH, local HEAD $(git rev-parse HEAD)"
    echo "remote: $(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)"
    echo "Unpushed commits are on /root (ephemeral). Copies: $WS/phase18_backup (files + phase18.bundle)."
    echo "Restore: git clone <repo> && git fetch $WS/phase18_backup/phase18.bundle $BRANCH && push."
  } > PHASE18_BLOCKED.txt
  cp PHASE18_BLOCKED.txt "$WS/PHASE18_BLOCKED.txt"
}

blocked() {                                   # a push could not be verified: no further stage starts
  say "BLOCKED: $1"
  status "BLOCKED at stage $STAGE: $1"
  write_blocked "$1"
  for f in PHASE18_BLOCKED.txt PHASE18_STATUS.md; do [ -e "$f" ] && git add "$f"; done; git commit -q -m "Phase 18: BLOCKED ($1)" 2>/dev/null
  exit 4                                      # -> finalize: one more push attempt, backup, stop pod
}

ensure_pushed() {                             # after each run: everything the runner committed must be on origin
  local remote; remote=$(GIT_TERMINAL_PROMPT=0 timeout 60 git ls-remote origin "refs/heads/$BRANCH" | cut -f1)
  [ "$remote" = "$(git rev-parse HEAD)" ] && return 0
  push_verified || blocked "push not verified after $1"
}

commit_stage() {
  for f in PHASE18_RESULTS.md PHASE18_STATUS.md; do [ -e "$f" ] && git add "$f"; done
  for f in runs/phase18_paired_se.json runs/phase18_paired_se_*_stdout.log runs/phase18_decision.json; do
    [ -e "$f" ] && git add -f "$f"
  done
  git diff --cached --quiet || git commit -q -m "Phase 18: $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  push_verified || blocked "push failed after: $1"
}

finalize() {
  rc=$?; trap - EXIT HUP INT TERM
  if [ "$STARTED" = 0 ]; then say "refused to start (exit $rc); nothing run, pod left running"; exit "$rc"; fi
  say "finalizing (exit $rc, stage $STAGE)"
  python -u phase18_report.py > /dev/null 2>&1
  python - "$rc" "$STAGE" >> PHASE18_STATUS.md 2>/dev/null <<'PY'
import json, sys
from phase18_report import run_info
rc, stage = sys.argv[1:3]
print(f"\n## Chain finished {__import__('datetime').datetime.now():%Y-%m-%d %H:%M} (exit {rc}, last stage: {stage})\n")
dec = json.load(open("runs/phase18_decision.json")) if __import__("os").path.exists("runs/phase18_decision.json") else None
if dec:
    print(f"- W decision (on {', '.join(dec['names_by'])}): row {dec['row']}; named {dec['n_named']} of 3; "
          f"closure mean {dec['closure_mean']}; L configuration: {dec['winner']}")
runs = [f"Wjas{s}" for s in range(3)] + ([f"{dec['winner']}{l}s{s}" for l in ("it", "es") for s in range(3)] if dec else [])
for r in runs:
    i = run_info(r)
    print(f"- {r}: category {i['cat']}; names {i['names']} ({i['names_by']}); N0 {i['n0']}; N200 {i['n200']}; "
          f"closure {i['clos']}")
print("- Primary outcome is naming by reading; the above uses the regex proxy until runs/phase18_reading.json exists.")
PY
  for f in PHASE18_STATUS.md PHASE18_RESULTS.md; do [ -e "$f" ] && git add "$f"; done
  cp "$CHAIN_LOG" runs/phase18_chain_stdout.log 2>/dev/null && git add -f runs/phase18_chain_stdout.log
  for f in runs/phase18_paired_se.json runs/phase18_paired_se_*_stdout.log runs/phase18_decision.json; do
    [ -e "$f" ] && git add -f "$f"
  done
  git diff --cached --quiet || git commit -q -m "Phase 18: chain finished (exit $rc, stage $STAGE)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  if ! push_verified; then
    say "final push NOT verified"
    write_blocked "final push not verified (chain exit $rc, stage $STAGE)"
  fi
  backup
  sleep "${STOP_DELAY:-0}"
  stop_pod
  exit "$rc"
}
trap finalize EXIT
trap 'say SIGHUP; exit 129' HUP
trap 'say SIGINT; exit 130' INT
trap 'say "SIGTERM (timeout or kill)"; exit 143' TERM

# ---------------------------------------------------------------- 0. preflight
say "preflight: verifying a real push of HEAD to origin/$BRANCH"
git diff --quiet && git diff --cached --quiet || { say "uncommitted changes to tracked files; refusing to start"; exit 2; }
push_verified || { say "PREFLIGHT FAILED: push not verified; refusing to start"; exit 2; }
STARTED=1
status "started (pid $$); preflight push verified at $(git rev-parse --short HEAD)"
git add PHASE18_STATUS.md && git commit -q -m "Phase 18: chain started" && push_verified || blocked "push failed at chain start"

# ---------------------------------------------------------------- 1. W on Japanese
STAGE="W (Japanese, 3 seeds)"
for s in 0 1 2; do
  bash run_phase18.sh "Wjas$s"; rc=$?
  say "Wjas$s exit $rc"
  ensure_pushed "Wjas$s"
done

# ---------------------------------------------------------------- 2. W results + decision
STAGE="W results and decision"
timeout 7200 python -u phase18_paired_se.py Wjas0 Wjas1 Wjas2 > runs/phase18_paired_se_W_stdout.log 2>&1
say "paired SE (W) exit $?"
CFG=$(python -u phase18_report.py --decide | tail -1)
[[ "$CFG" =~ ^(W|C3)$ ]] || { say "decision failed ('$CFG'); defaulting to C3 per §5 (W is the fix only if row 1 is established)"; CFG=C3; }
say "decision: L runs with $CFG"
status "W stage done; decision by the pre-registered rule: L runs with $CFG"
commit_stage "W results and decision (L configuration: $CFG)"

# ---------------------------------------------------------------- 3. L on Italian and Spanish
STAGE="L ($CFG; Italian and Spanish, 3 seeds each)"
for lg in it es; do
  for s in 0 1 2; do
    bash run_phase18.sh "${CFG}${lg}s$s"; rc=$?
    say "${CFG}${lg}s$s exit $rc"
    ensure_pushed "${CFG}${lg}s$s"
  done
done

# ---------------------------------------------------------------- 4. L results
STAGE="L results"
timeout 7200 python -u phase18_paired_se.py ${CFG}its0 ${CFG}its1 ${CFG}its2 ${CFG}ess0 ${CFG}ess1 ${CFG}ess2 \
  > runs/phase18_paired_se_L_stdout.log 2>&1
say "paired SE (L) exit $?"
python -u phase18_report.py > /dev/null 2>&1
status "L stage done"
commit_stage "L results ($CFG on Italian and Spanish)"
STAGE="complete"
status "COMPLETE"
exit 0

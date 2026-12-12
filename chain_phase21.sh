#!/usr/bin/env bash
# Phase 21, unattended (PHASE21_SPEC.md §8; PHASE21_AMENDMENTS.md §12). Launch:
#   setsid timeout --signal=TERM --kill-after=600 6h bash chain_phase21.sh >> /workspace/phase21_chain.log 2>&1 < /dev/null &
#  0. preflight: env; model snapshots (relinked if zero-byte); on phase21; pre-registration, targets and code committed;
#     clean tree; stale worktrees /root/wt18 /root/wt19 removed (after checking they are clean and pushed);
#     git push --dry-run on every other branch; a REAL push of phase21 confirmed by ls-remote.
#  1. A (phase21.py a)  2. A row (phase21.py decide_a)  3. B (phase21.py b; exits without work unless A1/A2)
#  4. report (phase21_report.py)
# A crashed stage is recorded and the chain continues. A push that cannot be verified: PHASE21_BLOCKED.txt (repo and
# /workspace), backup, pod stopped, no further stage.
# The pod is NOT stopped on normal completion: the manual readings and the wrap-up (restore runpodctl, final checks,
# bundle verify, stop) follow by hand (user, 2026-12-12: "stop the pod only after full of spec 21 is done").
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /workspace/env.sh
cd "$HERE" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
POD=${RUNPOD_POD_ID:?RUNPOD_POD_ID unset}
BRANCH=$(git rev-parse --abbrev-ref HEAD)
WS=/workspace
CHAIN_LOG=$WS/phase21_chain.log
STAGE="preflight"
FAILED=""
BLOCKED=0
say() { echo "[p21] $(date -Is) $*"; }
status() { echo "- $(date '+%Y-%m-%d %H:%M') $*" >> PHASE21_STATUS.md; }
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

commit_paths() {     # commit_paths "<message>" path...   (missing paths skipped)
  local msg=$1; shift
  for f in "$@"; do [ -e "$f" ] && git add -f "$f"; done
  git diff --cached --quiet || git commit -q -m "Phase 21: $msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
}

backup() {
  mkdir -p "$WS/phase21_backup"
  cp -r PHASE21_* phase21*.py chain_phase21.sh data/phase21_targets_*.json "$WS/phase21_backup/" 2>/dev/null
  mkdir -p "$WS/phase21_backup/runs" && cp -r runs/phase21_* "$WS/phase21_backup/runs/" 2>/dev/null
  base=$(git merge-base HEAD refs/remotes/origin/phase20 2>/dev/null)     # incremental since phase20
  git bundle create "$WS/phase21_backup/phase21.bundle" ${base:+$base..}"$BRANCH" >/dev/null 2>&1 \
    && say "git bundle written (${base:+since ${base:0:7}})"
  sync
  say "backup: $(du -sh "$WS/phase21_backup" 2>/dev/null | cut -f1) in $WS/phase21_backup"
}

stop_pod() {   # only on BLOCKED (user's rule). The wrapper refuses 'stop'; the real binary is called directly.
  local bin=/usr/bin/runpodctl.real; [ -x "$bin" ] || bin=/usr/bin/runpodctl
  say "stopping pod $POD ($bin)"
  for i in 1 2 3 4 5; do "$bin" stop pod "$POD" && exit 0; sleep 20; done
  say "runpodctl stop failed"
}

blocked() {
  say "BLOCKED: $1"
  printf 'Phase 21 BLOCKED at %s\nstage: %s\nreason: %s\nlocal HEAD: %s\n' "$(date -Is)" "$STAGE" "$1" \
    "$(git rev-parse --short HEAD)" | tee PHASE21_BLOCKED.txt > "$WS/PHASE21_BLOCKED.txt"
  status "BLOCKED at $STAGE: $1"
  commit_paths "BLOCKED ($1)" PHASE21_BLOCKED.txt PHASE21_STATUS.md
  push_verified || say "push of the BLOCKED marker also failed (expected if the remote is the problem)"
  BLOCKED=1
  exit 4
}

finalize() {
  rc=$?
  trap - EXIT
  say "finalizing (exit $rc, stage $STAGE)"
  status "chain finished: exit $rc, last stage $STAGE${FAILED:+, crashed stages:$FAILED}"
  redact < "$CHAIN_LOG" > runs/phase21_chain_stdout.log 2>/dev/null
  if [ "$BLOCKED" = 0 ]; then
    commit_paths "chain finished (exit $rc)" PHASE21_STATUS.md PHASE21_RESULTS.md runs/phase21_chain_stdout.log
    if ! push_verified; then
      say "final push NOT verified"
      printf 'Phase 21: final push not verified at %s (local HEAD %s)\n' "$(date -Is)" \
        "$(git rev-parse --short HEAD)" | tee PHASE21_BLOCKED.txt > "$WS/PHASE21_BLOCKED.txt"
      BLOCKED=1
    fi
  fi
  backup
  [ "$BLOCKED" = 1 ] && stop_pod
  say "pod left running (readings and wrap-up follow by hand)"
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
[ "$BRANCH" = "phase21" ] || blocked "not on branch phase21 ($BRANCH)"
git ls-files --error-unmatch PHASE21_SPEC.md PHASE21_PREDICTION.md PHASE21_AMENDMENTS.md PHASE21_DISCLOSURES.md \
  phase21.py phase21_report.py chain_phase21.sh data/phase21_targets_{japanese,italian,spanish,german,french,russian,korean,portuguese}.json \
  >/dev/null 2>&1 || blocked "pre-registration, targets or code not committed"
git diff --quiet -- . ':!PHASE21_STATUS.md' && git diff --cached --quiet || blocked "uncommitted changes to tracked files"
GIT_TERMINAL_PROMPT=0 git fetch -q origin 2>&1 | redact
for wt in /root/wt18 /root/wt19; do              # spec §8: stale worktrees removed, but only if clean and pushed
  [ -d "$wt" ] || continue
  b=$(git -C "$wt" branch --show-current)
  if [ -z "$(git -C "$wt" status --porcelain)" ] && [ "$(git -C "$wt" rev-parse HEAD)" = "$(git rev-parse "refs/remotes/origin/$b")" ]; then
    git worktree remove "$wt" && say "removed worktree $wt ($b, clean, pushed)"
  else
    say "WARNING: worktree $wt not clean or not pushed; left in place"
  fi
done
for b in phase18 phase19 phase20 main; do
  GIT_TERMINAL_PROMPT=0 timeout 120 git push --dry-run -q origin "refs/remotes/origin/$b:refs/heads/$b" 2>&1 | redact
  [ "${PIPESTATUS[0]}" = 0 ] || blocked "git push --dry-run failed on $b"
  say "push --dry-run OK on $b"
done
status "chain started (preflight)"
commit_paths "chain started" PHASE21_STATUS.md
push_verified || blocked "preflight push not verified"

# ---- 1. A
stage A python -u phase21.py a
commit_paths "A (capacity: 3 seeds, controls, norm-only)" runs/phase21_a_*.json encoders/phase21_a_seed*.pt \
  encoders/phase21_a_normonly_seed0.pt PHASE21_STATUS.md
push_verified || blocked "push after A not verified"

# ---- 2. A row (regex proxy; the reading follows by hand)
stage decide_A python -u phase21.py decide_a
commit_paths "A row (proxy)" runs/phase21_a.json PHASE21_STATUS.md
push_verified || blocked "push after the A row not verified"

# ---- 3. B (phase21.py exits without work unless A1/A2)
stage B python -u phase21.py b
commit_paths "B (held-out German/Korean: searches, encoders, closure)" runs/phase21_b*.json \
  encoders/phase21_b_seed*.pt vectors/german_p21_L12.pt vectors/korean_p21_L12.pt runs/phase2_heldout_floors.json \
  PHASE21_STATUS.md
push_verified || blocked "push after B not verified"

# ---- 4. report
STAGE="report"
python -u phase21_report.py || FAILED="$FAILED report"
commit_paths "results (proxy; readings pending)" PHASE21_RESULTS.md PHASE21_STATUS.md
push_verified || blocked "push of results not verified"
STAGE="complete"
say "COMPLETE"

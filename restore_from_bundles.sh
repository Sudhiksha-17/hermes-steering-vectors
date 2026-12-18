#!/usr/bin/env bash
# restore_from_bundles.sh -- rebuild the repo after a pod restart from the git bundles on /workspace,
# fetching from GitHub only the commits the bundles do not hold.
#
#   bash restore_from_bundles.sh <branch> [target_dir]
#
# Default target_dir: /root/hermes-steering-vectors. It refuses to touch a target that already exists
# and is not empty (move it aside first); it never deletes anything.
#
# How it works
#   1. git init the target; origin = the GitHub repo (credentials: the store helper on
#      /workspace/.git-credentials, as bootstrap.sh sets up; the token is never printed).
#   2. Every *.bundle under /workspace/*_backup/ is imported, in passes: a bundle whose prerequisite
#      commits are present is fetched into refs/bundles/<file>/...; one whose prerequisites are missing
#      waits for a later pass. Incremental bundles (base..branch) therefore import in dependency order.
#   3. Prerequisites that no bundle supplies are fetched from GitHub by commit id (GitHub serves any
#      reachable commit), then step 2 repeats.
#   4. `git fetch origin`: the negotiation advertises every commit already imported, so only the
#      objects the bundles lack are transferred.
#   5. <branch> is checked out tracking origin/<branch>; a bundle head that is not on origin (work made
#      after the last push) is kept under refs/bundles/ and reported, never silently dropped.
#   6. The commit identity is set REPO-LOCALLY: GIT_USER_NAME / GIT_USER_EMAIL if set, else the most
#      frequent author identity on the branch's history. Nothing is written to /workspace: `git config`
#      on an existing file there fails (git chmods its lock file, which the volume refuses).
# Checks at the end: the branch's commit equals origin's; `git fsck --connectivity-only` passes.
set -uo pipefail

REPO_URL="${REPO_URL:-https://github.com/Sudhiksha-17/hermes-steering-vectors.git}"   # overridable for testing
BUNDLE_GLOB="${BUNDLE_GLOB:-/workspace/*_backup/*.bundle}"   # overridable, e.g. to test on a subset
CRED_FILE="/workspace/.git-credentials"
unset GIT_CONFIG_GLOBAL   # all config is repo-local (.git/config on /root); none is read from the volume
export GIT_TERMINAL_PROMPT=0

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: bash restore_from_bundles.sh <branch> [target_dir]" >&2
  exit 2
fi
BRANCH="$1"
TARGET="${2:-/root/hermes-steering-vectors}"
die() { printf 'FATAL: %s\n' "$*" >&2; exit 1; }

if [[ -e "$TARGET" ]] && [[ -n "$(ls -A "$TARGET" 2>/dev/null)" ]]; then
  die "$TARGET exists and is not empty: move it aside first (nothing was changed)"
fi
mkdir -p "$TARGET" && cd "$TARGET" || die "cannot create $TARGET"
git init -q && git remote add origin "$REPO_URL" || die "git init failed"
git config credential.helper "store --file=${CRED_FILE}"

shopt -s nullglob
bundles=($BUNDLE_GLOB)
[[ ${#bundles[@]} -gt 0 ]] || echo "no bundles match $BUNDLE_GLOB: everything will come from GitHub"
declare -A done_b=()

IMPORTED=0
import_pass() {  # imports every not-yet-imported bundle whose prerequisites are present; sets IMPORTED
  local b tag
  IMPORTED=0
  for b in "${bundles[@]}"; do
    [[ -n "${done_b[$b]:-}" ]] && continue
    if git bundle verify -q "$b" >/dev/null 2>&1; then
      tag="$(basename "$(dirname "$b")")/$(basename "$b" .bundle)"
      if git fetch -q "$b" "refs/heads/*:refs/bundles/${tag}/*" 2>/dev/null; then
        done_b[$b]=1; IMPORTED=$((IMPORTED + 1)); echo "  imported $b"
      fi
    fi
  done
}

missing_prereqs() {  # commit ids that remaining bundles need, the repo lacks, and no pending bundle supplies
  local b supplied
  supplied="$(for b in "${bundles[@]}"; do
    [[ -z "${done_b[$b]:-}" ]] && git bundle list-heads "$b" 2>/dev/null | cut -d' ' -f1
  done | sort -u)"
  for b in "${bundles[@]}"; do
    [[ -n "${done_b[$b]:-}" ]] && continue
    # prerequisites are the header lines "-<sha> <subject>" before the first blank line
    head -c 65536 "$b" | sed -n '/^$/q;p' | grep -aoE '^-[0-9a-f]{40}' | cut -c2- || true
  done | sort -u | while read -r c; do
    git cat-file -e "${c}^{commit}" 2>/dev/null && continue
    grep -qxF "$c" <<<"$supplied" || echo "$c"
  done
}

echo "==> importing ${#bundles[@]} bundles"
for round in 1 2 3 4 5 6 7 8; do
  import_pass
  while [[ $IMPORTED -gt 0 ]]; do import_pass; done
  need="$(missing_prereqs)"
  [[ -z "$need" ]] && break
  echo "==> round $round: fetching $(wc -l <<<"$need") prerequisite commit(s) from GitHub"
  # shellcheck disable=SC2086
  git fetch -q origin $need 2>/dev/null || {
    echo "  fetch by commit id refused; fetching the branches that contain them instead"
    git fetch -q origin || die "fetch from origin failed"
  }
done
left=0
for b in "${bundles[@]}"; do [[ -z "${done_b[$b]:-}" ]] && { echo "  NOT imported (prerequisites still missing): $b"; left=1; }; done

echo "==> fetching the rest from GitHub (only objects the bundles lack are sent)"
before="$(git count-objects -v | awk '/^size-pack/ {print $2}')"
git fetch -q origin || die "fetch from origin failed"
after="$(git count-objects -v | awk '/^size-pack/ {print $2}')"
echo "  pack size ${before:-0} KiB -> ${after:-0} KiB"

git show-ref --verify -q "refs/remotes/origin/$BRANCH" || die "origin has no branch $BRANCH"
git checkout -q -b "$BRANCH" --track "origin/$BRANCH" || die "checkout $BRANCH failed"

echo "==> commit identity (repo-local)"
[[ -n "${GIT_USER_NAME:-}" ]] && git config user.name "$GIT_USER_NAME"
[[ -n "${GIT_USER_EMAIL:-}" ]] && git config user.email "$GIT_USER_EMAIL"
ident="$(git log --format='%an%x09%ae' HEAD | sort | uniq -c | sort -rn | head -1 | sed -E 's/^ *[0-9]+ //')"
[[ -z "$(git config --local user.name)" && -n "$ident" ]] && git config user.name "${ident%%$'\t'*}"
[[ -z "$(git config --local user.email)" && -n "$ident" ]] && git config user.email "${ident#*$'\t'}"
echo "  $(git config --local user.name) <$(git config --local user.email)>"

echo "==> bundle heads not on any origin branch (work after the last push, kept under refs/bundles/):"
unpushed=0
while read -r sha ref; do
  if [[ -z "$(git branch -r --contains "$sha" 2>/dev/null)" ]]; then
    echo "  $ref $sha"; unpushed=1
  fi
done < <(git for-each-ref --format='%(objectname) %(refname)' refs/bundles/)
[[ $unpushed -eq 0 ]] && echo "  none"

echo "==> checks"
fail=0
[[ "$(git rev-parse HEAD)" == "$(git rev-parse "origin/$BRANCH")" ]] && echo "  OK    $BRANCH = origin/$BRANCH ($(git rev-parse --short HEAD))" \
  || { echo "  FAIL  $BRANCH differs from origin/$BRANCH"; fail=1; }
git fsck --no-progress --connectivity-only >/dev/null 2>&1 && echo "  OK    fsck --connectivity-only" || { echo "  FAIL  fsck"; fail=1; }
[[ -n "$(git config --local user.name)" && -n "$(git config --local user.email)" ]] && echo "  OK    repo-local identity set" \
  || { echo "  FAIL  repo-local identity unset: re-run with GIT_USER_NAME=... GIT_USER_EMAIL=..."; fail=1; }
[[ $left -eq 0 ]] && echo "  OK    every bundle imported" || echo "  WARN  some bundles not imported (listed above)"
echo "Next: bash bootstrap.sh $BRANCH   (environment checks; it reuses this checkout)"
exit $fail

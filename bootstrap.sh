#!/usr/bin/env bash
# bootstrap.sh -- rebuild this pod from scratch. Idempotent: safe to re-run.
#
#   bash bootstrap.sh <branch> [github_token]
#   bash bootstrap.sh --step packages <target_dir>   # test: only the package step, into <target_dir>
#   bash bootstrap.sh --step identity <repo_dir>     # test: only the identity step, on <repo_dir>
#
# Optional environment: GIT_USER_NAME, GIT_USER_EMAIL (override the commit identity; see step 4).
#
# On a fresh pod:
#   curl -fsSL https://raw.githubusercontent.com/Sudhiksha-17/hermes-steering-vectors/main/bootstrap.sh \
#     -o /root/bootstrap.sh && bash /root/bootstrap.sh <branch> <token>
#
# Layout: node, Claude Code and the repo go on /root (fast, but ephemeral: wiped on restart).
# What must survive a restart lives on /workspace. That is a network volume which rejects chmod,
# chown and timestamp changes (EPERM), and has repeatedly produced zero-byte files. So nothing here
# may chmod, preserve metadata or move a file across devices onto it. Plain writes, renames within
# the volume, deletes and symlinks work. Concretely:
#   - Python packages install to PYLIB = /root/.pylib (ephemeral). `pip install --target` onto the
#     volume fails: pip moves files from /tmp with copy2, which chmods (Errno 1). What persists is a
#     wheel cache, PIPCACHE = /workspace/.pipcache. pip only READS it (--no-index --find-links), so
#     a reinstall after a restart needs no downloads. Missing wheels are downloaded to /root and
#     copied onto the volume with a plain write plus a same-volume rename. pip's own cache stays on
#     /root (the image sets PIP_CACHE_DIR to the volume).
#   - Console scripts (hf, accelerate) run through small wrappers in /root/.pybin, rebuilt each run.
#   - The git identity and credential helper are set REPO-LOCALLY (.git/config, on /root), with the
#     identity read from the branch's commits. No global gitconfig on the volume: `git config` on an
#     existing file there fails, because git chmods its lock file.
#   - The token lives in /workspace/.git-credentials (written plainly; mode stays 666, see checks).
#   - The HF cache, whose zero-byte snapshot links are relinked from blobs/ automatically
#     (huggingface_hub tolerates the chmod failure and renames within the volume).
# The repo itself is on /root, so a pod that cannot push loses its work on restart -- the push
# check below is not optional. After a restart, restore_from_bundles.sh rebuilds the repo from
# the /workspace bundles and fetches only what they lack from GitHub.
#
# Install steps abort on failure. Checks never abort: they are collected and printed
# in a summary at the end, and the exit code is non-zero if any check FAILed.
set -uo pipefail

# ---------------------------------------------------------------- config
REPO_URL="https://github.com/Sudhiksha-17/hermes-steering-vectors.git"
REPO_DIR="/root/hermes-steering-vectors"
NODE_VERSION="20.20.2"
NODE_DIR="/root/nodejs"
NPM_PREFIX="/root/.npm-global"
PYLIB="/root/.pylib"                 # ephemeral; rebuilt from PIPCACHE after a restart
PIPCACHE="/workspace/.pipcache"      # persistent wheel cache; pip only reads it
PIP_OWN_CACHE="/root/.cache/pip"     # pip's http cache (the image points PIP_CACHE_DIR at the volume)
PYBIN="/root/.pybin"                 # console-script wrappers (ephemeral; rebuilt each run)
CLAUDE_PKG="@anthropic-ai/claude-code"
ENV_FILE="/workspace/env.sh"
CRED_FILE="/workspace/.git-credentials"
HF_HOME_DIR="/workspace/.cache/huggingface"
RUNS_DATA="/workspace/runs_data"
ZERO_BYTE_SWEEP=(/workspace/runs /workspace/vectors /workspace/data)
BAD_TORCH_PREFIX="2.15"     # a torch pulled in by a dependency, not the base image's
# Installed with --no-deps on top of the base image (which supplies torch, numpy, ...).
PIP_PKGS=(
  accelerate==1.16.0
  click==8.5.1
  hf_xet==1.8.0
  httpcore2==2.17.1
  httpx2==2.17.1
  huggingface_hub==2.5.0
  kernels==0.19.1
  lingua-language-detector==2.2.0
  peft==0.22.0
  pyarrow==26.0.1
  regex==2026.12.2
  safetensors==0.8.0
  scipy==1.18.1
  tokenizers==0.23.3
  tqdm==4.70.1
  transformers==5.25.1
  truststore==0.10.5
  typer==0.29.3
)
IMPORT_CHECK="import transformers, peft, accelerate, safetensors, tokenizers, huggingface_hub, scipy, pyarrow, lingua"

# ---------------------------------------------------------------- helpers
SUMMARY=()
FAILED=0
step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'FATAL: %s\n' "$*" >&2; exit 1; }
ok()   { SUMMARY+=("  OK    $*"); }
warn() { SUMMARY+=("  WARN  $*"); }
fail() { SUMMARY+=("  FAIL  $*"); FAILED=1; }

# Pinned specs whose wheel is absent from PIPCACHE or is not a valid zip (a zero-byte or truncated
# wheel is deleted, then re-fetched). Prints one spec per line.
uncached_specs() {
  local spec name ver w
  for spec in "$@"; do
    name="${spec%%==*}"; ver="${spec##*==}"
    w="$(compgen -G "$PIPCACHE/${name//-/_}-${ver}-*.whl" | head -1)"
    if [[ -n "$w" ]] && python3 -I -c 'import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)' "$w" 2>/dev/null; then
      continue
    fi
    [[ -n "$w" ]] && { echo "corrupt cached wheel, deleting: $w" >&2; rm -f "$w"; }
    echo "$spec"
  done
}

# Download wheels for the given specs to /root, then copy each onto the volume with a plain write
# and a same-volume rename. Never pip -d onto the volume: that move goes through copy2, which chmods.
fill_pipcache() {
  local tmp w
  mkdir -p "$PIPCACHE" || die "cannot create $PIPCACHE"
  tmp="$(mktemp -d /root/.pipdl.XXXXXX)"
  PIP_CACHE_DIR="$PIP_OWN_CACHE" pip download -q --no-deps --only-binary=:all: -d "$tmp" "$@" \
    || { rm -rf "$tmp"; die "pip download failed"; }
  for w in "$tmp"/*.whl; do
    cat "$w" > "$PIPCACHE/.$(basename "$w").part" || { rm -rf "$tmp"; die "cannot write to $PIPCACHE"; }
    mv -f "$PIPCACHE/.$(basename "$w").part" "$PIPCACHE/$(basename "$w")" || { rm -rf "$tmp"; die "rename in $PIPCACHE failed"; }
    echo "cached $(basename "$w")"
  done
  rm -rf "$tmp"
}

# Install the pinned packages into <target> from PIPCACHE only (no index, no downloads at this point).
# Extra pip args (e.g. --force-reinstall) follow the target.
install_packages() {  # <target> [pip args...] -- installs every PIP_PKGS spec missing from <target>
  local target="$1"; shift
  local spec name ver missing=() need
  mkdir -p "$target"
  for spec in "${PIP_PKGS[@]}"; do
    name="${spec%%==*}"; ver="${spec##*==}"
    if [[ " $* " == *" --force-reinstall "* ]] || ! compgen -G "$target/${name//-/_}-${ver}.dist-info" >/dev/null; then
      missing+=("$spec")
    fi
  done
  if [[ ${#missing[@]} -eq 0 ]]; then
    echo "all ${#PIP_PKGS[@]} packages present in $target"
    return 0
  fi
  mapfile -t need < <(uncached_specs "${missing[@]}")
  if [[ ${#need[@]} -gt 0 ]]; then
    echo "not in $PIPCACHE, downloading: ${need[*]}"
    fill_pipcache "${need[@]}"
  else
    echo "all ${#missing[@]} wheels found in $PIPCACHE: no downloads"
  fi
  echo "installing from $PIPCACHE into $target: ${missing[*]}"
  # --upgrade lets --target replace a stale version already in the directory
  PIP_CACHE_DIR="$PIP_OWN_CACHE" pip install --no-deps --no-index --find-links "$PIPCACHE" \
    --upgrade --target "$target" "$@" "${missing[@]}" || die "pip install from $PIPCACHE failed"
}

# Repo-local commit identity (.git/config, on /root). Order: GIT_USER_NAME / GIT_USER_EMAIL if set;
# else what the repo already has; else the most frequent author identity on HEAD's history.
set_repo_identity() {  # <repo_dir>
  local repo="$1" ident name email
  [[ -n "${GIT_USER_NAME:-}" ]] && git -C "$repo" config user.name "$GIT_USER_NAME"
  [[ -n "${GIT_USER_EMAIL:-}" ]] && git -C "$repo" config user.email "$GIT_USER_EMAIL"
  if [[ -z "$(git -C "$repo" config --local user.name)" || -z "$(git -C "$repo" config --local user.email)" ]]; then
    ident="$(git -C "$repo" log --format='%an%x09%ae' HEAD 2>/dev/null | sort | uniq -c | sort -rn | head -1 | sed -E 's/^ *[0-9]+ //')"
    name="${ident%%$'\t'*}"; email="${ident#*$'\t'}"
    if [[ -n "$ident" && -n "$name" && -n "$email" ]]; then
      [[ -z "$(git -C "$repo" config --local user.name)" ]] && git -C "$repo" config user.name "$name"
      [[ -z "$(git -C "$repo" config --local user.email)" ]] && git -C "$repo" config user.email "$email"
      echo "identity from commits: $(git -C "$repo" config user.name) <$(git -C "$repo" config user.email)>"
    fi
  else
    echo "identity (repo-local): $(git -C "$repo" config user.name) <$(git -C "$repo" config user.email)>"
  fi
}

# ---------------------------------------------------------------- args
if [[ "${1:-}" == "--step" ]]; then
  [[ $# -eq 3 ]] || { echo "usage: bash bootstrap.sh --step packages|identity <dir>" >&2; exit 2; }
  case "$2" in
    packages) install_packages "$3"; exit $? ;;
    identity) set_repo_identity "$3"
              [[ -n "$(git -C "$3" config --local user.name)" && -n "$(git -C "$3" config --local user.email)" ]]; exit $? ;;
    *) echo "unknown step $2" >&2; exit 2 ;;
  esac
fi
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: bash bootstrap.sh <branch> [github_token]" >&2
  exit 2
fi
BRANCH="$1"
TOKEN="${2:-}"

# ---------------------------------------------------------------- 1. node (tarball)
step "Node v${NODE_VERSION} -> ${NODE_DIR}"
if [[ -x "$NODE_DIR/bin/node" && "$("$NODE_DIR/bin/node" -v 2>/dev/null)" == "v${NODE_VERSION}" ]]; then
  echo "already installed"
else
  case "$(uname -m)" in
    x86_64)  NODE_ARCH=x64 ;;
    aarch64) NODE_ARCH=arm64 ;;
    *) die "unsupported arch $(uname -m)" ;;
  esac
  tmp="$(mktemp -d)"
  curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${NODE_ARCH}.tar.xz" \
    -o "$tmp/node.tar.xz" || die "node download failed"
  tar -xJf "$tmp/node.tar.xz" -C "$tmp" || die "node extract failed"
  rm -rf "$NODE_DIR"
  mv "$tmp/node-v${NODE_VERSION}-linux-${NODE_ARCH}" "$NODE_DIR"
  rm -rf "$tmp"
  echo "installed $("$NODE_DIR/bin/node" -v)"
fi

# ---------------------------------------------------------------- 2. env.sh
step "env file -> ${ENV_FILE}"
mkdir -p "$HF_HOME_DIR"
cat > "$ENV_FILE" <<EOF
# written by bootstrap.sh -- re-run it rather than editing by hand
export PATH=${NODE_DIR}/bin:${NPM_PREFIX}/bin:${PYBIN}:\$PATH   # PYBIN: hf, accelerate wrappers
unset GIT_CONFIG_GLOBAL   # identity is repo-local; git cannot rewrite a config file on /workspace
export PIP_CACHE_DIR=${PIP_OWN_CACHE}   # the image points it at /workspace, where pip cannot use it
export CLAUDE_CONFIG_DIR=/root/.claude
export HF_HOME=${HF_HOME_DIR}
export PYTHONPATH=${PYLIB}
export REPO=${REPO_DIR}
export RUNS=${RUNS_DATA}
export USE_HUB_KERNELS=0
EOF
[[ -s "$ENV_FILE" ]] || die "$ENV_FILE is empty after writing (volume problem?)"
if ! grep -qxF "source $ENV_FILE" /root/.bashrc 2>/dev/null; then
  echo "source $ENV_FILE" >> /root/.bashrc
  echo "added 'source $ENV_FILE' to ~/.bashrc"
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

# ---------------------------------------------------------------- 3. claude code
step "Claude Code -> ${NPM_PREFIX}"
npm config set prefix "$NPM_PREFIX" >/dev/null
if [[ -x "$NPM_PREFIX/bin/claude" ]]; then
  echo "already installed: $("$NPM_PREFIX/bin/claude" --version 2>/dev/null)"
else
  npm install -g "$CLAUDE_PKG" || die "claude code install failed"
  echo "installed: $(claude --version 2>/dev/null)"
fi

# ---------------------------------------------------------------- 4. repo
step "repo -> ${REPO_DIR} (branch ${BRANCH})"
# No global gitconfig: the credential helper and identity go in the repo's own .git/config (on /root).
unset GIT_CONFIG_GLOBAL
if [[ -n "$TOKEN" ]]; then
  # plain write: no chmod (the volume refuses it; the resulting mode is reported in the checks)
  printf 'https://x-access-token:%s@github.com\n' "$TOKEN" > "$CRED_FILE"
  echo "wrote token to $CRED_FILE"
elif [[ ! -s "$CRED_FILE" ]]; then
  echo "no token given and $CRED_FILE is missing/empty: clone/push may fail"
fi
export GIT_TERMINAL_PROMPT=0   # never hang on a password prompt

if [[ ! -d "$REPO_DIR/.git" ]]; then
  git -c credential.helper="store --file=${CRED_FILE}" clone "$REPO_URL" "$REPO_DIR" || die "clone failed"
fi
cd "$REPO_DIR" || die "cannot cd to $REPO_DIR"
git config credential.helper "store --file=${CRED_FILE}"   # repo-local
git fetch origin --prune || die "fetch failed"
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  warn "repo has uncommitted changes: left checkout as-is on $(git branch --show-current)"
elif git show-ref --verify --quiet "refs/heads/$BRANCH"; then
  git checkout "$BRANCH" || die "checkout $BRANCH failed"
  if git show-ref --verify --quiet "refs/remotes/origin/$BRANCH"; then
    git merge --ff-only "origin/$BRANCH" || warn "local $BRANCH has diverged from origin/$BRANCH: not updated"
  fi
elif git show-ref --verify --quiet "refs/remotes/origin/$BRANCH"; then
  git checkout -b "$BRANCH" --track "origin/$BRANCH" || die "checkout $BRANCH failed"
else
  git checkout -b "$BRANCH" origin/main || die "cannot create $BRANCH from origin/main"
  warn "branch $BRANCH not on origin: created from origin/main (push with -u to publish)"
fi
set_repo_identity "$REPO_DIR"
if [[ -z "$(git config user.name)" || -z "$(git config user.email)" ]]; then
  warn "git identity unset: re-run with GIT_USER_NAME=... GIT_USER_EMAIL=... (set repo-locally)"
fi

# ---------------------------------------------------------------- 5. pip --no-deps
step "pip packages (--no-deps) -> ${PYLIB}, wheels from ${PIPCACHE}"
install_packages "$PYLIB"
# The volume has produced zero-byte files: if any package module came back empty, reinstall them all.
zb="$(python3 -I -c '
import os, sys
bad = set()
for root, _, files in os.walk(sys.argv[1]):
    for f in files:
        p = os.path.join(root, f)
        if f.endswith(".py") and f != "__init__.py" and os.path.getsize(p) == 0:
            bad.add(os.path.relpath(root, sys.argv[1]).split(os.sep)[0])
print(" ".join(sorted(bad)))' "$PYLIB")"
if [[ -n "$zb" ]]; then
  echo "zero-byte modules under: $zb; reinstalling every pinned package"
  install_packages "$PYLIB" --force-reinstall
fi
# Console scripts: wrappers on /root (the volume cannot store executable bits).
mkdir -p "$PYBIN"
write_wrapper() {  # <name> <module> <function>
  cat > "$PYBIN/$1" <<EOF
#!/usr/bin/env bash
export PYTHONPATH=${PYLIB}\${PYTHONPATH:+:\$PYTHONPATH}
exec python3 -c 'import sys; from $2 import $3 as m; sys.argv[0] = "$1"; sys.exit(m())' "\$@"
EOF
  chmod +x "$PYBIN/$1"
}
write_wrapper hf huggingface_hub.cli.hf main
write_wrapper accelerate accelerate.commands.accelerate_cli main
"$PYBIN/hf" version >/dev/null 2>&1 && echo "wrappers OK: $(ls "$PYBIN" | tr '\n' ' ')" || warn "hf wrapper does not run"

# ---------------------------------------------------------------- 6. workspace dirs
step "workspace dirs"
if [[ -L "$RUNS_DATA" || ( -e "$RUNS_DATA" && ! -d "$RUNS_DATA" ) ]]; then
  echo "removing non-directory $RUNS_DATA"
  rm -f "$RUNS_DATA"
fi
mkdir -p "$RUNS_DATA"
for p in "${ZERO_BYTE_SWEEP[@]}"; do
  # symlinks on this volume also report size 0: never treat a link as a dead file
  if [[ ! -L "$p" && -f "$p" && ! -s "$p" ]]; then
    rm -f "$p" && echo "deleted zero-byte file $p"
  fi
done

# ================================================================ checks
step "checks"

# chmod on the volume
probe="/workspace/.bootstrap_chmod_probe.$$"
if touch "$probe" 2>/dev/null; then
  chmod 600 "$probe" 2>/dev/null
  mode="$(stat -c %a "$probe" 2>/dev/null)"
  rm -f "$probe"
  if [[ "$mode" == "600" ]]; then
    ok "/workspace accepts chmod"
  else
    warn "/workspace rejects chmod (mode stays $mode): expected on this volume; $CRED_FILE is readable by anyone on the pod"
  fi
else
  fail "/workspace is not writable"
fi

# wheel cache: every pinned wheel present, so the next restart reinstalls with no downloads
mapfile -t uncached < <(uncached_specs "${PIP_PKGS[@]}" 2>/dev/null)
if [[ ${#uncached[@]} -eq 0 ]]; then
  ok "wheel cache $PIPCACHE holds all ${#PIP_PKGS[@]} pinned wheels"
else
  warn "wheel cache $PIPCACHE lacks: ${uncached[*]} (the next restart will download them)"
fi

# torch from the base image
torch_info="$(python -c 'import torch; print(torch.__version__); print(torch.__file__); print(torch.cuda.is_available())' 2>&1)"
if [[ $? -ne 0 ]]; then
  fail "import torch failed: $(tail -1 <<<"$torch_info")"
else
  tver="$(sed -n 1p <<<"$torch_info")"; tfile="$(sed -n 2p <<<"$torch_info")"; tcuda="$(sed -n 3p <<<"$torch_info")"
  if [[ "$tfile" == "$PYLIB"* || -d "$PYLIB/torch" ]]; then
    fail "torch $tver is in $PYLIB, shadowing the base image: rm -rf $PYLIB/torch* and re-run"
  elif [[ "$tver" == "$BAD_TORCH_PREFIX"* ]]; then
    fail "torch is $tver (expected the base image's, not $BAD_TORCH_PREFIX): $tfile"
  else
    ok "torch $tver from base image ($tfile), cuda=$tcuda"
  fi
fi

# pip packages import
if imp_err="$(python -c "$IMPORT_CHECK" 2>&1)"; then
  ok "pylib imports ($(python -c 'import transformers;print("transformers", transformers.__version__)'))"
else
  fail "pylib import failed: $(tail -1 <<<"$imp_err")"
fi

# zero-byte HF snapshot files.
# Checked with os.stat from Python, not find: find here is bfs, which trusts the file type
# readdir reports, and this volume has reported intact symlinks as regular files (a bfs run
# counted 0 symlinks in a snapshot dir that ls showed as 21 good links).
# Seen causes of real zero-byte entries: snapshot symlink creation failed and left an empty
# regular file while blobs/ holds the data. Fix = rebuild snapshots/ only, never blobs/.
hub="$HF_HOME_DIR/hub"
if [[ -d "$hub" ]]; then
  HF_CHECK_PY="$(cat <<'PY'
import glob, os, sys
hub = sys.argv[1]
for mdir in sorted(glob.glob(os.path.join(hub, "models--*"))):
    bad = []
    for snap in glob.glob(os.path.join(mdir, "snapshots", "*")):
        for root, _, files in os.walk(snap):
            for f in files:
                p = os.path.join(root, f)
                try:
                    if os.stat(p).st_size == 0: bad.append(p)   # follows the link to its blob
                except OSError:
                    bad.append(p)                              # broken link
    if bad:
        repo = os.path.basename(mdir)[len("models--"):].replace("--", "/", 1)
        print(f"{repo}\t{len(bad)}\t{mdir}")
PY
)"
  hf_report="$(python3 -I - "$hub" <<<"$HF_CHECK_PY")"
  if [[ -z "$hf_report" ]]; then
    ok "HF snapshots: no zero-byte or broken files under $hub"
  else
    # Relink automatically: rebuild snapshots/ from blobs/ at the SAME revision. hf download checks
    # hashes against blobs/ and re-creates the links without re-downloading weights. blobs/ is untouched.
    while IFS=$'\t' read -r repo_id nz mdir; do
      rev="$(ls "$mdir/snapshots" 2>/dev/null | head -1)"
      echo "relinking $repo_id ($nz zero-byte/broken files) at revision ${rev:-<default>}"
      rm -rf "$mdir/snapshots"
      HF_HUB_OFFLINE=0 timeout 1800 "$PYBIN/hf" download "$repo_id" ${rev:+--revision "$rev"} >/dev/null 2>&1 \
        || echo "hf download failed for $repo_id"
    done <<<"$hf_report"
    left="$(python3 -I - "$hub" <<<"$HF_CHECK_PY")"
    if [[ -z "$left" ]]; then
      ok "HF snapshots: relinked automatically: $(cut -f1 <<<"$hf_report" | tr '\n' ' ')"
    else
      while IFS=$'\t' read -r repo_id nz mdir; do
        fail "HF $repo_id: still $nz zero-byte/broken snapshot files after the automatic relink"
      done <<<"$left"
    fi
  fi
else
  warn "no HF hub cache at $hub yet (models will download on first use)"
fi

# git push --dry-run: the repo is on ephemeral disk, so unpushable == work lost on restart
if push_out="$(timeout 60 git -C "$REPO_DIR" push --dry-run origin "HEAD:refs/heads/$(git -C "$REPO_DIR" branch --show-current)" 2>&1)"; then
  ok "git push --dry-run works"
else
  fail "git push --dry-run FAILED -- do not start long runs until fixed: $(tail -1 <<<"$push_out")"
fi

# ---------------------------------------------------------------- summary
printf '\n==================== bootstrap summary ====================\n'
printf '%s\n' "${SUMMARY[@]}"
printf '============================================================\n'
echo "open a new shell or run: source $ENV_FILE"
exit $FAILED

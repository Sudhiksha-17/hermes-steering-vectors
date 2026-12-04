#!/usr/bin/env bash
# bootstrap.sh -- rebuild this pod from scratch. Idempotent: safe to re-run.
#
#   bash bootstrap.sh <branch> [github_token]
#
# On a fresh pod:
#   curl -fsSL https://raw.githubusercontent.com/Sudhiksha-17/hermes-steering-vectors/main/bootstrap.sh \
#     -o /root/bootstrap.sh && bash /root/bootstrap.sh <branch> <token>
#
# Layout: everything installable goes on /root (fast, but ephemeral: wiped on restart);
# only data that must survive lives on /workspace (network volume: rejects chmod, and
# has repeatedly produced zero-byte files). The repo itself is on /root, so a pod that
# cannot push loses its work on restart -- the push check below is not optional.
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
PYLIB="/root/.pylib"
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

# ---------------------------------------------------------------- args
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: bash bootstrap.sh <branch> [github_token]" >&2
  exit 2
fi
BRANCH="$1"
TOKEN="${2:-}"

# ---------------------------------------------------------------- helpers
SUMMARY=()
FAILED=0
step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'FATAL: %s\n' "$*" >&2; exit 1; }
ok()   { SUMMARY+=("  OK    $*"); }
warn() { SUMMARY+=("  WARN  $*"); }
fail() { SUMMARY+=("  FAIL  $*"); FAILED=1; }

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
export PATH=${NODE_DIR}/bin:${NPM_PREFIX}/bin:${PYLIB}/bin:\$PATH   # PYLIB/bin: hf, accelerate CLIs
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
git config --global credential.helper "store --file=${CRED_FILE}"
if [[ -n "$TOKEN" ]]; then
  printf 'https://x-access-token:%s@github.com\n' "$TOKEN" > "$CRED_FILE"
  chmod 600 "$CRED_FILE" 2>/dev/null || true   # the volume refuses; reported below
  echo "wrote token to $CRED_FILE"
elif [[ ! -s "$CRED_FILE" ]]; then
  echo "no token given and $CRED_FILE is missing/empty: clone/push may fail"
fi
export GIT_TERMINAL_PROMPT=0   # never hang on a password prompt

if [[ ! -d "$REPO_DIR/.git" ]]; then
  git clone "$REPO_URL" "$REPO_DIR" || die "clone failed"
fi
cd "$REPO_DIR" || die "cannot cd to $REPO_DIR"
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
if [[ -z "$(git config user.name)" || -z "$(git config user.email)" ]]; then
  warn "git user.name/user.email unset: run git config --global user.name/user.email before committing"
fi

# ---------------------------------------------------------------- 5. pip --no-deps
step "pip packages (--no-deps) -> ${PYLIB}"
mkdir -p "$PYLIB"
missing=()
for spec in "${PIP_PKGS[@]}"; do
  name="${spec%%==*}"; ver="${spec##*==}"
  dist="${name//-/_}-${ver}.dist-info"
  compgen -G "$PYLIB/$dist" >/dev/null || missing+=("$spec")
done
if [[ ${#missing[@]} -eq 0 ]]; then
  echo "all ${#PIP_PKGS[@]} packages present"
else
  echo "installing: ${missing[*]}"
  # --upgrade lets --target replace a stale version already in the directory
  pip install --no-deps --upgrade --target "$PYLIB" "${missing[@]}" || die "pip install failed"
fi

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
    warn "/workspace rejects chmod (mode stays $mode): $CRED_FILE is readable by anyone on the pod; never put scripts that need +x there"
  fi
else
  fail "/workspace is not writable"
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
  hf_report="$(python3 -I - "$hub" <<'PY'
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
  if [[ -z "$hf_report" ]]; then
    ok "HF snapshots: no zero-byte or broken files under $hub"
  else
    while IFS=$'\t' read -r repo_id nz mdir; do
      blobs="$(du -sh "$mdir/blobs" 2>/dev/null | cut -f1)"
      fail "HF $repo_id: $nz zero-byte/broken snapshot files (blobs/ holds ${blobs:-0}). Re-run to confirm, then: rm -rf $mdir/snapshots && hf download $repo_id  (relinks from blobs/ in seconds, no re-download)"
    done <<<"$hf_report"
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

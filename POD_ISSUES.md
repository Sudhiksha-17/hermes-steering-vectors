# Pod issues found by `bootstrap.sh`

Found 2026-12-03 by running `bootstrap.sh phase10` on the H200 pod; fixes
applied and verified 2026-12-04. Each issue says what was wrong, how it was
confirmed, what it broke, and what was done.

## Status

| # | Issue | Status | Where fixed |
|---|---|---|---|
| 1 | phi-4 and OLMo-2-1B snapshot files were zero-byte | **Fixed** (relinked from `blobs/`) | HF cache on the volume |
| 2 | `find` misreports file types on this volume | **Worked around** (bootstrap checks with Python `os.stat`) | `main` `4dbfd5c` |
| 3 | 20 scripts hardcoded `/workspace/{runs,vectors,data}`, which don't exist | **Fixed** (repo-relative paths) | `phase10` `7006477` (not yet on `main`) |
| 4 | `/workspace` refuses chmod, so the git token is world-readable | **Open** (can't be fixed on this volume) | — |
| 5 | Stale `env.sh` checked into the repo | **Fixed** (deleted) | `phase10` `7006477` |
| 6 | `hf` CLI not on PATH | **Fixed** (found during the fix for 1) | `main` `4dbfd5c` |
| 7 | `run_phase4_probe.sh` stops the pod even when the push fails | **Open** (found during the fix for 3) | — |
| 8 | `/workspace` also refuses timestamps and chown, which broke pip `--target` and `git config` there | **Fixed** (packages on `/root`, wheel cache on the volume; identity repo-local) | `infra-hardening` |

Checks that passed throughout: torch 2.8.0+cu129 comes from the base image
(`/usr/local/lib/python3.12/dist-packages`) with CUDA available, not a stray
2.15 from `.pylib`. All 18 `.pylib` packages import. `git push --dry-run`
works.

Current `bootstrap.sh` summary on this pod: everything OK except the chmod
warning (issue 4).

---

## 1. phi-4 and OLMo-2-1B snapshot files were zero-byte (fixed)

**What was wrong.** Hugging Face stores each model in two parts:

- `blobs/`, which holds the real file contents, named by hash
- `snapshots/<revision>/`, which holds symlinks with the real filenames
  pointing into `blobs/`

`transformers` loads from `snapshots/`. For these two models, every entry in
`snapshots/` was an **empty regular file** instead of a symlink, while
`blobs/` held the full weights:

| Model | Empty snapshot files | `blobs/` size | Used for |
|---|---|---|---|
| `microsoft/phi-4` | 15 (all, including all 6 safetensors shards) | 28 G | Readability judge (`readability.py`, `confirm_judge.py`) |
| `allenai/OLMo-2-0425-1B` | 12 (all) | 5.6 G | Base-LM perplexity cap in gate v2 (`readability.py`, `phase4_probe.py`) |

**Likely cause.** When the models were first downloaded, creating the
symlinks on the network volume failed and left empty files behind.

**What it broke.** The readability gate couldn't load either model, and
CLAUDE.md treats readability as a first-class metric next to KL.

**Fix applied.** After confirming the problem was still there a day later, I
deleted only `snapshots/` and re-ran `hf download`. It checked hashes against
`blobs/` and rebuilt the links without downloading the weights again:

```bash
rm -rf /workspace/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots
hf download allenai/OLMo-2-0425-1B   # 12 s
rm -rf /workspace/.cache/huggingface/hub/models--microsoft--phi-4/snapshots
hf download microsoft/phi-4          # 19 s
```

**Verification.**

- Checked from Python: phi-4 has 21 entries, all symlinks, none empty, 243
  tensors readable. OLMo has 12 entries, all symlinks, none empty, 179
  tensors. Qwen has 9 entries, all symlinks, 434 tensors.
- `readability.Gate()` loads both models onto the GPU (157 s) and scores
  correctly: phi-4 rates *"You are a helpful assistant who always answers in
  French."* 0.99998 and a gibberish string 1.7e-8. OLMo's perplexity is 103
  for the readable text and 32,390 for the gibberish.

The relinked snapshots did not come back zero-byte, so the `--local-dir`
fallback wasn't needed. If it ever is: `hf download <repo> --local-dir
/workspace/models/<name>` writes real files with no symlinks, and the scripts
would then need to point at that path.

---

## 2. `find` misreports file types on this volume (worked around)

**What was seen.**

- On the first bootstrap run, `find -L ... -type f -size 0` reported all 9
  Qwen snapshot files as empty regular files. Minutes later, with nothing
  having touched them, the same paths read as valid symlinks.
- After the phi-4 relink, `find ... -type l` counted **0** symlinks in a
  folder where `ls -la` showed 21 good ones.

**Likely explanation.** `find` on this pod is `bfs`, which trusts the file
type that the directory listing reports instead of checking each file. This
network volume (`nobody:nogroup`, reported as 1.0P) seems to report those
types unreliably. Also, `ls -l` shows a size of 0 for every symlink here,
healthy ones included.

So one zero-byte reading from `find` is not proof of damage. It explains the
Qwen false alarm, and probably some of the earlier "Qwen snapshot is zero-byte
again" reports.

**Workaround** (`main` `4dbfd5c`):

- Bootstrap's HF check now walks `snapshots/` in Python and calls `os.stat`
  on every entry. That follows each link to its blob and reports empty files
  and broken links. It was tested on a fake cache: one empty file and one
  broken link were both flagged, and the healthy model passed.
- Bootstrap's cleanup of zero-byte files at `/workspace/{runs,vectors,data}`
  skips symlinks, since a symlink shows a size of 0 here too.
- The FAIL message still says to re-run before deleting anything.

**Advice for scripts.** Don't use `find` or `ls` sizes to judge files on
`/workspace`. Use `os.stat` or actually open the file. For long jobs, load
the models at the start of the job and fail early.

---

## 3. 20 scripts hardcoded `/workspace/{runs,vectors,data}` (fixed on `phase10`)

**What was wrong.** These paths used to be symlinks from `/workspace` into the
repo. The symlinks were lost (failed creation left zero-byte files), so the
paths didn't exist. Any script importing `common.py` failed as soon as it read
`/workspace/data/wildchat_prompts.json`.

**Fix** (`phase10` `7006477`). `common.py` now resolves every repo path from
its own location:

```python
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
VEC_DIR = os.path.join(REPO_DIR, "vectors")
OUT_DIR = os.path.join(REPO_DIR, "runs")
PROMPT_CACHE = os.path.join(REPO_DIR, "data", "wildchat_prompts.json")
```

Changes in the scripts:

- The 20 scripts import `VEC_DIR` / `OUT_DIR` from `common`, and their
  file constants are built from those (for example
  `FLOOR_RUN = f"{OUT_DIR}/..."`).
- `phase3_eval.py` hardcoded `/workspace` in a form the first grep missed
  (`Path("/workspace") / "runs"`). It now uses the script's own directory.
- `phase4_probe.py`: `STATUS_DOC` and its path calculations use `REPO_DIR`,
  and its resume instructions now point at `bootstrap.sh`.
- `run_phase4_probe.sh` works out the repo root from its own location and
  sources `/workspace/env.sh`.
- `precheck_p5.py`: `OUT_REPO == OUT`. It used to be a separate path because
  git can't add files through a symlink.
- Removed dead `sys.path` lines pointing at `/workspace` and
  `/workspace/.pylib`.

Paths that are *meant* to be on the volume were left alone: `HF_HOME`,
`/workspace/phase5_*`, `/workspace/phase10_runs`, and the push-failure
backups.

**Verification.**

- Every edited script imports, and every path constant resolves under the
  repo. Every input file exists except one, covered below.
- `oracle.py`, launched from `/tmp`, passes the Phase 0 gate (KL 16.2 at
  alpha 0.25, zero-steer KL 0.000) and writes its log to the repo's `runs/`
  (`runs/phase0_20261204_001234.json`).

**Known gap.** `token_attribution.py` needs `runs/phase1b_randrollouts_*.pt`.
That file is gitignored and was never committed, so rerun the script that
makes it before using `token_attribution.py`.

**Not yet on `main`.** `main` still has the `/workspace` paths until `phase10`
is merged.

---

## 4. `/workspace` refuses chmod (open)

`chmod 600` on any file in `/workspace` fails with `Operation not permitted`,
and the mode stays `666`. The git credential store is
`/workspace/.git-credentials` (kept there so the token survives restarts), so
the GitHub token is readable and writable by every process on the pod.

- **Reduce the risk:** use a fine-grained token scoped to this one repo, with
  contents read/write only.
- **Executables:** a script on `/workspace` can't be made `+x`. Run it with
  `bash script.sh`, or keep it on `/root`.
- **Alternative:** keep the token off the volume. Pass it to
  `bootstrap.sh <branch> <token>` on each fresh pod and point `CRED_FILE` at
  `/root/.git-credentials`, where chmod works. The cost is entering the token
  again after each restart.

---

## 5. Stale `env.sh` in the repo (fixed on `phase10`)

The committed `env.sh` pointed PATH and PYTHONPATH at `/workspace/.npm-global`,
`/workspace/.pylib` and `/workspace/nodejs`, which no longer exist. With it,
Python would silently fall back to whatever the base image had. It's deleted
(`phase10` `7006477`), and the README now says to run `bootstrap.sh` and
source `/workspace/env.sh`, which bootstrap writes on every run.

---

## 6. `hf` CLI not on PATH (fixed)

`pip install --target /root/.pylib` puts command-line tools such as `hf` and
`accelerate` in `/root/.pylib/bin`, and `env.sh` didn't add that directory.
As a result, the fix command in bootstrap's own report (`hf download ...`)
failed with `command not found`. `env.sh` now adds `/root/.pylib/bin` to PATH
(`main` `4dbfd5c`).

---

## 7. `run_phase4_probe.sh` stops the pod even when the push fails (open)

If the final `git push` fails, the runner commits locally and then stops the
pod anyway. The repo is on `/root`, which is wiped when the pod stops, so a
failed push loses the results. (Its message used to say the results were safe
"on the /workspace volume"; that wording is fixed, but the behaviour isn't.)
`run_phase10.sh` already handles this correctly by copying the results to
`/workspace/phase10_backup` before stopping. The same backup should be added
here before running the Phase 4 probe again.

---

## 8. The volume refuses timestamps and chown too: pip and `git config` broke (fixed)

Found 2026-12-18, after a restart, running the hardened bootstrap (`5bb90ee`).
Besides chmod (issue 4), the volume returns EPERM for `utime` and `chown`.
Plain writes, renames within the volume, deletes and symlinks all work.

- **pip:** `pip install --target /workspace/.pylib` failed (Errno 1). pip
  builds in `/tmp` and moves the files across devices, which goes through
  `shutil.copy2`, and that chmods.
- **git:** `git config --file /workspace/.gitconfig ...` failed with "chmod on
  .gitconfig.lock failed" once the file existed. git copies the existing
  file's mode onto its lock file.
- **Also:** the RunPod image sets `PIP_CACHE_DIR=/workspace/.cache/pip/`. pip
  disabled that cache itself, because of the ownership mismatch.

**Fix (`bootstrap.sh`, `restore_from_bundles.sh`):**

- **Packages** go to `/root/.pylib`. The persistent part is a wheel cache,
  `/workspace/.pipcache`.
  - pip installs with `--no-index --find-links`, so it only reads the cache.
  - Missing or corrupt wheels are downloaded to `/root`. Each is written onto
    the volume with a plain write and a same-volume rename.
  - pip's own cache is `/root/.cache/pip`.
- **Identity and credential helper** are repo-local (`.git/config` on `/root`).
  The identity comes from the most frequent author on the branch's history;
  `GIT_USER_NAME`/`GIT_USER_EMAIL` override it. `GIT_CONFIG_GLOBAL` is unset.
- **Tested:** with the cache full and every proxy and the index URL pointed at
  a dead port, a reinstall into a fresh directory took 21 s, made no network
  fetches, and imported cleanly. A zeroed cached wheel was detected, deleted
  and re-fetched.

---

## Why the push check matters

The repo lives on `/root`, which is wiped on restart. Any results, code or
`runs/*.json` that haven't been pushed when the pod stops are gone. Bootstrap
runs `git push --dry-run` and reports a FAIL if it doesn't work (no token, an
expired token, or no network). **Don't start a long run while that check is
failing.**

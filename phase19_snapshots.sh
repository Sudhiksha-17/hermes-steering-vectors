#!/usr/bin/env bash
# Model-snapshot preflight (as run_phase18.sh): any zero-byte / broken snapshot file -> rebuild snapshots/ from blobs/
# with `hf download` (online only for the relink), then recheck. Exit 1 if still broken.
set -uo pipefail
source /workspace/env.sh
report() {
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
bad="$(report)"
[ -z "$bad" ] && { echo "[p19] snapshots OK"; exit 0; }
while IFS=$'\t' read -r repo mdir; do
  echo "[p19] relinking $repo (zero-byte or broken snapshot files; blobs intact)"
  rm -rf "$mdir/snapshots" && HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 timeout 1800 hf download "$repo" >/dev/null 2>&1
done <<<"$bad"
bad="$(report)"
[ -z "$bad" ] || { echo "[p19] snapshots still broken: $bad"; exit 1; }
echo "[p19] snapshots relinked and verified"

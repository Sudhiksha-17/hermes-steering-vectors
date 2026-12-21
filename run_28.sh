#!/bin/bash
# Phase 28 driver (PHASE28_SPEC.md §14): runs pipeline_28.py under `timeout 6h` per segment, restarting from the last
# verified stage. After 3 consecutive failures of the same stage: write the results with the reason and run the end
# stage (`pipeline_28.py finish`). A BLOCKED file (failed push or bundle) stops everything and the pod stays up.
# The end stage stops the pod once everything is pushed and bundled (F1, user instruction).
export PYTHONPATH=/root/.pylib HF_HOME=/workspace/.cache/huggingface HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
unset GIT_CONFIG_GLOBAL
cd /root/hermes-steering-vectors || exit 1
last=""; fails=0
while true; do
  [ -f PHASE28_BLOCKED.txt ] && { echo "BLOCKED file present; stopping, pod left running"; exit 4; }
  echo "=== segment start $(date -u)"
  timeout 6h python pipeline_28.py
  rc=$?
  echo "=== segment exit rc=$rc $(date -u)"
  [ -f PHASE28_BLOCKED.txt ] && { echo "BLOCKED; pod left running"; exit 4; }
  if python - <<'E'
import json,sys
s=json.load(open("runs/phase28/status.json"))
sys.exit(0 if s.get("end",{}).get("state")=="done" else 1)
E
  then echo "pipeline finished"; exit 0; fi
  stage=$(python - <<'E'
import json
s=json.load(open("runs/phase28/status.json"))
print(next((k for k,v in s.items() if v.get("state")!="done"), "unknown"))
E
)
  if [ "$stage" = "$last" ]; then fails=$((fails+1)); else fails=1; last=$stage; fi
  echo "stage $stage failed ($fails consecutive)"
  if [ $fails -ge 3 ]; then
    timeout 2h python pipeline_28.py finish "unrecoverable crash: stage $stage failed 3 times in a row (rc $rc)"
    exit 5
  fi
  sleep 60
done

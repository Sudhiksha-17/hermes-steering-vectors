#!/bin/bash
# Job driver (distill): run pipeline_distill.py under `timeout 6h` per segment, restarting
# from the last verified stage. After 3 consecutive failures of the same stage: write the results with the reason and
# run the end stage (no pod stop: post-pilot override) (`pipeline_distill.py finish`). A BLOCKED file (failed push) stops everything; the pod stays up.
export PYTHONPATH=/root/.pylib HF_HOME=/workspace/.cache/huggingface HF_HUB_DISABLE_PROGRESS_BARS=1
unset GIT_CONFIG_GLOBAL
cd /root/wt/distill-pilot || exit 1
last=""; fails=0
while true; do
  [ -f DISTILL_PILOT_BLOCKED.txt ] && { echo "BLOCKED file present; stopping, pod left running"; exit 4; }
  echo "=== segment start $(date -u)"
  timeout 6h python pipeline_distill.py
  rc=$?
  echo "=== segment exit rc=$rc $(date -u)"
  [ -f DISTILL_PILOT_BLOCKED.txt ] && { echo "BLOCKED; pod left running"; exit 4; }
  if python - <<'E'
import json,sys
s=json.load(open("runs/distill_pilot/status.json"))
sys.exit(0 if s.get("end",{}).get("state")=="done" else 1)
E
  then echo "pipeline finished"; exit 0; fi
  stage=$(python - <<'E'
import json
s=json.load(open("runs/distill_pilot/status.json"))
print(next((k for k,v in s.items() if v.get("state")!="done"), "unknown"))
E
)
  if [ "$stage" = "$last" ]; then fails=$((fails+1)); else fails=1; last=$stage; fi
  echo "stage $stage failed ($fails consecutive)"
  if [ $fails -ge 3 ]; then
    timeout 2h python pipeline_distill.py finish "unrecoverable crash: stage $stage failed 3 times in a row (rc $rc)"
    exit 5
  fi
  sleep 60
done

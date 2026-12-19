#!/bin/bash
# Every 15 minutes: log tail, status, GPU, and how many pipeline runs are active, into /workspace/MONITOR.md
# (post-pilot spec §3). Flags "no progress for 45 minutes" when no status file or log changed in that time.
# Diagnosis and fixes are done by hand; this only keeps the notes.
M=/workspace/MONITOR.md
LOGS="/workspace/phase25_chain.log"
STS="/root/hermes-steering-vectors/runs/phase25a/status.json /root/wt/phase18-control/runs/phase18_control/status.json /root/wt/distill-pilot/runs/distill_pilot/status.json"
while true; do
  {
    echo ""
    echo "## $(date -u +%FT%TZ) (automatic)"
    n=$(pgrep -fc "python pipeline_(25a|18c|distill).py$")
    echo "- active pipeline drivers (top-level python processes): $n; chain running: $(pgrep -fc run_overnight.sh)"
    for s in $STS; do
      [ -f "$s" ] && echo "- $(basename $(dirname $s)): $(python3 -c "import json,sys;d=json.load(open('$s'));k=list(d)[-1];print(k, d[k].get('state'), d[k].get('time'))")"
    done
    echo "- GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    echo "- log tail: $(tail -c 600 $LOGS 2>/dev/null | tr '\n' ' ' | tail -c 400)"
    newest=$(stat -c %Y $STS $LOGS 2>/dev/null | sort -n | tail -1)
    [ -n "$newest" ] && [ $(( $(date +%s) - newest )) -gt 2700 ] && echo "- **NO PROGRESS for over 45 minutes: investigate**"
    [ -f /root/hermes-steering-vectors/PHASE25_BLOCKED.txt ] && echo "- PHASE25_BLOCKED.txt present"
  } >> $M
  sleep 900
done

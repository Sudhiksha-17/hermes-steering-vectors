#!/bin/bash
# Every 15 minutes: status, GPU, active processes and log tail into /workspace/MONITOR.md (PHASE28_SPEC.md §14).
# Flags "no progress for 45 minutes". Diagnosis and fixes are done by hand; this only keeps the notes.
M=/workspace/MONITOR.md
LOG=/workspace/phase28_chain.log
STS=/root/hermes-steering-vectors/runs/phase28/status.json
echo -e "\n# Phase 28 monitoring (started $(date -u +%FT%TZ))" >> $M
while true; do
  {
    echo ""
    echo "## $(date -u +%FT%TZ) (automatic)"
    echo "- pipeline processes: $(pgrep -fc 'python pipeline_28.py'); driver running: $(pgrep -fc run_28.sh)"
    [ -f "$STS" ] && echo "- last stage: $(python3 -c "import json;d=json.load(open('$STS'));k=list(d)[-1];print(k, d[k].get('state'), d[k].get('time'))")"
    echo "- GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null)"
    echo "- log tail: $(tail -c 600 $LOG 2>/dev/null | tr '\n' ' ' | tail -c 400)"
    newest=$(stat -c %Y $STS $LOG 2>/dev/null | sort -n | tail -1)
    [ -n "$newest" ] && [ $(( $(date +%s) - newest )) -gt 2700 ] && echo "- **NO PROGRESS for over 45 minutes: investigate**"
    [ -f /root/hermes-steering-vectors/PHASE28_BLOCKED.txt ] && echo "- PHASE28_BLOCKED.txt present"
  } >> $M
  pgrep -fc run_28.sh >/dev/null || { echo "- driver no longer running; monitor exits" >> $M; exit 0; }
  sleep 900
done

#!/bin/bash
export PYTHONPATH=/root/.pylib HF_HOME=/workspace/.cache/huggingface
unset GIT_CONFIG_GLOBAL
cd /root/hermes-steering-vectors
for s in texts train samples; do
  echo "=== stage $s $(date)"
  timeout 6h python analysis/gateB.py $s || { echo "STAGE $s FAILED rc=$?"; exit 1; }
done
echo "=== chain1 done $(date)"

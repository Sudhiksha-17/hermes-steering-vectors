#!/bin/bash
export PYTHONPATH=/root/.pylib HF_HOME=/workspace/.cache/huggingface
unset GIT_CONFIG_GLOBAL
cd /root/hermes-steering-vectors
while ! grep -q "chain1 done" runs/phase22v2_gateB_chain1.log; do
  grep -q "FAILED" runs/phase22v2_gateB_chain1.log && { echo "chain1 failed"; exit 1; }
  sleep 60
done
( for s in g1 d; do echo "=== stage $s $(date)"; timeout 6h python analysis/gateB.py $s || { echo "STAGE $s FAILED"; exit 1; }; done; echo "=== chainA done $(date)" ) > runs/phase22v2_gateB_chainA.log 2>&1 &
( for s in judge axb; do echo "=== stage $s $(date)"; timeout 6h python analysis/gateB.py $s || { echo "STAGE $s FAILED"; exit 1; }; done; echo "=== chainB done $(date)" ) > runs/phase22v2_gateB_chainB.log 2>&1 &
wait

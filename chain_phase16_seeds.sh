#!/usr/bin/env bash
# Phase 16 seed replication (PHASE16_SEEDS_PREDICTION.md): C3s1, bases1, C3s2, bases2 at step 200 only, then the
# collapse probe and paired SEs. Each runner pre-flights (clean tree, verified push) and pushes as it goes.
cd "$(dirname "$0")"
source /workspace/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
for r in C3s1 bases1 C3s2 bases2; do
  CKPTS=200 SKIP_PROBE=1 bash run_phase16.sh "$r"; echo "[chain] $r exit $?"
done
python -u phase16_collapse.py > runs/phase16_collapse_stdout.log 2>&1; echo "[chain] probe exit $?"
python -u phase16_paired_se.py C3 base C3s1 bases1 C3s2 bases2 > runs/phase16_paired_se_stdout.log 2>&1
echo "[chain] paired SE exit $?"
git add -f runs/phase16_collapse.json runs/phase16_collapse_stdout.log PHASE16_COLLAPSE.md runs/phase16_paired_se.json \
  runs/phase16_paired_se_stdout.log
git commit -q -m "Phase 16: seed replication probe and paired SEs

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && GIT_TERMINAL_PROMPT=0 git push -q origin phase16
echo "[chain] done"

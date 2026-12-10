#!/usr/bin/env bash
# Phase 16 C2 (PHASE16_C2_PREDICTION.md): C2, C2s1, C2s2 at G 24, step 200 only, then paired SEs (incl. same-seed C3).
cd "$(dirname "$0")"
source /workspace/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
for r in C2 C2s1 C2s2; do
  CKPTS=200 SKIP_PROBE=1 bash run_phase16.sh "$r"; echo "[chain] $r exit $?"
done
python -u phase16_paired_se.py C3 base C3s1 bases1 C3s2 bases2 C2 C2s1 C2s2 > runs/phase16_paired_se_stdout.log 2>&1
echo "[chain] paired SE exit $?"
git add -f runs/phase16_paired_se.json runs/phase16_paired_se_stdout.log
git commit -q -m "Phase 16: C2 paired SEs (incl. same-seed C3)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && GIT_TERMINAL_PROMPT=0 git push -q origin phase16
echo "[chain] done"
